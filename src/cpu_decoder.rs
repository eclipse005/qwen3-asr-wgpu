use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, bail, Result};
use half::f16;
use rayon::prelude::*;

use crate::decoder::{TextConfig, KV_INITIAL_CAP, KV_STEP};
use crate::quant::{self, PackedMatrix, PreparedA8};
use crate::weights::{self, RawTensor};

struct Mat {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn load(w: &HashMap<String, RawTensor>, name: &str) -> Result<Self> {
        let (data, shape) = weights::get_f16(w, name)?;
        anyhow::ensure!(shape.len() == 2, "{name}: shape {shape:?}");
        Ok(Self {
            data: data.iter().map(|v| v.to_f32()).collect(),
            rows: shape[0],
            cols: shape[1],
        })
    }

    fn batch_dot(&self, x: &[f16], rows: usize, out: &mut [f16]) {
        debug_assert_eq!(x.len(), rows * self.cols);
        debug_assert_eq!(out.len(), rows * self.rows);
        if rows >= 2 {
            let xs = widen_batch(x, rows, self.cols);
            let mut acc = vec![0.0f32; rows * self.rows];
            gemm_row_major(&mut acc, &xs, &self.data, rows, self.rows, self.cols, 0.0);
            out.par_iter_mut().enumerate().for_each(|(i, y)| *y = f16::from_f32(acc[i]));
            return;
        }
        let acc = self.dot_transposed(x, rows);
        let n_out = self.rows;
        out.par_iter_mut()
            .enumerate()
            .for_each(|(i, y)| *y = f16::from_f32(acc[(i % n_out) * rows + i / n_out]));
    }

    fn batch_dot_acc(&self, x: &[f16], rows: usize, h: &mut [f16]) {
        debug_assert_eq!(x.len(), rows * self.cols);
        debug_assert_eq!(h.len(), rows * self.rows);
        if rows >= 2 {
            let xs = widen_batch(x, rows, self.cols);
            let mut acc = vec![0.0f32; rows * self.rows];
            gemm_row_major(&mut acc, &xs, &self.data, rows, self.rows, self.cols, 0.0);
            h.par_iter_mut()
                .enumerate()
                .for_each(|(i, y)| *y = f16::from_f32(y.to_f32() + acc[i]));
            return;
        }
        let acc = self.dot_transposed(x, rows);
        let n_out = self.rows;
        h.par_iter_mut().enumerate().for_each(|(i, y)| {
            *y = f16::from_f32(y.to_f32() + acc[(i % n_out) * rows + i / n_out]);
        });
    }

    fn dot_transposed(&self, x: &[f16], rows: usize) -> Vec<f32> {
        const OB: usize = 64;
        let (n_out, cols) = (self.rows, self.cols);
        let mut xs = vec![0.0f32; rows * cols];
        xs.par_chunks_mut(cols)
            .zip(x.par_chunks(cols))
            .for_each(|(dst, src)| {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = s.to_f32();
                }
            });
        let mut acc = vec![0.0f32; n_out * rows];
        acc.par_chunks_mut(OB * rows).enumerate().for_each(|(bi, block)| {
            let o0 = bi * OB;
            for (oi, orow) in block.chunks_mut(rows).enumerate() {
                let o = o0 + oi;
                let w_row = &self.data[o * cols..(o + 1) * cols];
                for (r, y) in orow.iter_mut().enumerate() {
                    let x_row = &xs[r * cols..(r + 1) * cols];
                    // Apple silicon: the same four lanes in one `f32x4` register.
                    // `vmulq` + `vaddq` (not `vfmaq`) keeps the scalar loop's two roundings, and
                    // the lane sum is the scalar `(a0 + a1) + (a2 + a3)`, so the result is
                    // bit-identical.
                    let quads = cols / 4;
                    #[cfg(target_arch = "aarch64")]
                    let mut s = {
                        use core::arch::aarch64::*;
                        let mut a = unsafe { vdupq_n_f32(0.0) };
                        unsafe {
                            for q in 0..quads {
                                let wv = vld1q_f32(w_row.as_ptr().add(q * 4));
                                let xv = vld1q_f32(x_row.as_ptr().add(q * 4));
                                a = vaddq_f32(a, vmulq_f32(wv, xv));
                            }
                        }
                        let mut lanes = [0.0f32; 4];
                        unsafe { vst1q_f32(lanes.as_mut_ptr(), a) };
                        (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
                    };
                    #[cfg(not(target_arch = "aarch64"))]
                    let mut s = {
                        let mut a = [0.0f32; 4];
                        for q in 0..quads {
                            let k = q * 4;
                            a[0] += w_row[k] * x_row[k];
                            a[1] += w_row[k + 1] * x_row[k + 1];
                            a[2] += w_row[k + 2] * x_row[k + 2];
                            a[3] += w_row[k + 3] * x_row[k + 3];
                        }
                        (a[0] + a[1]) + (a[2] + a[3])
                    };
                    for k in quads * 4..cols {
                        s += w_row[k] * x_row[k];
                    }
                    *y = s;
                }
            }
        });
        acc
    }
}

enum Linear {
    Float(Mat),
    W8A8(PackedMatrix),
}

impl Linear {
    fn load(w: &HashMap<String, RawTensor>, name: &str, packed: bool, n: usize, k: usize) -> Result<Self> {
        if packed {
            Ok(Self::W8A8(PackedMatrix::load(w, name, n, k)?))
        } else {
            Ok(Self::Float(Mat::load(w, name)?))
        }
    }

    /// Q/K/V and gate/up share one activation pack, with no float weight expansion.
    fn run<const N: usize>(
        x: &[f16],
        rows: usize,
        jobs: [(&Self, &mut [f16]); N],
        residual: bool,
    ) -> Result<()> {
        let a8 = jobs.iter().find_map(|(m, _)| match m {
            Self::W8A8(p) => Some(PreparedA8::new(x, rows, p.k)),
            _ => None,
        }).transpose()?;
        for (m, out) in jobs {
            match m {
                Self::Float(f) if residual => f.batch_dot_acc(x, rows, out),
                Self::Float(f) => f.batch_dot(x, rows, out),
                Self::W8A8(p) => p.project(a8.as_ref().expect("W8A8 inputs were prepared"), out, residual),
            }
        }
        Ok(())
    }
}

struct Layer {
    iln: Vec<f32>,
    pln: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn load(w: &HashMap<String, RawTensor>, prefix: &str, cfg: &TextConfig, packed: bool) -> Result<Self> {
        let (h, q, k, i) = (cfg.hidden_size, cfg.q_dim(), cfg.kv_dim(), cfg.intermediate_size);
        let linear = |name, n, k| Linear::load(w, &format!("{prefix}.{name}.weight"), packed, n, k);
        let vec_f32 = |n: &str| -> Result<Vec<f32>> {
            Ok(weights::get_vector(w, &format!("{prefix}.{n}"))?
                .into_iter()
                .map(|v| v.to_f32())
                .collect())
        };
        Ok(Self {
            iln: vec_f32("input_layernorm.weight")?,
            pln: vec_f32("post_attention_layernorm.weight")?,
            qn: vec_f32("self_attn.q_norm.weight")?,
            kn: vec_f32("self_attn.k_norm.weight")?,
            q_proj: linear("self_attn.q_proj", q, h)?,
            k_proj: linear("self_attn.k_proj", k, h)?,
            v_proj: linear("self_attn.v_proj", k, h)?,
            o_proj: linear("self_attn.o_proj", h, q)?,
            gate: linear("mlp.gate_proj", i, h)?,
            up: linear("mlp.up_proj", i, h)?,
            down: linear("mlp.down_proj", h, i)?,
        })
    }
}

/// The host-side decoder.  Its method set mirrors [`crate::decoder::WgpuTextDecoder`]
/// so the caller can switch between them with one enum.
pub struct CpuTextDecoder {
    cfg: TextConfig,
    embed: Vec<f16>,
    vocab: usize,
    hs: usize,
    layers: Vec<Layer>,
    packed: bool,
    norm_w: Vec<f32>,
    pub max_seq: usize,
    /// KV slots actually allocated: [`KV_INITIAL_CAP`] after load, grown on
    /// demand up to `max_seq`.  Both caches are strided by this, not by the
    /// ceiling.
    pub cap: usize,
    /// Positions already in the KV cache (the GPU decoder's `pos`).
    pub pos: usize,
    last_token: u32,
    cos: Vec<f32>,
    sin: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    /// Milliseconds per phase (norm, projections, rope, attention, mlp) —
    /// filled in by [`Self::forward`] and printed by `QASR_CPU_PROFILE=1`.
    pub profile: [f64; 5],
}

impl CpuTextDecoder {
    /// Build the decoder from `{prefix}.*` weights.
    ///
    /// `max_seq` is the ceiling on `seq_len + max_new_tokens`; both f32 KV caches
    /// start at [`KV_INITIAL_CAP`] slots and grow up to it on demand.
    pub fn load(
        model_dir: &Path,
        prefix: &str,
        cfg: TextConfig,
        max_seq: usize,
        rope_positions: usize,
    ) -> Result<Self> {
        let w = weights::load_tensors(model_dir)?;
        let packed = quant::detect(&w, &cfg, prefix)?;
        let hs = cfg.hidden_size;
        let (embed, shape) = weights::get_f16(&w, &format!("{prefix}.embed_tokens.weight"))?;
        if shape.len() != 2 || shape[0] != cfg.vocab_size || shape[1] != hs {
            bail!("embed_tokens is {shape:?}, expected [{}, {}]", cfg.vocab_size, hs);
        }
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| Layer::load(&w, &format!("{prefix}.layers.{i}"), &cfg, packed))
            .collect::<Result<Vec<_>>>()?;
        let norm_w: Vec<f32> = weights::get_vector(&w, &format!("{prefix}.norm.weight"))?
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        let zeros = vec![0.0f32; rope_positions * cfg.head_dim];
        let cap = KV_INITIAL_CAP.min(max_seq);
        let kv = cfg.num_key_value_heads * cap * cfg.head_dim;
        Ok(Self {
            vocab: cfg.vocab_size,
            hs,
            embed,
            layers,
            packed,
            norm_w,
            max_seq,
            cap,
            pos: 0,
            last_token: 0,
            cos: zeros.clone(),
            sin: zeros,
            k_cache: vec![0.0; cfg.num_hidden_layers * kv],
            v_cache: vec![0.0; cfg.num_hidden_layers * kv],
            profile: [0.0; 5],
            cfg,
        })
    }

    /// The f16-rounded RoPE tables, exactly as the GPU consumes them.
    pub fn set_rope_tables(&mut self, cos: &[f16], sin: &[f16]) {
        let hd = self.cfg.head_dim;
        self.cos = cos.iter().map(|v| v.to_f32()).collect();
        self.sin = sin.iter().map(|v| v.to_f32()).collect();
        debug_assert_eq!(self.cos.len() % hd, 0);
    }

    /// Grow both KV caches so that they hold `need` positions.
    ///
    /// Same contract as the GPU decoder's: grow-only, stepped ([`KV_STEP`]), and
    /// a request that already fits costs one comparison.
    pub fn ensure_capacity(&mut self, need: usize) -> usize {
        let target = (need.div_ceil(KV_STEP) * KV_STEP).min(self.max_seq).max(self.cap);
        if target == self.cap {
            return self.cap;
        }
        let t0 = std::time::Instant::now();
        let prev = self.cap;
        let n = self.cfg.num_hidden_layers * self.cfg.num_key_value_heads * target * self.cfg.head_dim;
        // Release before reallocating: the old contents are dead (every sequence
        // writes its KV from position zero), and holding both would double the
        // transient peak of an already large allocation.
        self.k_cache = Vec::new();
        self.v_cache = Vec::new();
        self.k_cache = vec![0.0f32; n];
        self.v_cache = vec![0.0f32; n];
        self.cap = target;
        eprintln!(
            "[kv] cpu capacity {prev} -> {target} slots ({:.0} MiB host) in {:.1} ms",
            (2 * n * 4) as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        self.cap
    }

    fn rope_at(&self, pos: usize, j: usize) -> (f32, f32) {
        let hd = self.cfg.head_dim;
        (self.cos[pos * hd + j], self.sin[pos * hd + j])
    }

    fn embed_row(&self, token: u32, out: &mut [f16]) {
        let row = &self.embed[token as usize * self.hs..(token as usize + 1) * self.hs];
        out.copy_from_slice(row);
    }

    fn rms_norm_row(&self, x: &[f16], w: &[f32], out: &mut [f16]) {
        let n = x.len();
        let mut sum2 = 0.0f32;
        for v in x {
            let f = v.to_f32();
            sum2 += f * f;
        }
        let inv = 1.0f32 / (sum2 / n as f32 + self.cfg.rms_norm_eps).sqrt();
        for i in 0..n {
            out[i] = f16::from_f32(x[i].to_f32() * inv * w[i]);
        }
    }

    fn norm_rope_head(&self, raw: &[f16], nw: &[f32], pos: usize, out: &mut [f16]) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        let mut sum2 = 0.0f32;
        for v in raw {
            let f = v.to_f32();
            sum2 += f * f;
        }
        let inv = 1.0f32 / (sum2 / hd as f32 + self.cfg.rms_norm_eps).sqrt();
        for j in 0..hd {
            let xj = raw[j].to_f32() * inv * nw[j];
            let (pj, sign) = if j < half { (j + half, -1.0f32) } else { (j - half, 1.0f32) };
            let xp = raw[pj].to_f32() * inv * nw[pj];
            let (c, s) = self.rope_at(pos, j);
            out[j] = f16::from_f32(xj * c + sign * xp * s);
        }
    }

    fn attention(&self, q: &[f16], layer: usize, q0: usize, attn: &mut [f16]) {
        let (nqh, nkvh, hd) = (self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let rep = nqh / nkvh;
        let kv_stride = self.cap * hd;
        let base = layer * nkvh * kv_stride;
        let _cur = (q0 + attn.len() / (nqh * hd)).min(self.max_seq);

        let row_elems = nqh * hd;
        attn.par_chunks_mut(hd)
            .enumerate()
            .map_init(
                || {
                    (
                        vec![0.0f32; self.cap],
                        vec![0.0f32; hd],
                        vec![0.0f32; hd],
                    )
                },
                |(scores, acc, qrow), (hi, out)| {
            let (r, h) = (hi / nqh, hi % nqh);
            let pos = q0 + r;
            let valid = (pos + 1).min(self.cap);
            {
                let qh = &q[r * row_elems + h * hd..r * row_elems + (h + 1) * hd];
                for (d, s) in qrow.iter_mut().zip(qh) {
                    *d = s.to_f32();
                }
                let kh = h / rep;
                let kh_base = base + kh * kv_stride;
                let krow_all = &self.k_cache[kh_base..kh_base + valid * hd];
                let vrow_all = &self.v_cache[kh_base..kh_base + valid * hd];
                let mut best = f32::NEG_INFINITY;
                let quads = hd / 4;
                for t in 0..valid {
                    let krow = &krow_all[t * hd..(t + 1) * hd];
                    let mut a = [0.0f32; 4];
                    for q in 0..quads {
                        let j = q * 4;
                        a[0] += qrow[j] * krow[j];
                        a[1] += qrow[j + 1] * krow[j + 1];
                        a[2] += qrow[j + 2] * krow[j + 2];
                        a[3] += qrow[j + 3] * krow[j + 3];
                    }
                    let dot = (a[0] + a[1]) + (a[2] + a[3]);
                    let s = dot * scale;
                    scores[t] = s;
                    if s > best {
                        best = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in scores[..valid].iter_mut() {
                    *s = (*s - best).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                for a in acc.iter_mut() {
                    *a = 0.0;
                }
                for (t, sc) in scores[..valid].iter().enumerate() {
                    let w = sc * inv;
                    let vrow = &vrow_all[t * hd..(t + 1) * hd];
                    for j in 0..hd {
                        acc[j] += w * vrow[j];
                    }
                }
                for j in 0..hd {
                    out[j] = f16::from_f32(acc[j]);
                }
            }
        })
        .for_each(|_| {});
    }

    fn forward(&mut self, x: &mut [f16], q0: usize, rows: usize) -> Result<()> {
        let hs = self.hs;
        let (nqh, nkvh, hd) = (self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim);
        let (q_dim, kv_dim) = (nqh * hd, nkvh * hd);
        let inter = self.cfg.intermediate_size;
        let kv_stride = self.cap * hd;

        let mut normed = vec![f16::from_f32(0.0); rows * hs];
        let mut q = vec![f16::from_f32(0.0); rows * q_dim];
        let mut k = vec![f16::from_f32(0.0); rows * kv_dim];
        let mut v = vec![f16::from_f32(0.0); rows * kv_dim];
        let mut attn = vec![f16::from_f32(0.0); rows * q_dim];
        let mut norm2 = vec![f16::from_f32(0.0); rows * hs];
        let mut gate = vec![f16::from_f32(0.0); rows * inter];
        let mut up = vec![f16::from_f32(0.0); rows * inter];

        let mut timings = [0.0f64; 5];
        let mut mark = std::time::Instant::now();
        for (li, layer) in self.layers.iter().enumerate() {
            for r in 0..rows {
                let (src, dst) = (&x[r * hs..(r + 1) * hs], &mut normed[r * hs..(r + 1) * hs]);
                self.rms_norm_row(src, &layer.iln, dst);
            }
            timings[0] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();
            Linear::run(&normed, rows, [(&layer.q_proj, &mut q), (&layer.k_proj, &mut k),
                (&layer.v_proj, &mut v)], false)?;
            timings[1] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();

            let k_layer = li * nkvh * kv_stride;
            let v_off = li * nkvh * kv_stride;
            let mut raw = vec![f16::from_f32(0.0); hd];
            let mut tmp = vec![f16::from_f32(0.0); hd];
            for r in 0..rows {
                let pos = q0 + r;
                for h in 0..nqh {
                    let off = r * q_dim + h * hd;
                    raw.copy_from_slice(&q[off..off + hd]);
                    self.norm_rope_head(&raw, &layer.qn, pos, &mut tmp);
                    q[off..off + hd].copy_from_slice(&tmp);
                }
                for h in 0..nkvh {
                    let off = r * kv_dim + h * hd;
                    raw.copy_from_slice(&k[off..off + hd]);
                    self.norm_rope_head(&raw, &layer.kn, pos, &mut tmp);
                    let dst = k_layer + h * kv_stride + pos * hd;
                    for (d, t) in self.k_cache[dst..dst + hd].iter_mut().zip(&tmp) {
                        *d = t.to_f32();
                    }
                    let dv = v_off + h * kv_stride + pos * hd;
                    for (d, s) in self.v_cache[dv..dv + hd].iter_mut().zip(&v[off..off + hd]) {
                        *d = s.to_f32();
                    }
                }
            }

            timings[2] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();
            self.attention(&q, li, q0, &mut attn);
            timings[3] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();

            Linear::run(&attn, rows, [(&layer.o_proj, x)], true)?;
            timings[1] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();

            for r in 0..rows {
                let (src, dst) = (&x[r * hs..(r + 1) * hs], &mut norm2[r * hs..(r + 1) * hs]);
                self.rms_norm_row(src, &layer.pln, dst);
            }

            Linear::run(&norm2, rows, [(&layer.gate, &mut gate), (&layer.up, &mut up)], false)?;
            for (gr, ur) in gate.chunks_mut(inter).zip(up.chunks(inter)) {
                for i in 0..inter {
                    let g = gr[i].to_f32();
                    let silu = g / (1.0 + (-g).exp());
                    gr[i] = f16::from_f32(silu * ur[i].to_f32());
                }
            }
            Linear::run(&gate, rows, [(&layer.down, x)], true)?;
            timings[4] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();
        }
        for (a, b) in self.profile.iter_mut().zip(timings) {
            *a += b;
        }
        Ok(())
    }

    fn final_norm_logits(&self, x: &[f16]) -> Vec<f32> {
        let hs = self.hs;
        let mut normed = vec![f16::from_f32(0.0); hs];
        self.rms_norm_row(&x[x.len() - hs..], &self.norm_w, &mut normed);
        let mut logits = vec![0.0f32; self.vocab];
        logits.par_iter_mut().enumerate().for_each(|(t, out)| {
            let row = &self.embed[t * hs..(t + 1) * hs];
            let mut acc = 0.0f32;
            for (wv, xv) in row.iter().zip(&normed) {
                acc += wv.to_f32() * xv.to_f32();
            }
            *out = acc;
        });
        logits
    }

    fn argmax(&self, logits: &[f32]) -> i32 {
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        best as i32
    }

    /// The GPU decoder's `prefill`: run `s` positions of f16 hidden states
    /// (little-endian words, `[s][hs]`) through every layer, then return the
    /// argmax of the last position.
    pub fn prefill(&mut self, hidden_words: &[u8], s: usize, kv_start: usize) -> Result<i32> {
        let hs = self.hs;
        anyhow::ensure!(hidden_words.len() >= s * hs * 2, "prefill hidden size mismatch");
        anyhow::ensure!(
            kv_start + s <= self.max_seq,
            "prefill needs {} positions, max_seq is {}",
            kv_start + s,
            self.max_seq
        );
        let mut x: Vec<f16> = hidden_words[..s * hs * 2]
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let t0 = std::time::Instant::now();
        self.forward(&mut x, kv_start, s)?;
        self.pos = kv_start + s;
        if std::env::var("QASR_CPU_PROFILE").is_ok() {
            let [norm, proj, rope, attn, mlp] = self.profile;
            eprintln!(
                "[cpu] prefill {} rows: norm {norm:.0} / proj {proj:.0} / rope {rope:.0} / attn {attn:.0} / mlp {mlp:.0} ms (forward {:.0} ms)",
                s,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let logits = self.final_norm_logits(&x);
        let tok = self.argmax(&logits);
        self.last_token = tok as u32;
        Ok(tok)
    }

    /// The GPU decoder's `step`: embed the previous token, run one position.
    pub fn step(&mut self) -> Result<i32> {
        let hs = self.hs;
        anyhow::ensure!(self.pos < self.max_seq, "decode past max_seq {}", self.max_seq);
        let mut x = vec![f16::from_f32(0.0); hs];
        self.embed_row(self.last_token, &mut x);
        let q0 = self.pos;
        self.forward(&mut x, q0, 1)?;
        self.pos += 1;
        let logits = self.final_norm_logits(&x);
        let tok = self.argmax(&logits);
        self.last_token = tok as u32;
        Ok(tok)
    }

    /// Tokens per second this decoder can be expected to reach — not measured,
    /// just a shape sanity check used by the CLI.
    pub fn describe(&self) -> String {
        format!(
            "cpu decoder: {} layers, hidden {}, {} heads ({} kv), max_seq {}, {} weights",
            self.cfg.num_hidden_layers,
            self.hs,
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.max_seq,
            if self.packed { "W8A8" } else { "float" },
        )
    }
}

fn widen_batch(x: &[f16], rows: usize, cols: usize) -> Vec<f32> {
    let mut xs = vec![0.0f32; rows * cols];
    xs.par_chunks_mut(cols)
        .zip(x.par_chunks(cols))
        .for_each(|(dst, src)| {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = s.to_f32();
            }
        });
    xs
}

fn gemm_row_major(out: &mut [f32], x: &[f32], w: &[f32], m: usize, n: usize, k: usize, beta: f32) {
    debug_assert_eq!(out.len(), m * n);
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n as isize,
            beta != 0.0,
            x.as_ptr(),
            1,
            k as isize,
            w.as_ptr(),
            k as isize,
            1,
            beta,
            1.0,
            false,
            false,
            false,
            gemm::Parallelism::Rayon(0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_row_major_matches_naive() {
        for &(m, n, k) in &[
            (3usize, 5usize, 4usize),
            (8, 8, 8),
            (4, 64, 32),
            (210, 1280, 1024),
            (64, 3072, 1024),
            (64, 1024, 3072),
        ] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 61) as f32) * 0.03 - 0.9).collect();
            let w: Vec<f32> = (0..n * k).map(|i| ((i * 7 % 53) as f32) * 0.02 - 0.5).collect();
            let mut got = vec![0.0f32; m * n];
            gemm_row_major(&mut got, &x, &w, m, n, k, 0.0);
            let mut worst = 0.0f32;
            for r in 0..m {
                for o in 0..n {
                    let mut s = 0.0f32;
                    for p in 0..k {
                        s += x[r * k + p] * w[o * k + p];
                    }
                    worst = worst.max((got[r * n + o] - s).abs());
                }
            }
            assert!(worst < 1e-3, "shape {m}x{n}x{k}: worst |Δ| = {worst}");
        }
    }
}

/// Reject a config this decoder cannot run, with a legible message rather than
/// an index panic later.  Called from the loader, so a bad config fails before
/// any allocation.
pub fn check_config(cfg: &TextConfig) -> Result<()> {
    if cfg.vocab_size == 0 || cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 {
        return Err(anyhow!("degenerate text config {cfg:?}"));
    }
    if cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
        return Err(anyhow!(
            "{} heads are not a multiple of {} kv heads",
            cfg.num_attention_heads,
            cfg.num_key_value_heads
        ));
    }
    Ok(())
}
