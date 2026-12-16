//! Qwen3-ASR W8A8 v1 checkpoint and CPU reference kernels.
//!
//! Only the decoder's seven linear weights per layer are packed; the tied
//! embedding/head, acoustic tower, norms and all other tensors are copied
//! byte-for-byte. CPU and WGPU consume the same little-endian codes and scales.
//! The checkpoint does not contain activations. Each input row is quantized
//! dynamically, independently for each group of 64 inputs.
use std::{borrow::Cow, collections::HashMap, fs, path::Path};

use anyhow::{bail, ensure, Context, Result};
use bytes::Bytes;
use half::{bf16, f16};
use rayon::prelude::*;
use safetensors::{tensor::View, Dtype};
use serde::{Deserialize, Serialize};

use crate::{
    decoder::TextConfig,
    weights::{self, RawTensor},
};

pub(crate) const GROUP: usize = 64;
pub(crate) const TILE: usize = 16;
const QUAD: usize = 4;
const PREFIX: &str = "__qwen3_asr_w8a8.";
const MANIFEST: &str = "__qwen3_asr_w8a8.manifest";
const FORMAT: &str = "qwen3-asr-decoder-w8a8";
const LAYOUT: &str = "n16-k64-kquad-nlane-i8le";
const VERSION: u32 = 1;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    version: u32,
    layout: String,
    matrices: usize,
}

fn code_key(name: &str) -> String {
    format!("{PREFIX}{name}.codes")
}
fn scale_key(name: &str) -> String {
    format!("{PREFIX}{name}.scales")
}

/// The decoder owns this exact weight policy, rather than trusting an arbitrary
/// manifest to select matrices for quantization.
fn projections(cfg: &TextConfig, prefix: &str) -> Vec<(String, usize, usize)> {
    let (h, q, k, i) = (
        cfg.hidden_size,
        cfg.q_dim(),
        cfg.kv_dim(),
        cfg.intermediate_size,
    );
    (0..cfg.num_hidden_layers)
        .flat_map(|l| {
            [
                ("self_attn.q_proj", q, h),
                ("self_attn.k_proj", k, h),
                ("self_attn.v_proj", k, h),
                ("self_attn.o_proj", h, q),
                ("mlp.gate_proj", i, h),
                ("mlp.up_proj", i, h),
                ("mlp.down_proj", h, i),
            ]
            .map(|(name, n, k)| (format!("{prefix}.layers.{l}.{name}.weight"), n, k))
        })
        .collect()
}

fn dims(n: usize, k: usize) -> Result<([usize; 5], [usize; 3])> {
    ensure!(n != 0 && k != 0, "empty quantized matrix");
    Ok((
        [
            n.div_ceil(TILE),
            k.div_ceil(GROUP),
            GROUP / QUAD,
            TILE,
            QUAD,
        ],
        [n.div_ceil(TILE), k.div_ceil(GROUP), TILE],
    ))
}

type Tensors = HashMap<String, RawTensor>;

/// Strict format dispatch. An old INT8 checkpoint must not silently fall back
/// to floating point. A partially copied or unknown packed format must not bind
/// as floats either. Weight byte/scale checks are performed on each matrix load.
pub(crate) fn detect(w: &Tensors, cfg: &TextConfig, prefix: &str) -> Result<bool> {
    let legacy = || {
        w.iter().any(|(name, t)| {
            !name.starts_with(PREFIX)
                && (name.ends_with(".weight_scale")
                    || (name.ends_with(".weight") && t.dtype == Dtype::I8))
        })
    };
    let Some(m) = w.get(MANIFEST) else {
        ensure!(
            !w.keys().any(|k| k.starts_with(PREFIX)),
            "incomplete W8A8 checkpoint: missing format descriptor"
        );
        ensure!(!legacy(), "legacy INT8 checkpoint is no longer supported; use the original float checkpoint or create W8A8 from that original");
        return Ok(false);
    };
    ensure!(!legacy(), "W8A8 checkpoint contains legacy INT8 weights");
    ensure!(
        m.dtype == Dtype::U8 && m.shape == [m.data.len()] && m.data.len() <= 4096,
        "invalid W8A8 format descriptor tensor"
    );
    let manifest: Manifest =
        serde_json::from_slice(&m.data).context("invalid W8A8 format descriptor")?;
    ensure!(
        manifest.format == FORMAT && manifest.version == VERSION && manifest.layout == LAYOUT,
        "unsupported W8A8 format/version/layout"
    );
    let specs = projections(cfg, prefix);
    ensure!(
        manifest.matrices == specs.len()
            && w.keys().filter(|k| k.starts_with(PREFIX)).count() == 1 + specs.len() * 2,
        "W8A8 matrix inventory mismatch"
    );
    for (name, n, k) in specs {
        ensure!(
            !w.contains_key(&name),
            "W8A8 checkpoint contains duplicate float matrix {name}"
        );
        matrix_tensors(w, &name, n, k)?;
    }
    Ok(true)
}

fn matrix_tensors<'a>(
    w: &'a Tensors,
    name: &str,
    n: usize,
    k: usize,
) -> Result<(&'a RawTensor, &'a RawTensor)> {
    let (ws, ss) = dims(n, k)?;
    let codes = w
        .get(&code_key(name))
        .with_context(|| format!("{name}: missing W8 codes"))?;
    let scales = w
        .get(&scale_key(name))
        .with_context(|| format!("{name}: missing W8 scales"))?;
    let count = |x: &[usize]| x.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
    ensure!(
        codes.dtype == Dtype::I8 && codes.shape == ws && count(&ws) == Some(codes.data.len()),
        "{name}: invalid W8 code shape"
    );
    ensure!(
        scales.dtype == Dtype::F32
            && scales.shape == ss
            && count(&ss).and_then(|n| n.checked_mul(4)) == Some(scales.data.len()),
        "{name}: invalid W8 scale shape"
    );
    Ok((codes, scales))
}

#[derive(Debug, Clone)]
pub(crate) struct PackedMatrix {
    pub(crate) codes: Bytes,
    pub(crate) scales: Vec<f32>,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

impl PackedMatrix {
    pub(crate) fn load(w: &Tensors, name: &str, n: usize, k: usize) -> Result<Self> {
        let (codes, scales) = matrix_tensors(w, name, n, k)?;
        let scales: Vec<f32> = scales
            .data
            .chunks_exact(4)
            .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
            .collect();
        ensure!(
            scales.iter().all(|v| v.is_finite() && *v > 0.0),
            "{name}: W8 scales must be positive and finite"
        );
        Ok(Self {
            codes: codes.data.clone(),
            scales,
            n,
            k,
        })
    }

    pub(crate) fn pack(source: &RawTensor, n: usize, k: usize) -> Result<Self> {
        let (ws, ss) = dims(n, k)?;
        let step = match source.dtype {
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            _ => bail!(
                "repack W8A8 from original floating-point weights, not {:?}",
                source.dtype
            ),
        };
        ensure!(
            source.shape == [n, k]
                && n.checked_mul(k).and_then(|n| n.checked_mul(step)) == Some(source.data.len()),
            "unexpected source projection shape {:?}",
            source.shape
        );
        let groups = k.div_ceil(GROUP);
        let mut codes = vec![0u8; ws.into_iter().product()];
        let mut scales = vec![1.0f32; ss.into_iter().product()];
        codes
            .par_chunks_exact_mut(groups * TILE * GROUP)
            .zip(scales.par_chunks_exact_mut(groups * TILE))
            .enumerate()
            .try_for_each(|(t, (codes, scales))| -> Result<()> {
                for row in 0..TILE.min(n - t * TILE) {
                    let base = (t * TILE + row) * k;
                    for g in 0..groups {
                        let first = g * GROUP;
                        let mut vals = [0.0; GROUP];
                        for (j, dst) in vals.iter_mut().take(GROUP.min(k - first)).enumerate() {
                            let at = (base + first + j) * step;
                            let x = &source.data[at..at + step];
                            *dst = match source.dtype {
                                Dtype::F16 => f16::from_le_bytes(x.try_into().unwrap()).to_f32(),
                                Dtype::BF16 => bf16::from_le_bytes(x.try_into().unwrap()).to_f32(),
                                Dtype::F32 => f32::from_le_bytes(x.try_into().unwrap()),
                                _ => unreachable!(),
                            };
                        }
                        let s = quant_scale(&vals)?;
                        scales[g * TILE + row] = s;
                        for (j, x) in vals.into_iter().enumerate() {
                            codes[g * TILE * GROUP + (j / QUAD * TILE + row) * QUAD + j % QUAD] =
                                quant_code(x, s) as u8;
                        }
                    }
                }
                Ok(())
            })?;
        Ok(Self {
            codes: codes.into(),
            scales,
            n,
            k,
        })
    }

    fn into_tensors(self) -> Result<(RawTensor, RawTensor)> {
        let (ws, ss) = dims(self.n, self.k)?;
        Ok((
            RawTensor {
                data: self.codes,
                shape: ws.into(),
                dtype: Dtype::I8,
            },
            RawTensor {
                data: self
                    .scales
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
                    .into(),
                shape: ss.into(),
                dtype: Dtype::F32,
            },
        ))
    }

    /// Row tiles are independently packed, so official QKV and gate/up pieces
    /// with aligned output widths can be concatenated without any requantization.
    pub(crate) fn fuse(parts: &[Self]) -> Result<Self> {
        let last = parts.last().context("empty W8 fusion")?;
        ensure!(
            parts.iter().all(|p| p.k == last.k)
                && parts[..parts.len() - 1].iter().all(|p| p.n % TILE == 0),
            "invalid W8 fusion shape"
        );
        Ok(Self {
            codes: parts
                .iter()
                .flat_map(|p| p.codes.iter().copied())
                .collect::<Vec<_>>()
                .into(),
            scales: parts
                .iter()
                .flat_map(|p| p.scales.iter().copied())
                .collect(),
            n: parts.iter().map(|p| p.n).sum(),
            k: last.k,
        })
    }

    pub(crate) fn project(&self, x: &PreparedA8, out: &mut [f16], residual: bool) {
        assert_eq!(x.k, self.k);
        assert_eq!(out.len(), self.n * x.m);
        let dot_group = select_dot_group();
        if x.m == 1 {
            out.par_chunks_mut(TILE)
                .enumerate()
                .for_each(|(t, o)| self.project_tile(x, 0, t, o, residual, dot_group));
        } else {
            out.par_chunks_mut(self.n).enumerate().for_each(|(r, row)| {
                for (t, o) in row.chunks_mut(TILE).enumerate() {
                    self.project_tile(x, r, t, o, residual, dot_group);
                }
            });
        }
    }

    fn project_tile(
        &self,
        x: &PreparedA8,
        r: usize,
        t: usize,
        out: &mut [f16],
        residual: bool,
        dot_group: DotGroup,
    ) {
        let groups = x.groups;
        let mut sums = [0.0f32; TILE];
        for g in 0..groups {
            let block = t * groups + g;
            let a = r * groups + g;
            let w = &self.codes[block * TILE * GROUP..(block + 1) * TILE * GROUP];
            let xc = &x.codes[a * GROUP..(a + 1) * GROUP];
            let dot = dot_group(w, xc);
            let sa = x.scales[a];
            for lane in 0..TILE {
                sums[lane] =
                    (dot[lane] as f32).mul_add(sa * self.scales[block * TILE + lane], sums[lane]);
            }
        }
        for (o, v) in out.iter_mut().zip(sums) {
            *o = f16::from_f32(if residual { o.to_f32() + v } else { v });
        }
    }
}

pub(crate) struct PreparedA8 {
    codes: Vec<i8>,
    scales: Vec<f32>,
    m: usize,
    k: usize,
    groups: usize,
}

impl PreparedA8 {
    pub(crate) fn new(x: &[f16], m: usize, k: usize) -> Result<Self> {
        ensure!(
            m > 0 && k > 0 && m.checked_mul(k) == Some(x.len()),
            "invalid A8 input shape"
        );
        let groups = k.div_ceil(GROUP);
        let mut codes = vec![0i8; m * groups * GROUP];
        let mut scales = vec![1.0; m * groups];
        // A decode row is small; parallelizing its preparation costs more than it saves.
        for (r, row) in x.chunks_exact(k).enumerate() {
            for (g, v) in row.chunks(GROUP).enumerate() {
                let slot = r * groups + g;
                let mut vals = [0.0; GROUP];
                for (dst, src) in vals.iter_mut().zip(v) {
                    *dst = src.to_f32();
                }
                let s = quant_scale(&vals)?;
                scales[slot] = s;
                for (dst, val) in codes[slot * GROUP..(slot + 1) * GROUP].iter_mut().zip(vals) {
                    *dst = quant_code(val, s);
                }
            }
        }
        Ok(Self {
            codes,
            scales,
            m,
            k,
            groups,
        })
    }
}

type DotGroup = fn(&[u8], &[i8]) -> [i32; TILE];

fn select_dot_group() -> DotGroup {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return dot_group_avx2;
    }
    dot_group_scalar
}

fn dot_group_scalar(w: &[u8], a: &[i8]) -> [i32; TILE] {
    let mut dot = [0i32; TILE];
    for (qw, qa) in w.chunks_exact(TILE * QUAD).zip(a.chunks_exact(QUAD)) {
        for (d, qw) in dot.iter_mut().zip(qw.chunks_exact(QUAD)) {
            *d += qw[0] as i8 as i32 * qa[0] as i32
                + qw[1] as i8 as i32 * qa[1] as i32
                + qw[2] as i8 as i32 * qa[2] as i32
                + qw[3] as i8 as i32 * qa[3] as i32;
        }
    }
    dot
}

#[cfg(target_arch = "x86_64")]
fn dot_group_avx2(w: &[u8], a: &[i8]) -> [i32; TILE] {
    // The selector guards the ISA. Check slice lengths before using raw loads.
    assert_eq!(w.len(), TILE * GROUP);
    assert_eq!(a.len(), GROUP);
    unsafe { dot_group_avx2_inner(w, a) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_group_avx2_inner(w: &[u8], a: &[i8]) -> [i32; TILE] {
    use core::arch::x86_64::*;
    let mut lo = _mm256_setzero_si256();
    let mut hi = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    for (wg, ag) in w.chunks_exact(TILE * QUAD).zip(a.chunks_exact(QUAD)) {
        let a_quad = i32::from_le_bytes([ag[0] as u8, ag[1] as u8, ag[2] as u8, ag[3] as u8]);
        let a8 = _mm256_set1_epi32(a_quad);
        // maddubs adds two unsigned-by-signed products into a saturating i16.
        // Moving W's sign onto A avoids offset corrections. A is in [-127,127],
        // so even |W|=128 yields a magnitude <= 2*128*127: no saturation.
        let accumulate = |v| {
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(a8, v));
            _mm256_madd_epi16(pairs, ones)
        };
        let p = wg.as_ptr().cast::<__m256i>();
        lo = _mm256_add_epi32(lo, accumulate(unsafe { _mm256_loadu_si256(p) }));
        hi = _mm256_add_epi32(hi, accumulate(unsafe { _mm256_loadu_si256(p.add(1)) }));
    }
    let mut out = [0i32; TILE];
    let p = out.as_mut_ptr().cast::<__m256i>();
    unsafe {
        _mm256_storeu_si256(p, lo);
        _mm256_storeu_si256(p.add(1), hi);
    }
    out
}

fn quant_scale(x: &[f32]) -> Result<f32> {
    ensure!(x.iter().all(|x| x.is_finite()), "non-finite W8A8 group");
    let max = x.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    Ok(if max == 0.0 {
        1.0
    } else {
        (max / 127.0).max(f32::MIN_POSITIVE)
    })
}

fn quant_code(x: f32, scale: f32) -> i8 {
    (x / scale).round().clamp(-127.0, 127.0) as i8
}

impl View for RawTensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn pack_tensors(mut tensors: Tensors, cfg: &TextConfig) -> Result<Tensors> {
    ensure!(
        !detect(&tensors, cfg, "thinker.model")?,
        "source is already W8A8"
    );
    let specs = projections(cfg, "thinker.model");
    let manifest = Manifest {
        format: FORMAT.into(),
        version: VERSION,
        layout: LAYOUT.into(),
        matrices: specs.len(),
    };
    for (name, n, k) in specs {
        let t = tensors
            .remove(&name)
            .with_context(|| format!("missing original {name}"))?;
        let (codes, scales) = PackedMatrix::pack(&t, n, k)
            .with_context(|| name.clone())?
            .into_tensors()?;
        tensors.insert(code_key(&name), codes);
        tensors.insert(scale_key(&name), scales);
    }
    let m = serde_json::to_vec(&manifest)?;
    tensors.insert(
        MANIFEST.into(),
        RawTensor {
            shape: vec![m.len()],
            data: m.into(),
            dtype: Dtype::U8,
        },
    );
    ensure!(
        detect(&tensors, cfg, "thinker.model")?,
        "packed model validation failed"
    );
    Ok(tensors)
}

/// Export W8A8 from original BF16/F16/F32 decoder weights. Output is a new
/// directory; the source is never changed. Retained tensors are written from
/// their mmap byte views without allocating a floating-point model copy.
pub fn pack_checkpoint(source: &Path, dest: &Path) -> Result<()> {
    let cfg = TextConfig::from_model_dir(source)?;
    let tokenizer = if source.join("tokenizer.json").is_file() {
        None
    } else {
        let read = |name| {
            fs::read_to_string(source.join(name)).with_context(|| {
                format!("source tokenizer requires tokenizer.json or original {name}")
            })
        };
        Some(crate::qwen_tokenizer::build_qwen3_tokenizer_json(
            &read("vocab.json")?,
            &read("merges.txt")?,
            &read("tokenizer_config.json")?,
        )?)
    };
    ensure!(
        !dest.exists(),
        "output directory already exists: {}",
        dest.display()
    );
    let tensors = pack_tensors(weights::load_tensors(source)?, &cfg)?;
    fs::create_dir(dest).with_context(|| format!("creating {}", dest.display()))?;
    for name in [
        "config.json",
        "tokenizer.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
        "generation_config.json",
        "LICENSE",
        "NOTICE",
    ] {
        if source.join(name).is_file() {
            fs::copy(source.join(name), dest.join(name))?;
        }
    }
    if let Some(tokenizer) = tokenizer {
        fs::write(dest.join("tokenizer.json"), tokenizer)?;
    }
    let pending = dest.join("model.safetensors.part");
    safetensors::serialize_to_file(tensors, &None, &pending)?;
    fs::rename(pending, dest.join("model.safetensors"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(n: usize, k: usize) -> RawTensor {
        let data = (0..n * k)
            .flat_map(|i| bf16::from_f32(((i * 7 % 257) as f32 - 128.0) / 512.0).to_le_bytes())
            .collect::<Vec<_>>();
        RawTensor {
            data: data.into(),
            shape: vec![n, k],
            dtype: Dtype::BF16,
        }
    }

    #[test]
    fn dispatched_dot_is_exact_for_adversarial_signed_codes() {
        let dot = select_dot_group();
        let arms = [i8::MIN, -127, -126, -63, -1, 0, 1, 63, 126, i8::MAX];
        for seed in 0..100 {
            let mut w = [0; TILE * GROUP];
            let mut a = [0; GROUP];
            for (i, v) in a.iter_mut().enumerate() {
                *v = arms[1 + (i * 57 + seed * 29) % (arms.len() - 1)];
            }
            for (i, v) in w.iter_mut().enumerate() {
                *v = arms[(i * 7 + seed * 11 + i / 15) % arms.len()] as u8;
            }
            assert_eq!(dot(&w, &a), dot_group_scalar(&w, &a), "seed {seed}");
        }
        for (w, a) in [(-128i8, -127i8), (127, 127), (-128, 127), (127, -127)] {
            assert_eq!(
                dot(&[w as u8; TILE * GROUP], &[a; GROUP]),
                [GROUP as i32 * w as i32 * a as i32; TILE]
            );
        }
    }

    #[test]
    fn w8a8_integer_products_cover_tails_decode_prefill_and_float_residual() {
        let (n, k) = (19, 131);
        let w = raw(n, k);
        let p = PackedMatrix::pack(&w, n, k).unwrap();
        let wf = w.to_f32_vec().unwrap();
        for m in [1, 3] {
            let x: Vec<_> = (0..m * k)
                .map(|i| f16::from_f32(((i * 13 % 117) as f32 - 58.0) / 64.0))
                .collect();
            let a = PreparedA8::new(&x, m, k).unwrap();
            assert_eq!(a.codes.len(), m * k.div_ceil(GROUP) * GROUP);
            let mut worst = 0f32;
            for residual in [false, true] {
                let mut out = vec![f16::from_f32(0.125); m * n];
                p.project(&a, &mut out, residual);
                for (j, y) in out.iter().enumerate() {
                    let wr = &wf[j % n * k..(j % n + 1) * k];
                    let xr = &x[j / n * k..(j / n + 1) * k];
                    let mut f32_quantized = 0.;
                    for (wg, xg) in wr.chunks(GROUP).zip(xr.chunks(GROUP)) {
                        let xv: Vec<_> = xg.iter().map(|v| v.to_f32()).collect();
                        let s_w = quant_scale(wg).unwrap();
                        let s_x = quant_scale(&xv).unwrap();
                        let integer: i32 = wg
                            .iter()
                            .zip(xv)
                            .map(|(&w, x)| {
                                i32::from(quant_code(w, s_w)) * i32::from(quant_code(x, s_x))
                            })
                            .sum();
                        f32_quantized = (integer as f32).mul_add(s_w * s_x, f32_quantized);
                    }
                    let r = if residual { 0.125 } else { 0.0 };
                    assert_eq!(*y, f16::from_f32(r + f32_quantized));
                    let float: f32 = wr.iter().zip(xr).map(|(&w, x)| w * x.to_f32()).sum();
                    worst = worst.max((y.to_f32() - float - r).abs());
                }
            }
            assert!(worst < 0.015, "max quantization error {worst}");
            eprintln!("W8A8 fixture M={m}, max absolute error {worst}");
        }
        assert_eq!(quant_code(-0.5, 1.0), -1);
        assert_eq!(quant_code(0.5, 1.0), 1);
        assert_eq!(quant_scale(&[0.0; GROUP]).unwrap(), 1.0);
        assert!(PreparedA8::new(&[f16::NAN], 1, 1).is_err());
        let q = RawTensor {
            data: vec![0i8 as u8; 4].into(),
            shape: vec![2, 2],
            dtype: Dtype::I8,
        };
        assert!(PackedMatrix::pack(&q, 2, 2).is_err());
    }

    fn cfg() -> TextConfig {
        TextConfig {
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            vocab_size: 32,
            rms_norm_eps: 1e-6,
        }
    }

    #[test]
    fn w8a8_checkpoint_inventory_preserves_non_decoder_weights_and_rejects_partial() {
        let cfg = cfg();
        let mut tensors = Tensors::new();
        for (n, o, k) in projections(&cfg, "thinker.model") {
            tensors.insert(n, raw(o, k));
        }
        let unchanged = "thinker.model.embed_tokens.weight";
        tensors.insert(unchanged.into(), raw(32, 64));
        let original = tensors[unchanged].data.clone();
        let mut packed = pack_tensors(tensors, &cfg).unwrap();
        assert_eq!(packed[unchanged].data, original);
        assert!(detect(&packed, &cfg, "thinker.model").unwrap());
        let q = "thinker.model.layers.0.self_attn.q_proj.weight";
        assert!(PackedMatrix::load(&packed, q, 64, 64).is_ok());
        packed.get_mut(&scale_key(q)).unwrap().data = vec![0u8; 64 * 4].into();
        assert!(PackedMatrix::load(&packed, q, 64, 64).is_err());
        packed.remove(&code_key(q));
        assert!(detect(&packed, &cfg, "thinker.model").is_err());
        let mut old = Tensors::new();
        old.insert(
            q.into(),
            RawTensor {
                data: vec![0u8; 64 * 64].into(),
                shape: vec![64, 64],
                dtype: Dtype::I8,
            },
        );
        assert!(detect(&old, &cfg, "thinker.model")
            .unwrap_err()
            .to_string()
            .contains("legacy"));
    }
}
