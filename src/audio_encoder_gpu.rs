use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use half::f16;

use crate::audio_encoder::feo;
use crate::config::AudioEncoderConfig;
use crate::gpu::{BulkUpload, Gpu, PipeJob};
use crate::shaders;
use crate::weights::{self, PackedWeight, RawTensor};

const GEMM_BM: usize = shaders::PREFILL_GEMM_BM;
const GEMM_BN: usize = shaders::PREFILL_GEMM_BN;
const GEMM_BK: usize = shaders::PREFILL_GEMM_BK;
const TAPS: usize = 9;
const MAX_TOKENS: usize = 16384;
const MAX_WINDOW: usize = 2048;
const MAX_GEMMS: usize = 256;
const CONV_TILE: usize = 8;
/// `CONV_TILE`, published for the diagnostic's round bookkeeping.
pub fn conv_tile() -> usize {
    CONV_TILE
}

const TAP_OOB: u32 = shaders::TAP_OOB;

/// `audio_extract_qkv`'s `@workgroup_size`, mirrored here because the dispatch
/// grid has to be divided by it.
const ENC_EXTRACT_WG: usize = 256;

/// `QASR_ENC_TRACE`: split the encoder into its conv stem, its transformer and
/// its host-side mel packing, and print the conv geometry.
///
/// The phase line in `transcribe` reports the encoder as one number, which hid
/// the fact that the *conv stem* is 43% of it (0.6B / 90 s_en, r31: conv 148 ms,
/// transformer 196 ms of an encoder 344 ms).  Both halves are compute-bound and
/// the conv is the faster one: its 27 GEMMs (9 rounds x 3 levels) do **432 GFLOP
/// at 3.66 TFLOP/s** -- the exact price is `QASR_ENC_SKIP=cgemm` removing 118 ms
/// of the phase's 148, which is also the fastest GEMM rate anywhere in this
/// project, above the prefill's 2.9-3.5 and above `gemm_bench`'s 3.24 for the
/// analogous single call, against the card's 6.55 TFLOP/s measured FMA peak.
/// The transformer's four projections are **1.98-2.91 TFLOP/s** by the same
/// instrument.  So the encoder's headroom is not in the conv -- which was
/// concluded here for the right reason ("the conv is the faster one") off two
/// wrong numbers (1.80 and 1.04 TFLOP/s, from a `DUP` marginal and a ratio of
/// wall clocks).  The numbers above are the exact ones.
///
/// The trace also breaks the transformer's wall clock into the two blocking
/// mid-loop `submit`+`poll` calls, compute-pass recording, `create_bind_group`
/// and the device drain.  That split is the point: the first reading of this
/// trace said "host encode 202 ms, device 102 ms" and was written up as
/// host-bound before it was checked, when in fact 199.7 of those 202 ms are the
/// host *blocked on the GPU* and the real host cost is ~2 ms.
fn enc_trace() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("QASR_ENC_TRACE").is_ok())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GDims {
    m: u32,
    n: u32,
    k: u32,
    ldc: u32,
    bsa: u32,
    bsb: u32,
    bsc: u32,
    beta: u32,
    row0: u32,
    lda: u32,
    q_off: u32,
    /// The encoder has no GQA: one KV head per query head, so the operand base
    /// is `wid.z * bsb` for every batch index (the GEMM divides by `max(. , 1)`).
    gqa_group: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Im2Cfg {
    taps: u32,
    k: u32,
    k_pad: u32,
    plane: u32,
    plane_pad: u32,
    n_chunks: u32,
    n_all: u32,
    in_chunk: u32,
    in_ic: u32,
    chunk0: u32,
    bpc: u32,
    _a: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScaleCfg {
    n: u32,
    words: u32,
    mode: u32,
    gx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ExCfg {
    n_tokens: u32,
    nh: u32,
    hd: u32,
    tpc: u32,
    row_stride: u32,
    attn_cols: u32,
    pe_stride: u32,
    dm: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SmCfg {
    wlen: u32,
    wpad: u32,
    n_win: u32,
    scale: f32,
    _a: u32,
    _b: u32,
    _c: u32,
    _d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WinCfg {
    wlen: u32,
    wpad: u32,
    hd: u32,
    n_win: u32,
    acols: u32,
    pad_n: u32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LnCfg {
    d: u32,
    eps: f32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PmCfg {
    c: u32,
    f: u32,
    t3: u32,
    s_pad: u32,
    n_all: u32,
    plane_pad: u32,
    tok0: u32,
    n_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PeCfg {
    d: u32,
    tpc: u32,
    s_pad: u32,
    rows: u32,
    dst_row: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CpCfg {
    cols: u32,
    wlen: u32,
    wpad: u32,
    hd: u32,
    n_win: u32,
    rows: u32,
    _a: u32,
    _b: u32,
}

struct GpuLinear {
    w: wgpu::Buffer,
    bias: wgpu::Buffer,
    n: usize,
    n_pad: usize,
    k: usize,
}

impl GpuLinear {
    fn finish(
        up: &mut BulkUpload,
        label: &str,
        w: PackedWeight,
        bias_host: Option<Vec<f16>>,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        let n_pad = align(n, GEMM_BM);
        let bias_host = bias_host.unwrap_or_else(|| vec![f16::ZERO; n]);
        anyhow::ensure!(
            bias_host.len() == n,
            "{label}: bias {} != n {n}",
            bias_host.len()
        );
        anyhow::ensure!(
            w.rows == n_pad && w.cols == k,
            "{label}: weight {:?}",
            (w.rows, w.cols)
        );
        Ok(Self {
            w: upload_words(up, &format!("{label}.w"), &w)?,
            bias: upload_bias(up, &format!("{label}.b"), n, n_pad, &bias_host)?,
            n,
            n_pad,
            k,
        })
    }

    fn load(
        up: &mut BulkUpload,
        weights: &HashMap<String, RawTensor>,
        prefix: &str,
        label: &str,
    ) -> Result<Self> {
        let w = weights::get_matrix(weights, &format!("{prefix}.weight"))?;
        let n = w.rows;
        let k = w.cols;
        let bias = weights::get_f16(weights, &format!("{prefix}.bias"))
            .ok()
            .map(|(b, _)| b);
        let w = pad_k(&pad_rows(&w, align(n, GEMM_BM))?)?;
        Self::finish(up, label, w, bias, n, pad_k_tile(k))
    }

    fn load_conv(
        up: &mut BulkUpload,
        weights: &HashMap<String, RawTensor>,
        prefix: &str,
        label: &str,
    ) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let t = weights
            .get(&name)
            .ok_or_else(|| anyhow::anyhow!("weight not found: {name}"))?;
        anyhow::ensure!(t.shape.len() >= 2, "{name}: shape {:?} not 2D+", t.shape);
        let n = t.shape[0];
        let k: usize = t.shape[1..].iter().product();
        anyhow::ensure!(
            t.shape.last() == Some(&3) && t.shape.get(t.shape.len() - 2) == Some(&3),
            "{name}: shape {:?} is not a 3×3 conv",
            t.shape
        );
        let (w, shape) = t.as_f16()?;
        anyhow::ensure!(shape[0] == n && w.len() == n * k);
        let (bias, bshape) = weights::get_f16(weights, &format!("{prefix}.bias"))?;
        anyhow::ensure!(
            bshape.len() == 1 && bshape[0] == n,
            "{prefix}.bias {bshape:?} != [{n}]"
        );
        let packed = pad_k(&PackedWeight::from_f16(&w, n, k))?;
        let packed = pad_rows(&packed, align(n, GEMM_BM))?;
        Self::finish(up, label, packed, Some(bias), n, pad_k_tile(k))
    }

    fn load_fused(
        up: &mut BulkUpload,
        weights: &HashMap<String, RawTensor>,
        prefix: &str,
        parts: &[&str],
        label: &str,
    ) -> Result<Self> {
        let mut mats = Vec::with_capacity(parts.len());
        let mut bias: Vec<f16> = Vec::new();
        for p in parts {
            mats.push(weights::get_matrix(
                weights,
                &format!("{prefix}.{p}.weight"),
            )?);
            let (b, _) = weights::get_f16(weights, &format!("{prefix}.{p}.bias"))?;
            bias.extend_from_slice(&b);
        }
        let k = mats[0].cols;
        for m in &mats {
            anyhow::ensure!(m.cols == k, "{prefix}: fused cols differ");
        }
        let n: usize = mats.iter().map(|m| m.rows).sum();
        let w = pad_rows(&PackedWeight::concat_rows(&mats, k)?, align(n, GEMM_BM))?;
        Self::finish(up, label, w, Some(bias), n, pad_k_tile(k))
    }
}

struct GpuLayerNorm {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    eps: f32,
}

impl GpuLayerNorm {
    fn load(
        up: &mut BulkUpload,
        weights: &HashMap<String, RawTensor>,
        prefix: &str,
        label: &str,
        eps: f32,
    ) -> Result<Self> {
        let w = weights::get_vector(weights, &format!("{prefix}.weight"))?;
        let b = weights::get_vector(weights, &format!("{prefix}.bias"))?;
        anyhow::ensure!(w.len() == b.len(), "{prefix}: weight/bias len mismatch");
        Ok(Self {
            w: upload_f16(up, &format!("{label}.w"), &w)?,
            b: upload_f16(up, &format!("{label}.b"), &b)?,
            eps,
        })
    }
}

struct GpuLayer {
    sln: GpuLayerNorm,
    fln: GpuLayerNorm,
    qkv: GpuLinear,
    o: GpuLinear,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

struct Pipes {
    im2col: wgpu::ComputePipeline,
    gelu: wgpu::ComputePipeline,
    gemm: wgpu::ComputePipeline,
    gemm_t: wgpu::ComputePipeline,
    extract: wgpu::ComputePipeline,
    win_pack: wgpu::ComputePipeline,
    gemm_beta: wgpu::ComputePipeline,
    gemm_bias: wgpu::ComputePipeline,
    gemm_beta_bias: wgpu::ComputePipeline,
    // 64x64 forms for short utterances: at m=195 the 128-row tile leaves the
    // tower's 896-wide projections with seven column tiles, i.e. 14
    // workgroups on the whole GPU.
    gemm_64: wgpu::ComputePipeline,
    gemm_beta_64: wgpu::ComputePipeline,
    gemm_bias_64: wgpu::ComputePipeline,
    gemm_beta_bias_64: wgpu::ComputePipeline,
    softmax: wgpu::ComputePipeline,
    layernorm: wgpu::ComputePipeline,
    permute: wgpu::ComputePipeline,
    add_pe: wgpu::ComputePipeline,
    attn_flat: wgpu::ComputePipeline,
}

/// One conv round's tensors, in the buffers' own layouts — the comparator in
/// `inference.rs` indexes them with the same `ConvLevel` fields the dispatches
/// use, so a layout change cannot silently desynchronise the two.
pub struct ConvRound {
    pub chunk0: usize,
    pub n_chunks: usize,
    /// Per level (in chain order): the im2col operand `[k_pad][n_all]`, the raw
    /// GEMM output `[m_pad][n_all]`, the post-GELU activation.
    pub col: Vec<Vec<f16>>,
    pub raw: Vec<Vec<f16>>,
    pub act: Vec<Vec<f16>>,
}

/// Layer 0's attention tensors, read back verbatim so a host recomputation can
/// check them without any other oracle in the loop.
#[derive(Default)]
pub struct AttnShot {
    /// `[s_pad][acols]` projected Q/K/V.
    pub q: Vec<f16>,
    pub k: Vec<f16>,
    pub v: Vec<f16>,
    /// `[z][wpad][wpad]` raw scores and softmax probabilities, `[z][wpad][128]`
    /// AV output.
    pub scores: Vec<f16>,
    pub probs: Vec<f16>,
    pub attn_out: Vec<f16>,
    /// The per-`(head, window)` operands the two batched GEMMs read:
    /// `[z][wpad][hd]`, `[z][hd][wpad]` and `[z][wpad][hd_pad]`.
    pub qp: Vec<f16>,
    pub kt: Vec<f16>,
    pub vp: Vec<f16>,
    pub hd_pad: usize,
    /// `[n_total][d_model]` after layer 0's LN1, the fused QKV projection and
    /// the whole attention block.
    pub normed: Vec<f16>,
    pub qkv: Vec<f16>,
    pub attn_flat: Vec<f16>,
    /// `h` right after layer 0's attention residual, before its FFN.
    pub mid: Vec<f16>,
    pub s: usize,
    pub acols: usize,
    pub nh: usize,
    pub hd: usize,
    pub wlen: usize,
    pub wpad: usize,
    pub n_win: usize,
}

/// Optional host-side capture from [`GpuAudioEncoder::encode_capture`].  Empty
/// vectors mean "not captured".
#[derive(Default)]
pub struct Capture {
    /// Tokens this utterance produced (what `conv_into` reports back).
    pub conv_tokens: usize,
    pub rounds: Vec<ConvRound>,
    /// The first 64 mel halves and the first 72 taps of each level.
    pub mel_head: Vec<f16>,
    pub taps: Vec<Vec<u32>>,
    /// `[s_pad][conv_out.k]` before `conv_out`, and `[s_pad][d_model]` after.
    pub packed: Vec<f16>,
    pub h: Vec<f16>,
    /// `[s_pad][d_model]` after each transformer layer (capture mode submits
    /// once per layer, so this is what every layer actually produced).
    pub layers: Vec<Vec<f16>>,
    /// Layer 0's attention internals, for a self-contained oracle.
    pub attn: Option<AttnShot>,
    pub embeds: Vec<f16>,
}

struct ConvLevel {
    n_all: usize,
    k: usize,
    k_pad: usize,
    c_in: usize,
    c_out: usize,
    m_pad: usize,
    plane: usize,
    plane_pad: usize,
    h_in: usize,
    w_in: usize,
    in_chunk: usize,
    in_ic: usize,
    taps: wgpu::Buffer,
    w: GpuLinear,
}

impl ConvLevel {
    #[allow(clippy::too_many_arguments)]
    fn build(
        up: &mut BulkUpload,
        weights: &HashMap<String, RawTensor>,
        prefix: &str,
        label: &str,
        h_in: usize,
        w_in: usize,
        w_stride: usize,
        c_in: usize,
        in_chunk: usize,
        in_ic: usize,
        n_all: usize,
    ) -> Result<Self> {
        let w = GpuLinear::load_conv(up, weights, prefix, label)?;
        let k = c_in * TAPS;
        let k_pad = pad_k_tile(k);
        anyhow::ensure!(
            w.k == k_pad,
            "{label}: weight k {} != c_in·9 = {k} padded to {k_pad}",
            w.k
        );
        let (offs, plane, h_out, w_out) = conv_taps(h_in, w_in, w_stride);
        anyhow::ensure!(
            (plane, h_out, w_out) == (h_out * w_out, plane / w_out, w_out),
            "{label}: tap table plane {plane} != {h_out}x{w_out}"
        );
        let taps = up.storage(&format!("{label}.taps"), (offs.len() * 4) as u64);
        up.upload(&taps, &u32_bytes(&offs))?;
        Ok(Self {
            n_all,
            k,
            k_pad,
            c_in,
            c_out: w.n,
            m_pad: w.n_pad,
            plane,
            plane_pad: align(plane, 32),
            h_in,
            w_in,
            in_chunk,
            in_ic,
            taps,
            w,
        })
    }

    fn h_out(&self) -> usize {
        (self.h_in + 2 - 3) / 2 + 1
    }

    fn w_out(&self) -> usize {
        (self.w_in + 2 - 3) / 2 + 1
    }
}

/// A read-only view of one [`ConvLevel`], for the diagnostic comparator: it
/// publishes exactly the numbers the dispatches are built from, so the two
/// cannot drift.
#[derive(Clone, Copy, Debug)]
pub struct LevelView {
    /// Positions of the whole round per level (`align(CONV_TILE·plane_pad, BN)`).
    pub n_all: usize,
    pub k: usize,
    pub k_pad: usize,
    pub c_in: usize,
    pub c_out: usize,
    /// `align(c_out, GEMM_BM)`: the activation's row count.
    pub m_pad: usize,
    pub plane: usize,
    pub plane_pad: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub h_out: usize,
    pub w_out: usize,
    pub in_chunk: usize,
    pub in_ic: usize,
}

pub struct GpuAudioEncoder {
    pub d_model: usize,
    pub out_dim: usize,
    nh: usize,
    hd: usize,
    inter: usize,
    tpc: usize,
    cs: usize,
    n_mels: usize,
    window_infer: usize,

    conv: [ConvLevel; 3],
    conv_out: GpuLinear,
    layers: Vec<GpuLayer>,
    ln_post: GpuLayerNorm,
    proj1: GpuLinear,
    proj2: GpuLinear,
    pe: wgpu::Buffer,
    p: Pipes,

    w0: usize,
    mel_chunk: usize,
    attn_cols: usize,

    col: [wgpu::Buffer; 3],
    raw: [wgpu::Buffer; 3],
    act: [wgpu::Buffer; 3],
    /// Clip-sized tensors (`packed`, `mel_in`, the transformer's activations):
    /// at `MAX_TOKENS` rows the big ones are hundreds of MB each, so they grow
    /// with the clip instead of being allocated per `encode`.
    scratch: EncScratch,

    u_gd: wgpu::Buffer,
    u_im: [wgpu::Buffer; 3],
    u_sc: [wgpu::Buffer; 5],
    u_ex: wgpu::Buffer,
    u_sm: wgpu::Buffer,
    u_ln: wgpu::Buffer,
    u_pm: wgpu::Buffer,
    u_pe: wgpu::Buffer,
    u_wp: wgpu::Buffer,
    u_cp: wgpu::Buffer,

    gd_slot: std::cell::Cell<usize>,
    mid_capture: std::cell::Cell<bool>,
    mid_h: std::cell::RefCell<Option<Vec<f16>>>,
}

#[derive(Clone, Copy, Default, Debug)]
struct Geom {
    s: usize,
    wlen: usize,
    n_win: usize,
}

struct LayerCtx<'a> {
    geom: Geom,
    s_pad: usize,
    acols: usize,
    win_valid: &'a wgpu::Buffer,
    h: &'a wgpu::Buffer,
    normed: &'a wgpu::Buffer,
    norm2: &'a wgpu::Buffer,
    qkv: &'a wgpu::Buffer,
    q: &'a wgpu::Buffer,
    k: &'a wgpu::Buffer,
    v: &'a wgpu::Buffer,
    scores: &'a wgpu::Buffer,
    attn: &'a wgpu::Buffer,
    attn_flat: &'a wgpu::Buffer,
    gu: &'a wgpu::Buffer,
    act: &'a wgpu::Buffer,
    qp: &'a wgpu::Buffer,
    kt: &'a wgpu::Buffer,
    vp: &'a wgpu::Buffer,
    attn_out: &'a wgpu::Buffer,
}

/// Grow-only buffers for one encoder pass.  The conv stem and the transformer
/// share them, and consecutive clips reuse every allocation that still fits, so
/// an equal-or-shorter clip costs no `wgpu::Buffer` creation at all.
///
/// Only ever grows: a batched pass may size the buffers for its whole token
/// block, and the per-utterance conv stages that run before it must not shrink
/// (or reallocate) `h_buf` while the batch already holds a handle to it.
struct EncScratch {
    cap_mel_bytes: u64,
    mel_buf: wgpu::Buffer,
    cap_s_pad: usize,
    packed: wgpu::Buffer,
    h_raw: wgpu::Buffer,
    h_buf: wgpu::Buffer,
    normed: wgpu::Buffer,
    norm2: wgpu::Buffer,
    qkv: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_flat: wgpu::Buffer,
    gu: wgpu::Buffer,
    gact: wgpu::Buffer,
    out_emb: wgpu::Buffer,
    cap_win_valid: usize,
    win_valid: wgpu::Buffer,
    cap_z_blocks: usize,
    qp: wgpu::Buffer,
    kt: wgpu::Buffer,
    vp: wgpu::Buffer,
    scores: wgpu::Buffer,
    attn: wgpu::Buffer,
    attn_out: wgpu::Buffer,
}

impl EncScratch {
    fn new(gpu: &Gpu) -> Self {
        let storage = |label: &str| gpu.storage(label, 16);
        Self {
            cap_mel_bytes: 0,
            mel_buf: storage("enc.mel"),
            cap_s_pad: 0,
            packed: storage("enc.packed"),
            h_raw: storage("enc.h_raw"),
            h_buf: storage("enc.h"),
            normed: storage("enc.normed"),
            norm2: storage("enc.norm2"),
            qkv: storage("enc.qkv"),
            q_buf: storage("enc.q"),
            k_buf: storage("enc.k"),
            v_buf: storage("enc.v"),
            attn_flat: storage("enc.attn_flat"),
            gu: storage("enc.gu"),
            gact: storage("enc.gact"),
            out_emb: storage("enc.out"),
            cap_win_valid: 0,
            win_valid: storage("enc.win_valid"),
            cap_z_blocks: 0,
            qp: storage("enc.qp"),
            kt: storage("enc.kt"),
            vp: storage("enc.vp"),
            scores: storage("enc.scores"),
            attn: storage("enc.attn"),
            attn_out: storage("enc.attn_out"),
        }
    }

    /// Grow whatever the next pass needs; every buffer that still fits is kept.
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        gpu: &Gpu,
        mel_bytes: u64,
        s_pad: usize,
        n_win: usize,
        z_blocks: usize,
        words: &impl Fn(usize) -> u64,
        (cf, dm, qkv_cols, acols, gu_pad, inter_pad, out_dim, wpad, hd, hd_pad): (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
    ) {
        if mel_bytes > self.cap_mel_bytes {
            self.mel_buf = gpu.storage("enc.mel", mel_bytes);
            self.cap_mel_bytes = mel_bytes;
        }
        if s_pad > self.cap_s_pad {
            let token: [(&str, &mut wgpu::Buffer, u64); 13] = [
                ("enc.packed", &mut self.packed, words(s_pad * cf)),
                ("enc.h_raw", &mut self.h_raw, words(s_pad * dm)),
                ("enc.h", &mut self.h_buf, words(s_pad * dm)),
                ("enc.normed", &mut self.normed, words(s_pad * dm)),
                ("enc.norm2", &mut self.norm2, words(s_pad * dm)),
                ("enc.qkv", &mut self.qkv, words(s_pad * qkv_cols)),
                ("enc.q", &mut self.q_buf, words(s_pad * acols)),
                ("enc.k", &mut self.k_buf, words(s_pad * acols)),
                ("enc.v", &mut self.v_buf, words(s_pad * acols)),
                ("enc.attn_flat", &mut self.attn_flat, words(s_pad * acols)),
                ("enc.gu", &mut self.gu, words(s_pad * gu_pad)),
                ("enc.gact", &mut self.gact, words(s_pad * inter_pad)),
                ("enc.out", &mut self.out_emb, words(s_pad * out_dim)),
            ];
            for (label, buf, need) in token {
                *buf = gpu.storage(label, need);
            }
            self.cap_s_pad = s_pad;
        }
        if n_win > self.cap_win_valid {
            self.win_valid = gpu.storage("enc.win_valid", (n_win * 4) as u64);
            self.cap_win_valid = n_win;
        }
        if z_blocks > self.cap_z_blocks {
            let win: [(&str, &mut wgpu::Buffer, u64); 6] = [
                ("enc.qp", &mut self.qp, (z_blocks * wpad * hd * 2) as u64),
                ("enc.kt", &mut self.kt, (z_blocks * hd * wpad * 2) as u64),
                (
                    "enc.vp",
                    &mut self.vp,
                    (z_blocks * wpad * hd_pad * 2) as u64,
                ),
                (
                    "enc.scores",
                    &mut self.scores,
                    (z_blocks * wpad * wpad * 2) as u64,
                ),
                (
                    "enc.attn",
                    &mut self.attn,
                    (z_blocks * wpad * wpad * 2) as u64,
                ),
                (
                    "enc.attn_out",
                    &mut self.attn_out,
                    (z_blocks * wpad * hd_pad * 2) as u64,
                ),
            ];
            for (label, buf, need) in win {
                *buf = gpu.storage(label, need);
            }
            self.cap_z_blocks = z_blocks;
        }
    }
}

/// Every buffer one transformer pass reads or writes, sized by *its* `s_pad`.
///
/// The conv stem and the transformer meet here: the batched encoder runs the conv
/// per utterance (it is per-utterance work anyway) and then a single transformer
/// pass over all of their token blocks, which is where the GEMMs get their rows.
struct XfBufs<'a> {
    win_valid: &'a wgpu::Buffer,
    h: &'a wgpu::Buffer,
    normed: &'a wgpu::Buffer,
    norm2: &'a wgpu::Buffer,
    qkv: &'a wgpu::Buffer,
    q: &'a wgpu::Buffer,
    k: &'a wgpu::Buffer,
    v: &'a wgpu::Buffer,
    attn_flat: &'a wgpu::Buffer,
    qp: &'a wgpu::Buffer,
    kt: &'a wgpu::Buffer,
    vp: &'a wgpu::Buffer,
    scores: &'a wgpu::Buffer,
    attn: &'a wgpu::Buffer,
    attn_out: &'a wgpu::Buffer,
    gu: &'a wgpu::Buffer,
    act: &'a wgpu::Buffer,
    out_emb: &'a wgpu::Buffer,
}

impl GpuAudioEncoder {
    pub fn load(
        gpu: &Gpu,
        weights: &HashMap<String, RawTensor>,
        prefix: &str,
        cfg: &AudioEncoderConfig,
        window_infer: usize,
    ) -> Result<Self> {
        let dm = cfg.d_model;
        let nh = cfg.encoder_attention_heads;
        anyhow::ensure!(dm % nh == 0, "d_model {dm} not divisible by {nh} heads");
        let hd = dm / nh;
        let inter = cfg.encoder_ffn_dim;
        let out_dim = cfg.output_dim;
        let eps = 1e-5f32;
        let cs = cfg.n_window * 2;
        let n_mels = cfg.num_mel_bins;
        let tpc = feo(cs);

        let mut up = gpu.uploader();

        let c1 = GpuLinear::load_conv(&mut up, weights, &format!("{prefix}.conv2d1"), "enc.c1")?;
        anyhow::ensure!(
            c1.k == pad_k_tile(TAPS),
            "conv2d1 k {} != {}",
            c1.k,
            pad_k_tile(TAPS)
        );
        let c2 = GpuLinear::load_conv(&mut up, weights, &format!("{prefix}.conv2d2"), "enc.c2")?;
        let c3 = GpuLinear::load_conv(&mut up, weights, &format!("{prefix}.conv2d3"), "enc.c3")?;
        anyhow::ensure!(c2.k == c1.n * TAPS, "conv2d2 k={} != {}*9", c2.k, c1.n);
        anyhow::ensure!(c3.k == c2.n * TAPS, "conv2d3 k={} != {}*9", c3.k, c2.n);
        let conv_out = GpuLinear::load(&mut up, weights, &format!("{prefix}.conv_out"), "enc.co")?;

        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            let p = format!("{prefix}.layers.{i}");
            let l = |s: &str| format!("enc.l{i}.{s}");
            let fc1 = GpuLinear::load(&mut up, weights, &format!("{p}.fc1"), &l("fc1"))?;
            layers.push(GpuLayer {
                sln: GpuLayerNorm::load(
                    &mut up,
                    weights,
                    &format!("{p}.self_attn_layer_norm"),
                    &l("sln"),
                    eps,
                )?,
                fln: GpuLayerNorm::load(
                    &mut up,
                    weights,
                    &format!("{p}.final_layer_norm"),
                    &l("fln"),
                    eps,
                )?,
                qkv: GpuLinear::load_fused(
                    &mut up,
                    weights,
                    &format!("{p}.self_attn"),
                    &["q_proj", "k_proj", "v_proj"],
                    &l("qkv"),
                )?,
                o: GpuLinear::load(
                    &mut up,
                    weights,
                    &format!("{p}.self_attn.out_proj"),
                    &l("o"),
                )?,
                fc1,
                fc2: GpuLinear::load(&mut up, weights, &format!("{p}.fc2"), &l("fc2"))?,
            });
        }
        let ln_post = GpuLayerNorm::load(
            &mut up,
            weights,
            &format!("{prefix}.ln_post"),
            "enc.lnp",
            eps,
        )?;
        let proj1 = GpuLinear::load(&mut up, weights, &format!("{prefix}.proj1"), "enc.p1")?;
        let proj2 = GpuLinear::load(&mut up, weights, &format!("{prefix}.proj2"), "enc.p2")?;

        let w0 = pad_even(cs);
        let h1 = conv_out_len(n_mels);
        let t1 = conv_out_len(cs);
        let h2 = conv_out_len(h1);
        let t2 = conv_out_len(t1);
        let h3 = conv_out_len(h2);
        let t3 = conv_out_len(t2);
        anyhow::ensure!(t3 == tpc, "conv chain: t3 {t3} != tpc feo({cs}) = {tpc}");
        anyhow::ensure!(
            conv_out.k == c3.n * h3,
            "conv_out k={} != c3_out·h3 = {}·{} = {}",
            conv_out.k,
            c3.n,
            h3,
            c3.n * h3
        );
        anyhow::ensure!(
            conv_out.n == dm,
            "conv_out n={} != d_model {dm}",
            conv_out.n
        );

        let planes = [h1 * t1, h2 * t2, h3 * t3];
        let plane_pads = planes.map(|p| align(p, 32));
        let n_alls = plane_pads.map(|p| align(CONV_TILE * p, GEMM_BN));
        for (i, (pl, pp)) in planes.iter().zip(&plane_pads).enumerate() {
            anyhow::ensure!(pl % 2 == 0, "conv{} plane {pl} is odd", i + 1);
            anyhow::ensure!(
                pp % 32 == 0,
                "conv{} plane_pad {pp} not a 32-multiple",
                i + 1
            );
        }
        anyhow::ensure!(
            t3 == planes[2] / h3,
            "conv3 plane {} is not h3·t3",
            planes[2]
        );

        let mel_chunk = mel_elems(n_mels, w0);
        let conv = [
            ConvLevel::build(
                &mut up,
                weights,
                &format!("{prefix}.conv2d1"),
                "enc.c1",
                n_mels,
                cs,
                w0,
                1,
                mel_chunk,
                0,
                n_alls[0],
            )?,
            ConvLevel::build(
                &mut up,
                weights,
                &format!("{prefix}.conv2d2"),
                "enc.c2",
                h1,
                t1,
                t1,
                c1.n,
                plane_pads[0],
                n_alls[0],
                n_alls[1],
            )?,
            ConvLevel::build(
                &mut up,
                weights,
                &format!("{prefix}.conv2d3"),
                "enc.c3",
                h2,
                t2,
                t2,
                c2.n,
                plane_pads[1],
                n_alls[1],
                n_alls[2],
            )?,
        ];
        for i in 1..3 {
            anyhow::ensure!(
                (conv[i].h_in, conv[i].w_in, conv[i].c_in)
                    == (conv[i - 1].h_out(), conv[i - 1].w_out(), conv[i - 1].c_out),
                "conv{} input plane {}x{}x{} != conv{} output {}x{}x{}",
                i + 1,
                conv[i].h_in,
                conv[i].w_in,
                conv[i].c_in,
                i,
                conv[i - 1].h_out(),
                conv[i - 1].w_out(),
                conv[i - 1].c_out
            );
        }

        for (i, l) in layers.iter().enumerate() {
            anyhow::ensure!(
                l.qkv.k == dm && l.qkv.n == 3 * dm,
                "layer {i} qkv {:?}",
                (l.qkv.n, l.qkv.k)
            );
            anyhow::ensure!(
                l.o.k == nh * hd && l.o.n == dm,
                "layer {i} out_proj {:?}",
                (l.o.n, l.o.k)
            );
            anyhow::ensure!(
                l.fc1.k == dm && l.fc1.n == inter,
                "layer {i} fc1 {:?}",
                (l.fc1.n, l.fc1.k)
            );
            anyhow::ensure!(
                l.fc2.k == inter && l.fc2.n == dm,
                "layer {i} fc2 {:?}",
                (l.fc2.n, l.fc2.k)
            );
        }
        anyhow::ensure!(
            proj1.k == dm && proj2.k == proj1.n && proj2.n == out_dim,
            "projector chain {:?}/{:?} (d_model {dm}, out {out_dim})",
            (proj1.n, proj1.k),
            (proj2.n, proj2.k)
        );

        let pe_rows = cfg.max_source_positions;
        let half = dm / 2;
        let lt = (10000.0f64).ln() / (half as f64 - 1.0);
        let mut pe = vec![f16::ZERO; pe_rows * dm];
        for p in 0..pe_rows {
            for i in 0..half {
                let a = p as f64 * (-(i as f64) * lt).exp();
                pe[p * dm + i] = f16::from_f32(a.sin() as f32);
                pe[p * dm + half + i] = f16::from_f32(a.cos() as f32);
            }
        }
        let pe_buf = upload_f16(&mut up, "enc.pe", &pe)?;

        let attn_cols = align(nh * hd, GEMM_BM);
        let wlen = tpc * (window_infer / cs);
        anyhow::ensure!(wlen <= MAX_WINDOW, "window {wlen} > {MAX_WINDOW}");

        eprintln!(
            "gpu audio encoder: conv {h1}x{t1} -> {h2}x{t2} -> {h3}x{t3} \
             [{} pos/chunk, {CONV_TILE}-chunk rounds], d_model {dm} / {nh}h x {hd}, \
             ffn {inter}, out {out_dim}, chunk {cs} -> {tpc} tok, wlen {wlen}",
            planes
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join("/"),
        );
        if enc_trace() {
            // Geometry, because the conv stem's cost is not the transformer's and
            // its GEMMs have very different shapes from the decoder's.
            for (i, c) in conv.iter().enumerate() {
                eprintln!(
                    "enc geom c{}: plane {}x{} c_in {} c_out {} k {} k_pad {} m_pad {}",
                    i + 1,
                    c.h_in,
                    c.w_in,
                    c.c_in,
                    c.c_out,
                    c.k,
                    c.k_pad,
                    c.m_pad
                );
            }
            eprintln!(
                "enc geom conv_out: k {} n {} | s_pad would be align(n_total, {GEMM_BM})",
                conv_out.k, conv_out.n
            );
        }

        // The tower stays on the 128x128 tile: every GEMM's `n` is padded to
        // `GEMM_BN` and the conv/window geometry is built on those strides.
        let use_f16 = gpu.use_f16_kernel();
        let gemm = |transb: bool, beta: bool, bias: bool| {
            shaders::prefill_gemm_cfg(transb, beta, bias, false, false, false, false, use_f16)
        };
        let gemm64 = |transb: bool, beta: bool, bias: bool| {
            shaders::prefill_gemm_cfg(transb, beta, bias, false, false, false, true, use_f16)
        };
        let gemm_layout = gemm_layout(gpu, "enc_gemm", 3, &[2]);
        let gemm_bias_layout = gemm_bias_layout(gpu, "enc_gemm_bias", &[2]);
        // One batch, built on every core: the backend compiles each PSO on the
        // calling thread and holds no lock, so the tower's 14 pipelines cost
        // one pipeline's time instead of fourteen ([`Gpu::pipelines`]).
        let jobs = [
            PipeJob::new("enc_im2col", shaders::audio_im2col(), "im2col", None),
            PipeJob::new("enc_gelu", shaders::audio_bias_gelu(), "bias_gelu", None),
            PipeJob::new(
                "enc_gemm",
                gemm(false, false, false),
                "gemm",
                Some(&gemm_layout),
            ),
            PipeJob::new(
                "enc_gemm_t",
                gemm(true, false, false),
                "gemm",
                Some(&gemm_layout),
            ),
            PipeJob::new("enc_extract", shaders::audio_extract_qkv(), "extract", None),
            PipeJob::new("enc_win_pack", shaders::audio_win_pack(), "win_pack", None),
            PipeJob::new(
                "enc_gemm_beta",
                gemm(false, true, false),
                "gemm",
                Some(&gemm_layout),
            ),
            PipeJob::new(
                "enc_gemm_bias",
                gemm(false, false, true),
                "gemm",
                Some(&gemm_bias_layout),
            ),
            PipeJob::new(
                "enc_gemm_beta_bias",
                gemm(false, true, true),
                "gemm",
                Some(&gemm_bias_layout),
            ),
            PipeJob::new(
                "enc_gemm_64",
                gemm64(false, false, false),
                "gemm",
                Some(&gemm_layout),
            ),
            PipeJob::new(
                "enc_gemm_beta_64",
                gemm64(false, true, false),
                "gemm",
                Some(&gemm_layout),
            ),
            PipeJob::new(
                "enc_gemm_bias_64",
                gemm64(false, false, true),
                "gemm",
                Some(&gemm_bias_layout),
            ),
            PipeJob::new(
                "enc_gemm_beta_bias_64",
                gemm64(false, true, true),
                "gemm",
                Some(&gemm_bias_layout),
            ),
            PipeJob::new(
                "enc_softmax",
                shaders::audio_window_softmax(),
                "softmax",
                None,
            ),
            PipeJob::new(
                "enc_layernorm",
                shaders::audio_layernorm(),
                "layernorm",
                None,
            ),
            PipeJob::new(
                "enc_permute",
                shaders::audio_permute_pe(),
                "permute_pe",
                None,
            ),
            PipeJob::new("enc_add_pe", shaders::audio_add_pe(), "add_pe", None),
            PipeJob::new(
                "enc_attn_flat",
                shaders::audio_attn_flat(),
                "attn_flat",
                None,
            ),
        ];
        let mut built = gpu.pipelines(&jobs)?;
        let mut take = |name: &str| -> Result<wgpu::ComputePipeline> {
            built
                .remove(name)
                .with_context(|| format!("pipeline {name} was not built"))
        };
        let p = Pipes {
            im2col: take("enc_im2col")?,
            gelu: take("enc_gelu")?,
            gemm: take("enc_gemm")?,
            gemm_t: take("enc_gemm_t")?,
            extract: take("enc_extract")?,
            win_pack: take("enc_win_pack")?,
            gemm_beta: take("enc_gemm_beta")?,
            gemm_bias: take("enc_gemm_bias")?,
            gemm_beta_bias: take("enc_gemm_beta_bias")?,
            gemm_64: take("enc_gemm_64")?,
            gemm_beta_64: take("enc_gemm_beta_64")?,
            gemm_bias_64: take("enc_gemm_bias_64")?,
            gemm_beta_bias_64: take("enc_gemm_beta_bias_64")?,
            softmax: take("enc_softmax")?,
            layernorm: take("enc_layernorm")?,
            permute: take("enc_permute")?,
            add_pe: take("enc_add_pe")?,
            attn_flat: take("enc_attn_flat")?,
        };

        let f16s = |n: usize| (n * 2) as u64;
        let col = [
            up.storage("enc.c1_col", f16s(conv[0].k_pad * conv[0].n_all)),
            up.storage("enc.c2_col", f16s(conv[1].k_pad * conv[1].n_all)),
            up.storage("enc.c3_col", f16s(conv[2].k_pad * conv[2].n_all)),
        ];
        let raw = [
            up.storage("enc.c1_raw", f16s(conv[0].m_pad * conv[0].n_all)),
            up.storage("enc.c2_raw", f16s(conv[1].m_pad * conv[1].n_all)),
            up.storage("enc.c3_raw", f16s(conv[2].m_pad * conv[2].n_all)),
        ];
        let act = [
            up.storage("enc.c1_act", f16s(conv[0].m_pad * conv[0].n_all)),
            up.storage("enc.c2_act", f16s(conv[1].m_pad * conv[1].n_all)),
            up.storage("enc.c3_act", f16s(conv[2].m_pad * conv[2].n_all)),
        ];

        let u_gd = up.uniform("enc.gd", (MAX_GEMMS * 256) as u64);
        let u_im = [
            up.uniform("enc.im0", 48),
            up.uniform("enc.im1", 48),
            up.uniform("enc.im2", 48),
        ];
        let u_sc = [
            up.uniform("enc.sc.c1", 32),
            up.uniform("enc.sc.c2", 32),
            up.uniform("enc.sc.c3", 32),
            up.uniform("enc.sc.ffn", 32),
            up.uniform("enc.sc.proj", 32),
        ];
        let u_ex = up.uniform("enc.ex", 32);
        let u_sm = up.uniform("enc.sm", 32);
        let u_ln = up.uniform("enc.ln", 32);
        let u_pm = up.uniform("enc.pm", 32);
        let u_pe = up.uniform("enc.pe_cfg", 32);
        let u_wp = up.uniform("enc.win_cfg", 32);
        let u_cp = up.uniform("enc.cp", 32);

        up.finish()?;

        Ok(Self {
            d_model: dm,
            out_dim,
            nh,
            hd,
            inter,
            tpc,
            cs,
            n_mels,
            window_infer,
            conv,
            conv_out,
            layers,
            ln_post,
            proj1,
            proj2,
            pe: pe_buf,
            p,
            w0,
            mel_chunk,
            attn_cols,
            col,
            raw,
            act,
            scratch: EncScratch::new(gpu),
            u_gd,
            u_im,
            u_sc,
            u_ex,
            u_sm,
            u_ln,
            u_pm,
            u_pe,
            u_wp,
            u_cp,
            gd_slot: std::cell::Cell::new(0),
            mid_capture: std::cell::Cell::new(false),
            mid_h: std::cell::RefCell::new(None),
        })
    }

    /// Geometry of one conv level, as the dispatches see it.
    pub fn level(&self, i: usize) -> LevelView {
        let l = &self.conv[i];
        LevelView {
            n_all: l.n_all,
            k: l.k,
            k_pad: l.k_pad,
            c_in: l.c_in,
            c_out: l.c_out,
            m_pad: l.m_pad,
            plane: l.plane,
            plane_pad: l.plane_pad,
            h_in: l.h_in,
            w_in: l.w_in,
            h_out: l.h_out(),
            w_out: l.w_out(),
            in_chunk: l.in_chunk,
            in_ic: l.in_ic,
        }
    }

    /// Encode `[n_mels, n_frames]` (mel-bin major) into `[n_tokens, out_dim]` f16.
    pub fn encode(
        &mut self,
        gpu: &Gpu,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
    ) -> Result<Vec<f16>> {
        Ok(self
            .encode_capture(gpu, mel, n_mels, n_frames, false)?
            .embeds)
    }

    /// As [`Self::encode`], optionally snapshotting each conv round's tensors on
    /// the host.  `cap` forces a submit+poll per readback, so it is a
    /// diagnostic path only: the production call passes `None` and runs a whole
    /// round — and then the transformer — without a host round trip.
    /// How far [`Self::encode_capture`] runs.
    ///
    /// `ConvInto` stops after the conv stem and appends the utterance's token
    /// rows to the given buffer: that is what lets several utterances share one
    /// transformer pass (their windows never span a boundary, so the arithmetic
    /// per token does not change).
    pub fn encode_capture(
        &mut self,
        gpu: &Gpu,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        capture: bool,
    ) -> Result<Capture> {
        self.encode_stage(gpu, mel, n_mels, n_frames, capture, None)
    }

    /// Run the conv stem for one utterance and append its token rows to `dst`
    /// starting at row `dst_row`, returning the token count.
    ///
    /// The rows written are exactly the ones the transformer would have read for
    /// this utterance alone; the caller pads the block up to a whole number of
    /// attention windows so a shared pass cannot mix two utterances.
    pub fn encode_conv_into(
        &mut self,
        gpu: &Gpu,
        dst: &wgpu::Buffer,
        dst_row: usize,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
    ) -> Result<usize> {
        let c = self.encode_stage(gpu, mel, n_mels, n_frames, false, Some((dst, dst_row)))?;
        Ok(c.conv_tokens)
    }

    /// Encode several utterances with **one** transformer pass.
    ///
    /// The two halves of the encoder want different shapes, exactly like the
    /// decoder's prefill:
    ///
    /// * the **conv stem** is per utterance (its im2col is chunk-indexed by that
    ///   utterance's mel), so it runs once per utterance as before;
    /// * the **transformer** attends inside windows of `wlen` tokens and its
    ///   projections are row-independent, so laying the utterances out
    ///   back-to-back -- each block padded up to a whole number of windows --
    ///   makes one pass compute per token what a lone pass computes.  A window
    ///   never spans a block boundary, which is what keeps the arithmetic
    ///   identical rather than merely close.
    ///
    /// The embeddings come back per utterance, `n_total_i * out_dim` each.
    pub fn encode_batch(
        &mut self,
        gpu: &Gpu,
        utts: &[(&[f32], usize, usize)],
    ) -> Result<Vec<Vec<f16>>> {
        if utts.is_empty() {
            return Ok(Vec::new());
        }
        if utts.len() == 1 {
            let (mel, n_mels, n_frames) = utts[0];
            return Ok(vec![self.encode(gpu, mel, n_mels, n_frames)?]);
        }

        let (cs, tpc) = (self.cs, self.tpc);
        let dm = self.d_model;
        let out_dim = self.out_dim;
        let cf = self.conv_out.k;
        let wlen = tpc * (self.window_infer / cs);
        anyhow::ensure!(wlen > 0, "encoder window is empty");

        // Tokens per utterance, then the layout: every block is rounded up to a
        // whole number of attention windows.
        let lens: Vec<usize> = utts
            .iter()
            .map(|&(_, n_mels, n_frames)| {
                anyhow::ensure!(
                    n_mels == self.n_mels,
                    "mel bins {n_mels} != {}",
                    self.n_mels
                );
                let nfull = n_frames / cs;
                let tail = n_frames % cs;
                let n_chunks = nfull + usize::from(tail > 0);
                anyhow::ensure!(n_chunks > 0, "empty mel");
                let n: usize = (0..n_chunks)
                    .map(|i| if i < nfull { tpc } else { feo(tail) })
                    .sum();
                Ok(n)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut row0 = Vec::with_capacity(lens.len());
        let mut acc = 0usize;
        for &n in &lens {
            row0.push(acc);
            acc += n.div_ceil(wlen) * wlen;
        }
        let s_total = acc;
        anyhow::ensure!(
            s_total <= MAX_TOKENS,
            "batch needs {s_total} tokens > {MAX_TOKENS}"
        );
        let s_pad = align(s_total, GEMM_BM);
        let n_win = s_total / wlen;
        let valids = window_valids(&lens, wlen);
        assert_eq!(
            valids.len(),
            n_win,
            "batch window count {n_win} != per-utterance windows {}",
            valids.len()
        );
        let geom = Geom {
            s: s_total,
            wlen,
            n_win,
        };

        let (nh, hd, inter, acols) = (self.nh, self.hd, self.inter, self.attn_cols);
        let qkv_cols = align(3 * dm, GEMM_BM);
        let inter_pad = align(inter, GEMM_BM);
        let gu_pad = align(2 * inter, GEMM_BM);
        let hd_pad = align(hd, GEMM_BN);
        let wpad = align(wlen, GEMM_BM);
        let z_blocks = nh * n_win;
        let words = |n: usize| (n / 2 * 4) as u64;

        // Size the pool for the whole block first: the per-utterance conv stages
        // below must find every buffer already large enough, because `h_dst`
        // points into `h_buf` for the whole loop.
        self.scratch.ensure(
            gpu,
            0,
            s_pad,
            n_win,
            z_blocks,
            &words,
            (
                cf, dm, qkv_cols, acols, gu_pad, inter_pad, out_dim, wpad, hd, hd_pad,
            ),
        );
        // The rows between an utterance's last token and its window boundary are
        // the zeros a lone run's tail would be -- and a pooled `h_buf` still holds
        // the previous clip's activations there, so clear the block explicitly.
        {
            let mut zenc = gpu.device.create_command_encoder(&Default::default());
            zenc.clear_buffer(&self.scratch.h_buf, 0, Some(words(s_pad * dm)));
            gpu.queue.submit([zenc.finish()]);
        }
        // A cheap handle clone: `encode_conv_into` takes `&mut self`, so the loop
        // cannot hold a borrow of `self.scratch` across it.
        let h_dst = self.scratch.h_buf.clone();
        let normed = self.scratch.normed.clone();
        let norm2 = self.scratch.norm2.clone();
        let qkv = self.scratch.qkv.clone();
        let q_buf = self.scratch.q_buf.clone();
        let k_buf = self.scratch.k_buf.clone();
        let v_buf = self.scratch.v_buf.clone();
        let attn_flat = self.scratch.attn_flat.clone();
        let qp = self.scratch.qp.clone();
        let kt = self.scratch.kt.clone();
        let vp = self.scratch.vp.clone();
        let scores = self.scratch.scores.clone();
        let attn = self.scratch.attn.clone();
        let attn_out = self.scratch.attn_out.clone();
        let gu = self.scratch.gu.clone();
        let gact = self.scratch.gact.clone();
        let out_emb = self.scratch.out_emb.clone();
        let win_valid = self.scratch.win_valid.clone();

        // The conv stem, one utterance at a time, straight into its block.
        for (i, &(mel, n_mels, n_frames)) in utts.iter().enumerate() {
            let got = self.encode_conv_into(gpu, &h_dst, row0[i], mel, n_mels, n_frames)?;
            anyhow::ensure!(
                got == lens[i],
                "conv produced {got} tokens, planned {}",
                lens[i]
            );
        }

        // Upload after the per-utterance conv stages: those run `encode_stage`
        // with their own single-window bounds and must not overwrite this pass's
        // per-block bounds.
        gpu.upload(&win_valid, &u32_bytes(&valids));
        let b = XfBufs {
            win_valid: &win_valid,
            h: &h_dst,
            normed: &normed,
            norm2: &norm2,
            qkv: &qkv,
            q: &q_buf,
            k: &k_buf,
            v: &v_buf,
            attn_flat: &attn_flat,
            qp: &qp,
            kt: &kt,
            vp: &vp,
            scores: &scores,
            attn: &attn,
            attn_out: &attn_out,
            gu: &gu,
            act: &gact,
            out_emb: &out_emb,
        };
        self.xf_forward(gpu, &b, geom, s_pad, false, &mut Capture::default())?;

        // One readback per utterance, from its own rows.
        let mut out = Vec::with_capacity(utts.len());
        for (i, &n) in lens.iter().enumerate() {
            let off = (row0[i] * out_dim * 2) as u64;
            let bytes = gpu.readback_at(&out_emb, off, (n * out_dim * 2) as u64)?;
            out.push(
                bytes
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            );
        }
        Ok(out)
    }

    fn encode_stage(
        &mut self,
        gpu: &Gpu,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        capture: bool,
        conv_into: Option<(&wgpu::Buffer, usize)>,
    ) -> Result<Capture> {
        let t_all = std::time::Instant::now();
        anyhow::ensure!(
            n_mels == self.n_mels,
            "mel bins {n_mels} != {}",
            self.n_mels
        );
        let (cs, tpc) = (self.cs, self.tpc);
        let nfull = n_frames / cs;
        let tail = n_frames % cs;
        let n_chunks = nfull + usize::from(tail > 0);
        anyhow::ensure!(n_chunks > 0, "empty mel");
        let n_total: usize = (0..n_chunks)
            .map(|i| if i < nfull { tpc } else { feo(tail) })
            .sum();
        anyhow::ensure!(
            n_total <= MAX_TOKENS,
            "mel needs {n_total} tokens > {MAX_TOKENS}"
        );

        let t_pack = std::time::Instant::now();
        let w0 = self.w0;
        let mut chunked = vec![0.0f32; n_chunks * self.mel_chunk];
        for i in 0..nfull + usize::from(tail > 0) {
            let len = if i < nfull { cs } else { tail };
            for m in 0..n_mels {
                let dst = (i * n_mels + m) * w0;
                let src = m * n_frames + i * cs;
                chunked[dst..dst + len].copy_from_slice(&mel[src..src + len]);
            }
        }
        let mel_f16: Vec<f16> = chunked.iter().map(|v| f16::from_f32(*v)).collect();
        let t_pack = t_pack.elapsed();

        let (dm, nh, hd, inter, acols) =
            (self.d_model, self.nh, self.hd, self.inter, self.attn_cols);
        let out_dim = self.out_dim;
        let cf = self.conv_out.k;
        let s_pad = align(n_total, GEMM_BM);
        let qkv_cols = align(3 * dm, GEMM_BM);
        let inter_pad = align(inter, GEMM_BM);
        let gu_pad = align(2 * inter, GEMM_BM);
        let wlen = tpc * (self.window_infer / cs);
        let n_win = n_total.div_ceil(wlen);
        let valids = window_valids(&[n_total], wlen);
        assert_eq!(valids.len(), n_win, "single window count");
        let geom = Geom {
            s: n_total,
            wlen,
            n_win,
        };
        let words = |n: usize| (n / 2 * 4) as u64;

        let wpad = align(wlen, GEMM_BM);
        let hd_pad = align(hd, GEMM_BN);
        let z_blocks = nh * n_win;
        // Grow-only: an equal-or-shorter clip reuses every buffer, and a batched
        // pass that already sized them for its whole block keeps them.
        self.scratch.ensure(
            gpu,
            (mel_f16.len() * 2) as u64,
            s_pad,
            n_win,
            z_blocks,
            &words,
            (
                cf, dm, qkv_cols, acols, gu_pad, inter_pad, out_dim, wpad, hd, hd_pad,
            ),
        );
        let mel_buf = self.scratch.mel_buf.clone();
        let packed = self.scratch.packed.clone();
        let h_raw = self.scratch.h_raw.clone();
        let h_buf = self.scratch.h_buf.clone();
        let normed = self.scratch.normed.clone();
        let norm2 = self.scratch.norm2.clone();
        let qkv = self.scratch.qkv.clone();
        let q_buf = self.scratch.q_buf.clone();
        let k_buf = self.scratch.k_buf.clone();
        let v_buf = self.scratch.v_buf.clone();
        let attn_flat = self.scratch.attn_flat.clone();
        let qp = self.scratch.qp.clone();
        let kt = self.scratch.kt.clone();
        let vp = self.scratch.vp.clone();
        let scores = self.scratch.scores.clone();
        let attn = self.scratch.attn.clone();
        let attn_out = self.scratch.attn_out.clone();
        let gu = self.scratch.gu.clone();
        let gact = self.scratch.gact.clone();
        let out_emb = self.scratch.out_emb.clone();
        let win_valid = self.scratch.win_valid.clone();
        if conv_into.is_none() {
            gpu.upload(&win_valid, &u32_bytes(&valids));
        }
        gpu.upload(&mel_buf, &weights::words_bytes(&mel_f16));

        for (i, (rows, lin, by_channel)) in [
            (s_pad, &self.layers[0].fc1, false),
            (s_pad, &self.proj1, false),
        ]
        .into_iter()
        .enumerate()
        {
            let words = lin.n_pad / 2;
            let n = rows * lin.n_pad;
            gpu.queue.write_buffer(
                &self.u_sc[3 + i],
                0,
                bytemuck::bytes_of(&ScaleCfg {
                    n: n as u32,
                    words: words as u32,
                    mode: u32::from(by_channel),
                    gx: crate::decoder::grid_xy(n.div_ceil(512)).0,
                }),
            );
        }

        let xb = XfBufs {
            win_valid: &win_valid,
            h: &h_buf,
            normed: &normed,
            norm2: &norm2,
            qkv: &qkv,
            q: &q_buf,
            k: &k_buf,
            v: &v_buf,
            attn_flat: &attn_flat,
            qp: &qp,
            kt: &kt,
            vp: &vp,
            scores: &scores,
            attn: &attn,
            attn_out: &attn_out,
            gu: &gu,
            act: &gact,
            out_emb: &out_emb,
        };
        let mut out = Capture::default();
        let t_conv = std::time::Instant::now();

        let mut ch0 = 0usize;
        while ch0 < n_chunks {
            let n = CONV_TILE.min(n_chunks - ch0);
            self.gd_slot.set(0);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for level in 0..3 {
                let (input, cin0) = if level == 0 {
                    (&mel_buf, ch0)
                } else {
                    (&self.act[level - 1], 0)
                };
                self.im2col(gpu, &mut enc, level, input, cin0, n);
                self.gemm_conv(gpu, &mut enc, level);
                self.bias_gelu(gpu, &mut enc, level);
            }
            self.permute(gpu, &mut enc, &packed, ch0, n_total, tpc, cf);
            if capture {
                self.capture_round(gpu, &mut enc, &mut out, ch0, n, &mel_buf)?;
            } else {
                // Submit only: the rounds reuse the same activation buffers, and
                // the queue already orders this round's writes after the last
                // one's reads.  Waiting for idle here cost ~60 ms per utterance
                // (the trace's `host encode: wait`) and stopped the host from
                // queueing the next round while the GPU was busy.
                gpu.queue.submit([enc.finish()]);
            }
            ch0 += n;
        }

        self.gd_slot.set(0);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.gemm(
            gpu,
            &mut enc,
            &packed,
            &self.conv_out.w,
            &h_raw,
            n_total,
            self.conv_out.n_pad,
            cf,
            self.conv_out.n_pad,
            None,
            "convout",
        );
        self.add_pe(
            gpu,
            &mut enc,
            &h_raw,
            conv_into.map_or(&h_buf, |(dst, _)| dst),
            conv_into.map_or(0, |(_, row)| row),
            s_pad,
            // Only an utterance's real tokens go into a shared block: the block
            // is a whole number of windows, not of GEMM tiles.
            if conv_into.is_some() { n_total } else { s_pad },
        );
        gpu.queue.submit([enc.finish()]);
        if capture {
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow::anyhow!("audio encoder: device lost after conv_out: {e:?}"))?;
            out.h = read_f16_buf(gpu, &h_buf, s_pad * dm)?;
        }
        // The conv half on its own: `add_pe` above already wrote this
        // utterance's token rows straight into its block of the shared buffer
        // (the pooled `h_buf` *is* the batch's `h`, so a copy would be a
        // same-buffer copy), and the block's rows past `s_pad` were zeroed by
        // the caller.  Nothing is left to move.
        if conv_into.is_some() {
            out.conv_tokens = n_total;
            ENC_MS.store(
                (t_all.elapsed().as_secs_f64() * 1000.0) as u64,
                Ordering::Relaxed,
            );
            PACK_MS.store((t_pack.as_secs_f64() * 1000.0) as u64, Ordering::Relaxed);
            return Ok(out);
        }
        // Phase split under `QASR_ENC_TRACE`: the conv rounds each end in a
        // submit + wait-for-idle, the whole transformer is one command buffer,
        // and the readback is the third piece.  `t_all` mixes them, which is
        // why the encoder's rate was never compared against its own GEMM.
        let conv_ms = t_conv.elapsed().as_secs_f64() * 1000.0;
        let t_xf = std::time::Instant::now();
        HOST_REC_US.store(0, Ordering::Relaxed);
        HOST_WAIT_US.store(0, Ordering::Relaxed);

        self.xf_forward(gpu, &xb, geom, s_pad, capture, &mut out)?;
        let host_ms = 0.0f64;
        let xf_ms = t_xf.elapsed().as_secs_f64() * 1000.0;
        if enc_trace() {
            eprintln!(
                "enc trace: tokens={n_total} conv={conv_ms:.1}ms xf={xf_ms:.1}ms \
                 (host encode {host_ms:.1}: wait {:.1}, passes {:.1}, bg {:.1}, device {:.1}) pack={:.2}ms",
                HOST_WAIT_US.load(Ordering::Relaxed) as f64 / 1000.0,
                HOST_REC_US.load(Ordering::Relaxed) as f64 / 1000.0,
                HOST_BUILD_US.load(Ordering::Relaxed) as f64 / 1000.0,
                xf_ms - host_ms,
                t_pack.as_secs_f64() * 1000.0
            );
        }

        let read_f16 = |buf: &wgpu::Buffer, n: usize| -> Result<Vec<f16>> {
            let bytes = gpu.readback(buf, (n * 2) as u64)?;
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]))
                .collect())
        };
        if capture {
            out.packed = read_f16(&packed, s_pad * cf)?;
        }
        let mut embeds = read_f16(&out_emb, s_pad * out_dim)?;
        embeds.truncate(n_total * out_dim);
        out.embeds = embeds;
        out.conv_tokens = n_total;

        ENC_MS.store(
            (t_all.elapsed().as_secs_f64() * 1000.0) as u64,
            Ordering::Relaxed,
        );
        PACK_MS.store((t_pack.as_secs_f64() * 1000.0) as u64, Ordering::Relaxed);
        Ok(out)
    }

    /// The transformer + the projector over `b.h`, then the submit that finishes
    /// them.
    ///
    /// One pass is one contiguous token range with `n_win` windows of `wlen`
    /// tokens; the attention never crosses a window, so a range made of several
    /// utterances -- each padded up to a whole number of windows -- computes per
    /// token exactly what a lone run computes.
    fn xf_forward(
        &self,
        gpu: &Gpu,
        b: &XfBufs<'_>,
        geom: Geom,
        s_pad: usize,
        capture: bool,
        out: &mut Capture,
    ) -> Result<()> {
        let Geom {
            s: n_total,
            wlen,
            n_win,
        } = geom;
        let z_blocks = self.nh * n_win;
        let (dm, nh, hd, inter, acols) =
            (self.d_model, self.nh, self.hd, self.inter, self.attn_cols);
        let qkv_cols = align(3 * dm, GEMM_BM);
        let _ = (inter, qkv_cols);
        self.mid_capture.set(capture);
        self.gd_slot.set(0);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let ctx = LayerCtx {
            geom,
            s_pad,
            acols,
            win_valid: b.win_valid,
            h: b.h,
            normed: b.normed,
            norm2: b.norm2,
            qkv: b.qkv,
            q: b.q,
            k: b.k,
            v: b.v,
            scores: b.scores,
            attn: b.attn,
            attn_flat: b.attn_flat,
            gu: b.gu,
            act: b.act,
            qp: b.qp,
            kt: b.kt,
            vp: b.vp,
            attn_out: b.attn_out,
        };
        // These four uniforms are geometry-only: every layer writes the *same*
        // bytes, so writing them once instead of 14 times is 56 fewer
        // `queue.write_buffer` calls per encode.  Measured worth 2.4 ms of a
        // 3900 ms run, i.e. nothing; kept because writing the same 32 bytes
        // fourteen times is not a design, it is a habit.
        {
            let (wpad, hd_pad) = (align(wlen, GEMM_BM), align(hd, GEMM_BN));
            gpu.queue.write_buffer(
                &self.u_ex,
                0,
                bytemuck::bytes_of(&ExCfg {
                    n_tokens: n_total as u32,
                    nh: nh as u32,
                    hd: hd as u32,
                    tpc: self.tpc as u32,
                    row_stride: (3 * dm) as u32,
                    attn_cols: acols as u32,
                    pe_stride: 0,
                    dm: dm as u32,
                }),
            );
            gpu.queue.write_buffer(
                &self.u_wp,
                0,
                bytemuck::bytes_of(&WinCfg {
                    wlen: wlen as u32,
                    wpad: wpad as u32,
                    hd: hd as u32,
                    n_win: geom.n_win as u32,
                    acols: acols as u32,
                    pad_n: hd_pad as u32,
                    _a: 0,
                    _b: 0,
                }),
            );
            gpu.queue.write_buffer(
                &self.u_sm,
                0,
                bytemuck::bytes_of(&SmCfg {
                    wlen: wlen as u32,
                    wpad: wpad as u32,
                    n_win: geom.n_win as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    _a: 0,
                    _b: 0,
                    _c: 0,
                    _d: 0,
                }),
            );
            gpu.queue.write_buffer(
                &self.u_cp,
                0,
                bytemuck::bytes_of(&CpCfg {
                    cols: (nh * hd) as u32,
                    wlen: wlen as u32,
                    wpad: wpad as u32,
                    hd: hd as u32,
                    n_win: geom.n_win as u32,
                    rows: n_total as u32,
                    _a: 0,
                    _b: 0,
                }),
            );
        }
        for li in 0..self.layers.len() {
            self.layer(gpu, &mut enc, &ctx, li)?;
            if capture {
                gpu.queue.submit([enc.finish()]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| {
                        anyhow::anyhow!("audio encoder: device lost after layer {li}: {e:?}")
                    })?;
                enc = gpu.device.create_command_encoder(&Default::default());
                out.layers.push(read_f16_buf(gpu, b.h, s_pad * dm)?);
                if li == 0 {
                    let mid = self.mid_h.borrow_mut().take().unwrap_or_default();
                    let (wpad, hd_pad) = (align(wlen, GEMM_BM), align(hd, GEMM_BN));
                    out.attn = Some(AttnShot {
                        q: read_f16_buf(gpu, ctx.q, s_pad * acols)?,
                        k: read_f16_buf(gpu, ctx.k, s_pad * acols)?,
                        v: read_f16_buf(gpu, ctx.v, s_pad * acols)?,
                        scores: read_f16_buf(gpu, ctx.scores, z_blocks * wpad * wpad)?,
                        probs: read_f16_buf(gpu, ctx.attn, z_blocks * wpad * wpad)?,
                        attn_out: read_f16_buf(gpu, ctx.attn_out, z_blocks * wpad * hd_pad)?,
                        qp: read_f16_buf(gpu, ctx.qp, z_blocks * wpad * hd)?,
                        kt: read_f16_buf(gpu, ctx.kt, z_blocks * hd * wpad)?,
                        vp: read_f16_buf(gpu, ctx.vp, z_blocks * wpad * hd_pad)?,
                        hd_pad,
                        normed: read_f16_buf(gpu, ctx.normed, n_total * dm)?,
                        qkv: read_f16_buf(gpu, ctx.qkv, n_total * qkv_cols)?,
                        attn_flat: read_f16_buf(gpu, ctx.attn_flat, n_total * acols)?,
                        mid,
                        s: n_total,
                        acols,
                        nh,
                        hd,
                        wlen,
                        wpad,
                        n_win,
                    });
                }
            }
            if !capture && (li + 1) % 6 == 0 && li + 1 < self.layers.len() {
                // This submit blocks until the GPU has drained the six layers
                // encoded so far, so the wall clock around `layer()` includes
                // that GPU time.  Timed separately, or the "host encode"
                // figure silently absorbs it.
                let t_wait = std::time::Instant::now();
                gpu.queue.submit([enc.finish()]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| {
                        anyhow::anyhow!("audio encoder: device lost after layer {li}: {e:?}")
                    })?;
                HOST_WAIT_US.fetch_add(t_wait.elapsed().as_micros() as u64, Ordering::Relaxed);
                enc = gpu.device.create_command_encoder(&Default::default());
            }
        }
        self.layernorm(
            gpu,
            &mut enc,
            ctx.h,
            &self.ln_post,
            ctx.normed,
            geom.s,
            "lnpost",
        );
        self.gemm(
            gpu,
            &mut enc,
            ctx.normed,
            &self.proj1.w,
            b.gu,
            geom.s,
            self.proj1.n_pad,
            self.proj1.k,
            self.proj1.n_pad,
            None,
            "proj1",
        );
        self.bias_gelu_tensor(
            gpu,
            &mut enc,
            b.gu,
            &self.proj1.bias,
            b.act,
            &self.u_sc[4],
            s_pad * self.proj1.n_pad,
            self.proj1.n_pad / 2,
            false,
            "pgelu",
        );
        self.gemm(
            gpu,
            &mut enc,
            b.act,
            &self.proj2.w,
            b.out_emb,
            geom.s,
            self.proj2.n_pad,
            self.proj2.k,
            self.proj2.n_pad,
            Some(&self.proj2.bias),
            "proj2",
        );

        anyhow::ensure!(
            self.gd_slot.get() <= MAX_GEMMS,
            "{} GEMM slots > {MAX_GEMMS}",
            self.gd_slot.get()
        );
        gpu.queue.submit([enc.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("audio encoder: device lost at readback: {e:?}"))?;
        Ok(())
    }

    fn capture_round(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        out: &mut Capture,
        ch0: usize,
        n: usize,
        mel_buf: &wgpu::Buffer,
    ) -> Result<()> {
        let cb = std::mem::replace(enc, gpu.device.create_command_encoder(&Default::default()));
        gpu.queue.submit([cb.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("audio encoder: device lost during capture: {e:?}"))?;
        let mut r = ConvRound {
            chunk0: ch0,
            n_chunks: n,
            col: Vec::new(),
            raw: Vec::new(),
            act: Vec::new(),
        };
        for level in 0..3 {
            let l = &self.conv[level];
            r.col
                .push(read_f16_buf(gpu, &self.col[level], l.k_pad * l.n_all)?);
            r.raw
                .push(read_f16_buf(gpu, &self.raw[level], l.m_pad * l.n_all)?);
            r.act
                .push(read_f16_buf(gpu, &self.act[level], l.m_pad * l.n_all)?);
        }
        if out.rounds.is_empty() {
            out.mel_head = read_f16_buf(gpu, mel_buf, 64)?;
            for level in 0..3 {
                let bytes = gpu.readback(&self.conv[level].taps, (TAPS * 8 * 4) as u64)?;
                out.taps.push(
                    bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                );
            }
        }
        out.rounds.push(r);
        Ok(())
    }

    fn layer(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        ctx: &LayerCtx<'_>,
        li: usize,
    ) -> Result<()> {
        let l = &self.layers[li];
        let geom = ctx.geom;
        let s = geom.s;
        let dm = self.d_model;
        let (nh, hd) = (self.nh, self.hd);
        let wlen = geom.wlen;

        self.layernorm(gpu, enc, ctx.h, &l.sln, ctx.normed, s, "ln");
        if !enc_skip("qkv") {
            self.gemm(
                gpu,
                enc,
                ctx.normed,
                &l.qkv.w,
                ctx.qkv,
                s,
                l.qkv.n_pad,
                l.qkv.k,
                l.qkv.n_pad,
                Some(&l.qkv.bias),
                "qkv",
            );
        }
        {
            let bg = mkbg(
                gpu,
                wgpu::BindGroupDescriptor {
                    label: Some("enc.extract"),
                    layout: &self.p.extract.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.qkv.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ctx.q.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ctx.k.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ctx.v.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.u_ex.as_entire_binding(),
                        },
                    ],
                },
            );
            let _pg = PassGuard::new();
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p.extract);
            cp.set_bind_group(0, &bg, &[]);
            // `extract` is `@workgroup_size(256)` with `gid.x` over the token's
            // q/k/v words and `gid.y` over the token, so the grid is
            // `(ceil(acols/2 / 256), s_pad, 1)`.  It used to dispatch `s_pad`
            // workgroups on x while indexing them as tokens, which launched 256x
            // the invocations needed (524 160 workgroups per layer, 2 240 of
            // them doing work); that part was measured neutral, the *lane
            // mapping* was not.
            dup_dispatch(
                &mut cp,
                "extract",
                (ctx.acols / 2).div_ceil(ENC_EXTRACT_WG) as u32,
                ctx.s_pad as u32,
                1,
            );
        }
        let (wpad, hd_pad) = (align(wlen, GEMM_BM), align(hd, GEMM_BN));
        let n_blocks = nh * geom.n_win;
        {
            let bg = mkbg(
                gpu,
                wgpu::BindGroupDescriptor {
                    label: Some("enc.win_pack"),
                    layout: &self.p.win_pack.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.q.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ctx.k.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ctx.v.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ctx.qp.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: ctx.kt.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ctx.vp.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.u_wp.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: ctx.win_valid.as_entire_binding(),
                        },
                    ],
                },
            );
            let _pg = PassGuard::new();
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p.win_pack);
            cp.set_bind_group(0, &bg, &[]);
            dup_dispatch(
                &mut cp,
                "winpack",
                (wpad / 32) as u32,
                (hd_pad / 2 / 16) as u32,
                n_blocks as u32,
            );
        }
        {
            let bsa = wpad * hd / 2;
            let bsb = hd * wpad / 2;
            let bsc = wpad * wpad;
            self.gemm_batched(
                gpu,
                enc,
                &self.p.gemm_t,
                ctx.qp,
                ctx.kt,
                ctx.scores,
                wpad,
                wpad,
                hd,
                wpad,
                bsa,
                bsb,
                bsc,
                n_blocks,
                1,
                1,
                0,
                "scores",
            );
        }
        {
            let bg = mkbg(
                gpu,
                wgpu::BindGroupDescriptor {
                    label: Some("enc.sm"),
                    layout: &self.p.softmax.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.scores.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ctx.attn.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.u_sm.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ctx.win_valid.as_entire_binding(),
                        },
                    ],
                },
            );
            let _pg = PassGuard::new();
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p.softmax);
            cp.set_bind_group(0, &bg, &[]);
            dup_dispatch(&mut cp, "softmax", (wpad / 128) as u32, n_blocks as u32, 1);
        }
        {
            let bsa = wpad * wpad / 2;
            let bsb = wpad * hd_pad / 2;
            let bsc = wpad * hd_pad;
            self.gemm_batched(
                gpu,
                enc,
                &self.p.gemm_t,
                ctx.attn,
                ctx.vp,
                ctx.attn_out,
                wpad,
                hd_pad,
                wpad,
                hd_pad,
                bsa,
                bsb,
                bsc,
                n_blocks,
                1,
                1,
                0,
                "attnout",
            );
        }
        {
            let bg = mkbg(
                gpu,
                wgpu::BindGroupDescriptor {
                    label: Some("enc.attn_flat"),
                    layout: &self.p.attn_flat.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.attn_out.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ctx.attn_flat.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.u_cp.as_entire_binding(),
                        },
                    ],
                },
            );
            let _pg = PassGuard::new();
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p.attn_flat);
            cp.set_bind_group(0, &bg, &[]);
            dup_dispatch(
                &mut cp,
                "attnflat",
                (ctx.s_pad * ctx.acols / 2).div_ceil(256) as u32,
                1,
                1,
            );
        }
        if !enc_skip("o") {
            self.gemm_beta(
                gpu,
                enc,
                ctx.attn_flat,
                &l.o.w,
                ctx.h,
                s,
                l.o.n_pad,
                l.o.k,
                dm,
                Some(&l.o.bias),
                "o",
            );
        }
        if self.mid_capture.get() && li == 0 {
            let cb = std::mem::replace(enc, gpu.device.create_command_encoder(&Default::default()));
            gpu.queue.submit([cb.finish()]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow::anyhow!("audio encoder: device lost at mid capture: {e:?}"))?;
            *self.mid_h.borrow_mut() = Some(read_f16_buf(gpu, ctx.h, ctx.s_pad * dm)?);
        }
        self.layernorm(gpu, enc, ctx.h, &l.fln, ctx.norm2, s, "ln");
        if !enc_skip("fc1") {
            self.gemm(
                gpu,
                enc,
                ctx.norm2,
                &l.fc1.w,
                ctx.gu,
                s,
                l.fc1.n_pad,
                l.fc1.k,
                l.fc1.n_pad,
                None,
                "fc1",
            );
        }
        self.bias_gelu_tensor(
            gpu,
            enc,
            ctx.gu,
            &l.fc1.bias,
            ctx.act,
            &self.u_sc[3],
            ctx.s_pad * l.fc1.n_pad,
            l.fc1.n_pad / 2,
            false,
            "gelu",
        );
        if !enc_skip("fc2") {
            self.gemm_beta(
                gpu,
                enc,
                ctx.act,
                &l.fc2.w,
                ctx.h,
                s,
                l.fc2.n_pad,
                l.fc2.k,
                dm,
                Some(&l.fc2.bias),
                "fc2",
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_beta(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
        m: usize,
        n: usize,
        k: usize,
        ldc: usize,
        bias: Option<&wgpu::Buffer>,
        name: &str,
    ) {
        let tile64 = gpu.use_tile64(m);
        let pipe = match (tile64, bias.is_some()) {
            (true, true) => &self.p.gemm_beta_bias_64,
            (true, false) => &self.p.gemm_beta_64,
            (false, true) => &self.p.gemm_beta_bias,
            (false, false) => &self.p.gemm_beta,
        };
        let bm = if tile64 { 64 } else { GEMM_BM };
        let bn = if tile64 { 64 } else { GEMM_BN };
        self.dispatch_gemm(
            gpu,
            enc,
            pipe,
            a,
            w,
            c,
            m,
            n,
            k,
            ldc,
            0,
            0,
            0,
            1,
            (n / bn) as u32,
            (align(m, bm) / bm) as u32,
            bm,
            bias,
            name,
        );
    }

    fn gemm_bind_bias(
        &self,
        gpu: &Gpu,
        pipe: &wgpu::ComputePipeline,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
        bias: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.gemm_bias"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: w.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.u_gd,
                            offset: 0,
                            size: std::num::NonZeroU64::new(64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bias.as_entire_binding(),
                    },
                ],
            },
        )
    }

    fn gemm_bind(
        &self,
        gpu: &Gpu,
        pipe: &wgpu::ComputePipeline,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.gemm"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: w.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.u_gd,
                            offset: 0,
                            size: std::num::NonZeroU64::new(64),
                        }),
                    },
                ],
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
        m: usize,
        n: usize,
        k: usize,
        ldc: usize,
        bias: Option<&wgpu::Buffer>,
        name: &str,
    ) {
        let tile64 = gpu.use_tile64(m);
        let pipe = match (tile64, bias.is_some()) {
            (true, true) => &self.p.gemm_bias_64,
            (true, false) => &self.p.gemm_64,
            (false, true) => &self.p.gemm_bias,
            (false, false) => &self.p.gemm,
        };
        let bm = if tile64 { 64 } else { GEMM_BM };
        let bn = if tile64 { 64 } else { GEMM_BN };
        self.dispatch_gemm(
            gpu,
            enc,
            pipe,
            a,
            w,
            c,
            m,
            n,
            k,
            ldc,
            0,
            0,
            0,
            1,
            (n / bn) as u32,
            (align(m, bm) / bm) as u32,
            bm,
            bias,
            name,
        );
    }

    fn gemm_conv(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, level: usize) {
        let l = &self.conv[level];
        self.dispatch_gemm(
            gpu,
            enc,
            &self.p.gemm_t,
            &l.w.w,
            &self.col[level],
            &self.raw[level],
            l.m_pad,
            l.n_all,
            l.k_pad,
            l.n_all,
            0,
            0,
            0,
            1,
            (l.n_all / GEMM_BN) as u32,
            (l.m_pad / GEMM_BM) as u32,
            GEMM_BM,
            None,
            "cgemm",
        );
    }

    fn im2col(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        level: usize,
        input: &wgpu::Buffer,
        cin0: usize,
        n_chunks_round: usize,
    ) {
        let l = &self.conv[level];
        gpu.queue.write_buffer(
            &self.u_im[level],
            0,
            bytemuck::bytes_of(&Im2Cfg {
                taps: TAPS as u32,
                k: l.k as u32,
                k_pad: l.k_pad as u32,
                plane: l.plane as u32,
                plane_pad: l.plane_pad as u32,
                n_chunks: n_chunks_round as u32,
                n_all: l.n_all as u32,
                in_chunk: l.in_chunk as u32,
                in_ic: l.in_ic as u32,
                chunk0: cin0 as u32,
                bpc: (l.plane_pad / 32) as u32,
                _a: 0,
            }),
        );
        let bg = mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.im2col"),
                layout: &self.p.im2col.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: l.taps.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.col[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.u_im[level].as_entire_binding(),
                    },
                ],
            },
        );
        let _pg = PassGuard::new();
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&self.p.im2col);
        cp.set_bind_group(0, &bg, &[]);
        dup_dispatch(
            &mut cp,
            "im2col",
            (l.n_all / 32) as u32,
            (l.k_pad / 16) as u32,
            1,
        );
    }

    fn bias_gelu(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, level: usize) {
        let l = &self.conv[level];
        self.bias_gelu_tensor(
            gpu,
            enc,
            &self.raw[level],
            &l.w.bias,
            &self.act[level],
            &self.u_sc[level],
            l.m_pad * l.n_all,
            l.n_all / 2,
            true,
            "cgelu",
        );
    }

    fn permute(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        packed: &wgpu::Buffer,
        ch0: usize,
        n_total: usize,
        tpc: usize,
        cf: usize,
    ) {
        let l = &self.conv[2];
        gpu.queue.write_buffer(
            &self.u_pm,
            0,
            bytemuck::bytes_of(&PmCfg {
                c: l.c_out as u32,
                f: (l.plane / tpc) as u32,
                t3: tpc as u32,
                s_pad: cf as u32,
                n_all: l.n_all as u32,
                plane_pad: l.plane_pad as u32,
                tok0: (ch0 * tpc) as u32,
                n_tokens: n_total as u32,
            }),
        );
        let bg = mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.permute"),
                layout: &self.p.permute.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.act[2].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: packed.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.u_pm.as_entire_binding(),
                    },
                ],
            },
        );
        let _pg = PassGuard::new();
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&self.p.permute);
        cp.set_bind_group(0, &bg, &[]);
        dup_dispatch(
            &mut cp,
            "permute",
            align(n_total, GEMM_BM) as u32,
            (cf / 2 / 256) as u32,
            1,
        );
    }

    /// `dst` row `dst_row` onward receives `src` + positional encoding, up to
    /// `write_rows` rows: a batched pass' block can be shorter than the padded
    /// `rows` the dispatch covers, and those tail rows belong to the next
    /// utterance.
    #[allow(clippy::too_many_arguments)]
    fn add_pe(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        dst_row: usize,
        rows: usize,
        write_rows: usize,
    ) {
        let dm = self.d_model;
        gpu.queue.write_buffer(
            &self.u_pe,
            0,
            bytemuck::bytes_of(&PeCfg {
                d: dm as u32,
                tpc: self.tpc as u32,
                s_pad: dm as u32,
                rows: write_rows as u32,
                dst_row: dst_row as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            }),
        );
        let bg = mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.add_pe"),
                layout: &self.p.add_pe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.pe.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        // Bound from offset 0 so `dst_row` never depends on
                        // `min_storage_buffer_offset_alignment`.
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.u_pe.as_entire_binding(),
                    },
                ],
            },
        );
        let _pg = PassGuard::new();
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&self.p.add_pe);
        cp.set_bind_group(0, &bg, &[]);
        dup_dispatch(
            &mut cp,
            "addpe",
            align(rows, GEMM_BM) as u32,
            (dm / 2).div_ceil(256) as u32,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_batched(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        pipe: &wgpu::ComputePipeline,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
        m: usize,
        n: usize,
        k: usize,
        ldc: usize,
        bsa: usize,
        bsb: usize,
        bsc: usize,
        batch: usize,
        gx: u32,
        gy: u32,
        _reserved: usize,
        name: &str,
    ) {
        self.dispatch_gemm(
            gpu, enc, pipe, a, w, c, m, n, k, ldc, bsa, bsb, bsc, batch, gx, gy, GEMM_BM, None,
            name,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        pipe: &wgpu::ComputePipeline,
        a: &wgpu::Buffer,
        w: &wgpu::Buffer,
        c: &wgpu::Buffer,
        m: usize,
        n: usize,
        k: usize,
        ldc: usize,
        bsa: usize,
        bsb: usize,
        bsc: usize,
        batch: usize,
        gx: u32,
        gy: u32,
        bm: usize,
        bias: Option<&wgpu::Buffer>,
        name: &str,
    ) {
        let slot = self.gd_slot.get();
        self.gd_slot.set(slot + 1);
        gpu.queue.write_buffer(
            &self.u_gd,
            (slot * 256) as u64,
            bytemuck::bytes_of(&GDims {
                m: align(m, bm) as u32,
                n: n as u32,
                k: k as u32,
                ldc: ldc as u32,
                bsa: bsa as u32,
                bsb: bsb as u32,
                bsc: bsc as u32,
                beta: 0,
                row0: 0,
                lda: k as u32,
                q_off: 0,
                gqa_group: 1,
            }),
        );
        let bg = match bias {
            Some(b) => self.gemm_bind_bias(gpu, pipe, a, w, c, b),
            None => self.gemm_bind(gpu, pipe, a, w, c),
        };
        let _pg = PassGuard::new();
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(pipe);
        cp.set_bind_group(0, &bg, &[(slot * 256) as u32]);
        dup_dispatch(&mut cp, name, gx, gy, batch.max(1) as u32);
    }

    fn bias_gelu_tensor(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        bias: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        sc: &wgpu::Buffer,
        n: usize,
        words: usize,
        by_channel: bool,
        name: &str,
    ) {
        assert!(n % 2 == 0, "bias_gelu needs an even element count");
        let (gx, gy) = crate::decoder::grid_xy(n.div_ceil(512));
        gpu.queue.write_buffer(
            sc,
            0,
            bytemuck::bytes_of(&ScaleCfg {
                n: n as u32,
                words: words as u32,
                mode: u32::from(by_channel),
                gx,
            }),
        );
        let bg = mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.gelu"),
                layout: &self.p.gelu.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: bias.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sc.as_entire_binding(),
                    },
                ],
            },
        );
        let _pg = PassGuard::new();
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&self.p.gelu);
        cp.set_bind_group(0, &bg, &[]);
        dup_dispatch(&mut cp, name, gx, gy, 1);
    }

    fn layernorm(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        ln: &GpuLayerNorm,
        dst: &wgpu::Buffer,
        rows: usize,
        name: &str,
    ) {
        // `QASR_ENC_SKIP=ln` had no effect until this guard existed: the skip
        // instrument returned "0.0%, MATCH" for a dispatch it never dropped,
        // which reads exactly like a free op.  Every `dup_dispatch` name that is
        // supposed to be priceable needs one of these beside it.
        if enc_skip(name) {
            return;
        }
        let mut u: [u8; 32] = [0; 32];
        u[0..4].copy_from_slice(&(self.d_model as u32).to_le_bytes());
        u[4..8].copy_from_slice(&ln.eps.to_le_bytes());
        gpu.upload(&self.u_ln, &u);
        let bg = mkbg(
            gpu,
            wgpu::BindGroupDescriptor {
                label: Some("enc.ln"),
                layout: &self.p.layernorm.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: ln.w.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ln.b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.u_ln.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dst.as_entire_binding(),
                    },
                ],
            },
        );
        let _pg = PassGuard::new();
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&self.p.layernorm);
        cp.set_bind_group(0, &bg, &[]);
        // `layernorm` is now `@workgroup_size(32)` with one row per lane, so the
        // grid is in groups of 32 rows and still covers the padded `rows`.
        dup_dispatch(&mut cp, name, (align(rows, GEMM_BM) / 32) as u32, 1, 1);
    }
}

/// Times `gpu.device.create_bind_group` into [`HOST_BUILD_US`], unless tracing
/// is off.
fn mkbg(gpu: &Gpu, d: wgpu::BindGroupDescriptor<'_>) -> wgpu::BindGroup {
    if !enc_trace() {
        return gpu.device.create_bind_group(&d);
    }
    let t = std::time::Instant::now();
    let v = gpu.device.create_bind_group(&d);
    HOST_BUILD_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    v
}

/// RAII: accumulates the enclosing compute pass (begin, record, end) into
/// [`HOST_REC_US`].  Declared *before* the pass handle so it drops *after* it,
/// which is what makes the span include the pass end.  Inert without
/// `QASR_ENC_TRACE`.
struct PassGuard(Option<std::time::Instant>);

impl PassGuard {
    fn new() -> Self {
        Self(enc_trace().then(std::time::Instant::now))
    }
}

impl Drop for PassGuard {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            HOST_REC_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}
/// `QASR_ENC_DUP=<op>`: issue the named op's dispatch one extra time per layer.
///
/// The same instrument as the decoder's `QASR_DUP`: the extra dispatch goes
/// into the *same* command buffer with the same bind group, so what the phase
/// line's delta prices is that op's work and nothing else.  Values can change
/// (the `gemm_beta` sites accumulate into `C`, and duplicating upstream of a
/// softmax can drive it to NaN), so read only the timing, never the transcript.
/// This is what turns "the transformer is 1.04 TFLOP/s where the conv is 1.80"
/// into a list of which dispatches are actually spending the difference.
///
/// Names in use: `im2col`, `cgemm`, `cgelu`, `permute`, `convout`, `addpe`,
/// `ln`, `qkv`, `extract`, `winpack`, `scores`, `softmax`, `attnout`,
/// `attnflat`, `o`, `fc1`, `gelu`, `fc2`, `proj1`, `proj2`.
fn enc_dup(name: &str) -> bool {
    static WANT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let want = WANT.get_or_init(|| std::env::var("QASR_ENC_DUP").unwrap_or_default());
    !want.is_empty() && want == name
}

/// `QASR_ENC_SKIP=<op>`: drop the named op's dispatch entirely.
///
/// Where `QASR_ENC_DUP` gives a *marginal* price, this gives an exact one, and
/// for the encoder it is safe to read: the token count comes from the audio, not
/// from the values, so `xf` stays comparable even with garbage activations.
/// That is what makes it possible to check the engine's GEMM rate against
/// `gemm_bench` at the same shapes instead of against its own marginal.
fn enc_skip(name: &str) -> bool {
    static WANT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let want = WANT.get_or_init(|| std::env::var("QASR_ENC_SKIP").unwrap_or_default());
    !want.is_empty() && want == name
}

/// `cp.dispatch_workgroups`, plus the `QASR_ENC_DUP` repeat.
///
/// **Every named dispatch is also a `QASR_ENC_SKIP` site**, because the guard is
/// here rather than at each call: without that, a name only reachable through
/// `dup_dispatch` answered "+0.0%, MATCH" to a skip -- a silent no-op that reads
/// exactly like a free op, which is how the conv stem's four ops went a round
/// without an exact price.  The explicit `enc_skip` calls in the callers stay:
/// they skip the uniform writes too.
fn dup_dispatch(cp: &mut wgpu::ComputePass<'_>, name: &str, gx: u32, gy: u32, gz: u32) {
    if enc_skip(name) {
        return;
    }
    cp.dispatch_workgroups(gx, gy, gz);
    if enc_dup(name) {
        cp.dispatch_workgroups(gx, gy, gz);
    }
}

static ENC_MS: AtomicU64 = AtomicU64::new(0);
static PACK_MS: AtomicU64 = AtomicU64::new(0);
/// Host-side microseconds spent *recording* compute passes (begin, record, end),
/// accumulated under `QASR_ENC_TRACE` by [`PassGuard`].
static HOST_REC_US: AtomicU64 = AtomicU64::new(0);
/// Host-side microseconds spent in `create_bind_group`.
static HOST_BUILD_US: AtomicU64 = AtomicU64::new(0);
/// Host-side microseconds blocked in the encoder mid-loop submit+poll.
static HOST_WAIT_US: AtomicU64 = AtomicU64::new(0);

pub fn last_encode_ms() -> f64 {
    ENC_MS.load(Ordering::Relaxed) as f64
}
pub fn last_pack_ms() -> f64 {
    PACK_MS.load(Ordering::Relaxed) as f64
}

fn gemm_layout(gpu: &Gpu, label: &str, n_storage: u32, read_write: &[u32]) -> wgpu::PipelineLayout {
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..n_storage)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: !read_write.contains(&binding),
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: n_storage,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    });
    let bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}_bgl")),
            entries: &entries,
        });
    gpu.device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}_pl")),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        })
}

fn gemm_bias_layout(gpu: &Gpu, label: &str, read_write: &[u32]) -> wgpu::PipelineLayout {
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..5u32)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: !read_write.contains(&binding),
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    entries[3] = wgpu::BindGroupLayoutEntry {
        binding: 3,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}_bgl")),
            entries: &entries,
        });
    gpu.device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}_pl")),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        })
}

fn read_f16_buf(gpu: &Gpu, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f16>> {
    let bytes = gpu.readback(buf, (n * 2) as u64)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]))
        .collect())
}

#[inline]
pub(crate) fn feo_positions(n_mels: usize) -> usize {
    let f = |l: usize| (l + 2 - 3) / 2 + 1;
    f(f(f(n_mels)))
}

pub(crate) fn conv_out_len(l: usize) -> usize {
    (l + 2 - 3) / 2 + 1
}

#[inline]
fn mel_elems(n_mels: usize, w0: usize) -> usize {
    n_mels * w0
}

fn pad_k(w: &PackedWeight) -> Result<PackedWeight> {
    let kw = pad_k_tile(w.cols);
    if kw == w.cols {
        return Ok(PackedWeight {
            data: w.data.clone(),
            rows: w.rows,
            cols: w.cols,
        });
    }
    let mut data = Vec::with_capacity(w.rows * kw * 2);
    for r in 0..w.rows {
        data.extend_from_slice(&w.data[r * w.cols * 2..(r + 1) * w.cols * 2]);
        data.resize(data.len() + (kw - w.cols) * 2, 0);
    }
    Ok(PackedWeight {
        data: data.into(),
        rows: w.rows,
        cols: kw,
    })
}

fn pad_rows(w: &PackedWeight, new_rows: usize) -> Result<PackedWeight> {
    anyhow::ensure!(new_rows >= w.rows, "pad_rows: shrink not supported");
    if new_rows == w.rows {
        return Ok(PackedWeight {
            data: w.data.clone(),
            rows: w.rows,
            cols: w.cols,
        });
    }
    let mut data = w.data.to_vec();
    data.resize(new_rows * w.cols * 2, 0);
    Ok(PackedWeight {
        data: data.into(),
        rows: new_rows,
        cols: w.cols,
    })
}

fn conv_taps(h: usize, w_in: usize, w_stride: usize) -> (Vec<u32>, usize, usize, usize) {
    let h_out = (h + 2 - 3) / 2 + 1;
    let w_out = (w_in + 2 - 3) / 2 + 1;
    let mut off = vec![TAP_OOB; h_out * w_out * TAPS];
    for ho in 0..h_out {
        for wo in 0..w_out {
            for kh in 0..3 {
                for kw in 0..3 {
                    let ih = (ho * 2 + kh) as isize - 1;
                    let iw = (wo * 2 + kw) as isize - 1;
                    let v = if ih < 0 || ih >= h as isize || iw < 0 || iw >= w_in as isize {
                        TAP_OOB
                    } else {
                        (ih as usize * w_stride + iw as usize) as u32
                    };
                    off[(ho * w_out + wo) * TAPS + kh * 3 + kw] = v;
                }
            }
        }
    }
    (off, h_out * w_out, h_out, w_out)
}

fn upload_bias(
    up: &mut BulkUpload,
    label: &str,
    n: usize,
    n_pad: usize,
    host: &[f16],
) -> Result<wgpu::Buffer> {
    let mut v = vec![f16::ZERO; n_pad.max(n)];
    v[..n].copy_from_slice(host);
    upload_f16(up, label, &v)
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn align(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

/// Valid token count for every attention window of one or more utterances.
///
/// Each utterance occupies `ceil(n / wlen)` whole windows; every window is full
/// except that utterance's last one.  A packed transformer pass lays utterance
/// blocks back-to-back, so the global token count cannot tell an interior
/// block's tail from a real token — the per-window bound can, and the shaders
/// mask both rows and keys by it.
fn window_valids(lens: &[usize], wlen: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for &n in lens {
        let mut left = n;
        while left > 0 {
            let v = left.min(wlen);
            out.push(v as u32);
            left -= v;
        }
    }
    out
}

fn pad_even(v: usize) -> usize {
    if v % 2 == 1 {
        v + 1
    } else {
        v
    }
}

#[inline]
fn pad_k_tile(k: usize) -> usize {
    align(k, GEMM_BK)
}

fn upload_words(up: &mut BulkUpload, label: &str, w: &PackedWeight) -> Result<wgpu::Buffer> {
    let b = up.storage(label, w.data.len() as u64);
    up.upload(&b, &w.data)?;
    Ok(b)
}

fn upload_f16(up: &mut BulkUpload, label: &str, v: &[f16]) -> Result<wgpu::Buffer> {
    let b = up.storage(label, (v.len() * 2) as u64);
    up.upload(&b, &weights::words_bytes(v))?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::window_valids;

    #[test]
    fn window_valids_marks_each_utterances_tail_window() {
        // A single utterance keeps the old global rule: full windows, then the
        // remainder (and no extra window for an exact multiple).
        assert_eq!(window_valids(&[195], 104), vec![104, 91]);
        assert_eq!(window_valids(&[208], 104), vec![104, 104]);
        // Packed blocks: the first block's tail is 26 even though more tokens
        // follow it in the global pass; the second block has its own tail 52.
        assert_eq!(
            window_valids(&[130, 260], 104),
            vec![104, 26, 104, 104, 52]
        );
    }
}
