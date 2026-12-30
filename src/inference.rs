use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use half::f16;
use tokenizers::Tokenizer;

use crate::audio_encoder::CpuAudioEncoder;
use crate::audio_encoder_gpu::GpuAudioEncoder;
use crate::backend::Backend;
use crate::config::AsrConfig;
use crate::decode_profile::{self, DecodeProfile};
use crate::decoder::{TextConfig, WgpuTextDecoder};
use crate::gpu::{DeviceSelector, Gpu};
use crate::mel::{load_audio_wav, MelExtractor, HOP_LENGTH, MEL_SAMPLE_RATE, N_FFT};
use crate::mrope::{compute_mrope_cos_sin, text_positions};
use crate::prompt::{self, StopReason, TranscribeResult, ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID};
use crate::weights;

const DECODER_MAX_SEQ: usize = 16384;

/// Which audio-tower implementation a [`WgpuAsr`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderBackend {
    Cpu,
    Gpu,
}

/// One incremental decode event: the token id the decoder just produced and the
/// raw text so far.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct StreamToken {
    /// The token id the decoder just produced.
    pub token_id: u32,
    /// Raw decoding of every token generated so far — not parsed (no
    /// `language X<asr_text>` split, no repetition fix), so a caller sees the
    /// text grow exactly as the reference's callback does.
    pub text_so_far: String,
}

/// The languages the forced-language suffix accepts, in the reference's order
/// (`qwen_asr.inference.utils.SUPPORTED_LANGUAGES` / the processor's
/// `LANGUAGE_CODE_TO_NAME` values — the two lists are the same 30 names).
pub fn supported_languages() -> &'static [&'static str] {
    &prompt::SUPPORTED_LANGUAGES
}

/// Pick a local checkpoint directory for `"0.6B"` / `"1.7B"`.
///
/// Order: the `QWEN3_ASR_MODEL_06_DIR` / `QWEN3_ASR_MODEL_17_DIR` environment
/// override, then `root/models/Qwen3-ASR-{size}-hf`, then
/// `root/models/Qwen3-ASR-{size}`.  The `-hf` suffix marks the
/// transformers-native checkpoint the frozen baselines were made with.
#[must_use]
pub fn resolve_model_dir(root: &Path, size: &str) -> std::path::PathBuf {
    let env_key = match size {
        "0.6B" => "QWEN3_ASR_MODEL_06_DIR",
        "1.7B" => "QWEN3_ASR_MODEL_17_DIR",
        _ => "",
    };
    if !env_key.is_empty() {
        if let Ok(p) = std::env::var(env_key) {
            return std::path::PathBuf::from(p);
        }
    }
    let hf = root.join(format!("models/Qwen3-ASR-{size}-hf"));
    if hf.join("config.json").is_file() {
        return hf;
    }
    root.join(format!("models/Qwen3-ASR-{size}"))
}

fn emit_token(
    cb: &mut dyn FnMut(StreamToken),
    tokenizer: &tokenizers::Tokenizer,
    generated: &[u32],
) -> Result<()> {
    let text_so_far = tokenizer
        .decode(generated, true)
        .map_err(|e| anyhow::anyhow!("decode: {}", e))?;
    cb(StreamToken { token_id: *generated.last().unwrap_or(&0), text_so_far });
    Ok(())
}

fn mel_pad_even(v: usize) -> usize {
    if v % 2 == 1 { v + 1 } else { v }
}

/// Per-request knobs, mirroring `Qwen3ASRModel.transcribe(audio,
/// context=…, language=…)` (= transformers
/// `apply_transcription_request(audio=…, prompt=…, language=…)`).
/// `context` is the free-form context / hotwords text and goes into
/// the chat template's **system** message; `language` forces text-only output by
/// prefilling `language {Language}<asr_text>` after the assistant header.
///
/// Every entry point that takes these reads `max_new_tokens` from here — there
/// is no second, positional copy of it to fall out of sync with.
///
/// `#[non_exhaustive]` on purpose: fields get added (this one did), and a
/// harmless struct-literal at a call site would then be a breaking change.
/// Build one with [`TranscribeOptions::default`] plus the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// Hotword / bias text — the content of the chat template's `system` turn.
    /// This is the official `prompt=` (transformers `apply_transcription_request`)
    /// / `context=` (`qwen-asr` `transcribe`) slot, e.g. the official
    /// `"Vocabulary: Quilter, apostle, gospel."` / `"交易 停滞"`.
    /// Empty means "no context", which is what the frozen baselines were made
    /// with.
    pub context: String,
    /// `None` = let the model detect it.  Normalised and validated against
    /// [`prompt::SUPPORTED_LANGUAGES`] on use: a code (`"en"`) or
    /// a full name (`"English"`), either case.
    pub language: Option<String>,
    /// Upper bound on generated tokens (the stop is EOS, as in HF `generate`).
    /// The default matches common product / transformers use (2048).
    pub max_new_tokens: usize,
    /// `Some(dir)` also dumps every decode step's last-layer hidden state into
    /// `dir`, together with a host-side `lm_head` check of the mapping from a
    /// step's state to the token it predicted.  It reads `scratch.h` with one
    /// extra buffer copy per step and changes no dispatch -- the tokens are the
    /// ones the run would produce anyway.  Needs the GPU text decoder and the
    /// single-sequence (b=1) path.
    pub dump_states: Option<std::path::PathBuf>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            context: String::new(),
            language: None,
            max_new_tokens: 2048,
            dump_states: None,
        }
    }
}

impl TranscribeOptions {
    /// Free-form context (e.g. domain-specific vocabulary, names, or background
    /// information) to bias the transcription — the chat template's `system`
    /// message.  This is the official `prompt=` (`apply_transcription_request`)
    /// / `context=` (`transcribe`) slot; pass the official strings verbatim,
    /// e.g. `"Vocabulary: Quilter, apostle, gospel."`.
    #[must_use]
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = context.into();
        self
    }

    /// Force the output language, text-only (no language metadata turn).
    /// Accepts a code or a full name; an unsupported one fails at the call, not
    /// here, so the setter stays infallible like the other two.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Replace the generated-token ceiling.
    #[must_use]
    pub fn with_max_new_tokens(mut self, n: usize) -> Self {
        self.max_new_tokens = n;
        self
    }

    /// Also write the per-step hidden states (and their `lm_head` self-check)
    /// into `dir` — see [`TranscribeOptions::dump_states`].
    #[must_use]
    pub fn with_dump_states(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.dump_states = Some(dir.into());
        self
    }

    pub(crate) fn forced_language(&self) -> anyhow::Result<Option<String>> {
        let Some(raw) = self.language.as_deref() else {
            return Ok(None);
        };
        if raw.trim().is_empty() {
            return Ok(None);
        }
        Ok(Some(prompt::resolve_language(raw.trim())?))
    }
}

fn ch0_of(cap: &crate::audio_encoder_gpu::Capture, r: &crate::audio_encoder_gpu::ConvRound) -> usize {
    let _ = cap;
    r.chunk0
}

#[derive(Default)]
struct Diff {
    max: f32,
    sum2: f64,
    n: usize,
    bad: usize,
    first: Option<(usize, usize, f32, f32)>,
}

impl Diff {
    fn add(&mut self, i: usize, j: usize, got: f32, want: f32, tol: f32) {
        let d = (got - want).abs();
        if d > self.max {
            self.max = d;
        }
        self.sum2 += (d as f64) * (d as f64);
        self.n += 1;
        if d > tol {
            self.bad += 1;
            if self.first.is_none() {
                self.first = Some((i, j, want, got));
            }
        }
    }

    fn report(&self, what: &str, tag: &str) {
        let rms = if self.n > 0 { (self.sum2 / self.n as f64).sqrt() as f32 } else { 0.0 };
        let mut line = format!(
            "    {what:<20} max|d| {:.6}  rms {:.6}  bad {}/{}",
            self.max, rms, self.bad, self.n
        );
        if let Some((i, j, want, got)) = self.first {
            line += &format!("  first [{i},{j}] want {want:+.6} got {got:+.6}");
        }
        eprintln!("{line} ({tag})");
    }
}

pub(crate) enum TextBackend {
    Gpu(WgpuTextDecoder),
    Cpu(crate::cpu_decoder::CpuTextDecoder),
}

impl TextBackend {
    pub(crate) fn prefill(&mut self, hidden_words: &[u8], s: usize, kv_start: usize) -> Result<i32> {
        match self {
            Self::Gpu(d) => d.prefill(hidden_words, s, kv_start),
            Self::Cpu(d) => d.prefill(hidden_words, s, kv_start),
        }
    }

    pub(crate) fn step(&mut self) -> Result<i32> {
        match self {
            Self::Gpu(d) => d.step(),
            Self::Cpu(d) => d.step(),
        }
    }

    pub(crate) fn max_seq(&self) -> usize {
        match self {
            Self::Gpu(d) => d.max_seq,
            Self::Cpu(d) => d.max_seq,
        }
    }

    /// Make sure the KV cache holds `need` positions — a no-op when it already
    /// does, which is the common case (the capacity is grow-only).
    pub(crate) fn ensure_capacity(&mut self, need: usize) -> usize {
        match self {
            Self::Gpu(d) => d.ensure_capacity(need),
            Self::Cpu(d) => d.ensure_capacity(need),
        }
    }

    fn gpu(&self) -> Option<&Gpu> {
        match self {
            Self::Gpu(d) => Some(&d.gpu),
            Self::Cpu(_) => None,
        }
    }

    fn host_ms(&self) -> (f64, f64) {
        match self {
            Self::Gpu(d) => (d.host_submit_ms, d.host_read_ms),
            Self::Cpu(_) => (0.0, 0.0),
        }
    }

    fn set_rope_tables(&mut self, cos: &[f16], sin: &[f16]) {
        match self {
            Self::Gpu(d) => d.set_rope_tables(cos, sin),
            Self::Cpu(d) => d.set_rope_tables(cos, sin),
        }
    }
}

pub(crate) struct Inner {
    pub(crate) config: AsrConfig,
    pub(crate) tokenizer: Tokenizer,
    /// The host audio tower, loaded on demand — see [`Inner::cpu_tower`].
    pub(crate) encoder: Option<CpuAudioEncoder>,
    pub(crate) gpu_encoder: Option<GpuAudioEncoder>,
    pub(crate) mel: MelExtractor,
    pub(crate) tensors: std::collections::HashMap<String, weights::RawTensor>,
    /// The checkpoint directory: only the state dump's provenance reads it (the
    /// shard names and mtimes that `meta.json` records), so this is the load
    /// path kept rather than a second scan of the disk.
    pub(crate) model_dir: std::path::PathBuf,
    pub(crate) decoder: TextBackend,
}

/// A loaded Qwen3-ASR model — the crate's entry point.
///
/// One `AsrInference` owns every device object, weight mapping and scratch
/// buffer the model needs, and serializes access behind a mutex.  That is what
/// lets one instance be shared rather than duplicated (the weights are ~1.2 GiB
/// at 0.6B, and the KV cache scales with the sequence cap):
///
/// ```no_run
/// use qwen3_asr_wgpu::{AsrInference, Backend, TranscribeOptions};
/// # fn main() -> qwen3_asr_wgpu::Result<()> {
/// let asr = std::sync::Arc::new(AsrInference::load(
///     std::path::Path::new("model-dir"),
///     Backend::best(),
/// )?);
///
/// let worker = std::sync::Arc::clone(&asr);
/// std::thread::spawn(move || worker.transcribe("clip.wav", TranscribeOptions::default()));
/// # Ok(())
/// # }
/// ```
///
/// Every method takes `&self`, so `AsrInference` is `Send + Sync`.  Concurrent
/// calls queue on the mutex — a transcription is not split across threads, it is
/// serialized.  Nothing leaks between calls: each generation prefills its own
/// prompt and resets the KV position to zero.
pub struct AsrInference {
    pub(crate) inner: std::sync::Mutex<Inner>,
}

impl AsrInference {
    pub(crate) fn lock(&self) -> crate::Result<std::sync::MutexGuard<'_, Inner>> {
        self.inner
            .lock()
            .map_err(|_| crate::AsrError::Inference(anyhow::anyhow!("mutex poisoned")))
    }

    /// Load a checkpoint directory with a one-word backend choice — the common
    /// path.  See [`Backend`] for what each variant does and
    /// [`Self::load_on`] / [`Self::load_with`] for the finer knobs.
    ///
    /// `model_dir` must hold `config.json`, `tokenizer.json` and the
    /// safetensors weights — i.e. one of the HuggingFace `Qwen/Qwen3-ASR-*`
    /// repositories, as downloaded or via [`Self::from_pretrained`].
    pub fn load(model_dir: &Path, backend: Backend) -> crate::Result<Self> {
        let plan = backend.plan();
        Self::load_with_fallback(model_dir, plan.selector, plan.encoder, plan.allow_fallback)
    }

    /// [`Self::load`] with [`Backend::Auto`].
    pub fn new(model_dir: &Path) -> crate::Result<Self> {
        Self::load(model_dir, Backend::Auto)
    }

    /// Load on a specific device, named by runtime and index (`vulkan:0`,
    /// `dx12`, `metal`), by raw enumeration index, or by a substring of the
    /// adapter name.  See [`crate::AsrInference::device_targets`] —
    /// or `transcribe --list-devices` — for the names this machine accepts.
    ///
    /// The GPU audio tower is required. Opening the device or building that
    /// tower returns the error — this does not fall back to the host.
    /// [`DeviceSelector::Auto`] still picks the best card.
    pub fn load_on(model_dir: &Path, selector: DeviceSelector) -> crate::Result<Self> {
        Self::load_with_fallback(model_dir, selector, EncoderBackend::Gpu, false)
    }

    /// The full form: pick the device *and* which audio tower to build.
    ///
    /// [`EncoderBackend::Cpu`] is the host f32 reference the GPU tower is
    /// verified against — ~2.7× slower on the encoder phase, and the reason the
    /// two can be diffed at all.
    ///
    /// [`DeviceSelector::Auto`] may use the CPU towers when no real adapter
    /// opens, or when the GPU audio tower cannot be built. Any other selector
    /// returns that error. For a required GPU even on the best card, use
    /// [`Self::load`] with [`Backend::Gpu`] or [`Self::load_with_fallback`].
    pub fn load_with(
        model_dir: &Path,
        selector: DeviceSelector,
        encoder: EncoderBackend,
    ) -> crate::Result<Self> {
        let allow_fallback = selector == DeviceSelector::Auto;
        Self::load_with_fallback(model_dir, selector, encoder, allow_fallback)
    }

    /// [`Self::load_with`] with the fallback stated by the caller.
    ///
    /// Fallback is the CPU towers, and only when `allow_fallback` is set **and**
    /// `selector` is [`DeviceSelector::Auto`]. It covers a failed open and a GPU
    /// audio tower that cannot be built. A named adapter returns the error
    /// either way. [`Backend::Gpu`] is the best card with `allow_fallback` false.
    pub fn load_with_fallback(
        model_dir: &Path,
        selector: DeviceSelector,
        encoder: EncoderBackend,
        allow_fallback: bool,
    ) -> crate::Result<Self> {
        if !allow_fallback
            && matches!(selector, DeviceSelector::Auto)
            && !Self::device_targets()
                .iter()
                .any(|t| t.info.device_type != wgpu::DeviceType::Cpu)
        {
            return Err(crate::AsrError::ModelLoad(anyhow::anyhow!(
                "no GPU adapter: wgpu sees no device that is not itself a CPU \
                 implementation — use Backend::Cpu, or Backend::Auto to fall back"
            )));
        }
        let inner = Inner::load_with_selector(model_dir, selector, encoder, allow_fallback)
            .map_err(crate::AsrError::ModelLoad)?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
        })
    }

    /// Download `model_id` from HuggingFace into `cache_dir` (if it is not
    /// already there) and load it.
    ///
    /// Requires the `hub` feature.  The download is resumed by presence, not by
    /// range: an interrupted one leaves a directory without the `.complete`
    /// marker and is fetched again from scratch.
    #[cfg(feature = "hub")]
    pub fn from_pretrained(
        model_id: &str,
        cache_dir: &Path,
        backend: Backend,
    ) -> crate::Result<Self> {
        let model_dir =
            crate::hub::ensure_model_cached(model_id, cache_dir).map_err(crate::AsrError::ModelLoad)?;
        Self::load(&model_dir, backend)
    }

    /// Every adapter wgpu can see on this machine, in the order
    /// [`DeviceSelector::Index`] indexes into.  Cheap: no device is created.
    pub fn devices() -> Vec<crate::gpu::DeviceInfo> {
        Inner::devices()
    }

    /// The user-facing device list: each target named `<runtime>:<index>`, the
    /// form [`Self::load_on`] accepts, with the default marked.
    pub fn device_targets() -> Vec<crate::gpu::DeviceTarget> {
        Inner::device_targets()
    }

    /// The device this instance actually runs on, or `None` on the CPU backend.
    pub fn device(&self) -> Option<wgpu::AdapterInfo> {
        self.lock().ok().and_then(|g| g.device().cloned())
    }

    /// One-line description of the running backend (device name, runtime,
    /// driver and limits — or that this is the CPU path).
    pub fn device_description(&self) -> String {
        match self.lock() {
            Ok(g) => g.device_description(),
            Err(e) => format!("unavailable: {e}"),
        }
    }

    /// True when the GPU audio tower is loaded rather than the host one.
    pub fn gpu_encoder_active(&self) -> bool {
        self.lock().map(|g| g.gpu_encoder_active()).unwrap_or(false)
    }

    /// Transcribe a list of wavs, `batch` of them decoding at a time.
    ///
    /// One entry per input, in input order.  An item's own failure -- a file that
    /// will not decode, an unsupported `language`, a prompt that cannot be built,
    /// a decode that errors, a cancellation -- is recorded in that item's entry
    /// and the rest still run.  Only a batch-wide failure (no VRAM for the slots,
    /// a lost device) costs more: it is retried at half the width, then one
    /// segment at a time, and whatever still cannot run comes back as that item's
    /// error.
    ///
    /// `batch = 1` is the shipped single-sequence path.  `batch > 1` decodes
    /// several segments together: the projections read their weights once for the
    /// whole batch, which is where the throughput comes from.  The transcripts are
    /// identical to calling [`Self::transcribe`] on each file -- the batch only
    /// changes when a dispatch reaches the GPU, never what it computes.  So the
    /// width is a throughput/VRAM knob, not a grouping directive: pass the whole
    /// list and let a freed slot take the next pending segment.
    ///
    /// `batch > 1` needs the GPU text decoder; a CPU decoder decodes the list one
    /// segment at a time.  A segment longer than the batched path's KV ceiling
    /// (`prompt + max_new > 4096`) is decoded by the per-segment path rather than
    /// failing.
    pub fn transcribe_wavs_batch(
        &self,
        wavs: &[std::path::PathBuf],
        opts: &TranscribeOptions,
        batch: usize,
    ) -> Vec<ItemOutcome> {
        let specs: Vec<AudioSpec> = wavs
            .iter()
            .map(|w| AudioSpec::from_options(w.clone(), opts))
            .collect();
        self.transcribe_specs(&specs, opts, batch)
    }

    /// [`Self::transcribe_wavs_batch`] with per-item options: each item's
    /// `language`, `context` and `max_new_tokens` win over `opts`, which supplies
    /// everything a call shares (streaming knobs, decoder choice) and the
    /// fallback for a field an item leaves empty.
    pub fn transcribe_specs(
        &self,
        specs: &[AudioSpec],
        opts: &TranscribeOptions,
        batch: usize,
    ) -> Vec<ItemOutcome> {
        self.transcribe_specs_with(specs, opts, batch, &mut ())
    }

    /// [`Self::transcribe_specs`] with per-item progress and cancellation.
    ///
    /// [`BatchEvents::on_item`] fires exactly once per input, as each transcript
    /// becomes final (completion order, not input order); failures are reported
    /// the same way, so a caller can stream results and commit them one by one
    /// instead of waiting for the whole list.  [`BatchEvents::should_stop`] is
    /// polled between decode steps: `true` abandons what has not finished, and
    /// those items come back as [`crate::AsrError::Cancelled`].
    ///
    /// `events` runs under the instance lock, on the decode thread: push to a
    /// queue rather than blocking, and do not call back into this instance.
    pub fn transcribe_specs_with(
        &self,
        specs: &[AudioSpec],
        opts: &TranscribeOptions,
        batch: usize,
        events: &mut dyn BatchEvents,
    ) -> Vec<ItemOutcome> {
        let mut t = BatchTimings::default();
        let (items, _) = self.transcribe_specs_timed_with(specs, opts, batch, &mut t, events);
        items
    }

    /// [`Self::transcribe_wavs_batch`] with a phase breakdown.
    pub fn transcribe_wavs_batch_timed(
        &self,
        wavs: &[std::path::PathBuf],
        opts: &TranscribeOptions,
        batch: usize,
    ) -> (Vec<ItemOutcome>, BatchTimings) {
        let specs: Vec<AudioSpec> = wavs
            .iter()
            .map(|w| AudioSpec::from_options(w.clone(), opts))
            .collect();
        self.transcribe_specs_timed(&specs, opts, batch)
    }

    /// [`Self::transcribe_specs`] with a phase breakdown.
    pub fn transcribe_specs_timed(
        &self,
        specs: &[AudioSpec],
        opts: &TranscribeOptions,
        batch: usize,
    ) -> (Vec<ItemOutcome>, BatchTimings) {
        let mut t = BatchTimings::default();
        self.transcribe_specs_timed_with(specs, opts, batch, &mut t, &mut ())
    }

    /// [`Self::transcribe_specs_with`] with a phase breakdown.
    pub fn transcribe_specs_timed_with(
        &self,
        specs: &[AudioSpec],
        opts: &TranscribeOptions,
        batch: usize,
        t: &mut BatchTimings,
        events: &mut dyn BatchEvents,
    ) -> (Vec<ItemOutcome>, BatchTimings) {
        let items = match self.lock() {
            Ok(mut g) => g.transcribe_specs_inner(specs, opts, batch, t, events),
            Err(e) => all_failed(specs, format!("{e:#}")),
        };
        (items, *t)
    }

    /// Transcribe a wav file (any sample rate; it is resampled to 16 kHz).
    ///
    /// Returns the parsed transcript plus the language — either the one the
    /// model named in its output, or, when the caller forced one, the caller's
    /// (see [`TranscribeOptions::language`]).
    pub fn transcribe(
        &self,
        audio_path: &str,
        opts: TranscribeOptions,
    ) -> crate::Result<TranscribeResult> {
        let forced = check_options(&opts)?;
        let samples = load_audio_wav(audio_path, MEL_SAMPLE_RATE)?;
        let mut guard = self.lock()?;
        let r = guard
            .transcribe_samples_impl(&samples, opts.max_new_tokens, None, false, &opts)
            .map_err(crate::AsrError::Inference)?;
        Ok(with_forced_language(r, forced))
    }

    /// [`Self::transcribe`] from 16 kHz mono samples already in memory.
    pub fn transcribe_samples(
        &self,
        samples: &[f32],
        opts: TranscribeOptions,
    ) -> crate::Result<TranscribeResult> {
        let forced = check_options(&opts)?;
        let mut guard = self.lock()?;
        let r = guard
            .transcribe_samples_impl(samples, opts.max_new_tokens, None, false, &opts)
            .map_err(crate::AsrError::Inference)?;
        Ok(with_forced_language(r, forced))
    }

    /// Transcribe a WAV file using built-in pure-Rust energy-based offline
    /// segmentation (no external VAD). Segments are decoded together via
    /// `batch` slots (when `batch > 1` on GPU) and joined in order.
    pub fn transcribe_segmented(
        &self,
        audio_path: &str,
        opts: TranscribeOptions,
        seg: crate::segment::SegmentOptions,
        batch: usize,
    ) -> crate::Result<TranscribeResult> {
        let forced = check_options(&opts)?;
        let samples = load_audio_wav(audio_path, MEL_SAMPLE_RATE)?;
        let mut guard = self.lock()?;
        let r = guard.transcribe_samples_segmented_inner(&samples, &opts, seg, batch)?;
        Ok(with_forced_language(r, forced))
    }

    /// [`Self::transcribe_segmented`] from 16 kHz mono samples already in memory.
    pub fn transcribe_samples_segmented(
        &self,
        samples: &[f32],
        opts: TranscribeOptions,
        seg: crate::segment::SegmentOptions,
        batch: usize,
    ) -> crate::Result<TranscribeResult> {
        let forced = check_options(&opts)?;
        let mut guard = self.lock()?;
        let r = guard.transcribe_samples_segmented_inner(samples, &opts, seg, batch)?;
        Ok(with_forced_language(r, forced))
    }

    /// [`Self::transcribe`] with `on_token` called once per generated token.
    ///
    /// The callback is host-side only: the token stream, and therefore the final
    /// text, is identical to the non-streaming call.  `text_so_far` is the raw
    /// decode — no metadata split, no repetition fix.
    pub fn transcribe_streaming<F>(
        &self,
        audio_path: &str,
        opts: TranscribeOptions,
        on_token: F,
    ) -> crate::Result<TranscribeResult>
    where
        F: FnMut(StreamToken),
    {
        let forced = check_options(&opts)?;
        let samples = load_audio_wav(audio_path, MEL_SAMPLE_RATE)?;
        let mut guard = self.lock()?;
        let r = guard
            .transcribe_samples_streaming(
                &samples,
                opts.max_new_tokens,
                None,
                false,
                &opts,
                on_token,
            )
            .map_err(crate::AsrError::Inference)?;
        Ok(with_forced_language(r, forced))
    }

    /// [`Self::transcribe_samples`] with `on_token` called once per token.
    pub fn transcribe_samples_streaming<F>(
        &self,
        samples: &[f32],
        opts: TranscribeOptions,
        on_token: F,
    ) -> crate::Result<TranscribeResult>
    where
        F: FnMut(StreamToken),
    {
        let forced = check_options(&opts)?;
        let mut guard = self.lock()?;
        let r = guard
            .transcribe_samples_streaming(
                samples,
                opts.max_new_tokens,
                None,
                false,
                &opts,
                on_token,
            )
            .map_err(crate::AsrError::Inference)?;
        Ok(with_forced_language(r, forced))
    }

    /// Start a session that takes audio incrementally and returns text at
    /// [`crate::AsrBufferedSession::flush`].
    ///
    /// The session holds this instance's lock until it is dropped, so the two
    /// cannot be used at once.
    pub fn create_buffered_session(
        &self,
        opts: TranscribeOptions,
    ) -> crate::Result<crate::AsrBufferedSession<'_>> {
        check_options(&opts)?;
        let forced = opts.forced_language().ok().flatten();
        let guard = self.lock()?;
        Ok(crate::AsrBufferedSession::new(guard, opts, forced))
    }

    /// Start a live session that decodes as audio arrives and emits committed
    /// text through `on_update` (see [`crate::AsrStreamSession`]).
    ///
    /// Unlike [`Self::create_buffered_session`] — which encodes incrementally
    /// but reproduces the offline result exactly at `flush` — this trades a
    /// little accuracy for text-while-listening and bounded memory on long
    /// input.  The session holds this instance's lock until dropped.
    pub fn create_stream_session<F: FnMut(crate::StreamUpdate)>(
        &self,
        opts: TranscribeOptions,
        on_update: F,
    ) -> crate::Result<crate::AsrStreamSession<'_, F>> {
        let forced = check_options(&opts)?;
        let guard = self.lock()?;
        Ok(crate::AsrStreamSession::new(guard, opts, forced, on_update))
    }
}

fn check_options(opts: &TranscribeOptions) -> crate::Result<Option<String>> {
    if opts.max_new_tokens == 0 {
        return Err(crate::AsrError::InvalidOptions(
            "max_new_tokens is 0 — nothing would be generated".to_string(),
        ));
    }
    opts.forced_language()
        .map_err(|e| crate::AsrError::InvalidOptions(e.to_string()))
}

pub(crate) fn with_forced_language(
    mut r: TranscribeResult,
    forced: Option<String>,
) -> TranscribeResult {
    if r.language.is_empty() {
        if let Some(name) = forced {
            r.language = name;
        }
    }
    r
}

/// Fill every free slot from the frontier, in **one** batched prefill.
///
/// The projections are row-independent, so the segments admitted together go
/// through one GEMM per layer ([`crate::decoder::prefill_batch`]); only their
/// attention stays separate.  A slot is reused across admissions -- the next
/// segment's prompt overwrites its own KV rows `0..len` and `pos` is set to
/// `len`, so there is nothing to clear and no bind group to rebuild.
#[allow(clippy::too_many_arguments)]
fn fill_slots(
    slots: &mut [WgpuTextDecoder],
    active: &mut [Option<usize>],
    frontier: &mut usize,
    plans: &[(usize, Vec<u8>)],
    order: &[usize],
    gen: &mut [Vec<u32>],
    stop: &mut [StopReason],
    eos: &[i32; 2],
    timings: &mut BatchTimings,
) -> Result<()> {
    loop {
        let free: Vec<usize> = (0..slots.len()).filter(|&s| active[s].is_none()).collect();
        let take = free.len().min(order.len() - *frontier);
        if take == 0 {
            return Ok(());
        }
        let segs: Vec<usize> = order[*frontier..*frontier + take].to_vec();
        // `free` is ascending, so one pass over the slots hands out exactly the
        // free ones and leaves the busy ones untouched.
        let mut handles: Vec<&mut WgpuTextDecoder> = Vec::with_capacity(take);
        {
            let mut want = free[..take].iter().copied().peekable();
            for (i, d) in slots.iter_mut().enumerate() {
                if want.peek() == Some(&i) {
                    handles.push(d);
                    want.next();
                }
            }
        }
        let batch: Vec<(usize, &[u8])> =
            segs.iter().map(|&g| (plans[g].0, plans[g].1.as_slice())).collect();
        let t0 = std::time::Instant::now();
        let firsts = crate::decoder::prefill_batch(&mut handles, &batch)?;
        timings.prefill += t0.elapsed();
        drop(handles);
        for (k, (&s, &g)) in free[..take].iter().zip(segs.iter()).enumerate() {
            let d = &mut slots[s];
            d.pos = plans[g].0;
            if eos.contains(&firsts[k]) {
                stop[g] = StopReason::Eos;
            } else {
                gen[g].push(firsts[k] as u32);
                d.set_input_token(firsts[k]);
                active[s] = Some(g);
            }
        }
        *frontier += take;
    }
}

/// One transcription input: its audio, plus the options a **manifest** can set
/// per line.
///
/// A plain list of paths is the common case and uses the command line's values
/// for all of them; a manifest exists because some pipelines do not: different
/// languages in one batch, or a hotword list that only applies to one item.
/// Per-item values win over the caller's [`TranscribeOptions`].
#[derive(Debug, Clone)]
pub struct AudioSpec {
    pub audio: std::path::PathBuf,
    /// Forced language for this item; `None` keeps detection.
    pub language: Option<String>,
    /// Hotword / context string for this item.
    pub context: String,
    /// Generation cap for this item.  A batch's per-slot KV is sized by the
    /// largest of these in the group.
    pub max_new_tokens: usize,
}

impl AudioSpec {
    /// An item that takes everything from `opts`.
    pub fn from_options(audio: std::path::PathBuf, opts: &TranscribeOptions) -> Self {
        Self {
            audio,
            language: opts.language.clone(),
            context: opts.context.clone(),
            max_new_tokens: opts.max_new_tokens,
        }
    }
}

/// Where the wall clock of a batched transcription goes.
///
/// The phases are sequential and each waits for the previous one -- mel on
/// the CPU, then the audio encoder, then the decoder's prefill, then the
/// batched decode -- so this split is what says which phase is worth
/// batching across segments (`mel`/`encoder`/`prefill` are still per segment).
///
/// Filled by [`Self::transcribe_wavs_batch_timed`].
#[derive(Default, Debug, Clone, Copy)]
pub struct BatchTimings {
    pub mel: std::time::Duration,
    pub encoder: std::time::Duration,
    pub prefill: std::time::Duration,
    pub decode: std::time::Duration,
}


/// One item's result from a list run.
///
/// The `result` belongs to this item alone: a failure here never means the other
/// items of the same call failed.  `index` is the position in the `specs` the
/// call was made with, so a caller can line the outcomes up with its own list
/// without relying on completion order.
#[derive(Debug)]
pub struct ItemOutcome {
    pub index: usize,
    pub audio: std::path::PathBuf,
    pub result: crate::Result<TranscribeResult>,
}

/// Per-item progress and cancellation for a list run.
///
/// Both methods have defaults, so implementing only the one you need is enough.
/// See [`AsrInference::transcribe_specs_with`] for the threading contract.
pub trait BatchEvents {
    /// One item's transcript is final, `Ok` or the error that belongs to that
    /// item.  Called exactly once per input, in completion order (the longest
    /// prompt is admitted first, so this is not input order).
    fn on_item(&mut self, index: usize, result: &crate::Result<TranscribeResult>) {
        let _ = (index, result);
    }

    /// Polled between decode steps.  `true` abandons the items that have not
    /// finished; they come back as [`crate::AsrError::Cancelled`].
    fn should_stop(&mut self) -> bool {
        false
    }
}

impl BatchEvents for () {}

/// One item that made it past mel extraction and the encoder.
struct Work {
    orig: usize,
    embeds: Vec<f32>,
    lang: Option<String>,
}

/// A runnable prompt keeps its own encoder output and per-item options.
/// Both mel extraction and prompt building can skip inputs: `work.orig` is
/// an index into the original specs/outcomes, never into the compact work list.
struct DecodeJob<'a> {
    work: &'a Work,
    options: TranscribeOptions,
}

/// Rows of the decode stage, dense over the items that are still runnable.
struct RunCtx<'a> {
    plans: &'a [(usize, Vec<u8>)],
    jobs: &'a [DecodeJob<'a>],
}

impl RunCtx<'_> {
    /// Shared by overlength prompts, width one and retries that narrow to one.
    fn decode_sequential(
        &self,
        indices: &[usize],
        ev: &mut dyn BatchEvents,
        items: &mut Outcomes,
        mut decode: impl FnMut(&Work, &TranscribeOptions) -> crate::Result<TranscribeResult>,
    ) {
        for &i in indices {
            let job = &self.jobs[i];
            let result = if ev.should_stop() {
                Err(crate::AsrError::Cancelled)
            } else {
                decode(job.work, &job.options)
            };
            items.done(job.work.orig, result, ev);
        }
    }
}

/// How one slot batch ended.
enum Attempt {
    All,
    /// A batch-wide failure (VRAM, device); the caller retries narrower.
    Failed(anyhow::Error),
    /// `BatchEvents::should_stop` said so.
    Stopped,
}

/// Filled one entry per input, emitting each item as soon as it is final.
struct Outcomes {
    audios: Vec<std::path::PathBuf>,
    results: Vec<Option<crate::Result<TranscribeResult>>>,
    emitted: Vec<bool>,
}

impl Outcomes {
    fn new(specs: &[AudioSpec]) -> Self {
        Self {
            audios: specs.iter().map(|s| s.audio.clone()).collect(),
            results: (0..specs.len()).map(|_| None).collect(),
            emitted: vec![false; specs.len()],
        }
    }

    fn done(&mut self, index: usize, r: crate::Result<TranscribeResult>, ev: &mut dyn BatchEvents) {
        if self.emitted[index] {
            return;
        }
        self.emitted[index] = true;
        ev.on_item(index, &r);
        self.results[index] = Some(r);
    }

    fn is_done(&self, index: usize) -> bool {
        self.emitted[index]
    }

    fn finish(mut self, ev: &mut dyn BatchEvents) -> Vec<ItemOutcome> {
        for i in 0..self.results.len() {
            if !self.emitted[i] {
                self.done(i, Err(not_decoded()), ev);
            }
        }
        self.results
            .into_iter()
            .zip(self.audios)
            .enumerate()
            .map(|(index, (result, audio))| ItemOutcome {
                index,
                audio,
                result: result.unwrap_or_else(|| Err(not_decoded())),
            })
            .collect()
    }
}

fn not_decoded() -> crate::AsrError {
    crate::AsrError::Inference(anyhow::anyhow!("item was not decoded"))
}

fn all_failed(specs: &[AudioSpec], msg: String) -> Vec<ItemOutcome> {
    (0..specs.len())
        .map(|index| ItemOutcome {
            index,
            audio: specs[index].audio.clone(),
            result: Err(crate::AsrError::Inference(anyhow::anyhow!("{msg}"))),
        })
        .collect()
}

/// `opts` with one item's own fields applied, for the shipped single-sequence
/// path (which reads all three out of the options struct).  An empty field falls
/// back to the call's, so a spec only has to fill in what it overrides.
fn item_options(opts: &TranscribeOptions, spec: &AudioSpec, lang: Option<String>) -> TranscribeOptions {
    let mut o = opts.clone();
    o.max_new_tokens = spec.max_new_tokens;
    o.language = lang;
    o.context = if spec.context.is_empty() { opts.context.clone() } else { spec.context.clone() };
    o
}

impl Inner {
    pub fn load_with_selector(
        model_dir: &Path,
        selector: DeviceSelector,
        backend: EncoderBackend,
        allow_fallback: bool,
    ) -> Result<Self> {
        let t = Instant::now();
        let config = AsrConfig::from_file(&model_dir.join("config.json"))
            .with_context(|| format!("config {}", model_dir.display()))?;
        // The tokenizer is a ~250 ms single-threaded JSON parse that has nothing
        // to do with the device, so it parses on its own thread and is joined at
        // the end — by then it is always ready, and it is off the load's
        // critical path instead of being 8% of it.
        let tok_path = model_dir.join("tokenizer.json");
        let tok_thread = std::thread::spawn(move || {
            Tokenizer::from_file(tok_path).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))
        });
        crate::load_trace::note("config (+ tokenizer thread)", t);
        let t = Instant::now();
        let tensors = weights::load_tensors(model_dir)?;
        crate::load_trace::note("safetensors (mmap + header)", t);
        let n_mels = config.thinker_config.audio_config.num_mel_bins;
        let text_cfg = TextConfig::from_model_dir(model_dir)?;
        crate::cpu_decoder::check_config(&text_cfg)?;
        crate::quant::detect(&tensors, &text_cfg, "thinker.model")?;
        let want_cpu = selector == DeviceSelector::Cpu;
        let t = Instant::now();
        let gpu = if want_cpu {
            None
        } else {
            match pollster::block_on(Gpu::new_with(selector.clone())) {
                Ok(g) => Some(g),
                Err(e) if allow_fallback && selector == DeviceSelector::Auto => {
                    eprintln!("[device] no usable GPU ({e:#}); falling back to the CPU backend");
                    None
                }
                Err(e) => return Err(e),
            }
        };
        crate::load_trace::note("adapter + device", t);
        let t = std::time::Instant::now();
        crate::load_trace::transfer::reset();
        let gpu_encoder = match (&gpu, backend) {
            (None, _) | (_, EncoderBackend::Cpu) => None,
            (Some(gpu), EncoderBackend::Gpu) => {
                let ac = &config.thinker_config.audio_config;
                let window_infer = ac.n_window_infer.max(ac.n_window * 2);
                match GpuAudioEncoder::load(gpu, &tensors, "thinker.audio_tower", ac, window_infer) {
                    Ok(e) => Some(e),
                    Err(e) if allow_fallback && selector == DeviceSelector::Auto => {
                        eprintln!("[gpu encoder] unavailable, falling back to CPU: {e:#}");
                        None
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        crate::load_trace::note("gpu audio tower", t);
        crate::load_trace::transfer::note("gpu audio tower: transfer");
        // The host tower is built now only when it is what will actually run;
        // otherwise it stays `None` and `cpu_tower()` fills it in if a probe
        // (`--cpu-enc`, `--compare-enc`, `--diag-enc`) asks for it.
        let t = Instant::now();
        let encoder = match backend == EncoderBackend::Cpu || gpu_encoder.is_none() {
            true => Some(CpuAudioEncoder::load(
                &tensors,
                "thinker.audio_tower",
                &config.thinker_config.audio_config,
            )?),
            false => None,
        };
        if encoder.is_some() {
            crate::load_trace::note("cpu audio tower (f16->f32)", t);
        }
        let t = Instant::now();
        crate::load_trace::transfer::reset();
        let mut decoder = match gpu {
            Some(gpu) => TextBackend::Gpu(WgpuTextDecoder::load(
                gpu,
                model_dir,
                "thinker.model",
                text_cfg,
                DECODER_MAX_SEQ,
                DECODER_MAX_SEQ,
            )?),
            None => {
                eprintln!("[decoder] CPU backend (no GPU involved)");
                TextBackend::Cpu(crate::cpu_decoder::CpuTextDecoder::load(
                    model_dir,
                    "thinker.model",
                    text_cfg,
                    DECODER_MAX_SEQ,
                    DECODER_MAX_SEQ,
                )?)
            }
        };
        crate::load_trace::note("text decoder (incl. pipelines)", t);
        crate::load_trace::transfer::note("text decoder: transfer");
        if let TextBackend::Gpu(d) = &decoder {
            if let Err(e) = d.gpu.save_pipeline_cache() {
                eprintln!("[pipeline cache] save skipped: {e:#}");
            }
        }
        let t = Instant::now();
        let text = &config.thinker_config.text_config;
        let (cos, sin) = compute_mrope_cos_sin(
            &text_positions(DECODER_MAX_SEQ),
            text.head_dim,
            text.rope_theta,
            &text.mrope_section(),
            text.mrope_interleaved(),
        );
        let cos_f16: Vec<f16> = cos.iter().copied().map(f16::from_f32).collect();
        let sin_f16: Vec<f16> = sin.iter().copied().map(f16::from_f32).collect();
        decoder.set_rope_tables(&cos_f16, &sin_f16);
        crate::load_trace::note("rope tables", t);
        let t = Instant::now();
        let tokenizer = tok_thread
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer thread panicked"))??;
        crate::load_trace::note("tokenizer join", t);
        Ok(Self {
            config,
            tokenizer,
            encoder,
            gpu_encoder,
            mel: MelExtractor::new(N_FFT, HOP_LENGTH, n_mels, MEL_SAMPLE_RATE),
            tensors,
            model_dir: model_dir.to_path_buf(),
            decoder,
        })
    }

    /// The host audio tower, loading it on first demand.
    ///
    /// It is the `--cpu-enc` / `--compare-enc` / `--diag-enc` reference, so a run
    /// that has the GPU tower never needs it — and at 0.6 B it is ~570 ms and
    /// ~0.7 GiB of f32 host RAM to build (1.7 B: ~2 GiB), which is a large slice
    /// of both the load time and the resident footprint for a tower that is
    /// about to not be used at all.
    fn cpu_tower(&mut self) -> Result<&mut CpuAudioEncoder> {
        if self.encoder.is_none() {
            let t = Instant::now();
            let e = CpuAudioEncoder::load(
                &self.tensors,
                "thinker.audio_tower",
                &self.config.thinker_config.audio_config,
            )?;
            crate::load_trace::note("cpu audio tower (deferred)", t);
            self.encoder = Some(e);
        }
        Ok(self.encoder.as_mut().expect("just loaded"))
    }

    /// Every adapter wgpu can see on this machine, in the order
    /// [`DeviceSelector::Index`] indexes into.  Cheap: no device is created.
    pub fn devices() -> Vec<crate::gpu::DeviceInfo> {
        pollster::block_on(crate::gpu::list_devices())
    }

    /// The user-facing device list: each target named `<runtime>:<index>`, the
    /// form `--device` accepts, with the default marked.
    pub fn device_targets() -> Vec<crate::gpu::DeviceTarget> {
        pollster::block_on(crate::gpu::list_targets())
    }

    /// The device this instance actually runs on, or `None` on the CPU backend.
    pub fn device(&self) -> Option<&wgpu::AdapterInfo> {
        self.decoder.gpu().map(|g| &g.info)
    }

    /// One-line description of the running backend (device name, runtime,
    /// driver and limits — or that this is the CPU path).
    pub fn device_description(&self) -> String {
        match self.decoder.gpu() {
            Some(g) => g.describe(),
            None => format!(
                "cpu ({} threads, f16 weights, rayon)",
                rayon::current_num_threads()
            ),
        }
    }

    /// True when the GPU audio tower is loaded (i.e. `--gpu-enc` took effect).
    pub fn gpu_encoder_active(&self) -> bool {
        self.gpu_encoder.is_some()
    }

    /// [`Inner::transcribe_file_opts`] with `context` / `language` knobs.
    pub fn transcribe_file_opts(
        &mut self,
        wav: &Path,
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        compare_enc: bool,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        let samples = load_audio_wav(wav, MEL_SAMPLE_RATE)?;
        if let Some(dir) = dump_dir {
            std::fs::create_dir_all(dir)?;
            let mut bytes = Vec::with_capacity(samples.len() * 4);
            for v in &samples {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join("wave16k.f32"), bytes)?;
        }
        self.transcribe_samples_impl(&samples, max_new_tokens, dump_dir, compare_enc, opts)
    }

    /// [`Self::transcribe_file_opts`] with a per-token callback.
    ///
    /// `on_token` fires once per generated token with the token id and the raw
    /// text so far.  The callback is host-side only: the token stream
    /// (and therefore the final text) is identical to the non-streaming call.
    pub fn transcribe_file_streaming<F>(
        &mut self,
        wav: &Path,
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        compare_enc: bool,
        opts: &TranscribeOptions,
        mut on_token: F,
    ) -> Result<TranscribeResult>
    where
        F: FnMut(StreamToken),
    {
        let samples = load_audio_wav(wav, MEL_SAMPLE_RATE)?;
        if let Some(dir) = dump_dir {
            std::fs::create_dir_all(dir)?;
            let mut bytes = Vec::with_capacity(samples.len() * 4);
            for v in &samples {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join("wave16k.f32"), bytes)?;
        }
        self.transcribe_samples_streaming(&samples, max_new_tokens, dump_dir, compare_enc, opts, &mut on_token)
    }

    /// [`Self::transcribe_samples`] with a per-token callback.
    pub fn transcribe_samples_streaming<F>(
        &mut self,
        samples: &[f32],
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        compare_enc: bool,
        opts: &TranscribeOptions,
        mut on_token: F,
    ) -> Result<TranscribeResult>
    where
        F: FnMut(StreamToken),
    {
        self.transcribe_samples_impl_stream(
            samples,
            max_new_tokens,
            dump_dir,
            compare_enc,
            opts,
            Some(&mut on_token),
        )
    }

    /// Mel-in entry point with an optional CPU-vs-GPU encoder comparison,
    /// with `context` / `language` knobs.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_from_mel_cmp_opts(
        &mut self,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        compare_enc: bool,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        let t1 = Instant::now();
        let audio_embeds = self.run_encoder(mel, n_mels, n_frames, compare_enc)?;
        let t_enc = t1.elapsed();
        if let Some(dir) = dump_dir {
            std::fs::create_dir_all(dir)?;
            write_f32_dump(dir, "mel.f32", mel)?;
            write_f32_dump(dir, "audio_embeds.f32", &audio_embeds)?;
            std::fs::write(
                dir.join("shapes.txt"),
                format!(
                    "mel {n_mels} {n_frames}\nembeds {} {}\n",
                    audio_embeds.len() / self.config.thinker_config.text_config.hidden_size,
                    self.config.thinker_config.text_config.hidden_size
                ),
            )?;
        }
        self.decode_from_audio_embeds(
            &audio_embeds,
            max_new_tokens,
            dump_dir,
            0.0,
            t_enc.as_secs_f64() * 1000.0,
            opts,
            None,
        )
    }

    /// Mel frontend only (probe hook — no GPU work).
    pub fn extract_mel(&self, samples: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
        self.mel.extract(samples)
    }

    pub(crate) fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))
    }

    /// Audio encoder only (probe hook — no GPU work).
    pub fn encode_mel(&mut self, mel: &[f32], n_mels: usize, n_frames: usize) -> Result<Vec<f32>> {
        self.cpu_tower()?.forward(mel, n_mels, n_frames)
    }

    /// CPU conv-stem geometry `(c,h,w)` per conv layer (probe hook).
    pub fn conv_geometry(&mut self, n_mels: usize) -> Result<[usize; 9]> {
        self.cpu_tower()?.conv_geometry(n_mels)
    }

    /// `conv_out` input width (probe hook).
    pub fn conv_out_in_features(&mut self) -> usize {
        self.cpu_tower()
            .map(|e| e.conv_out_in_features())
            .unwrap_or(0)
    }

    /// `conv2d1` bias (probe hook).
    pub fn conv_bias_c1(&mut self) -> Result<Vec<f32>> {
        self.cpu_tower()?.conv_bias_c1()
    }

    /// `conv2d1` weight as `(data, c_out, taps)`, row-major `[c_out, kh*3+kw]`
    /// (probe hook for hand-checking the GEMM).
    pub fn conv_weight_c1(&mut self) -> Result<(Vec<f32>, usize, usize)> {
        self.cpu_tower()?.conv_weight_c1()
    }

    /// Raw c1 conv output `[chunk][c_out][pos]` (probe hook).
    pub fn conv_reference_c1(
        &mut self,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize)> {
        self.cpu_tower()?.conv_reference_c1(mel, n_mels, n_frames)
    }

    /// Stage-by-stage GPU-vs-CPU comparison of the audio tower (diagnostic).
    pub fn diagnose_encoder(&mut self, wav: &Path) -> Result<()> {
        let samples = load_audio_wav(wav, MEL_SAMPLE_RATE)?;
        let (mel, n_mels, n_frames) = self.mel.extract(&samples)?;
        self.diagnose_encoder_mel(&mel, n_mels, n_frames)
    }

    /// As [`Self::diagnose_encoder`] but from a precomputed mel.
    pub fn diagnose_encoder_mel(
        &mut self,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
    ) -> Result<()> {
        self.cpu_tower()?;
        // Field-level borrows from here on: the GPU tower is held mutably, so
        // the host tower has to be reached without going through `&mut self`.
        let host = self.encoder.as_ref().expect("cpu tower just loaded");
        let cs = host.config().n_window * 2;
        let TextBackend::Gpu(dec) = &self.decoder else {
            anyhow::bail!("--diag-enc needs the GPU text decoder and audio tower");
        };
        let gpu = &dec.gpu;
        let Some(enc) = self.gpu_encoder.as_mut() else {
            anyhow::bail!("--diag-enc needs the GPU audio tower (it is the default; drop --cpu-enc)");
        };
        let cap = enc.encode_capture(gpu, mel, n_mels, n_frames, true)?;
        anyhow::ensure!(!cap.rounds.is_empty(), "no conv rounds captured");
        let n_chunks: usize = cap.rounds.iter().map(|r| r.n_chunks).sum();
        eprintln!(
            "-- conv stem: {} chunks in {} round(s) of {} | mel {}x{} | cs {cs}",
            n_chunks,
            cap.rounds.len(),
            crate::audio_encoder_gpu::conv_tile(),
            n_mels,
            n_frames
        );

        let w0 = {
            let v = enc.level(0);
            let _ = v;
            mel_pad_even(cs)
        };
        let mut input: Vec<f32> = vec![0.0; n_chunks * n_mels * w0];
        for i in 0..n_chunks {
            for m in 0..n_mels {
                for f in 0..cs.min(n_frames.saturating_sub(i * cs).max(0)) {
                    let src = if i * cs + f < n_frames { mel[m * n_frames + i * cs + f] } else { 0.0 };
                    input[(i * n_mels + m) * w0 + f] = half::f16::from_f32(src).to_f32();
                }
            }
        }
        let (mut c_in, mut h, mut w) = (1usize, n_mels, cs);

        for level in 0..3 {
            let v = enc.level(level);
            let cpu = host.conv_stages_from(level, &input, n_chunks, c_in, h, w)?;
            anyhow::ensure!(
                (cpu.plane, cpu.c_out, cpu.k) == (v.plane, v.c_out, v.k),
                "conv{}: CPU geometry {}x{}x{} != GPU {}x{}x{}",
                level + 1,
                cpu.plane,
                cpu.c_out,
                cpu.k,
                v.plane,
                v.c_out,
                v.k
            );
            eprintln!(
                "  conv{}: {}x{} -> {}x{} ({} pos/chunk, padded {}), c_out {} /*pad {}*/, k {} /*pad {}*/, n_all {}",
                level + 1,
                v.h_in, v.w_in, v.h_out, v.w_out, v.plane, v.plane_pad, v.c_out, v.m_pad, v.k, v.k_pad, v.n_all
            );

            let mut dcol = Diff::default();
            let mut draw = Diff::default();
            let mut dact = Diff::default();
            for r in &cap.rounds {
                for cc in 0..r.n_chunks {
                    let chunk = ch0_of(&cap, r) + cc;
                    let lcol = chunk * v.plane;
                    for p in 0..v.plane {
                        let gcol = cc * v.plane_pad + p;
                        for kk in 0..v.k {
                            dcol.add(
                                chunk,
                                kk,
                                r.col[level][kk * v.n_all + gcol].to_f32(),
                                cpu.cols[(lcol + p) * v.k + kk],
                                2e-3,
                            );
                        }
                        for c in 0..v.c_out {
                            let cri = c * (n_chunks * v.plane) + lcol + p;
                            let cai = (chunk * v.c_out + c) * v.plane + p;
                            draw.add(chunk, c, r.raw[level][c * v.n_all + gcol].to_f32(), cpu.raw[cri], 2e-3);
                            dact.add(chunk, c, r.act[level][c * v.n_all + gcol].to_f32(), cpu.act[cai], 2e-3);
                        }
                    }
                }
            }
            dcol.report(&format!("conv{} operand", level + 1), "[k][pos]");
            draw.report(&format!("conv{} GEMM", level + 1), "raw (pre-GELU)");
            dact.report(&format!("conv{} +bias/GELU", level + 1), "act");

            let (c_out, plane, plane_pad, n_all) = (v.c_out, v.plane, v.plane_pad, v.n_all);
            let mut next = vec![0.0f32; n_chunks * c_out * plane];
            for r in &cap.rounds {
                for cc in 0..r.n_chunks {
                    let chunk = ch0_of(&cap, r) + cc;
                    for c in 0..c_out {
                        for p in 0..plane {
                            next[(chunk * c_out + c) * plane + p] =
                                r.act[level][c * n_all + cc * plane_pad + p].to_f32();
                        }
                    }
                }
            }
            input = next;
            c_in = c_out;
            h = v.h_out;
            w = v.w_out;
        }

        let tower = host.conv_tower(mel, n_mels, n_frames)?;
        let cf = tower.packed.len().checked_div(tower.n_total).unwrap_or(0);
        let dm = host.config().d_model;
        if let Some(a) = cap.attn.as_ref() {
            let (hd, wlen, wpad) = (a.hd, a.wlen, a.wpad);
            let hd_pad = a.attn_out.len() / (a.nh * a.n_win * a.wpad);
            let scale = 1.0f32 / (hd as f32).sqrt();
            let norm = |src: &[f16]| {
                let n = (a.s * a.acols).min(src.len());
                src[..n].iter().fold(0.0f32, |m, v| m.max(v.to_f32().abs()))
            };
            let inv_scale = (hd as f32).sqrt();
            let (mut dsc, mut dpr, mut dav) = (Diff::default(), Diff::default(), Diff::default());
            for (head, win) in [(0usize, 0usize), (1, 0), (0, a.n_win - 1), (1, a.n_win - 1)] {
                let z = head * a.n_win + win;
                let valid = wlen.min(a.s - win * wlen);
                let rows = valid.min(8);
                let sc0 = dsc.bad;
                let (mut pbad, mut abad, mut first_bad) = (0usize, 0usize, usize::MAX);
                let (mut dq, mut dk, mut dv) = (0.0f32, 0.0f32, 0.0f32);
                let mut qat = (0usize, 0usize);
                for r in 0..valid {
                    for jj in 0..hd {
                        let g = a.qp[z * wpad * hd + r * hd + jj].to_f32();
                        let w = a.q[(win * wlen + r) * a.acols + head * hd + jj].to_f32();
                        if (g - w).abs() > dq {
                            dq = (g - w).abs();
                            qat = (r, jj);
                        }
                        let g = a.vp[z * wpad * a.hd_pad + r * a.hd_pad + jj].to_f32();
                        let w = a.v[(win * wlen + r) * a.acols + head * hd + jj].to_f32();
                        dv = dv.max((g - w).abs());
                    }
                }
                for j in 0..hd {
                    for t in 0..valid {
                        let g = a.kt[z * hd * wpad + j * wpad + t].to_f32();
                        let w = a.k[(win * wlen + t) * a.acols + head * hd + j].to_f32();
                        dk = dk.max((g - w).abs());
                    }
                }
                for row in 0..rows {
                    let tok = win * wlen + row;
                    let mut sc = vec![0.0f32; valid];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..valid {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            let qi = a.q[tok * a.acols + head * hd + d].to_f32();
                            let ki = a.k[(win * wlen + j) * a.acols + head * hd + d].to_f32();
                            dot += qi * ki;
                        }
                        sc[j] = dot * scale;
                        mx = mx.max(dot * scale);
                    }
                    let mut sum = 0.0f32;
                    for j in 0..valid {
                        sum += (sc[j] - mx).exp();
                    }
                    let pr_row = dpr.bad;
                    let av_row = dav.bad;
                    for j in 0..valid {
                        let row_g = z * wpad + row;
                        let gs = a.scores[z * wpad * wpad + row * wpad + j].to_f32();
                        let raw = sc[j] * inv_scale;
                        dsc.add(row_g, j, gs, raw, 2e-2 + 2e-3 * raw.abs());
                        let gp = a.probs[z * wpad * wpad + row * wpad + j].to_f32();
                        dpr.add(row_g, j, gp, (sc[j] - mx).exp() / sum, 2e-2);
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for j in 0..valid {
                            acc += (sc[j] - mx).exp() / sum * a.v[(win * wlen + j) * a.acols + head * hd + d].to_f32();
                        }
                        let got = a.attn_out[(z * wpad + row) * hd_pad + d].to_f32();
                        dav.add(z * wpad + row, d, got, acc, 2e-2);
                    }
                    if dpr.bad > pr_row {
                        pbad += 1;
                    }
                    if dav.bad > av_row {
                        abad += 1;
                        if first_bad == usize::MAX {
                            first_bad = row;
                        }
                    }
                }
                eprintln!(
                    "    head {head} win {win} z {z} (valid {valid}): operands qp {dq:.4}@{qat:?} kt {dk:.4} vp {dv:.4} | scores bad {} | probs bad rows {pbad} | av bad rows {abad}{}",
                    dsc.bad - sc0,
                    if first_bad == usize::MAX {
                        String::new()
                    } else {
                        format!(", first bad row {first_bad}")
                    },
                );
            }
            eprintln!(
                "    max|q| {:.4}  max|k| {:.4}  max|v| {:.4}  (must be non-zero)",
                norm(&a.q),
                norm(&a.k),
                norm(&a.v)
            );
            if !a.normed.is_empty() && !a.qkv.is_empty() && !a.attn_flat.is_empty() {
                let h0: Vec<f32> = cap.h[..tower.n_total * dm].iter().map(|v| v.to_f32()).collect();
                let n3 = tower.n_total * 3 * dm;
                let mut dn = Diff::default();
                let mut dq = Diff::default();
                let mut da = Diff::default();
                let want_normed = host.dbg_layer_norm(0, &h0, tower.n_total)?;
                for t in 0..tower.n_total {
                    for j in 0..dm {
                        dn.add(t, j, a.normed[t * dm + j].to_f32(), want_normed[t * dm + j], 3e-3);
                    }
                }
                let want_qkv = host.dbg_qkv(0, &want_normed, tower.n_total)?;
                for t in 0..tower.n_total {
                    for j in 0..3 * dm {
                        let gi = t * (n3 / tower.n_total) + j;
                        if gi < a.qkv.len() {
                            dq.add(t, j, a.qkv[gi].to_f32(), want_qkv[t * 3 * dm + j], 3e-3);
                        }
                    }
                }
                let want_attn = host.dbg_attn_flat(0, &want_normed, tower.n_total)?;
                for t in 0..tower.n_total {
                    for j in 0..dm {
                        da.add(t, j, a.attn_flat[t * a.acols + j].to_f32(), want_attn[t * dm + j], 3e-2);
                    }
                }
                if !a.mid.is_empty() {
                    let attn_out = host.dbg_attn(0, &want_normed, tower.n_total)?;
                    let mut dmid = Diff::default();
                    for t in 0..tower.n_total {
                        for j in 0..dm {
                            let want = h0[t * dm + j] + attn_out[t * dm + j];
                            dmid.add(t, j, a.mid[t * dm + j].to_f32(), want, 5e-3);
                        }
                    }
                    dmid.report("attn residual", "input + CPU attention");
                }
                eprintln!("-- layer 0 stages (CPU oracle on the same tokens) --");
                dn.report("LN1 (normed)", "vs CPU");
                dq.report("fused QKV", "vs CPU");
                da.report("attention block", "vs CPU attention+out_proj");
            }
            eprintln!("-- attention oracle (layer 0, heads 0/1, first/last window) --");
            dsc.report("scores", "host dot(q,k)");
            dpr.report("probs", "host softmax");
            dav.report("av out", "host prob*v");
        }

        if !cap.layers.is_empty() {
            let mut prev: Vec<f32> = cap.h.iter().take(tower.n_total * dm).map(|v| v.to_f32()).collect();
            for (li, got) in cap.layers.iter().enumerate() {
                let want = host.layer_forward(li, &prev, tower.n_total)?;
                let mut d = Diff::default();
                for t in 0..tower.n_total {
                    for j in 0..dm {
                        d.add(t, j, got[t * dm + j].to_f32(), want[t * dm + j], 5e-3);
                    }
                }
                d.report(&format!("layer {li}"), "vs CPU layer on the same input");
                prev = want;
            }
        }

        let mut dpack = Diff::default();
        if cf > 0 && cap.packed.len() >= tower.n_total * cf {
            for t in 0..tower.n_total {
                for j in 0..cf {
                    dpack.add(t, j, cap.packed[t * cf + j].to_f32(), tower.packed[t * cf + j], 5e-3);
                }
            }
        }
        for level in 0..3 {
            let v = enc.level(level);
            let mut d = Diff::default();
            for r in &cap.rounds {
                for cc in 0..r.n_chunks {
                    let chunk = ch0_of(&cap, r) + cc;
                    for c in 0..v.c_out {
                        for p in 0..v.plane {
                            let cai = (chunk * v.c_out + c) * v.plane + p;
                            d.add(
                                chunk,
                                c,
                                r.act[level][c * v.n_all + cc * v.plane_pad + p].to_f32(),
                                tower.stages[level].act[cai],
                                5e-3,
                            );
                        }
                    }
                }
            }
            d.report(&format!("conv{} act", level + 1), "vs CPU chain (loose, f16 drift included)");
        }
        dpack.report("packed [tok][c·f]", "vs CPU permute");
        let mut dh = Diff::default();
        for t in 0..tower.n_total {
            for j in 0..dm {
                if (t * dm + j) < cap.h.len() && (t * dm + j) < tower.h.len() {
                    dh.add(t, j, cap.h[t * dm + j].to_f32(), tower.h[t * dm + j], 5e-3);
                }
            }
        }
        dh.report("h [tok][d_model]", "vs CPU conv_out+PE");
        if cf > 0 {
            let gpu_packed: Vec<f32> = cap.packed[..tower.n_total * cf]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let tight = host.conv_out_from(&gpu_packed, tower.n_total)?;
            let mut dt = Diff::default();
            for t in 0..tower.n_total {
                for j in 0..dm {
                    dt.add(t, j, cap.h[t * dm + j].to_f32(), tight[t * dm + j], 5e-3);
                }
            }
            dt.report("h [tok][d_model]", "vs CPU conv_out(GPU operand)+PE");
            eprintln!(
                "    h[0..6] gpu {:?}",
                cap.h[..6].iter().map(|v| v.to_f32()).collect::<Vec<_>>()
            );
            eprintln!(
                "    h[0..6] cpu {:?}",
                tower.h[..6].iter().map(|v| *v).collect::<Vec<_>>()
            );
            eprintln!(
                "    pe[0..6]    {:?}",
                host.pe_row(0).into_iter().take(6).collect::<Vec<_>>()
            );
        }
        eprintln!(
            "  (the whole-chain rows carry {} chunks of f16 activation drift; the per-level",
            n_chunks
        );
        eprintln!("   tables above are the tight ones)");
        eprintln!(
            "-- gpu encode wall {:.1} ms (pack {:.1} ms)",
            crate::audio_encoder_gpu::last_encode_ms(),
            crate::audio_encoder_gpu::last_pack_ms()
        );
        Ok(())
    }

    pub(crate) fn run_encoder(
        &mut self,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        compare: bool,
    ) -> Result<Vec<f32>> {
        if !matches!(self.decoder, TextBackend::Gpu(_)) || self.gpu_encoder.is_none() {
            return self.cpu_tower()?.forward(mel, n_mels, n_frames);
        }
        let TextBackend::Gpu(dec) = &self.decoder else {
            unreachable!("checked above")
        };
        let enc = self.gpu_encoder.as_mut().expect("checked above");
        let t = Instant::now();
        let out16 = enc.encode(&dec.gpu, mel, n_mels, n_frames)?;
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let embeds: Vec<f32> = out16.iter().map(|v| v.to_f32()).collect();
        if compare {
            let t = Instant::now();
            let cpu = self.cpu_tower()?.forward(mel, n_mels, n_frames)?;
            let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
            print_embed_diff(&cpu, &embeds, n_frames);
            eprintln!(
                "encoder compare: cpu {cpu_ms:.1} ms vs gpu {gpu_ms:.1} ms (gpu pack {:.1} ms)",
                crate::audio_encoder_gpu::last_pack_ms()
            );
        }
        Ok(embeds)
    }

    /// [`Self::run_encoder`] for a whole list, one transformer pass per group.
    ///
    /// The encoder's windows never cross an utterance boundary, so a group's
    /// tokens can share one pass ([`crate::audio_encoder_gpu::GpuAudioEncoder::encode_batch`]).
    /// Groups are bounded by `MAX_TOKENS` and by a slot-sized count: the pass'
    /// scratch grows with the token count, not with the group size.
    /// `Ok(None)` means `events.should_stop` asked to stop before the list was
    /// encoded; the caller charges the items it could not reach.
    pub(crate) fn run_encoder_batch(
        &mut self,
        mels: &[(Vec<f32>, usize, usize)],
        events: &mut dyn BatchEvents,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        if !matches!(self.decoder, TextBackend::Gpu(_)) || self.gpu_encoder.is_none() {
            let mut out = Vec::with_capacity(mels.len());
            for (mel, nm, nf) in mels {
                if events.should_stop() {
                    return Ok(None);
                }
                out.push(self.cpu_tower()?.forward(mel, *nm, *nf)?);
            }
            return Ok(Some(out));
        }
        // The encoder's own ceiling is 16384 tokens of scratch; stop short of it
        // so a group never fails the encoder's own check.
        const GROUP_TOKENS: usize = 14336;
        let mut out = Vec::with_capacity(mels.len());
        let mut i = 0usize;
        while i < mels.len() {
            if events.should_stop() {
                return Ok(None);
            }
            // Grow the group until the token budget or the utterance count says
            // stop; `encode_batch` lays the group out and runs one pass.
            let mut j = i;
            let mut tokens = 0usize;
            while j < mels.len() && j - i < 16 {
                let (_mel, _nm, nf) = &mels[j];
                let est = (*nf / 100 + 1) * 13;
                if j > i && tokens + est > GROUP_TOKENS {
                    break;
                }
                tokens += est;
                j += 1;
            }
            let group: Vec<(&[f32], usize, usize)> =
                mels[i..j].iter().map(|(m, nm, nf)| (m.as_slice(), *nm, *nf)).collect();
            let TextBackend::Gpu(dec) = &self.decoder else {
                unreachable!("checked above")
            };
            let enc = self.gpu_encoder.as_mut().expect("checked above");
            let embs = enc.encode_batch(&dec.gpu, &group)?;
            for e in embs {
                out.push(e.iter().map(|v| v.to_f32()).collect());
            }
            i = j;
        }
        Ok(Some(out))
    }

    pub fn transcribe_from_embeds(
        &mut self,
        audio_embeds: &[f32],
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        self.decode_from_audio_embeds(
            audio_embeds,
            max_new_tokens,
            dump_dir,
            0.0,
            0.0,
            opts,
            None,
        )
    }

    fn transcribe_samples_impl(
        &mut self,
        samples: &[f32],
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        compare_enc: bool,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        self.transcribe_samples_impl_stream(samples, max_new_tokens, dump_dir, compare_enc, opts, None)
    }

    fn transcribe_samples_segmented_inner(
        &mut self,
        samples: &[f32],
        opts: &TranscribeOptions,
        seg: crate::segment::SegmentOptions,
        batch: usize,
    ) -> crate::Result<TranscribeResult> {
        let compacted = if seg.compact_silence {
            Some(crate::segment::compact_silence(samples, MEL_SAMPLE_RATE))
        } else {
            None
        };
        let audio = compacted.as_deref().unwrap_or(samples);
        let ranges = crate::segment::split_audio_energy(audio, MEL_SAMPLE_RATE, seg);
        if ranges.is_empty() {
            return Ok(TranscribeResult {
                text: String::new(),
                language: String::new(),
                raw_output: String::new(),
                stop_reason: StopReason::Eos,
            });
        }
        if ranges.len() == 1 && ranges[0].start == 0 && ranges[0].end == audio.len() {
            return self
                .transcribe_samples_impl(audio, opts.max_new_tokens, None, false, opts)
                .map_err(crate::AsrError::Inference);
        }

        let min_samples = (seg.min_sec.max(0.0) as f64 * MEL_SAMPLE_RATE as f64).round() as usize;
        let lang = opts
            .forced_language()
            .map_err(|e| crate::AsrError::InvalidOptions(e.to_string()))?;

        let mut mels = Vec::with_capacity(ranges.len());
        for range in &ranges {
            let slice = &audio[range.clone()];
            let padded = crate::segment::pad_min_samples(slice, min_samples);
            let input = padded.as_deref().unwrap_or(slice);
            let mel = self.mel.extract(input).map_err(crate::AsrError::Inference)?;
            mels.push(mel);
        }
        let embeds = self
            .run_encoder_batch(&mels, &mut ())
            .map_err(crate::AsrError::Inference)?
            .ok_or(crate::AsrError::Cancelled)?;

        if seg.past_text_conditioning {
            return self
                .decode_segments_conditioned(&ranges, &embeds, opts)
                .map_err(crate::AsrError::Inference);
        }

        let specs: Vec<AudioSpec> = ranges
            .iter()
            .map(|_| AudioSpec {
                audio: std::path::PathBuf::new(),
                language: lang.clone(),
                context: opts.context.clone(),
                max_new_tokens: opts.max_new_tokens,
            })
            .collect();
        let work: Vec<Work> = embeds
            .into_iter()
            .enumerate()
            .map(|(orig, embeds)| Work {
                orig,
                embeds,
                lang: lang.clone(),
            })
            .collect();
        let mut t = BatchTimings::default();
        let mut items = Outcomes::new(&specs);
        self.decode_batch_embeds(&work, &specs, opts, batch.max(1), &mut t, &mut (), &mut items);
        let outcomes = items.finish(&mut ());

        let mut texts = Vec::with_capacity(outcomes.len());
        let mut raws = Vec::with_capacity(outcomes.len());
        let mut detected_lang = String::new();
        let mut stop_reason = StopReason::Eos;
        for outcome in outcomes {
            let r = outcome.result?;
            if detected_lang.is_empty() && !r.language.is_empty() {
                detected_lang = r.language;
            }
            if matches!(r.stop_reason, StopReason::MaxTokens) {
                stop_reason = StopReason::MaxTokens;
            }
            texts.push(r.text);
            raws.push(r.raw_output);
        }
        Ok(TranscribeResult {
            text: crate::segment::join_segments(&texts),
            language: detected_lang,
            raw_output: raws.join("\n"),
            stop_reason,
        })
    }

    /// Sequential segmented decode with quickasr-style `past_text` conditioning,
    /// automatic unconditioned retry on collapse/drift, and permanent disable
    /// after two collapses.
    fn decode_segments_conditioned(
        &mut self,
        ranges: &[std::ops::Range<usize>],
        embeds: &[Vec<f32>],
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        let mut full_text = String::new();
        let mut raws = Vec::with_capacity(ranges.len());
        let mut detected_lang = String::new();
        let mut stop_reason = StopReason::Eos;
        let mut use_conditioning = true;
        let mut collapses = 0usize;

        for (range, seg_embeds) in ranges.iter().zip(embeds.iter()) {
            let core_samples = range.end - range.start;
            let prefix_ids: Option<Vec<i64>> = if use_conditioning && !full_text.is_empty() {
                self.tokenizer.encode(full_text.as_str(), false).ok().map(|enc| {
                    let mut ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
                    // Keep the conditioning prefix bounded so very long files stay within max_seq.
                    let max_past = self.decoder.max_seq() / 4;
                    if ids.len() > max_past && max_past > 0 {
                        ids.drain(..ids.len() - max_past);
                    }
                    if !ids.is_empty() {
                        ids.push(prompt::ASR_TEXT_SEP_TOKEN_ID as i64);
                    }
                    ids
                })
            } else {
                None
            };
            let prefix_slice = prefix_ids.as_deref().filter(|ids| !ids.is_empty());

            let mut gen = self.generate_from_embeds_with_prefix(
                seg_embeds,
                opts.max_new_tokens,
                opts,
                prefix_slice,
                None,
            )?;
            let mut res = prompt::decode_result(&self.tokenizer, &gen.ids, gen.stop_reason)?;

            if prefix_slice.is_some()
                && crate::segment::should_retry_unconditioned_segment(
                    &full_text,
                    res.text.trim(),
                    core_samples,
                    MEL_SAMPLE_RATE,
                    gen.ids.len(),
                )
            {
                collapses += 1;
                eprintln!(
                    "[segment] retrying segment without past_text conditioning (collapse #{collapses})"
                );
                gen = self.generate_from_embeds_with_prefix(
                    seg_embeds,
                    opts.max_new_tokens,
                    opts,
                    None,
                    None,
                )?;
                res = prompt::decode_result(&self.tokenizer, &gen.ids, gen.stop_reason)?;
                if collapses >= 2 {
                    use_conditioning = false;
                    eprintln!(
                        "[segment] disabling past_text conditioning after {collapses} collapses"
                    );
                }
            }

            if detected_lang.is_empty() && !res.language.is_empty() {
                detected_lang = res.language;
            }
            if matches!(res.stop_reason, StopReason::MaxTokens) {
                stop_reason = StopReason::MaxTokens;
            }
            raws.push(res.raw_output);
            let piece = res.text.trim();
            if !piece.is_empty() {
                full_text = if full_text.is_empty() {
                    piece.to_string()
                } else {
                    crate::segment::join_segments(&[full_text, piece.to_string()])
                };
            }
        }

        Ok(TranscribeResult {
            text: full_text,
            language: detected_lang,
            raw_output: raws.join("\n"),
            stop_reason,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn transcribe_samples_impl_stream(
        &mut self,
        samples: &[f32],
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        compare_enc: bool,
        opts: &TranscribeOptions,
        stream: Option<&mut dyn FnMut(StreamToken)>,
    ) -> Result<TranscribeResult> {
        let t0 = Instant::now();
        let (mel, n_mels, n_frames) = self.mel.extract(samples)?;
        let t_mel = t0.elapsed();

        let t1 = Instant::now();
        let audio_embeds = self.run_encoder(&mel, n_mels, n_frames, compare_enc)?;
        let t_enc = t1.elapsed();
        if let Some(dir) = dump_dir {
            std::fs::create_dir_all(dir)?;
            write_f32_dump(dir, "mel.f32", &mel)?;
            write_f32_dump(dir, "audio_embeds.f32", &audio_embeds)?;
            std::fs::write(
                dir.join("shapes.txt"),
                format!(
                    "mel {n_mels} {n_frames}\nembeds {} {}\n",
                    audio_embeds.len() / self.config.thinker_config.text_config.hidden_size,
                    self.config.thinker_config.text_config.hidden_size
                ),
            )?;
        }
        self.decode_from_audio_embeds(
            &audio_embeds,
            max_new_tokens,
            dump_dir,
            t_mel.as_secs_f64() * 1000.0,
            t_enc.as_secs_f64() * 1000.0,
            opts,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_from_audio_embeds(
        &mut self,
        audio_embeds: &[f32],
        max_new_tokens: usize,
        dump_dir: Option<&Path>,
        t_mel_ms: f64,
        t_enc_ms: f64,
        opts: &TranscribeOptions,
        stream: Option<&mut dyn FnMut(StreamToken)>,
    ) -> Result<TranscribeResult> {
        if let Some(dir) = dump_dir {
            std::fs::create_dir_all(dir)?;
            let mut bytes = Vec::with_capacity(audio_embeds.len() * 4);
            for v in audio_embeds {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join("audio_embeds.f32"), bytes)?;
        }
        let gen = self.generate_from_embeds(audio_embeds, max_new_tokens, opts, stream)?;
        let host = self.decoder.host_ms();
        eprintln!(
            "mel={:.0}ms enc={:.0}ms prefill={:.0}ms decode={:.0}ms [host submit {:.0} / read {:.0}] tokens={} seq={}",
            t_mel_ms,
            t_enc_ms,
            gen.prefill_ms,
            gen.decode_ms,
            host.0,
            host.1,
            gen.ids.len(),
            gen.seq_len,
        );
        if let Some(dir) = dump_dir {
            let ids: String = gen.ids.iter().map(|id| format!("{id}\n")).collect();
            std::fs::write(dir.join("gen_ids.txt"), ids)?;
        }
        prompt::decode_result(&self.tokenizer, &gen.ids, gen.stop_reason)
    }

    /// Encode `wavs` and decode them `batch` at a time.
    ///
    /// The audio tower and the prefill stay per segment; what is shared is the
    /// decode: `batch` segments fill one [`SlotPool`](crate::decoder::SlotPool),
    /// and every projection reads its weight once for all of them.  The token
    /// streams are the ones the b=1 path produces -- the batch only changes when
    /// a dispatch reaches the GPU (see [`crate::decoder::BatchProjections`]).
    ///
    /// Every stage above the slots fails per item, so one unreadable file, one
    /// unsupported language or one bad prompt costs only its own entry; a failure
    /// that belongs to the slots themselves (no VRAM for them, a lost device) is
    /// retried narrower before it is charged to the items it blocks.
    pub(crate) fn transcribe_specs_inner(
        &mut self,
        specs: &[AudioSpec],
        opts: &TranscribeOptions,
        batch: usize,
        t: &mut BatchTimings,
        ev: &mut dyn BatchEvents,
    ) -> Vec<ItemOutcome> {
        let mut items = Outcomes::new(specs);
        let n = specs.len();

        // Every mel first, then every encoder: the encoder's transformer takes a
        // group as one pass, so it must not be called per segment.
        let mut mels: Vec<Option<(Vec<f32>, usize, usize)>> = (0..n).map(|_| None).collect();
        let mut langs: Vec<Option<String>> = vec![None; n];
        for (i, sp) in specs.iter().enumerate() {
            if ev.should_stop() {
                items.done(i, Err(crate::AsrError::Cancelled), ev);
                continue;
            }
            let want = sp.language.as_deref().or(opts.language.as_deref());
            if let Some(l) = want.map(str::trim).filter(|l| !l.is_empty()) {
                match prompt::resolve_language(l) {
                    Ok(name) => langs[i] = Some(name),
                    Err(e) => {
                        items.done(i, Err(crate::AsrError::InvalidOptions(e.to_string())), ev);
                        continue;
                    }
                }
            }
            let t0 = std::time::Instant::now();
            let loaded: Result<(Vec<f32>, usize, usize)> =
                crate::mel::load_audio_wav(&sp.audio, MEL_SAMPLE_RATE)
                    .map_err(|e| anyhow::anyhow!("{e:#}"))
                    .and_then(|samples| self.mel.extract(&samples));
            t.mel += t0.elapsed();
            match loaded {
                Ok(mel) => mels[i] = Some(mel),
                Err(e) => items.done(i, Err(crate::AsrError::Inference(e)), ev),
            }
        }

        let alive: Vec<usize> = (0..n).filter(|&i| mels[i].is_some()).collect();
        if alive.is_empty() {
            return items.finish(ev);
        }
        let alive_mels: Vec<(Vec<f32>, usize, usize)> = alive
            .iter()
            .map(|&i| mels[i].take().expect("alive means a mel was extracted"))
            .collect();

        let t0 = std::time::Instant::now();
        let embeds = match self.run_encoder_batch(&alive_mels, ev) {
            Ok(Some(e)) => e,
            Ok(None) => {
                for &i in &alive {
                    items.done(i, Err(crate::AsrError::Cancelled), ev);
                }
                return items.finish(ev);
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for &i in &alive {
                    items.done(i, Err(crate::AsrError::Inference(anyhow::anyhow!("{msg}"))), ev);
                }
                return items.finish(ev);
            }
        };
        t.encoder += t0.elapsed();

        let work: Vec<Work> = alive
            .into_iter()
            .zip(embeds)
            .map(|(orig, embeds)| Work { orig, embeds, lang: langs[orig].clone() })
            .collect();
        self.decode_batch_embeds(&work, specs, opts, batch, t, ev, &mut items);
        items.finish(ev)
    }

    /// The decode half of [`Self::transcribe_specs_inner`].
    fn decode_batch_embeds(
        &mut self,
        work: &[Work],
        specs: &[AudioSpec],
        opts: &TranscribeOptions,
        batch: usize,
        t: &mut BatchTimings,
        ev: &mut dyn BatchEvents,
        items: &mut Outcomes,
    ) {
        let hs = self.config.thinker_config.text_config.hidden_size;
        let Some(et) = self.tensors.get("thinker.model.embed_tokens.weight") else {
            for w in work {
                items.done(
                    w.orig,
                    Err(crate::AsrError::Inference(anyhow::anyhow!("missing embed table"))),
                    ev,
                );
            }
            return;
        };

        // Prompt rows for every segment, once: admission below only picks the
        // next one.  A segment whose prompt cannot be built fails alone.
        let mut plans: Vec<(usize, Vec<u8>)> = Vec::with_capacity(work.len());
        let mut jobs = Vec::with_capacity(work.len());
        for w in work {
            let nat = w.embeds.len() / hs;
            let built = prompt::build_prompt(
                &self.tokenizer,
                self.config.thinker_config.audio_start_token_id,
                self.config.thinker_config.audio_token_id,
                self.config.thinker_config.audio_end_token_id,
                nat,
                w.lang.as_deref(),
                &specs[w.orig].context,
                None,
            );
            let (input_ids, asp) = match built {
                Ok(p) => p,
                Err(e) => {
                    items.done(w.orig, Err(crate::AsrError::Inference(e)), ev);
                    continue;
                }
            };
            let mut hidden: Vec<u8> = Vec::with_capacity(input_ids.len() * hs * 2);
            let row = (|hidden: &mut Vec<u8>| -> Result<()> {
                for &id in &input_ids[..asp] {
                    et.append_f16_row_le(id as usize, hs, hidden)?;
                }
                for v in &w.embeds {
                    hidden.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
                }
                for &id in &input_ids[asp + nat..] {
                    et.append_f16_row_le(id as usize, hs, hidden)?;
                }
                anyhow::ensure!(hidden.len() == input_ids.len() * hs * 2, "hidden size");
                Ok(())
            })(&mut hidden);
            match row {
                Ok(()) => {
                    plans.push((input_ids.len(), hidden));
                    jobs.push(DecodeJob {
                        work: w,
                        options: item_options(opts, &specs[w.orig], w.lang.clone()),
                    });
                }
                Err(e) => items.done(w.orig, Err(crate::AsrError::Inference(e)), ev),
            }
        }
        if plans.is_empty() {
            return;
        }
        let ctx = RunCtx { plans: &plans, jobs: &jobs };

        // A batched slot's attention is the decode kernel, which is bounded by
        // `BATCH_SEQ_CAP`; a segment whose prompt plus generation does not fit is
        // decoded by the shipped path instead of failing the whole set, and it is
        // charged to itself if that path fails too.
        let step = crate::decoder::KV_STEP;
        let cap_of = |i: usize| {
            (plans[i].0 + jobs[i].options.max_new_tokens + 8).div_ceil(step) * step
        };
        let (long, batchable): (Vec<usize>, Vec<usize>) =
            (0..plans.len()).partition(|&i| cap_of(i) > crate::decoder::BATCH_SEQ_CAP);
        if std::env::var("QASR_BATCH_DEBUG").is_ok() {
            eprintln!(
                "[batch] segments={} long={} batchable={} max_len_batchable={}",
                plans.len(),
                long.len(),
                batchable.len(),
                batchable.iter().map(|&i| plans[i].0).max().unwrap_or(0)
            );
        }
        if !long.is_empty() {
            let t0 = std::time::Instant::now();
            ctx.decode_sequential(&long, ev, items, |w, opts| self.decode_one(w, opts));
            t.decode += t0.elapsed();
        }

        let mut pending = batchable;
        let mut width = batch.max(1);
        while !pending.is_empty() {
            let t0 = std::time::Instant::now();
            // Fewer than two slots means there is nothing to share a weight read
            // with, so the shipped single-sequence path is the right one (and the
            // same arithmetic) -- and it charges each failure to its own item.
            if width < 2 {
                ctx.decode_sequential(&pending, ev, items, |w, opts| self.decode_one(w, opts));
                t.decode += t0.elapsed();
                break;
            }
            let ended = self.run_batch_attempt(&ctx, &pending, width, t, ev, items);
            t.decode += t0.elapsed();
            match ended {
                Attempt::All => pending.clear(),
                Attempt::Stopped => {
                    for &i in &pending {
                        items.done(ctx.jobs[i].work.orig, Err(crate::AsrError::Cancelled), ev);
                    }
                    pending.clear();
                }
                Attempt::Failed(e) => {
                    // The slots could not hold this group; halving keeps the
                    // items that already finished and re-runs only the rest.
                    // Width 1 is the per-item path above, so this terminates.
                    eprintln!("[batch] width {width} failed ({e:#}); retrying narrower");
                    width = (width / 2).max(1);
                    pending.retain(|&i| !items.is_done(ctx.jobs[i].work.orig));
                }
            }
        }
    }

    /// The shipped single-sequence path for one item, failures included.
    fn decode_one(
        &mut self,
        work: &Work,
        opts: &TranscribeOptions,
    ) -> crate::Result<TranscribeResult> {
        let gen = self
            .generate_from_embeds(&work.embeds, opts.max_new_tokens, opts, None)
            .map_err(|e| crate::AsrError::Inference(anyhow::anyhow!("{e:#}")))?;
        prompt::decode_result(&self.tokenizer, &gen.ids, gen.stop_reason)
            .map_err(|e| crate::AsrError::Inference(anyhow::anyhow!("{e:#}")))
    }

    /// Decode `run` with `width` slots, emitting every segment as it finishes so
    /// a failure partway still leaves the finished ones delivered.
    fn run_batch_attempt(
        &mut self,
        ctx: &RunCtx<'_>,
        run: &[usize],
        width: usize,
        t: &mut BatchTimings,
        ev: &mut dyn BatchEvents,
        items: &mut Outcomes,
    ) -> Attempt {
        use crate::decoder::{BatchProjectionSupport, BatchProjections, WgpuTextDecoder};
        let nslots = width.min(run.len());
        let cap = run
            .iter()
            .map(|&i| {
                (ctx.plans[i].0 + ctx.jobs[i].options.max_new_tokens + 8)
                    .div_ceil(crate::decoder::KV_STEP)
                    * crate::decoder::KV_STEP
            })
            .max()
            .unwrap_or(crate::decoder::KV_STEP);

        let mut slots: Vec<WgpuTextDecoder> = {
            let base = match &self.decoder {
                TextBackend::Gpu(d) => d,
                TextBackend::Cpu(_) => {
                    return Attempt::Failed(anyhow::anyhow!("batch decode needs the GPU decoder"));
                }
            };
            match (0..nslots).map(|_| base.fork_capped(cap)).collect::<Result<Vec<_>>>() {
                Ok(s) => s,
                Err(e) => return Attempt::Failed(e),
            }
        };
        let eos = [ENDOFTEXT_TOKEN_ID as i32, IM_END_TOKEN_ID as i32];
        let mut gen: Vec<Vec<u32>> = vec![Vec::new(); ctx.plans.len()];
        let mut stop: Vec<StopReason> = vec![StopReason::MaxTokens; ctx.plans.len()];
        // Which segment each slot is decoding, if any.
        let mut active: Vec<Option<usize>> = vec![None; nslots];
        let mut frontier = 0usize;

        // Longest prompt first.  The step cost is the weight stream, not the
        // number of live slots, so a batch whose slots finish together is what
        // makes `b` pay; admitting in arrival order leaves the last slots doing
        // short segments alone at full step cost.  Prompt length is the audio
        // token count plus a fixed prefix, i.e. the best predictor of how long a
        // slot will stay busy.
        let order: Vec<usize> = {
            let mut o = run.to_vec();
            o.sort_by_key(|&i| std::cmp::Reverse(ctx.plans[i].0));
            o
        };
        let fill = |slots: &mut [WgpuTextDecoder],
                    active: &mut [Option<usize>],
                    frontier: &mut usize,
                    gen: &mut [Vec<u32>],
                    stop: &mut [StopReason],
                    t: &mut BatchTimings|
         -> Result<()> { fill_slots(slots, active, frontier, ctx.plans, &order, gen, stop, &eos, t) };

        let t0 = std::time::Instant::now();
        if let Err(e) = fill(&mut slots, &mut active, &mut frontier, &mut gen, &mut stop, t) {
            t.decode += t0.elapsed();
            return Attempt::Failed(e);
        }
        if active.iter().any(Option::is_some) {
            // Built once for the whole run: the slots keep their buffers for the
            // entire job, so their bind groups stay valid across admissions.
            let proj = match BatchProjections::support(&slots[0], nslots) {
                BatchProjectionSupport::Available => match BatchProjections::new(&slots) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        t.decode += t0.elapsed();
                        return Attempt::Failed(e);
                    }
                },
                BatchProjectionSupport::TooFewSlots => None,
                BatchProjectionSupport::TooManySlots => {
                    t.decode += t0.elapsed();
                    return Attempt::Failed(anyhow::anyhow!(
                        "batch decode fits at most {} slots; use a smaller --batch",
                        crate::decoder::MAX_BATCH
                    ));
                }
                BatchProjectionSupport::QuantizedWeights => {
                    eprintln!("[batch] W8A8 weights: using the per-slot W8A8 decode step");
                    None
                }
                BatchProjectionSupport::SplitVocabulary => {
                    eprintln!("[batch] this device slices the vocabulary: using per-slot decode");
                    None
                }
                BatchProjectionSupport::NoBindingArrays => {
                    eprintln!(
                        "[batch] wgpu_binding_array unavailable (or QASR_BINDING_ARRAY=0); \
                         falling back to per-slot decode step"
                    );
                    None
                }
            };
            loop {
                if ev.should_stop() {
                    t.decode += t0.elapsed();
                    return Attempt::Stopped;
                }
                let toks: Vec<i32> = if let Some(proj) = &proj {
                    match proj.step(&mut slots) {
                        Ok(toks) => toks,
                        Err(e) => {
                            t.decode += t0.elapsed();
                            return Attempt::Failed(e);
                        }
                    }
                } else {
                    let mut toks = vec![0i32; nslots];
                    for s in 0..nslots {
                        if active[s].is_none() {
                            continue;
                        }
                        match slots[s].step() {
                            Ok(tok) => toks[s] = tok,
                            Err(e) => {
                                t.decode += t0.elapsed();
                                return Attempt::Failed(e);
                            }
                        }
                    }
                    toks
                };
                for s in 0..nslots {
                    let Some(seg) = active[s] else { continue };
                    let tok = toks[s];
                    if eos.contains(&tok) {
                        stop[seg] = StopReason::Eos;
                        active[s] = None;
                    } else if gen[seg].len() >= ctx.jobs[seg].options.max_new_tokens {
                        stop[seg] = StopReason::MaxTokens;
                        active[s] = None;
                    } else {
                        gen[seg].push(tok as u32);
                        slots[s].set_input_token(tok);
                    }
                    if active[s].is_none() {
                        let r = prompt::decode_result(&self.tokenizer, &gen[seg], stop[seg])
                            .map_err(|e| crate::AsrError::Inference(anyhow::anyhow!("{e:#}")));
                        items.done(ctx.jobs[seg].work.orig, r, ev);
                        if let Err(e) =
                            fill(&mut slots, &mut active, &mut frontier, &mut gen, &mut stop, t)
                        {
                            t.decode += t0.elapsed();
                            return Attempt::Failed(e);
                        }
                    }
                }
                if active.iter().all(Option::is_none) {
                    break;
                }
            }
        }
        t.decode += t0.elapsed();
        Attempt::All
    }

    pub(crate) fn generate_from_embeds(
        &mut self,
        audio_embeds: &[f32],
        max_new_tokens: usize,
        opts: &TranscribeOptions,
        stream: Option<&mut dyn FnMut(StreamToken)>,
    ) -> Result<Generation> {
        self.generate_from_embeds_with_prefix(audio_embeds, max_new_tokens, opts, None, stream)
    }

    pub(crate) fn generate_from_embeds_with_prefix(
        &mut self,
        audio_embeds: &[f32],
        max_new_tokens: usize,
        opts: &TranscribeOptions,
        prefix_ids: Option<&[i64]>,
        mut stream: Option<&mut dyn FnMut(StreamToken)>,
    ) -> Result<Generation> {
        let hs = self.config.thinker_config.text_config.hidden_size;
        let nat = audio_embeds.len() / hs;
        let language = opts.forced_language()?;
        let (input_ids, asp) = prompt::build_prompt(
            &self.tokenizer,
            self.config.thinker_config.audio_start_token_id,
            self.config.thinker_config.audio_token_id,
            self.config.thinker_config.audio_end_token_id,
            nat,
            language.as_deref(),
            &opts.context,
            prefix_ids,
        )?;
        let seq_len = input_ids.len();
        let mut profile = if decode_profile::requested() {
            anyhow::ensure!(
                pipelined_decode() && stream.is_none() && opts.dump_states.is_none(),
                "QASR_PROFILE_DECODE requires the pipelined single-file decode, without streaming or a state dump"
            );
            for name in ["QASR_SKIP", "QASR_DUP", "QASR_SPEC_STUDY"] {
                anyhow::ensure!(
                    !std::env::var_os(name).is_some_and(|v| !v.is_empty()),
                    "QASR_PROFILE_DECODE cannot be used with {name}"
                );
            }
            match &self.decoder {
                TextBackend::Gpu(d) => Some(DecodeProfile::new(d.gpu(), seq_len, d.cfg.num_hidden_layers)?),
                TextBackend::Cpu(_) => anyhow::bail!("QASR_PROFILE_DECODE requires a GPU decoder"),
            }
        } else {
            None
        };
        let host_base = profile.as_ref().map(|_| self.decoder.host_ms());
        let mut profiled_steps = 0;
        anyhow::ensure!(
            seq_len + max_new_tokens + 8 <= self.decoder.max_seq(),
            "seq {seq_len} + max_new {max_new_tokens} exceeds decoder max_seq {}",
            self.decoder.max_seq()
        );
        self.decoder.ensure_capacity(seq_len + max_new_tokens + 8);

        let name = "thinker.model.embed_tokens.weight";
        let et = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
        anyhow::ensure!(et.shape.len() == 2 && et.shape[1] == hs, "embed shape {:?}", et.shape);
        let mut hidden_bytes: Vec<u8> = Vec::with_capacity(seq_len * hs * 2);
        for &id in &input_ids[..asp] {
            et.append_f16_row_le(id as usize, hs, &mut hidden_bytes)?;
        }
        for v in audio_embeds {
            hidden_bytes.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
        }
        for &id in &input_ids[asp + nat..] {
            et.append_f16_row_le(id as usize, hs, &mut hidden_bytes)?;
        }
        anyhow::ensure!(hidden_bytes.len() == seq_len * hs * 2, "hidden {} bytes", hidden_bytes.len());

        let t2 = Instant::now();
        let first = self.decoder.prefill(&hidden_bytes, seq_len, 0)?;
        let t_prefill = t2.elapsed();

        // Speculative-decode feasibility study.  Decode is memory-bound: it
        // re-reads every weight for every token, so a batched pass that verifies
        // K drafted positions at once amortises those reads K ways.  Whether that
        // pays depends entirely on how many drafted tokens survive verification,
        // and that can be measured *without* building the batched engine: drive
        // the existing sequential `step()` with the drafted tokens, which gives
        // the model's argmax under exactly the prefix the batched pass would see.
        // Runs only under `QASR_SPEC_STUDY`; the KV it writes above `seq_len` is
        // rewritten by the real decode below, which never reads past its own
        // position, so the transcript is unaffected.
        if let Some(k) = spec_study_k() {
            if let TextBackend::Gpu(gpu_dec) = &mut self.decoder {
                let p0 = gpu_dec.pos;
                study_speculative(gpu_dec, first, k)?;
                gpu_dec.pos = p0;
                gpu_dec.set_input_token(first);
            } else {
                eprintln!("[spec-study] skipped: the CPU text backend has no batched pass");
            }
        }

        let eos = [ENDOFTEXT_TOKEN_ID as i32, IM_END_TOKEN_ID as i32];
        // Arm the per-step state dump here, not earlier: row 0 is the first
        // *decode* step, whose `scratch.h` is the hidden state that predicts
        // generated token 1.  `pos` is the prompt length now, which is what makes
        // `decode_h_base_pos` the right origin.
        if opts.dump_states.is_some() {
            match &mut self.decoder {
                TextBackend::Gpu(d) => d.start_decode_state_dump(max_new_tokens)?,
                TextBackend::Cpu(_) => anyhow::bail!(
                    "dump_states: the per-step hidden states come from the GPU decoder's \
                     scratch buffers; the CPU text backend has no such buffer"
                ),
            }
        }
        let mut generated: Vec<u32> = Vec::new();
        // Stop reason: start from "the ceiling cut it off" and downgrade on
        // every EOS exit below.  Reporting only — no path changes.
        let mut stop_reason = StopReason::MaxTokens;
        let t3 = Instant::now();
        if !eos.contains(&first) {
            generated.push(first as u32);
            if let Some(cb) = stream.as_deref_mut() {
                emit_token(cb, &self.tokenizer, &generated)?;
            }
            let pipelined = pipelined_decode() && stream.is_none();
            if let TextBackend::Gpu(d) = &mut self.decoder {
                if pipelined {
                    // One step in flight.  `record_step` runs while the previous
                    // step is still executing, so the 229-dispatch record -- which
                    // `step` makes the GPU idle through -- is off the critical
                    // path; the token is taken before this step is submitted, so
                    // an EOS drops the recorded step instead of running it (and
                    // has to *stop holding* it -- see `discard_step`).
                    let mut steps = 0usize;
                    let mut done = false;
                    while steps + 1 < max_new_tokens {
                        d.record_step_with_profile(profile.as_mut())?;
                        if steps > 0 {
                            let tok = d.take_token()?;
                            if eos.contains(&tok) {
                                d.discard_step();
                                done = true;
                                break;
                            }
                            generated.push(tok as u32);
                        }
                        let pos = d.pos;
                        d.submit_step()?;
                        if let Some(p) = profile.as_mut() {
                            p.submitted(pos);
                        }
                        steps += 1;
                    }
                    // The last step is in flight and belongs to the transcript:
                    // `for _ in 1..max_new` is `max_new - 1` steps and this is the
                    // `max_new - 1`th.
                    if !done && steps > 0 {
                        let tok = d.take_token()?;
                        if !eos.contains(&tok) {
                            generated.push(tok as u32);
                        } else {
                            // EOS as the very last allowed token: normal end.
                            done = true;
                        }
                    }
                    if done {
                        stop_reason = StopReason::Eos;
                    }
                    profiled_steps = steps;
                } else {
                    for _ in 1..max_new_tokens {
                        let tok = d.step()?;
                        if eos.contains(&tok) {
                            stop_reason = StopReason::Eos;
                            break;
                        }
                        generated.push(tok as u32);
                        if let Some(cb) = stream.as_deref_mut() {
                            emit_token(cb, &self.tokenizer, &generated)?;
                        }
                    }
                }
            } else {
                for _ in 1..max_new_tokens {
                    let tok = self.decoder.step()?;
                    if eos.contains(&tok) {
                        stop_reason = StopReason::Eos;
                        break;
                    }
                    generated.push(tok as u32);
                    if let Some(cb) = stream.as_deref_mut() {
                        emit_token(cb, &self.tokenizer, &generated)?;
                    }
                }
            }
        } else {
            // EOS before the first generated token: nothing to transcribe.
            stop_reason = StopReason::Eos;
        }
        let t_decode = t3.elapsed();
        if let (Some(profile), Some(base), TextBackend::Gpu(d)) = (profile, host_base, &self.decoder) {
            // Map only after the last production token has finished. Do not
            // add report/readback time to the decode or host-submit counters.
            profile.report(
                d.gpu(), d.uses_w8a8(), profiled_steps, t_decode.as_secs_f64() * 1000.0,
                (d.host_submit_ms - base.0, d.host_read_ms - base.1),
            )?;
        }
        if let Some(dir) = opts.dump_states.as_deref() {
            let states = match &mut self.decoder {
                TextBackend::Gpu(d) => d.take_decode_states()?,
                TextBackend::Cpu(_) => None,
            };
            self.write_decode_states(dir, states, &generated, stop_reason, seq_len)?;
        }
        Ok(Generation {
            ids: generated,
            seq_len,
            prefill_ms: t_prefill.as_secs_f64() * 1000.0,
            decode_ms: t_decode.as_secs_f64() * 1000.0,
            stop_reason,
        })
    }

    /// Write one decode run's per-step hidden states, plus the `lm_head` check
    /// that ties row `k` to generated token `k + 1`.
    ///
    /// `states.f16` is the raw dump: `[rows, hidden]`, row `k` = `scratch.h` at
    /// the end of decode step `k`.  `states_norm.f32` is that row after the final
    /// RMSNorm — `x * (1/sqrt(mean(x*x) + eps)) * w`, `w` = `thinker.model.norm.weight`,
    /// `eps` from `config.json` — because the shipped tail fuses that norm into
    /// `bg_gemv_lm_norm` and never materializes it in `final_norm`, so this is the
    /// first place it exists as a buffer.
    ///
    /// The check is the point of the dump: `lm_head` (= the tied
    /// `model.embed_tokens.weight`) run over each normalized row on the host, its
    /// argmax against `gen_ids[k + 1]`.  A row that matches the wrong token means
    /// the copy is off by a step or the norm is not the one the GPU applied, and
    /// the run fails instead of leaving `states.f16` looking trustworthy.
    fn write_decode_states(
        &self,
        dir: &Path,
        states: Option<crate::decoder::DecodeStates>,
        gen: &[u32],
        stop_reason: StopReason,
        seq_len: usize,
    ) -> Result<()> {
        use rayon::prelude::*;
        let tc = &self.config.thinker_config.text_config;
        let hidden = tc.hidden_size;
        let eps = tc.rms_norm_eps as f32;
        let vocab = tc.vocab_size;
        let st = match states {
            Some(s) => s,
            None => anyhow::bail!("dump_states: no state buffer was armed"),
        };
        anyhow::ensure!(st.hidden == hidden, "dump hidden {} != config {hidden}", st.hidden);
        anyhow::ensure!(st.states.len() == st.rows * hidden * 2, "dump byte length");
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("states.f16"), &st.states)?;

        let nw_name = "thinker.model.norm.weight";
        let nw = self.tensors.get(nw_name).ok_or_else(|| anyhow::anyhow!("missing {nw_name}"))?;
        let nw = nw.to_f16_vec()?;
        anyhow::ensure!(nw.len() == hidden, "norm weight {} != {hidden}", nw.len());
        let nw: Vec<f32> = nw.iter().map(|v| v.to_f32()).collect();
        let mut normed = vec![0f32; st.rows * hidden];
        for r in 0..st.rows {
            let src = &st.states[r * hidden * 2..(r + 1) * hidden * 2];
            let dst = &mut normed[r * hidden..(r + 1) * hidden];
            let mut ss = 0f32;
            for (j, dst_j) in dst.iter_mut().enumerate() {
                let x = f16::from_le_bytes([src[2 * j], src[2 * j + 1]]).to_f32();
                *dst_j = x;
                ss += x * x;
            }
            let inv = 1.0f32 / (ss / hidden as f32 + eps).sqrt();
            for (j, v) in dst.iter_mut().enumerate() {
                *v = *v * inv * nw[j];
            }
        }
        let mut bytes = Vec::with_capacity(normed.len() * 4);
        for v in &normed {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dir.join("states_norm.f32"), &bytes)?;

        // `tie_word_embeddings: true` and the decoder binds `embed_tokens` as both
        // the embedding table and `lm_head`, so this is the matrix the GPU used.
        let lm_name = "thinker.model.embed_tokens.weight";
        let lm = self.tensors.get(lm_name).ok_or_else(|| anyhow::anyhow!("missing {lm_name}"))?;
        anyhow::ensure!(
            lm.shape.len() == 2 && lm.shape[0] == vocab && lm.shape[1] == hidden,
            "{lm_name} is {:?}, expected [{vocab}x{hidden}]",
            lm.shape
        );
        anyhow::ensure!(
            matches!(lm.dtype, safetensors::Dtype::F16 | safetensors::Dtype::BF16 | safetensors::Dtype::F32),
            "{lm_name}: unsupported dtype {:?}",
            lm.dtype
        );
        let preds: Vec<u32> = (0..st.rows)
            .into_par_iter()
            .map(|k| lm_head_argmax(lm, &normed[k * hidden..(k + 1) * hidden]))
            .collect();

        // Row `k` pinned the token after row `k`'s own: `gen[0]` comes from the
        // prefill's last row, which is not in this dump.  A run that stopped on an
        // EOS has one more row than differences to check — that row predicted the
        // EOS, and it is reported separately rather than counted here.
        let checked = st.rows.min(gen.len().saturating_sub(1));
        let matched = (0..checked).filter(|&k| preds[k] == gen[k + 1]).count();
        let ratio = if checked == 0 { 0.0 } else { matched as f64 / checked as f64 };
        let last_is_eos = preds.last().map(|&p| {
            p == ENDOFTEXT_TOKEN_ID as u32 || p == IM_END_TOKEN_ID as u32
        });
        let ok = checked > 0 && ratio >= 0.99;
        println!(
            "states: rows={} hidden={} lm_head argmax {matched}/{checked} ({:.4}) last_row_is_eos={}",
            st.rows,
            hidden,
            ratio,
            last_is_eos.map(|b| b.to_string()).unwrap_or_else(|| "n/a".into()),
        );

        std::fs::write(
            dir.join("gen_ids.json"),
            serde_json::to_string(&gen)?,
        )?;
        let weights = weight_files(&self.model_dir)?;
        let meta = serde_json::json!({
            "hidden": hidden,
            "layers": tc.num_hidden_layers,
            "vocab": vocab,
            "stop_reason": match stop_reason {
                StopReason::Eos => "eos",
                StopReason::MaxTokens => "max-tokens",
            },
            "seq_len": seq_len,
            "base_pos": st.base_pos,
            "rows": st.rows,
            "gen_tokens": gen.len(),
            "rms_norm_eps": eps,
            "states_layout": "f16 [rows, hidden], row k = the decode step at base_pos + k, little-endian",
            "lm_head": lm_name,
            "norm_weight": nw_name,
            "weights": weights,
            "self_check": {
                "what": "argmax(lm_head(states_norm[k])) == gen_ids[k + 1]",
                "checked": checked,
                "matched": matched,
                "ratio": ratio,
                "threshold": 0.99,
                "ok": ok,
                "last_row_is_eos": last_is_eos,
            },
        });
        std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
        anyhow::ensure!(
            ok,
            "dump_states: lm_head argmax matched {matched}/{checked} ({ratio:.4}) of the \
             generated tokens, below 0.99 — the states do not line up with gen_ids"
        );
        Ok(())
    }
}

/// `lm_head` row `v` · `x`, in f32, from the checkpoint's own bytes.
///
/// The kernels see f16 weights (bf16 narrowed at load); widening bf16 to f32 is
/// exact, so this reads the same values without a 300 MB f32 copy of the table.
fn weight_row_dot(t: &weights::RawTensor, row: usize, x: &[f32]) -> f32 {
    let cols = x.len();
    let off = row * cols;
    match t.dtype {
        safetensors::Dtype::F16 => {
            let mut a = 0f32;
            for (j, c) in t.data[off * 2..(off + cols) * 2].chunks_exact(2).enumerate() {
                a += f16::from_le_bytes([c[0], c[1]]).to_f32() * x[j];
            }
            a
        }
        safetensors::Dtype::BF16 => {
            let mut a = 0f32;
            for (j, c) in t.data[off * 2..(off + cols) * 2].chunks_exact(2).enumerate() {
                let f = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                a += f * x[j];
            }
            a
        }
        _ => {
            let mut a = 0f32;
            for (j, c) in t.data[off * 4..(off + cols) * 4].chunks_exact(4).enumerate() {
                a += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[j];
            }
            a
        }
    }
}

/// The `vocab`-wide argmax of `lm_head · x` (see [`weight_row_dot`]).
fn lm_head_argmax(t: &weights::RawTensor, x: &[f32]) -> u32 {
    let vocab = t.shape[0];
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for v in 0..vocab {
        let s = weight_row_dot(t, v, x);
        if s > best_score {
            best_score = s;
            best = v;
        }
    }
    best as u32
}

/// The checkpoint's safetensors shards with their size and mtime — the
/// fingerprint `meta.json` records so a dump can be traced to the weights that
/// produced it without hashing 1.5 GB.
fn weight_files(model_dir: &Path) -> Result<serde_json::Value> {
    use std::time::UNIX_EPOCH;
    let mut files = Vec::new();
    for e in std::fs::read_dir(model_dir)? {
        let e = e?;
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("safetensors") {
            continue;
        }
        let md = e.metadata()?;
        let modified = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        files.push(serde_json::json!({
            "name": p.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
            "bytes": md.len(),
            "mtime_unix": modified,
        }));
    }
    files.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Ok(serde_json::json!({
        "model_dir": model_dir.display().to_string(),
        "files": files,
    }))
}

pub(crate) struct Generation {
    pub ids: Vec<u32>,
    pub seq_len: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// Why the loop stopped (see [`StopReason`]); observational.
    pub stop_reason: StopReason,
}

/// `QASR_SPEC_STUDY=<K>`: run the speculative-decode feasibility study at block
/// width `K` after the prompt prefill.  Unset (or < 2) disables it.
fn spec_study_k() -> Option<usize> {
    std::env::var("QASR_SPEC_STUDY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|k| (2..=64).contains(k))
}

/// Run the decode loop as a one-deep pipeline -- record step `k+1` while step `k`
/// executes, then take step `k`'s token, then submit -- instead of the serial
/// `step()` that makes the GPU wait out each step's recording (the cost
/// `QASR_RECORD_PAD` prices).  **Default on** (r34); `QASR_DEC_PIPE=0` restores
/// the serial loop, which is also what the streaming path uses unconditionally,
/// because a callback wants a token the moment it exists.
///
/// The first version of this held the `CommandEncoder` and finished it in
/// `submit_step`, which left the buffer's validation on the critical side of the
/// await and was worth only -15 ms of a 2586 ms decode (1.7B: +3 ms).  With
/// `record_step` holding the *finished* `CommandBuffer` the same interleaved A/B,
/// three reps, both arms MATCH, reads:
///
/// | fixture | pipe off | pipe on | delta |
/// |---|---|---|---|
/// | 0.6B / 90 s_en | 2597 | **2499** | -98 ms, **-3.8%** |
/// | 1.7B / 90 s_en | 5121 | **5000** | -121 ms, **-2.4%** |
///
/// i.e. -0.31 and -0.39 ms/token, and the two halves move together: `submit`
/// -105/-123 and `read` -102/-121, because the record now runs under the previous
/// step's execution instead of in front of it.
fn pipelined_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("QASR_DEC_PIPE").unwrap_or_default().as_str(),
            "0" | "off" | "false"
        )
    })
}

/// How many drafted tokens survive one verification pass, measured.
///
/// A batched verification pass would run the `K`-token block in one forward pass
/// and accept the longest drafted prefix the model agrees with.  This drives the
/// existing sequential `step()` instead: feeding drafted token `g_i` at position
/// `p+i` returns the model's argmax *at* `p+i`, i.e. its token for `p+i+1` given
/// the drafted prefix `g_0..g_i` — which for a causal model is exactly what the
/// batched pass computes for row `i+1`.  So the accept length measured here is
/// the accept length the batched engine would get, at the same arithmetic.
///
/// Two draft sources are tried, neither needing a second model:
/// `repeat` re-guesses the last accepted token for the whole block, `shift`
/// reuses the previous pass's own outputs (the Jacobi/lookahead iterate).
fn study_speculative(
    dec: &mut WgpuTextDecoder,
    first: i32,
    k_max: usize,
) -> Result<()> {
    let blocks: usize = std::env::var("QASR_SPEC_STUDY_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let p0 = dec.pos;
    let mut ks = vec![k_max];
    if k_max >= 4 {
        ks.push(k_max / 2);
    }
    if k_max >= 8 {
        ks.push(2);
    }
    ks.sort_unstable();
    ks.dedup();
    eprintln!(
        "[spec-study] prompt={p0} blocks={blocks} ks={ks:?} (sequential simulation; \
         pass cost is K sequential steps here, not the batched cost)"
    );

    // Self-test: a plain greedy walk through this same feed-token-then-step path
    // must reproduce the decode's own token stream.  If it does not, the
    // harness is lying and every number below is noise.
    {
        let n = 16.min(64);
        let mut t = first;
        let mut walk: Vec<i32> = Vec::with_capacity(n);
        for i in 0..n {
            dec.pos = p0 + i;
            dec.set_input_token(t);
            t = dec.step()?;
            walk.push(t);
        }
        let shown: Vec<String> = walk.iter().map(|v| v.to_string()).collect();
        eprintln!("[spec-study] greedy walk (must equal decode's tokens): {}", shown.join(" "));
    }
    eprintln!(
        "{:>3} {:>7} {:>7} {:>7} {:>9} {:>8}   advance histogram (1..=K)",
        "K", "mode", "passes", "tokens", "tok/pass", "vs 1.0"
    );
    for &k in &ks {
        for mode in ["repeat", "shift"] {
            let r = study_one(dec, p0, first, k, blocks, mode)?;
            let per_pass = r.tokens as f64 / r.passes as f64;
            let hist: Vec<String> = (1..=k.min(r.hist.len().saturating_sub(1)))
                .map(|i| format!("{}", r.hist[i]))
                .collect();
            eprintln!(
                "{:>3} {:>7} {:>7} {:>7} {:>9.3} {:>8.2}x   {}",
                k,
                mode,
                r.passes,
                r.tokens,
                per_pass,
                per_pass,
                hist.join(" ")
            );
        }
    }
    eprintln!(
        "[spec-study] tok/pass is the whole result: effective ms/token = \
         batched_pass_cost(K) / tok_per_pass, against 8.1 ms/token sequential."
    );
    Ok(())
}

struct StudyResult {
    passes: usize,
    tokens: usize,
    hist: Vec<usize>,
}

fn study_one(
    dec: &mut WgpuTextDecoder,
    p0: usize,
    first: i32,
    k: usize,
    blocks: usize,
    mode: &str,
) -> Result<StudyResult> {
    dec.pos = p0;
    dec.set_input_token(first);
    // Model's token at the position before the block start; `first` is the
    // argmax the prefill produced at `p0`, i.e. the token at `p0` itself.
    let mut prev = first;
    let mut p = p0;
    let mut carry: Vec<i32> = Vec::new();
    let mut passes = 0usize;
    let mut tokens = 0usize;
    let mut hist = vec![0usize; k + 2];

    for _ in 0..blocks {
        // Position `p` already has a known token (`prev`): the batched pass would
        // feed it as row 0 and only speculate rows 1..K-1.  So the draft covers
        // positions p+1..p+K-1 and a pass gains `j` tokens where `j` is the first
        // row whose draft the model rejects (j == K when none is rejected: K-1
        // confirmed plus the one the model hands back at the end).
        let mut guess: Vec<i32> = vec![prev; k];
        guess[0] = prev;
        if mode == "shift" {
            for i in 1..k {
                if i - 1 < carry.len() {
                    guess[i] = carry[i - 1];
                }
            }
        }

        // Feed the block and collect the model's argmax per position.
        let mut o = vec![0i32; k];
        for (i, g) in guess.iter().enumerate() {
            dec.pos = p + i;
            dec.set_input_token(*g);
            o[i] = dec.step()?;
        }

        // `o[i]` is the model's token at `p+i+1` given `guess[0..=i]`, so draft
        // `guess[i]` for position `p+i` is confirmed by `o[i-1]`.
        let mut j = k;
        for i in 1..k {
            if guess[i] != o[i - 1] {
                j = i;
                break;
            }
        }
        let adv = j; // 1..=k tokens gained this pass
        if passes < 6 && std::env::var("QASR_SPEC_STUDY_TRACE").is_ok() {
            eprintln!(
                "    trace k={k} {mode} blk#{passes} p={p} prev={prev} guess=[{}] o=[{}] j={j} adv={adv}",
                guess.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
                o.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
            );
        }
        passes += 1;
        tokens += adv;
        hist[adv.min(k)] += 1;

        // The new block starts at `p + adv`; `o[i]` is the model's token at
        // `p+i+1`, so `o[adv-1]` is the token at the new block start and
        // `o[adv..]` are the pass's own outputs for the positions after it.
        prev = o[adv - 1];
        carry = if adv < k { o[adv..].to_vec() } else { Vec::new() };
        p += adv;
        if p + k > p0 + 4096 {
            break;
        }
    }
    Ok(StudyResult { passes, tokens, hist })
}

fn write_f32_dump(dir: &Path, name: &str, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join(name), bytes)?;
    Ok(())
}

fn print_embed_diff(cpu: &[f32], gpu: &[f32], mel_frames: usize) {
    if cpu.len() != gpu.len() {
        eprintln!(
            "encoder compare: LENGTH MISMATCH cpu {} vs gpu {} (mel {mel_frames} frames)",
            cpu.len(),
            gpu.len()
        );
        return;
    }
    let n = cpu.len();
    let mut max_abs = 0.0f32;
    let mut rms = 0.0f64;
    let mut max_rel = 0.0f32;
    let mut over = 0usize;
    for i in 0..n {
        let d = (cpu[i] - gpu[i]).abs();
        max_abs = max_abs.max(d);
        rms += (d as f64) * (d as f64);
        let tol = 0.0625 + cpu[i].abs() * (1.0 / 512.0);
        if d > tol {
            over += 1;
        }
        max_rel = max_rel.max(d / (cpu[i].abs() + 1e-6));
    }
    rms = (rms / n as f64).sqrt();
    eprintln!(
        "encoder compare: {n} elements, max|d| {max_abs:.5}, rms {rms:.6}, max_rel {max_rel:.4}, \
         outside 0.0625+|x|*2^-9: {over}"
    );
}

#[cfg(test)]
mod outcomes_tests {
    use super::*;

    fn spec(audio: &str) -> AudioSpec {
        AudioSpec {
            audio: std::path::PathBuf::from(audio),
            language: None,
            context: String::new(),
            max_new_tokens: 16,
        }
    }

    #[derive(Default)]
    struct Recorder {
        seen: Vec<(usize, bool)>,
    }

    impl BatchEvents for Recorder {
        fn on_item(&mut self, index: usize, result: &crate::Result<TranscribeResult>) {
            self.seen.push((index, result.is_ok()));
        }
    }

    fn ok_result() -> crate::Result<TranscribeResult> {
        Ok(TranscribeResult {
            text: "x".to_string(),
            language: "English".to_string(),
            raw_output: "x".to_string(),
            stop_reason: StopReason::Eos,
        })
    }

    #[test]
    fn one_failure_does_not_drop_the_others() {
        let specs = vec![spec("a.wav"), spec("b.wav"), spec("c.wav")];
        let mut items = Outcomes::new(&specs);
        let mut rec = Recorder::default();
        items.done(0, ok_result(), &mut rec);
        items.done(
            1,
            Err(crate::AsrError::InvalidOptions("unsupported language".to_string())),
            &mut rec,
        );
        items.done(2, ok_result(), &mut rec);
        let out = items.finish(&mut rec);

        assert_eq!(out.len(), 3);
        assert!(out[0].result.is_ok());
        assert!(out[1].result.is_err(), "the bad item keeps its own error");
        assert!(out[2].result.is_ok(), "a failure in the middle must not cost c");
        assert_eq!(out[1].audio, std::path::PathBuf::from("b.wav"));
        assert_eq!(rec.seen, vec![(0, true), (1, false), (2, true)]);
    }

    #[test]
    fn sequential_decode_keeps_sparse_inputs_and_options_together() {
        // Input 0 failed to load; 2 made it through the encoder but not the prompt.
        let specs = [spec("bad.wav"), spec("a.wav"), spec("bad-prompt.wav"), spec("b.wav")];
        let mut items = Outcomes::new(&specs);
        let mut rec = Recorder::default();
        items.done(0, Err(not_decoded()), &mut rec);
        items.done(2, Err(not_decoded()), &mut rec);
        let work = [1, 2, 3].map(|orig| Work {
            orig,
            embeds: vec![orig as f32],
            lang: None,
        });
        let jobs = [0, 2].map(|i| DecodeJob {
            work: &work[i],
            options: TranscribeOptions::default().with_max_new_tokens(10 + work[i].orig),
        });
        let plans = [(1, vec![]), (1, vec![])];
        let ctx = RunCtx { plans: &plans, jobs: &jobs };

        // Retry a subset in a different order from the original manifest.
        ctx.decode_sequential(&[1, 0], &mut rec, &mut items, |w, opts| {
            let mut result = ok_result()?;
            result.text = format!("{}:{}", w.embeds[0], opts.max_new_tokens);
            Ok(result)
        });
        let out = items.finish(&mut rec);
        assert_eq!(rec.seen, [(0, false), (2, false), (3, true), (1, true)]);
        assert_eq!(out[1].result.as_ref().unwrap().text, "1:11");
        assert_eq!(out[3].result.as_ref().unwrap().text, "3:13");
    }

    #[test]
    fn an_unfinished_item_is_an_error_not_a_panic() {
        let specs = vec![spec("a.wav"), spec("b.wav")];
        let mut items = Outcomes::new(&specs);
        let mut rec = Recorder::default();
        items.done(0, ok_result(), &mut rec);
        let out = items.finish(&mut rec);
        assert!(out[0].result.is_ok());
        assert!(matches!(out[1].result, Err(crate::AsrError::Inference(_))));
        assert_eq!(rec.seen, vec![(0, true), (1, false)]);
    }

    #[test]
    fn an_item_is_reported_once_even_if_it_finishes_twice() {
        let specs = vec![spec("a.wav")];
        let mut items = Outcomes::new(&specs);
        let mut rec = Recorder::default();
        items.done(0, ok_result(), &mut rec);
        items.done(0, Err(crate::AsrError::Cancelled), &mut rec);
        let out = items.finish(&mut rec);
        assert!(out[0].result.is_ok(), "a retry must not overwrite a transcript");
        assert_eq!(rec.seen, vec![(0, true)]);
    }

    #[test]
    fn stopping_charges_the_remaining_items_and_keeps_the_finished_ones() {
        let specs = vec![spec("a.wav"), spec("b.wav")];
        let mut items = Outcomes::new(&specs);
        let mut rec = Recorder::default();
        items.done(0, ok_result(), &mut rec);
        items.done(1, Err(crate::AsrError::Cancelled), &mut rec);
        let out = items.finish(&mut rec);
        assert!(out[0].result.is_ok());
        assert!(matches!(out[1].result, Err(crate::AsrError::Cancelled)));
    }

    #[test]
    fn an_item_only_has_to_fill_in_what_it_overrides() {
        let call = TranscribeOptions::default()
            .with_language("English")
            .with_context("Vocabulary: Quilter")
            .with_max_new_tokens(512);
        let plain = spec("a.wav");
        let mut o = item_options(&call, &plain, Some("Chinese".to_string()));
        assert_eq!(o.context, "Vocabulary: Quilter", "empty context falls back");
        assert_eq!(o.language.as_deref(), Some("Chinese"), "resolved language wins");
        assert_eq!(o.max_new_tokens, 16, "the item's cap wins");

        let mut own = plain.clone();
        own.context = "own".to_string();
        o = item_options(&call, &own, None);
        assert_eq!(o.context, "own");
        assert_eq!(o.language, None, "a None language is not a silent English");
    }
}

#[cfg(test)]
mod state_dump_tests {
    use super::*;
    use bytes::Bytes;
    use safetensors::Dtype;

    /// `2 x 4` weight whose row 1 is the one that aligns with `x = [1,0,0,0]`.
    fn tensor(dtype: Dtype) -> weights::RawTensor {
        let v = [[0f32, 0., 0., 0.], [2., 0., 0., 0.]];
        let mut data = Vec::new();
        for row in v {
            for x in row {
                match dtype {
                    Dtype::F16 => data.extend_from_slice(&f16::from_f32(x).to_le_bytes()),
                    Dtype::BF16 => {
                        data.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
                    }
                    _ => data.extend_from_slice(&x.to_le_bytes()),
                }
            }
        }
        weights::RawTensor { data: Bytes::from(data), shape: vec![2, 4], dtype }
    }

    /// The host `lm_head` check the dump is gated on: row `v`'s dot with `x`,
    /// and the argmax over those dots, for every dtype a checkpoint can be in.
    #[test]
    fn host_lm_head_dot_and_argmax_read_each_checkpoint_dtype() {
        let x = [1f32, 0., 0., 0.];
        for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            let t = tensor(dtype);
            assert_eq!(weight_row_dot(&t, 0, &x), 0.0, "{dtype:?} row 0");
            assert_eq!(weight_row_dot(&t, 1, &x), 2.0, "{dtype:?} row 1");
            assert_eq!(lm_head_argmax(&t, &x), 1, "{dtype:?} argmax");
        }
    }
}
