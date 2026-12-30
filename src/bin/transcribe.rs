use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use qwen3_asr_wgpu::{
    diagnostics, AsrInference, AudioSpec, Backend, DeviceSelector, EncoderBackend, ItemOutcome,
    TranscribeOptions,
};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// `auto` may fall back. `cpu` is the host. `gpu` and any other spec require
/// that device. `--cpu-enc` keeps the host audio tower and still obeys the
/// same device policy for the text decoder.
fn load_asr(model: &std::path::Path, spec: &str, cpu_enc: bool) -> Result<AsrInference> {
    if spec.eq_ignore_ascii_case("cpu") {
        return Ok(AsrInference::load(model, Backend::Cpu)?);
    }
    if cpu_enc {
        let (selector, allow_fallback) = if spec.eq_ignore_ascii_case("auto") {
            (DeviceSelector::Auto, true)
        } else if spec.eq_ignore_ascii_case("gpu") {
            (DeviceSelector::Auto, false)
        } else {
            (DeviceSelector::parse(spec)?, false)
        };
        return Ok(AsrInference::load_with_fallback(
            model,
            selector,
            EncoderBackend::Cpu,
            allow_fallback,
        )?);
    }
    if spec.eq_ignore_ascii_case("auto") {
        return Ok(AsrInference::load(model, Backend::Auto)?);
    }
    if spec.eq_ignore_ascii_case("gpu") {
        return Ok(AsrInference::load(model, Backend::Gpu)?);
    }
    Ok(AsrInference::load_on(model, DeviceSelector::parse(spec)?)?)
}

fn required(args: &[String], name: &str, env: &str) -> Result<String> {
    arg(args, name)
        .or_else(|| std::env::var(env).ok().filter(|s| !s.is_empty()))
        .ok_or_else(|| anyhow::anyhow!("{name} is required (or set {env})"))
}


/// Every `--wav` value: variadic (a list) and repeatable, so both
/// `--wav a.wav b.wav` and `--wav a.wav --wav b.wav` work.
fn collect_wavs(args: &[String]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--wav" {
            let mut j = i + 1;
            while j < args.len() && !args[j].starts_with("--") {
                out.push(PathBuf::from(&args[j]));
                j += 1;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// One manifest line.  `audio` is required; the rest fall back to the command
/// line, so `--lang`/`--prompt`/`--max-new` still mean "for every item".
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestLine {
    audio: PathBuf,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    context: Option<String>,
    #[serde(default)]
    max_new: Option<usize>,
}

/// Read a JSONL manifest into specs, resolving relative paths against the
/// manifest's own directory and rejecting unknown fields so a typo is an error
/// rather than a silently ignored setting.
fn load_manifest(
    path: &std::path::Path,
    default_lang: Option<&str>,
    default_ctx: &str,
    default_max_new: usize,
) -> Result<Vec<AudioSpec>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let mut out = Vec::new();
    for (no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut de = serde_json::Deserializer::from_str(line);
        let item: ManifestLine = serde::Deserialize::deserialize(&mut de)
            .map_err(|e| anyhow::anyhow!("{}:{}: {e}", path.display(), no + 1))?;
        de.end()
            .map_err(|e| anyhow::anyhow!("{}:{}: {e}", path.display(), no + 1))?;
        let audio = if item.audio.is_absolute() { item.audio } else { base.join(&item.audio) };
        anyhow::ensure!(
            audio.is_file(),
            "{}:{}: audio not found: {}",
            path.display(),
            no + 1,
            audio.display()
        );
        out.push(AudioSpec {
            audio,
            language: item.language.or(item.lang).or_else(|| default_lang.map(str::to_string)),
            context: item
                .prompt
                .or(item.context)
                .unwrap_or_else(|| default_ctx.to_string()),
            max_new_tokens: item.max_new.unwrap_or(default_max_new),
        });
    }
    anyhow::ensure!(!out.is_empty(), "{}: no items", path.display());
    Ok(out)
}

/// The list half: one call, one transcript per item, in input order.
///
/// An item that fails is printed to stderr and left out of `--out`; the items
/// that succeeded are still written.  The exit code is the count-independent
/// "something failed" signal, so a script can tell the difference.
fn run_list(
    asr: &AsrInference,
    opts: &TranscribeOptions,
    specs: &[AudioSpec],
    batch: usize,
    compare: bool,
    timings: bool,
    out_path: Option<&std::path::Path>,
    jsonl: bool,
) -> Result<()> {
    let mut audio = 0.0f64;
    for sp in specs {
        if let Ok(rd) = hound::WavReader::open(&sp.audio) {
            audio += rd.duration() as f64 / rd.spec().sample_rate as f64;
        }
    }
    let t = Instant::now();
    let (items, ph) = asr.transcribe_specs_timed(specs, opts, batch);
    let secs = t.elapsed().as_secs_f64();
    if timings {
        println!(
            "phases  mel={:.2}s encoder={:.2}s prefill={:.2}s decode={:.2}s",
            ph.mel.as_secs_f64(),
            ph.encoder.as_secs_f64(),
            ph.prefill.as_secs_f64(),
            ph.decode.as_secs_f64()
        );
    }
    let ok: Vec<&ItemOutcome> = items.iter().filter(|i| i.result.is_ok()).collect();
    let bad: Vec<&ItemOutcome> = items.iter().filter(|i| i.result.is_err()).collect();
    println!(
        "batch={batch} files={} ok={} failed={} audio={audio:.1}s elapsed={secs:.2}s RTFx={:.2}",
        specs.len(),
        ok.len(),
        bad.len(),
        audio / secs
    );
    for item in &bad {
        let e = item.result.as_ref().err().expect("filtered to errors");
        eprintln!("failed  {}: {e}", item.audio.display());
    }
    if !jsonl {
        for item in &ok {
            let text = item.result.as_ref().expect("filtered to ok");
            println!(
                "  {} : {}",
                item.audio.display(),
                text.text.chars().take(40).collect::<String>()
            );
        }
    }
    if let Some(p) = out_path {
        let body = if jsonl {
            let mut v = String::new();
            for item in &items {
                let value = match &item.result {
                    Ok(r) => {
                        let stop = match r.stop_reason {
                            qwen3_asr_wgpu::StopReason::Eos => "eos",
                            qwen3_asr_wgpu::StopReason::MaxTokens => "max-tokens",
                        };
                        serde_json::json!({
                            "audio": item.audio.display().to_string(),
                            "language": r.language,
                            "stop": stop,
                            "text": r.text,
                        })
                    }
                    Err(e) => serde_json::json!({
                        "audio": item.audio.display().to_string(),
                        "error": e.to_string(),
                    }),
                };
                v.push_str(&value.to_string());
                v.push(NL);
            }
            v
        } else {
            let mut v: String = ok
                .iter()
                .map(|i| i.result.as_ref().expect("filtered to ok").text.as_str())
                .collect::<Vec<_>>()
                .join(&NL.to_string());
            v.push(NL);
            v
        };
        std::fs::write(p, body).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?;
    }
    if compare {
        // The batched path's own gate: the same list at `--batch 1` has to match
        // segment by segment, or a "faster" run changed a transcript.  Items that
        // failed on either side are not comparable and are counted separately.
        let (one, _) = asr.transcribe_specs_timed(specs, opts, 1);
        let mut bad_diff = 0usize;
        let mut compared = 0usize;
        for (a, b) in one.iter().zip(items.iter()) {
            let (Ok(a), Ok(b)) = (&a.result, &b.result) else { continue };
            compared += 1;
            if a.text != b.text {
                bad_diff += 1;
                println!("  DIFF {}", a.text.chars().take(40).collect::<String>());
                println!("   vs {}", b.text.chars().take(40).collect::<String>());
            }
        }
        println!(
            "vs b=1: {bad_diff} of {compared} comparable segments differ{}",
            if bad_diff == 0 { ", transcripts identical" } else { "" }
        );
        if bad_diff > 0 {
            std::process::exit(1);
        }
    }
    if !bad.is_empty() {
        return Err(anyhow::anyhow!(
            "{} of {} items failed",
            bad.len(),
            items.len()
        ));
    }
    Ok(())
}

const NL: char = '\n';

#[allow(dead_code)] // also compiled as a module by the `transcribe_batch` shim
fn main() -> Result<()> {
    run(std::env::args().collect())
}

/// The whole CLI as a function, so `transcribe_batch` can forward to it.
pub fn run(args: Vec<String>) -> Result<()> {
    // These two answer without a model, so they run before the paths are
    // required — `transcribe --list-devices` on a fresh machine is the first
    // thing anyone types.
    if flag(&args, "--languages") {
        println!("{}", qwen3_asr_wgpu::supported_languages().join(", "));
        return Ok(());
    }
    if flag(&args, "--list-devices") || flag(&args, "--devices") {
        println!("runtimes are the axis; the vendor is information (a card is reachable");
        println!("through several runtimes and those are different code paths).\n");
        for t in AsrInference::device_targets() {
            println!("{}", t.describe());
        }
        println!("* {:<10} host backend: CPU audio tower + CPU text decoder (--cpu-dec)", "cpu");
        return Ok(());
    }
    let model = PathBuf::from(required(&args, "--model", "QASR_MODEL")?);
    // Inputs: `--manifest items.jsonl`, or `--wav a.wav [b.wav ...]`.  One wav
    // keeps the single-file behaviour byte for byte; more than one (or a
    // manifest) goes through the list path.
    let manifest = arg(&args, "--manifest");
    let wavs = collect_wavs(&args);
    anyhow::ensure!(
        manifest.is_some() || !wavs.is_empty(),
        "--wav <file...> or --manifest <jsonl> is required"
    );
    anyhow::ensure!(
        !(manifest.is_some() && !wavs.is_empty()),
        "give either --manifest or --wav, not both"
    );
    let list_mode = manifest.is_some() || wavs.len() > 1;
    if std::env::var_os("QASR_PROFILE_DECODE").is_some_and(|v| v == "1") {
        let special = ["--stream", "--tokens", "--session", "--compare-enc", "--diag-enc",
            "--dump-states", "--mel", "--embeds", "--cpu-dec"];
        anyhow::ensure!(
            !list_mode && !special.iter().any(|f| flag(&args, f)),
            "QASR_PROFILE_DECODE requires one ordinary --wav run on a GPU"
        );
    }
    let wav = wavs
        .first()
        .cloned()
        .or_else(|| std::env::var("QASR_WAV").ok().filter(|s| !s.is_empty()).map(PathBuf::from))
        .unwrap_or_default();
    // `--cpu-dec` is the whole host path. Otherwise `auto` may fall back,
    // `gpu` must open a GPU, and a runtime or name is that adapter or an error.
    let spec = if flag(&args, "--cpu-dec") {
        "cpu".to_string()
    } else {
        arg(&args, "--device")
            .or_else(|| arg(&args, "--adapter"))
            .or_else(|| std::env::var("QASR_DEVICE").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "auto".to_string())
    };
    // The library's default (`TranscribeOptions::default()`), not a number of its
    // own: a CLI default lower than the library's silently truncates audio the
    // library path would finish (a 4-minute clip is ~1036 tokens).
    let max_new: usize = arg(&args, "--max-new")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| TranscribeOptions::default().max_new_tokens);
    let cpu_enc = flag(&args, "--cpu-enc");

    println!("model: {}", model.display());
    if let Some(m) = &manifest {
        println!("manifest: {m}");
    } else if list_mode {
        println!("inputs: {} file(s)", wavs.len());
    }
    if !list_mode {
        println!("wav:   {}", wav.display());
    }
    let t_load = Instant::now();
    let asr = load_asr(&model, &spec, cpu_enc)?;
    println!(
        "loaded in {:.1}s (audio tower: {})",
        t_load.elapsed().as_secs_f64(),
        if asr.gpu_encoder_active() { "gpu" } else { "cpu" }
    );

    let batch: usize = arg(&args, "--batch").and_then(|v| v.parse().ok()).unwrap_or(1);
    let segment_sec: f32 = arg(&args, "--segment-sec")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let search_sec: f32 = arg(&args, "--search-sec")
        .and_then(|v| v.parse().ok())
        .unwrap_or(5.0);
    let compact_silence = flag(&args, "--compact-silence");
    let past_text = flag(&args, "--past-text");
    let out_path = arg(&args, "--out").map(PathBuf::from);
    let jsonl = arg(&args, "--out-format").map(|f| f.eq_ignore_ascii_case("jsonl")).unwrap_or(false);
    let want_compare = flag(&args, "--compare");
    let want_timings = flag(&args, "--timings");
    if list_mode {
        for f in ["--stream", "--session", "--tokens", "--mel", "--embeds", "--diag-enc",
                  "--baseline", "--compare-enc", "--dump-states"] {
            anyhow::ensure!(
                !flag(&args, f),
                "{f} is a single-file mode; give it one --wav"
            );
        }
        let default_lang = arg(&args, "--language").or_else(|| arg(&args, "--lang"));
        let default_ctx = arg(&args, "--prompt")
            .or_else(|| arg(&args, "--context"))
            .unwrap_or_default();
        let specs = match &manifest {
            Some(m) => load_manifest(std::path::Path::new(m), default_lang.as_deref(),
                                     &default_ctx, max_new)?,
            None => wavs
                .iter()
                .map(|w| AudioSpec {
                    audio: w.clone(),
                    language: default_lang.clone(),
                    context: default_ctx.clone(),
                    max_new_tokens: max_new,
                })
                .collect(),
        };
        // The list's shared defaults: the per-item specs already carry the
        // resolved language/context, so only the knobs that stay global (here:
        // nothing yet, but the options are what `--compare` reruns with) ride on
        // this struct.
        let mut opts = TranscribeOptions::default().with_max_new_tokens(max_new);
        if let Some(l) = default_lang.as_deref() {
            opts = opts.with_language(l);
        }
        opts = opts.with_context(&default_ctx);
        return run_list(
            &asr, &opts, &specs, batch.max(1), want_compare, want_timings,
            out_path.as_deref(), jsonl,
        );
    }
    if (batch > 1 || want_compare) && segment_sec <= 0.0 {
        eprintln!(
            "{}",
            "note: --batch/--compare need a list (two or more --wav, or --manifest) or --segment-sec; running the single-file path"
        );
    }
    let mut opts = TranscribeOptions::default().with_max_new_tokens(max_new);
    // Official name first: transformers `apply_transcription_request(prompt=…)`
    // and the chat-template system message; `--context` is the qwen-asr
    // package's `transcribe(context=…)` spelling for the same slot.
    opts.context = arg(&args, "--prompt")
        .or_else(|| arg(&args, "--context"))
        .unwrap_or_default();
    opts.language = arg(&args, "--language").or_else(|| arg(&args, "--lang"));
    // `--dump-states <dir>`: the decoder's per-step last-layer hidden states and
    // the host `lm_head` check that ties row `k` to generated token `k + 1`.  One
    // buffer copy per step, no extra dispatch — the transcript is the same one.
    if let Some(d) = arg(&args, "--dump-states") {
        opts = opts.with_dump_states(PathBuf::from(d));
    }
    let dump = arg(&args, "--dump").map(PathBuf::from);
    let compare_enc = flag(&args, "--compare-enc");
    if flag(&args, "--diag-enc") {
        if let Some(mel_path) = arg(&args, "--mel") {
            let raw = std::fs::read(&mel_path)?;
            let mel: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let n_mels = 128usize;
            let n_frames = mel.len() / n_mels;
            println!("diag from mel: {n_mels}x{n_frames}");
            diagnostics::diagnose_encoder_mel(&asr, &mel, n_mels, n_frames)?;
        } else {
            diagnostics::diagnose_encoder(&asr, &wav)?;
        }
        return Ok(());
    }
    let t0 = Instant::now();
    let r = if let Some(mel_path) = arg(&args, "--mel") {
        let raw = std::fs::read(&mel_path)?;
        anyhow::ensure!(raw.len() % 4 == 0, "mel not f32");
        let mel: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let n_mels = 128usize;
        anyhow::ensure!(mel.len() % n_mels == 0, "mel length");
        let n_frames = mel.len() / n_mels;
        println!("mel: {n_mels}x{n_frames} from {mel_path}");
        diagnostics::transcribe_from_mel(
            &asr, &mel, n_mels, n_frames, &opts, dump.as_deref(), compare_enc,
        )?
    } else if let Some(embeds_path) = arg(&args, "--embeds") {
        let raw = std::fs::read(&embeds_path)?;
        anyhow::ensure!(raw.len() % 4 == 0, "embeds not f32");
        let embeds: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        println!("embeds: {} from {embeds_path}", embeds.len());
        diagnostics::transcribe_from_embeds(&asr, &embeds, &opts, dump.as_deref())?
    } else if flag(&args, "--session") {
        let samples = qwen3_asr_wgpu::load_audio_wav(&wav, 16_000)?;
        let mut sess = asr.create_buffered_session(opts.clone())?;
        let chunk = 16_000;
        for part in samples.chunks(chunk) {
            sess.push_samples(part)?;
        }
        println!("session encoded {} tokens", sess.encoded_tokens());
        sess.flush()?
    } else if flag(&args, "--tokens") {
        let mut shown = 0usize;
        diagnostics::transcribe_with_dump_streaming(
            &asr,
            &wav,
            &opts,
            dump.as_deref(),
            compare_enc,
            |t| {
                if t.text_so_far.len() > shown {
                    eprint!("{}", &t.text_so_far[shown..]);
                    shown = t.text_so_far.len();
                }
            },
        )?
    } else if flag(&args, "--stream") {
        let samples = qwen3_asr_wgpu::load_audio_wav(&wav, 16_000)?;
        let mut shown = 0usize;
        let mut sess = asr.create_stream_session(opts.clone(), |u| {
            if u.stable.len() > shown {
                eprint!("{}", &u.stable[shown..]);
                shown = u.stable.len();
            }
        })?;
        for part in samples.chunks(32_000) {
            sess.push_samples(part)?;
        }
        let r = sess.flush()?;
        eprintln!();
        r
    } else if segment_sec > 0.0 || compact_silence || past_text {
        let seg = qwen3_asr_wgpu::SegmentOptions {
            target_sec: segment_sec,
            search_sec,
            compact_silence,
            past_text_conditioning: past_text,
            ..qwen3_asr_wgpu::SegmentOptions::default()
        };
        asr.transcribe_segmented(
            wav.to_str().ok_or_else(|| anyhow::anyhow!("non-utf8 wav path"))?,
            opts.clone(),
            seg,
            batch.max(1),
        )?
    } else {
        diagnostics::transcribe_with_dump(&asr, &wav, &opts, dump.as_deref(), compare_enc)?
    };
    let elapsed = t0.elapsed().as_secs_f64();
    let audio_s = if arg(&args, "--mel").is_none() && arg(&args, "--embeds").is_none() {
        hound::WavReader::open(&wav).ok().map(|rdr| {
            let sr = rdr.spec().sample_rate as f64;
            rdr.duration() as f64 / sr
        })
    } else {
        None
    };
    let stop = match r.stop_reason {
        qwen3_asr_wgpu::StopReason::Eos => "eos",
        qwen3_asr_wgpu::StopReason::MaxTokens => "max-tokens",
    };
    match audio_s {
        Some(audio_s) => println!(
            "elapsed={elapsed:.3}s audio={audio_s:.3}s RTFx={:.3} lang={} stop={stop}",
            audio_s / elapsed,
            r.language
        ),
        None => println!("elapsed={elapsed:.3}s lang={} stop={stop}", r.language),
    }
    println!("{}", r.text);
    if let Some(p) = &out_path {
        std::fs::write(p, format!("{}{NL}", r.text))
            .map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?;
    }

    if let Some(base) = arg(&args, "--baseline") {
        let raw = std::fs::read_to_string(&base)?.replace("\r\n", "\n");
        let want = raw.split("\n\n").nth(1).unwrap_or("").trim();
        let ok = r.text.trim() == want;
        println!("vs {}: {}", base, if ok { "MATCH" } else { "MISMATCH" });
        if !ok {
            println!("WANT: {want}");
            println!("GOT:  {}", r.text);
            std::process::exit(1);
        }
    }
    Ok(())
}
