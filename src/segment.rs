//! Pure-Rust energy-based offline audio segmentation (no external VAD).
//!
//! Splits long recordings near `target_sec` boundaries by picking the quietest
//! 100 ms RMS window (50 ms hop) inside `±search_sec`. Short audio that already
//! fits inside `target_sec + search_sec` stays a single range so callers keep
//! exact single-pass transcripts.

use std::ops::Range;

/// Energy window length (100 ms) used when locating quiet split points.
const ENERGY_WINDOW_MS: usize = 100;

/// Options for built-in offline energy-based audio segmentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentOptions {
    /// Target segment length in seconds. `<= 0.0` disables splitting.
    pub target_sec: f32,
    /// Search half-window around each target split point in seconds.
    /// Clamped internally to `target_sec / 2.0` so search windows never overlap.
    pub search_sec: f32,
    /// Minimum segment duration in seconds; shorter segments are zero-padded
    /// on the right before mel extraction (matching the upstream pipeline).
    pub min_sec: f32,
    /// Drop long silent spans while preserving short pauses (up to 600 ms)
    /// using adaptive RMS gating, ported from quickasr's `compact_silence`.
    pub compact_silence: bool,
    /// Condition each segment on the accumulated prior transcript tokens, with
    /// automatic unconditioned retry on collapse and permanent disable after
    /// two collapses (ported from quickasr). Forces sequential decoding.
    pub past_text_conditioning: bool,
}

impl Default for SegmentOptions {
    fn default() -> Self {
        Self {
            target_sec: 60.0,
            search_sec: 5.0,
            min_sec: 0.5,
            compact_silence: false,
            past_text_conditioning: false,
        }
    }
}

/// Drop long silent spans while preserving short pauses (first 600 ms of each
/// silent run), using adaptive RMS gating with spike rejection.
/// Ported from quickasr's `compact_silence`.
pub fn compact_silence(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let sr = sample_rate as usize;
    let win = (sr / 100).max(1); // 10 ms
    let base_thresh = 0.002f32; // ~ -54 dBFS
    let max_thresh = 0.025f32;
    let smooth_alpha = 0.2f32;
    let min_voice_windows = 5usize; // reject < 50 ms bursts
    let pad_voice_windows = 3usize; // keep 30 ms around speech edges
    let pass_windows = 60usize; // keep first 600 ms of silence

    let n_win = samples.len().div_ceil(win);
    let mut rms_vals = Vec::with_capacity(n_win);
    for w in 0..n_win {
        let start = w * win;
        let end = (start + win).min(samples.len());
        let slice = &samples[start..end];
        let energy: f32 = slice.iter().map(|&v| v * v).sum();
        rms_vals.push((energy / slice.len().max(1) as f32).sqrt());
    }

    let mut smooth_vals = Vec::with_capacity(n_win);
    let mut smooth = rms_vals[0];
    for &r in &rms_vals {
        smooth = (1.0 - smooth_alpha) * smooth + smooth_alpha * r;
        smooth_vals.push(smooth);
    }

    let mut sorted = smooth_vals.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p25 = ((n_win - 1) as f32 * 0.25) as usize;
    let thresh = (sorted[p25] * 1.8).clamp(base_thresh, max_thresh);

    let mut is_voice: Vec<bool> = smooth_vals.iter().map(|&v| v > thresh).collect();

    // Remove very short voice bursts (clicks/hiss spikes).
    let mut i = 0;
    while i < n_win {
        if !is_voice[i] {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n_win && is_voice[j] {
            j += 1;
        }
        if j - i < min_voice_windows {
            is_voice[i..j].fill(false);
        }
        i = j;
    }

    // Pad speech edges so word onsets/offsets are not clipped.
    let mut padded = vec![false; n_win];
    for (w, &voice) in is_voice.iter().enumerate() {
        if !voice {
            continue;
        }
        let lo = w.saturating_sub(pad_voice_windows);
        let hi = (w + pad_voice_windows).min(n_win - 1);
        padded[lo..=hi].fill(true);
    }

    let mut out = Vec::with_capacity(samples.len());
    let mut silence_count = 0usize;
    for (w, &keep_voice) in padded.iter().enumerate() {
        let start = w * win;
        let end = (start + win).min(samples.len());
        if keep_voice {
            out.extend_from_slice(&samples[start..end]);
            silence_count = 0;
        } else {
            silence_count += 1;
            if silence_count <= pass_windows {
                out.extend_from_slice(&samples[start..end]);
            }
        }
    }

    if out.is_empty() {
        let keep = samples.len().min(sr / 2);
        out.extend_from_slice(&samples[..keep]);
    }
    out
}

/// Collapse/drift heuristic for `past_text_conditioning`, ported from
/// quickasr's `should_retry_unconditioned_segment`.
pub fn should_retry_unconditioned_segment(
    full_result: &str,
    seg_text: &str,
    core_samples: usize,
    sample_rate: u32,
    n_text_tokens: usize,
) -> bool {
    if seg_text.is_empty() {
        return true;
    }
    if sample_rate > 0 {
        let core_sec = core_samples as f32 / sample_rate as f32;
        if core_sec >= 8.0 {
            let min_tokens = ((core_sec * 1.75) as usize).max(12);
            if n_text_tokens < min_tokens {
                return true;
            }
        }
    }
    if !full_result.is_empty() && seg_text.len() >= 48 && full_result.contains(seg_text) {
        return true;
    }
    false
}

/// Find the sample index at the center of the lowest-energy window within
/// `[target - search_half, target + search_half]`.
pub fn find_split_point(
    samples: &[f32],
    target: usize,
    search_half: usize,
    window: usize,
) -> usize {
    let n = samples.len();
    if n == 0 || window == 0 {
        return target.min(n);
    }
    let lo = target.saturating_sub(search_half).min(n);
    let hi = target.saturating_add(search_half).min(n);
    if lo + window > hi {
        return target.clamp(lo, hi);
    }

    let step = (window / 2).max(1);
    let mut best_energy = f32::INFINITY;
    let mut best_center = target.clamp(lo, hi);
    let mut pos = lo;
    while pos + window <= hi {
        let slice = &samples[pos..pos + window];
        let energy = slice.iter().map(|&v| v * v).sum::<f32>() / slice.len() as f32;
        if energy < best_energy {
            best_energy = energy;
            best_center = pos + window / 2;
        }
        pos += step;
    }
    best_center
}

/// Split mono `samples` at `sample_rate` Hz into contiguous non-empty ranges
/// using local minimum-energy windows.
///
/// Returns `[0..samples.len()]` unchanged when `target_sec <= 0.0`,
/// `sample_rate == 0`, or the audio fits within `target_sec + search_sec`.
pub fn split_audio_energy(
    samples: &[f32],
    sample_rate: u32,
    opts: SegmentOptions,
) -> Vec<Range<usize>> {
    if samples.is_empty() {
        return Vec::new();
    }
    if opts.target_sec <= 0.0 || !opts.target_sec.is_finite() || sample_rate == 0 {
        return vec![0..samples.len()];
    }

    let sr = sample_rate as f64;
    let search_sec = opts.search_sec.max(0.0).min(opts.target_sec * 0.5);
    let target_samples = ((opts.target_sec as f64 * sr).round() as usize).max(1);
    let search_half = (search_sec as f64 * sr).round() as usize;
    let window = ((ENERGY_WINDOW_MS as f64 * sr) / 1000.0).round().max(1.0) as usize;

    if samples.len() <= target_samples.saturating_add(search_half) {
        return vec![0..samples.len()];
    }

    let mut ranges = Vec::new();
    let mut pos = 0usize;
    while pos.saturating_add(target_samples).saturating_add(search_half) < samples.len() {
        let split = find_split_point(samples, pos + target_samples, search_half, window)
            .clamp(pos + 1, samples.len() - 1);
        ranges.push(pos..split);
        pos = split;
    }
    ranges.push(pos..samples.len());
    ranges
}

/// Return a right-zero-padded buffer when `slice` is shorter than `min_samples`.
pub(crate) fn pad_min_samples(slice: &[f32], min_samples: usize) -> Option<Vec<f32>> {
    if slice.len() >= min_samples {
        return None;
    }
    let mut buf = vec![0.0f32; min_samples];
    buf[..slice.len()].copy_from_slice(slice);
    Some(buf)
}

/// Scripts written without inter-word spaces (CJK, kana, Thai, Lao, Myanmar,
/// Khmer, and full-width forms).
fn is_spaceless_script(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0E00..=0x0EFF
            | 0x1000..=0x109F
            | 0x1780..=0x17FF
            | 0x2E80..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}

fn is_closing_or_joining_punct(ch: char) -> bool {
    matches!(
        ch,
        '.' | ','
            | '!'
            | '?'
            | ';'
            | ':'
            | ')'
            | ']'
            | '}'
            | '。'
            | '，'
            | '！'
            | '？'
            | '；'
            | '：'
            | '、'
            | '）'
            | '】'
            | '」'
            | '』'
    )
}

/// Join consecutive segment transcripts with Unicode-aware spacing: insert a
/// single ASCII space only when neither side is whitespace, the next piece does
/// not start with closing punctuation, and the boundary is not between spaceless
/// script characters.
pub fn join_segments(parts: &[String]) -> String {
    let mut out = String::new();
    for raw in parts {
        let piece = raw.trim();
        if piece.is_empty() {
            continue;
        }
        if let (Some(prev), Some(next)) = (out.chars().last(), piece.chars().next()) {
            let need_space = !prev.is_whitespace()
                && !next.is_whitespace()
                && !is_closing_or_joining_punct(next)
                && !(is_spaceless_script(prev) && is_spaceless_script(next));
            if need_space {
                out.push(' ');
            }
        }
        out.push_str(piece);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_or_disabled_audio_stays_single_segment() {
        let x = vec![0.1f32; 16_000 * 30];
        assert_eq!(
            split_audio_energy(&x, 16_000, SegmentOptions::default()),
            vec![0..x.len()]
        );
        assert_eq!(
            split_audio_energy(
                &x,
                16_000,
                SegmentOptions {
                    target_sec: 0.0,
                    ..SegmentOptions::default()
                }
            ),
            vec![0..x.len()]
        );
        assert!(split_audio_energy(&[], 16_000, SegmentOptions::default()).is_empty());
    }

    #[test]
    fn finds_quiet_valley_near_target_boundary() {
        let sr = 16_000usize;
        let mut x = vec![0.5f32; sr * 25];
        // Quiet 400 ms gap centered at 11.2 s (inside 10s ± 2s).
        for s in &mut x[sr * 11..sr * 11 + sr * 2 / 5] {
            *s = 0.0;
        }
        let ranges = split_audio_energy(
            &x,
            sr as u32,
            SegmentOptions {
                target_sec: 10.0,
                search_sec: 2.0,
                min_sec: 0.5,
                ..SegmentOptions::default()
            },
        );
        assert!(ranges.len() >= 2, "got {ranges:?}");
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges.last().unwrap().end, x.len());
        for w in ranges.windows(2) {
            assert_eq!(w[0].end, w[1].start, "ranges must be contiguous");
        }
        let cut = ranges[0].end;
        assert!(
            cut >= sr * 11 && cut <= sr * 11 + sr * 2 / 5,
            "expected cut inside silence gap, got {cut}"
        );
    }

    #[test]
    fn join_segments_handles_latin_and_cjk() {
        assert_eq!(
            join_segments(&["hello".into(), "world.".into(), "!next".into()]),
            "hello world.!next"
        );
        assert_eq!(
            join_segments(&["你好".into(), "世界。".into(), "再见".into()]),
            "你好世界。再见"
        );
        assert_eq!(
            join_segments(&["hello,".into(), "你好".into(), "Rust".into()]),
            "hello, 你好 Rust"
        );
        assert_eq!(join_segments(&["".into(), "  ".into(), "only".into()]), "only");
    }

    #[test]
    fn pad_min_samples_only_allocates_when_short() {
        assert!(pad_min_samples(&[1.0; 10], 8).is_none());
        let padded = pad_min_samples(&[1.0, 2.0], 5).unwrap();
        assert_eq!(padded, vec![1.0, 2.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn compact_silence_shrinks_long_gaps_and_preserves_speech() {
        let sr = 16_000usize;
        let mut x = vec![0.0f32; sr * 6];
        // 1 s speech burst at 0..1 s and another at 4..5 s (3 s silent gap).
        for i in 0..sr {
            x[i] = 0.2 * ((i as f32 * 0.1).sin());
            x[sr * 4 + i] = 0.2 * ((i as f32 * 0.1).sin());
        }
        let y = compact_silence(&x, sr as u32);
        // Should keep ~2 s speech + ~0.6 s of each silent span + small pads (< 4 s).
        assert!(y.len() < sr * 4, "expected compaction, got {} samples", y.len());
        assert!(y.len() > sr * 2, "expected speech preserved, got {} samples", y.len());

        // All-silence keeps the first 600 ms (pass_windows = 60 * 10 ms).
        let silent = vec![0.0f32; sr * 2];
        assert_eq!(compact_silence(&silent, sr as u32).len(), sr * 6 / 10);
    }

    #[test]
    fn retry_heuristic_flags_empty_short_and_duplicate_spans() {
        assert!(should_retry_unconditioned_segment("prior", "", 16_000 * 10, 16_000, 0));
        assert!(should_retry_unconditioned_segment("prior", "hi", 16_000 * 10, 16_000, 4));
        assert!(!should_retry_unconditioned_segment("prior", "ok", 16_000 * 10, 16_000, 20));
        let dup = "a".repeat(50);
        assert!(should_retry_unconditioned_segment(&dup, &dup, 16_000 * 2, 16_000, 20));
    }
}
