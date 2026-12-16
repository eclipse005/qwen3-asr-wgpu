//! Bounded opt-in tracing of the production one-submit decode graph.
//!
//! QASR_PROFILE_DECODE=1 adds in-pass timestamps to selected steps of the
//! ordinary GPU WAV path. The JSON on stderr is diagnostic, not a throughput
//! result. Stage intervals include queue/pipeline effects; timestamp writes
//! can perturb them. Compare adjacent two-marker envelopes and a trace-off
//! run to estimate that overhead. Host wait includes GPU work already counted
//! by the timestamps; host recording may overlap the previous step's wait.
use crate::gpu::Gpu;
use anyhow::{ensure, Context, Result};

const WARMUP: usize = 12;
const STRIDE: usize = 40;
const PAIRS: usize = 8;
const START: &str = "start";
const END: &str = "argmax";

// Each pair samples a detailed step, then the next step with just two
// timestamps. The latter helps expose the cost of dense timestamp writes.
struct Sample {
    pos: usize,
    detail: bool,
    offset: u64,
    stages: Vec<&'static str>,
}

pub(crate) struct DecodeProfile {
    first_pos: usize,
    queries_per_detail: u32,
    stride_bytes: u64,
    timestamps: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    map: wgpu::Buffer,
    recorded: Option<Sample>,
    submitted: Vec<Sample>,
}

pub(crate) fn requested() -> bool {
    std::env::var_os("QASR_PROFILE_DECODE").is_some_and(|v| v == "1")
}

fn slot(pos: usize, first: usize) -> Option<(usize, bool)> {
    let step = pos.checked_sub(first)?.checked_sub(WARMUP)?;
    let (pair, within) = (step / STRIDE, step % STRIDE);
    (pair < PAIRS && within <= 1).then_some((pair, within == 0))
}

impl DecodeProfile {
    pub(crate) fn new(gpu: &Gpu, first_pos: usize, layers: usize) -> Result<Self> {
        let required =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        ensure!(
            gpu.device.features().contains(required) && gpu.queue.get_timestamp_period() > 0.0,
            "QASR_PROFILE_DECODE unavailable on {}: needs timestamps inside a compute pass",
            gpu.describe()
        );
        let queries_per_detail: u32 = layers.saturating_mul(10).saturating_add(4).try_into()?;
        let queries = (u64::from(queries_per_detail) + 2) * PAIRS as u64;
        ensure!(
            queries <= u64::from(wgpu::QUERY_SET_MAX_QUERIES),
            "decode profile query limit"
        );
        let stride_bytes = (u64::from(queries_per_detail) * 8)
            .next_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
        let timestamps = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("decode profile timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries as u32,
        });
        let buffer = |label, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: stride_bytes * (2 * PAIRS) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            first_pos,
            queries_per_detail,
            stride_bytes,
            timestamps,
            resolve: buffer(
                "decode profile resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            map: buffer(
                "decode profile map",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            recorded: None,
            submitted: vec![],
        })
    }

    pub(crate) fn captures(&self, pos: usize) -> bool {
        slot(pos, self.first_pos).is_some()
    }

    pub(crate) fn record(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        pos: usize,
        encode: impl FnOnce(
            &mut wgpu::CommandEncoder,
            &mut dyn FnMut(&mut wgpu::ComputePass<'_>, &'static str),
        ),
    ) -> Result<()> {
        let (pair, detail) =
            slot(pos, self.first_pos).context("unscheduled decode profile sample")?;
        let (skip, cap) = if detail {
            (0, self.queries_per_detail)
        } else {
            (self.queries_per_detail, 2)
        };
        let start = pair as u32 * (self.queries_per_detail + 2) + skip;
        let offset = self.stride_bytes * (2 * pair + usize::from(!detail)) as u64;
        let mut stages = Vec::with_capacity(cap as usize);
        encode(enc, &mut |cp, stage| {
            if detail || stage == START || stage == END {
                if stages.len() < cap as usize {
                    cp.write_timestamp(&self.timestamps, start + stages.len() as u32);
                }
                stages.push(stage);
            }
        });
        ensure!(
            (2..=cap as usize).contains(&stages.len())
                && stages.first() == Some(&START)
                && stages.last() == Some(&END),
            "decode profile stage markers do not cover the production step"
        );
        enc.resolve_query_set(
            &self.timestamps,
            start..(start + stages.len() as u32),
            &self.resolve,
            offset,
        );
        enc.copy_buffer_to_buffer(
            &self.resolve,
            offset,
            &self.map,
            offset,
            stages.len() as u64 * 8,
        );
        self.recorded = Some(Sample {
            pos,
            detail,
            offset,
            stages,
        });
        Ok(())
    }

    // record_step runs before waiting for the previous token. An EOS there
    // discards this command buffer: only a real submit enters the report.
    pub(crate) fn submitted(&mut self, pos: usize) {
        if let Some(sample) = self.recorded.take() {
            debug_assert_eq!(sample.pos, pos);
            self.submitted.push(sample);
        }
    }

    pub(crate) fn report(
        self,
        gpu: &Gpu,
        w8a8: bool,
        steps: usize,
        wall_ms: f64,
        host: (f64, f64),
    ) -> Result<()> {
        let mut samples = Vec::new();
        let mut columns: std::collections::BTreeMap<&str, Vec<f64>> = Default::default();
        let mut envelope = Vec::new();
        if !self.submitted.is_empty() {
            let slice = self.map.slice(..);
            let (send, recv) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = send.send(r);
            });
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
            recv.recv()
                .context("decode profile map callback dropped")??;
            let read = slice.get_mapped_range()?;
            let scale = f64::from(gpu.queue.get_timestamp_period()) * 1.0e-6;
            for s in &self.submitted {
                let from = s.offset as usize;
                let raw = &read[from..from + 8 * s.stages.len()];
                let (total, phases) = intervals(raw, &s.stages, scale)?;
                if s.detail {
                    for (phase, ms) in phases
                        .iter()
                        .chain(std::iter::once((&"sample_total", &total)))
                    {
                        columns.entry(phase).or_default().push(*ms);
                    }
                } else {
                    envelope.push(total);
                }
                samples.push(serde_json::json!({
                    "step": s.pos - self.first_pos, "kv_len": s.pos + 1,
                    "detail": s.detail, "gpu_ms": total,
                    "phases_ms": if s.detail { Some(phases) } else { None }
                }));
            }
            drop(read);
            self.map.unmap();
        }
        let median = |values: &mut [f64]| {
            values.sort_by(f64::total_cmp);
            let n = values.len();
            (n > 0).then(|| (values[(n - 1) / 2] + values[n / 2]) * 0.5)
        };
        let phases: std::collections::BTreeMap<_, _> = columns
            .iter_mut()
            .map(|(phase, v)| (*phase, median(v)))
            .collect();
        eprintln!(
            "[decode-profile] {}",
            serde_json::json!({
                "adapter": gpu.describe(),
                "path": if w8a8 { "w8a8" } else { "float" },
                "wall_ms": wall_ms, "submitted_decode_steps": steps,
                "host_record_submit_ms": host.0, "host_read_wait_ms_includes_gpu": host.1,
                "warmup_steps": WARMUP, "sample_stride": STRIDE, "max_pairs": PAIRS,
                "detail_gpu_ms_median": phases,
                "envelope_gpu_ms_median": median(&mut envelope),
                "samples": samples
            })
        );
        Ok(())
    }
}

fn intervals(
    raw: &[u8],
    stages: &[&'static str],
    scale: f64,
) -> Result<(f64, std::collections::BTreeMap<&'static str, f64>)> {
    ensure!(
        stages.len() >= 2 && raw.len() == stages.len() * 8,
        "decode profile data length"
    );
    let ticks: Vec<_> = raw
        .chunks_exact(8)
        .map(|q| u64::from_le_bytes(q.try_into().unwrap()))
        .collect();
    let mut phases = std::collections::BTreeMap::<&str, f64>::new();
    for (step, name) in ticks.windows(2).zip(stages.iter().skip(1)) {
        let dt = step[1]
            .checked_sub(step[0])
            .context("non-monotonic GPU timestamps; sample cannot be attributed")?;
        *phases.entry(name).or_default() += dt as f64 * scale;
    }
    let total = (*ticks.last().context("empty GPU timestamps")? - ticks[0]) as f64 * scale;
    ensure!(total > 0.0, "GPU timestamp sample has zero duration");
    Ok((total, phases))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_sampling_and_skips_warmup() {
        let first = 1185;
        let captured: Vec<_> = (0..1000)
            .filter_map(|i| slot(i + first, first).map(|s| (i, s)))
            .collect();
        assert_eq!(captured.len(), 16);
        assert_eq!(captured[0], (12, (0, true)));
        assert_eq!(captured[1], (13, (0, false)));
        assert_eq!(captured[15], (293, (7, false)));
        assert!(slot(first - 1, first).is_none());
    }

    #[test]
    fn converts_clock_intervals_and_combines_the_same_stage_across_layers() -> Result<()> {
        let ticks = [10u64, 20, 32, 54, 64, 80];
        let raw: Vec<_> = ticks.into_iter().flat_map(u64::to_le_bytes).collect();
        let (total, phases) = intervals(&raw, &[START, "embed", "o", "qkv", "o", END], 0.125)?;
        assert_eq!(total, 8.75);
        assert_eq!(phases["o"], 2.75);
        assert_eq!(phases.values().sum::<f64>(), total);
        assert!(intervals(&[0u8; 16], &[START, END], 1.0).is_err());
        Ok(())
    }

    #[test]
    fn vulkan_trace_keeps_pass_graph_and_discards_unsubmitted_steps() -> Result<()> {
        let devices = pollster::block_on(crate::gpu::list_devices());
        if !devices.iter().any(|d| d.backend == wgpu::Backend::Vulkan) {
            eprintln!("skipped: no Vulkan adapter");
            return Ok(());
        }
        let gpu = pollster::block_on(Gpu::new_with(crate::DeviceSelector::parse("vulkan:0")?))?;
        let mut trace = match DecodeProfile::new(&gpu, 20, 1) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("skipped: {e}");
                return Ok(());
            }
        };
        let source = "@group(0) @binding(0) var<storage,read_write> data: array<u32>; @compute @workgroup_size(1) fn run() { data[0] += 1u; }";
        let p = gpu.pipeline("profile correctness", source, "run", None)?;
        let out = gpu.storage("counter", 4);
        gpu.upload(&out, &[0; 4]);
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            }],
        });
        for (pos, submit) in [(32, true), (33, true), (72, false)] {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            trace.record(&mut enc, pos, |enc, mark| {
                let mut cp = enc.begin_compute_pass(&Default::default());
                mark(&mut cp, START);
                cp.set_pipeline(&p);
                cp.set_bind_group(0, &bg, &[]);
                cp.dispatch_workgroups(1, 1, 1);
                mark(&mut cp, "embed");
                cp.dispatch_workgroups(1, 1, 1);
                mark(&mut cp, END);
            })?;
            if submit {
                gpu.queue.submit([enc.finish()]);
                trace.submitted(pos);
            }
        }
        assert_eq!(&gpu.readback(&out, 4)?, &4u32.to_le_bytes());
        assert_eq!(trace.submitted.len(), 2);
        trace.report(&gpu, true, 2, 0.0, (0.0, 0.0))?;
        Ok(())
    }
}
