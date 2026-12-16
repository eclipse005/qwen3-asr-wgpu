//! Integer projections over the same checkpoint layout used on the host.
use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};

use crate::{
    gpu::Gpu,
    quant::{GROUP, TILE},
};

const SOURCE: &str = include_str!("quant_gpu.wgsl");
// The shader stages one i32 per output in each K64 group. This covers all
// decoder projections in 0.6B and 1.7B, including the 6144-wide down projection.
const DECODE_K_GROUPS: usize = 96;
// Depth >= 48 K64 groups gives the 16 K lanes at least three groups
// apiece. Use N8 only for the narrow-output case, where there are fewer N
// tiles to occupy the device; otherwise retain the coalesced N16 kernel.
const DECODE_DEEP_K_MIN: usize = 48;
const DECODE_DEEP_N: usize = 8;
const DECODE_STORAGE: u32 = (DECODE_K_GROUPS * TILE * std::mem::size_of::<i32>()) as u32;

// 16 x 8 invocations, four rows and four columns each. The shared tile
// stages (M + N) x K64 bytes and one FP32 scale per row/column.
const PREFILL_M: usize = 32;
const PREFILL_N: usize = 64;
const PREFILL_STORAGE: u32 = ((PREFILL_M + PREFILL_N) * (GROUP + 4)) as u32;

#[derive(Clone)]
pub(crate) struct QuantGpu {
    prepare: wgpu::ComputePipeline,
    prepare_silu: wgpu::ComputePipeline,
    dot: wgpu::ComputePipeline,
    dot_m1: Option<wgpu::ComputePipeline>,
    dot_m1_deep: Option<wgpu::ComputePipeline>,
    dot_prefill: Option<wgpu::ComputePipeline>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Shape {
    m: u32,
    n: u32,
    k: u32,
    residual: u32,
}

pub(crate) struct ActivationGroups {
    pack: wgpu::BindGroup,
    product: wgpu::BindGroup,
    product_pipeline: wgpu::ComputePipeline,
    pack_grid: (u32, u32),
    product_grid: (u32, u32),
}

pub(crate) struct SiluA8 {
    pack: wgpu::BindGroup,
    groups: u32,
}

impl QuantGpu {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            prepare: gpu.pipeline("qwen.prepare_a8", SOURCE, "prepare", None)?,
            prepare_silu: gpu.pipeline("qwen.prepare_silu_a8", SOURCE, "prepare_silu_m1", None)?,
            dot: gpu.pipeline("qwen.w8a8_dot", SOURCE, "product", None)?,
            dot_m1: (gpu.limits.max_compute_workgroup_storage_size >= DECODE_STORAGE)
                .then(|| gpu.pipeline("qwen.w8a8_dot_m1", SOURCE, "product_m1", None))
                .transpose()?,
            dot_m1_deep: (gpu.limits.max_compute_workgroup_storage_size >= DECODE_STORAGE
                && gpu.limits.max_compute_invocations_per_workgroup >= 128
                && gpu.limits.max_compute_workgroup_size_y >= 16)
                .then(|| gpu.pipeline("qwen.w8a8_dot_m1_deep", SOURCE, "product_m1_deep", None))
                .transpose()?,
            dot_prefill: (gpu.limits.max_compute_workgroup_storage_size >= PREFILL_STORAGE
                && gpu.limits.max_compute_invocations_per_workgroup >= 128
                && gpu.limits.max_compute_workgroup_size_x >= 16)
                .then(|| gpu.pipeline("qwen.w8a8_prefill", SOURCE, "product_prefill", None))
                .transpose()?,
        })
    }

    pub(crate) fn workspace(gpu: &Gpu, m: usize, k: usize) -> Result<wgpu::Buffer> {
        let bytes = (m as u64)
            .checked_mul(k.div_ceil(GROUP) as u64)
            .and_then(|groups| groups.checked_mul(68))
            .unwrap_or(u64::MAX);
        ensure!(
            bytes != 0
                && bytes <= gpu.limits.max_storage_buffer_binding_size
                && bytes <= gpu.limits.max_buffer_size,
            "W8A8 activation workspace exceeds the device storage binding limit ({bytes} bytes)"
        );
        Ok(gpu.storage("qwen.a8_groups", bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind(
        &self,
        gpu: &Gpu,
        scratch: &wgpu::Buffer,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        scales: &wgpu::Buffer,
        y: &wgpu::Buffer,
        m: usize,
        n: usize,
        k: usize,
        residual: bool,
    ) -> Result<ActivationGroups> {
        let ng = k.div_ceil(GROUP);
        let nt = n.div_ceil(TILE);
        let cap = gpu.limits.max_compute_workgroups_per_dimension as usize;
        let deep_nt = n.div_ceil(DECODE_DEEP_N);
        let m1_deep = self.dot_m1_deep.as_ref().filter(|_| {
            m == 1
                && n <= k / 2
                && (DECODE_DEEP_K_MIN..=DECODE_K_GROUPS).contains(&ng)
                && deep_nt <= cap
        });
        let m1 = self
            .dot_m1
            .as_ref()
            .filter(|_| m == 1 && ng <= DECODE_K_GROUPS && nt <= cap);
        // A partial tiny tile does not amortize staging both operands. Keep
        // the compact kernel for small inputs and devices with tighter limits.
        let prefill = self
            .dot_prefill
            .as_ref()
            .filter(|_| m >= PREFILL_M / 2 && n >= PREFILL_N);
        let (dot, pg, weight_binding) = if let Some(dot) = m1_deep {
            (dot, (deep_nt, 1), 2)
        } else if let Some(dot) = m1 {
            (dot, (nt, 1), 2)
        } else if let Some(dot) = prefill {
            (dot, (n.div_ceil(PREFILL_N), m.div_ceil(PREFILL_M)), 6)
        } else if m == 1 {
            (&self.dot, (nt.div_ceil(8), 1), 2)
        } else {
            (&self.dot, (nt, m.div_ceil(8)), 2)
        };
        let bytes = |a: usize, b: usize, c: usize| {
            (a as u64).saturating_mul(b as u64).saturating_mul(c as u64)
        };
        ensure!(
            m > 0
                && n > 0
                && k > 0
                && n % 2 == 0
                && m <= cap
                && ng <= cap
                && pg.0 <= cap
                && pg.1 <= cap
                && n <= u32::MAX as usize
                && k <= u32::MAX as usize,
            "unsupported W8A8 dispatch shape {m}x{n}x{k}"
        );
        ensure!(
            bytes(m, ng, 68) <= scratch.size()
                && bytes(m, k, 2).div_ceil(4) * 4 <= x.size()
                && bytes(nt, ng, TILE * GROUP) == w.size()
                && bytes(nt, ng, TILE * 4) == scales.size()
                && bytes(m, n, 2) <= y.size(),
            "W8A8 dispatch buffer/shape mismatch {m}x{n}x{k}"
        );
        let u = gpu.uniform("qwen.w8a8_shape", 16);
        gpu.upload(
            &u,
            bytemuck::bytes_of(&Shape {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                residual: u32::from(residual),
            }),
        );
        let make = |pipe: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: *i,
                    resource: b.as_entire_binding(),
                })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("qwen.w8a8"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        Ok(ActivationGroups {
            pack: make(&self.prepare, &[(0, x), (1, scratch), (5, &u)]),
            product: make(
                dot,
                &[(1, scratch), (weight_binding, w), (3, scales), (4, y), (5, &u)],
            ),
            product_pipeline: dot.clone(),
            pack_grid: (ng as u32, m as u32),
            product_grid: (pg.0 as u32, pg.1 as u32),
        })
    }

    pub(crate) fn bind_silu_m1(
        &self,
        gpu: &Gpu,
        scratch: &wgpu::Buffer,
        gate_up: &wgpu::Buffer,
        k: usize,
    ) -> Result<SiluA8> {
        let groups = k.div_ceil(GROUP);
        ensure!(
            k > 0 && k % 2 == 0
                && k <= u32::MAX as usize
                && groups <= gpu.limits.max_compute_workgroups_per_dimension as usize
                && groups as u64 * 68 <= scratch.size()
                && k as u64 * 4 <= gate_up.size(),
            "unsupported W8A8 fused SiLU shape {k}"
        );
        let u = gpu.uniform("qwen.silu_a8_shape", 16);
        gpu.upload(
            &u,
            bytemuck::bytes_of(&Shape { m: 1, n: 0, k: k as u32, residual: 0 }),
        );
        let pack = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("qwen.silu_a8"),
            layout: &self.prepare_silu.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: scratch.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: gate_up.as_entire_binding() },
            ],
        });
        Ok(SiluA8 { pack, groups: groups as u32 })
    }

    fn run_silu(&self, cp: &mut wgpu::ComputePass<'_>, b: &SiluA8) {
        cp.set_pipeline(&self.prepare_silu);
        cp.set_bind_group(0, &b.pack, &[]);
        cp.dispatch_workgroups(b.groups, 1, 1);
    }

    pub(crate) fn run(&self, cp: &mut wgpu::ComputePass<'_>, b: &ActivationGroups) {
        self.run_marked(cp, b, |_| {});
    }

    pub(crate) fn run_marked(
        &self,
        cp: &mut wgpu::ComputePass<'_>,
        b: &ActivationGroups,
        prepared: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) {
        cp.set_pipeline(&self.prepare);
        cp.set_bind_group(0, &b.pack, &[]);
        cp.dispatch_workgroups(b.pack_grid.0, b.pack_grid.1, 1);
        prepared(cp);
        self.project(cp, b);
    }

    pub(crate) fn run_with_silu(
        &self,
        cp: &mut wgpu::ComputePass<'_>,
        silu: &SiluA8,
        b: &ActivationGroups,
        prepared: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) {
        self.run_silu(cp, silu);
        prepared(cp);
        self.project(cp, b);
    }

    fn project(&self, cp: &mut wgpu::ComputePass<'_>, b: &ActivationGroups) {
        cp.set_pipeline(&b.product_pipeline);
        cp.set_bind_group(0, &b.product, &[]);
        cp.dispatch_workgroups(b.product_grid.0, b.product_grid.1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        quant::{PackedMatrix, PreparedA8},
        weights::RawTensor,
    };
    use half::f16;
    use safetensors::Dtype;

    #[test]
    fn quant_shader_validates_without_gpu() -> Result<()> {
        let module = wgpu::naga::front::wgsl::parse_str(SOURCE)
            .map_err(|err| anyhow::anyhow!("{}", err.emit_to_string(SOURCE)))?;
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .map_err(|err| anyhow::anyhow!("{}", err.emit_to_string(SOURCE)))?;
        Ok(())
    }

    #[test]
    fn software_or_hardware_vulkan_matches_cpu_integer_projection() -> Result<()> {
        let devices = pollster::block_on(crate::gpu::list_devices());
        if !devices.iter().any(|d| d.backend == wgpu::Backend::Vulkan) {
            eprintln!("skipped: no Vulkan adapter");
            return Ok(());
        }
        let g = pollster::block_on(Gpu::new_with(crate::DeviceSelector::parse("vulkan:0")?))?;
        let q = QuantGpu::new(&g)?;
        let serial = QuantGpu {
            dot_m1: None,
            dot_m1_deep: None,
            dot_prefill: None,
            ..q.clone()
        };
        verify_projection(&g, &q, &serial, 30, 131, &[1, 3, 19])?;
        // Full K span of the largest shipped decoder projection, with a partial
        // output tile. One extra K column must return to the original kernel.
        verify_projection(&g, &q, &serial, 34, 6144, &[1])?;
        verify_projection(&g, &q, &serial, 34, 6145, &[1])?;
        let n16 = QuantGpu {
            dot_m1_deep: None,
            ..q.clone()
        };
        // Verify K boundary, partial N8/K64 tiles, and both production down
        // shapes. Also compare the previous M=1 kernel directly when the
        // capability-selected N8 kernel is available on this adapter.
        verify_projection(&g, &q, &n16, 22, 3008, &[1])?;
        verify_projection(&g, &q, &n16, 22, 3010, &[1])?;
        verify_projection(&g, &q, &n16, 1024, 3072, &[1])?;
        verify_projection(&g, &q, &n16, 2048, 6144, &[1])?;
        // Check both sides of the prefill threshold, tails in all three
        // dimensions, a long prompt and a full-width down projection.
        verify_projection(&g, &q, &serial, 66, 131, &[15, 16, 31, 32, 33, 1185])?;
        verify_projection(&g, &q, &serial, 128, 6144, &[35])?;
        for k in [2, 64, 66, 3072, 6144] {
            verify_silu_a8(&g, &q, k)?;
        }
        eprintln!(
            "W8A8 real shader numeric comparison passed on {} (tiled prefill: {}; fused SiLU+A8: byte-identical; deep K decode: {})",
            g.describe(),
            q.dot_prefill.is_some(),
            q.dot_m1_deep.is_some()
        );
        Ok(())
    }

    fn verify_silu_a8(g: &Gpu, q: &QuantGpu, k: usize) -> Result<()> {
        let gate_up = g.storage("f16 gate and up", k as u64 * 4);
        let input: Vec<_> = (0..2 * k)
            .map(|i| {
                let v = ((i * 8317 % 11399) as f32 - 5699.) / 269.;
                // Exercise an all-zero scale group and both signs, with
                // half rounding, subnormal values and a partial K64 group.
                let x = if k > 64 && i < 64 { 0.0 } else if i % 17 == 0 { v * 1.0e-6 } else { v };
                f16::from_f32(x)
            })
            .flat_map(|v| v.to_le_bytes())
            .collect();
        g.upload(&gate_up, &input);
        let a8 = QuantGpu::workspace(g, 1, k)?;
        let fused = q.bind_silu_m1(g, &a8, &gate_up, k)?;
        let activated = g.storage("f16 activated", k as u64 * 2);
        let u_silu = g.uniform("silu cfg", 16);
        let words = (k / 2) as u32;
        let grid = words.div_ceil(256);
        g.upload(&u_silu, bytemuck::cast_slice(&[words, words, grid, 0]));
        let silu = g.pipeline("silu baseline", &crate::shaders::silu_mul_split(k), "silu_mul_split", None)?;
        let silu_bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("silu baseline"),
            layout: &silu.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: gate_up.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: activated.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: u_silu.as_entire_binding() },
            ],
        });
        let u = g.uniform("quant cfg", 16);
        g.upload(&u, bytemuck::bytes_of(&Shape { m: 1, n: 0, k: k as u32, residual: 0 }));
        let pack = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quant baseline"),
            layout: &q.prepare.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: activated.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a8.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: u.as_entire_binding() },
            ],
        });
        let run = |combined| -> Result<Vec<u8>> {
            let mut e = g.device.create_command_encoder(&Default::default());
            // Clear so a missing fused write cannot pass by inheriting bytes.
            e.clear_buffer(&a8, 0, None);
            {
                let mut cp = e.begin_compute_pass(&Default::default());
                if combined {
                    q.run_silu(&mut cp, &fused);
                } else {
                    cp.set_pipeline(&silu);
                    cp.set_bind_group(0, &silu_bg, &[]);
                    cp.dispatch_workgroups(grid, 1, 1);
                    cp.set_pipeline(&q.prepare);
                    cp.set_bind_group(0, &pack, &[]);
                    cp.dispatch_workgroups(fused.groups, 1, 1);
                }
            }
            g.queue.submit([e.finish()]);
            g.readback(&a8, a8.size())
        };
        let baseline = run(false)?;
        let fused = run(true)?;
        ensure!(baseline == fused, "fused SiLU+A8 differs at k={k}: {:x?} vs {:x?}",
            &baseline[..8], &fused[..8]);

        Ok(())
    }

    fn verify_projection(
        g: &Gpu,
        q: &QuantGpu,
        serial: &QuantGpu,
        n: usize,
        k: usize,
        rows: &[usize],
    ) -> Result<()> {
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 19 % 167) as f32 - 83.) / 400.)
            .collect();
        let rw = RawTensor {
            dtype: Dtype::F32,
            shape: vec![n, k],
            data: w
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
                .into(),
        };
        let packed = PackedMatrix::pack(&rw, n, k)?;
        let w = g.storage("w8", packed.codes.len() as u64);
        g.upload(&w, &packed.codes);
        let s = g.storage("w8.scales", (packed.scales.len() * 4) as u64);
        g.upload(&s, bytemuck::cast_slice(&packed.scales));
        for &m in rows {
            let input: Vec<_> = (0..m * k)
                .map(|i| f16::from_f32(((i * 17 % 271) as f32 - 135.) / 200.))
                .collect();
            let a = PreparedA8::new(&input, m, k)?;
            let mut raw: Vec<_> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
            raw.resize(raw.len().div_ceil(4) * 4, 0);
            let x = g.storage("f16 input", raw.len() as u64);
            g.upload(&x, &raw);
            let y = g.storage("f16 output", (2 * m * n) as u64);
            let a8 = QuantGpu::workspace(g, m, k)?;
            for residual in [false, true] {
                let mut expected = vec![f16::from_f32(0.125); m * n];
                let start: Vec<_> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
                let run = |q: &QuantGpu| -> Result<Vec<u8>> {
                    g.upload(&y, &start);
                    let plan = q.bind(g, &a8, &x, &w, &s, &y, m, n, k, residual)?;
                    let mut e = g.device.create_command_encoder(&Default::default());
                    {
                        let mut cp = e.begin_compute_pass(&Default::default());
                        q.run(&mut cp, &plan);
                    }
                    g.queue.submit([e.finish()]);
                    g.readback(&y, (2 * m * n) as u64)
                };
                let values = run(q)?;
                let baseline = run(serial)?;
                ensure!(
                    values == baseline,
                    "W8A8 {m}x{n}x{k} residual={residual}: optimized and baseline differ"
                );
                // Compare the larger stress cases only against the original
                // GPU kernel, keeping the CPU reference small.
                if k > 131 || m > 33 {
                    continue;
                }
                packed.project(&a, &mut expected, residual);
                let got = values
                    .chunks_exact(2)
                    .map(|v| f16::from_le_bytes(v.try_into().unwrap()));
                for (i, (a, b)) in got.zip(&expected).enumerate() {
                    ensure!(
                        (a.to_f32() - b.to_f32()).abs() <= 0.0005,
                        "W8A8 {m}x{n}x{k} {residual}: output {i}: {a} vs {b}"
                    );
                }
            }
        }
        Ok(())
    }
}
