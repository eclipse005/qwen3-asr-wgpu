use anyhow::{bail, Context, Result};

/// A wgpu device plus the queue, adapter info and negotiated limits.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    /// Features actually enabled on the device (a subset of the adapter's).
    pub features: wgpu::Features,
    /// Compiled-pipeline cache, when the adapter supports and offers it.
    pub pipeline_cache: Option<wgpu::PipelineCache>,
    /// Where that cache is persisted.
    pub pipeline_cache_path: Option<std::path::PathBuf>,
}

/// A handle clone, not a second device: `wgpu::Device`/`Queue` are `Arc` inside,
/// so a cloned `Gpu` owns the same device.  Batch slots need this to build a
/// decoder that shares the first one's device without re-opening it.
impl Clone for Gpu {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            queue: self.queue.clone(),
            info: self.info.clone(),
            limits: self.limits.clone(),
            features: self.features,
            pipeline_cache: self.pipeline_cache.clone(),
            pipeline_cache_path: self.pipeline_cache_path.clone(),
        }
    }
}

/// Which device to run on.
///
/// One binary, several devices is the whole point of the port, so the choice is
/// explicit and enumerable rather than "whatever wgpu hands back": a caller can
/// run on the integrated GPU while the discrete one is busy, pin a backend for
/// an A/B, or address the same machine's adapters by index.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DeviceSelector {
    #[default]
    Auto,
    Runtime { api: wgpu::Backend, index: usize },
    Cpu,
    Index(usize),
    Name(String),
}

/// The compute runtimes this engine can run on, in the order it tries them.
///
/// `cpu` is our own implementation (see [`DeviceSelector::Cpu`]).  There is
/// deliberately no vendor-specific runtime beyond wgpu's own four: wgpu drives
/// Windows through D3D12 **compute**, not DirectML.
pub const RUNTIMES: &[(&str, wgpu::Backend)] = &[
    ("vulkan", wgpu::Backend::Vulkan),
    ("metal", wgpu::Backend::Metal),
    ("dx12", wgpu::Backend::Dx12),
    ("d3d12", wgpu::Backend::Dx12),
    ("gl", wgpu::Backend::Gl),
    ("webgpu", wgpu::Backend::BrowserWebGpu),
];

impl DeviceSelector {
    /// Parse a CLI-style spec.
    ///
    /// * `auto` — the default policy
    /// * `cpu` — the CPU implementation (currently refuses, see [`Self::Cpu`])
    /// * `<runtime>[:<index>]` — `vulkan`, `vulkan:1`, `dx12`, `metal:0`, `gl`
    /// * `#<n>` / `<n>` — raw index into [`list_devices`]
    /// * anything else — substring of the adapter name
    pub fn parse(spec: &str) -> Result<Self> {
        let s = spec.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if s.eq_ignore_ascii_case("cpu") {
            return Ok(Self::Cpu);
        }
        if s.eq_ignore_ascii_case("gpu") {
            bail!("`gpu` is a backend, not an adapter name — use Backend::Gpu or `--device gpu`");
        }
        if let Some(rest) = s.strip_prefix('#') {
            return Ok(Self::Index(rest.trim().parse().context("device index")?));
        }
        if let Ok(i) = s.parse::<usize>() {
            return Ok(Self::Index(i));
        }
        let (name, index) = match s.split_once(':') {
            Some((n, i)) => (n, i.trim().parse().context("runtime device index")?),
            None => (s, 0usize),
        };
        if let Some((_, api)) = RUNTIMES.iter().find(|(n, _)| name.eq_ignore_ascii_case(n)) {
            return Ok(Self::Runtime { api: *api, index });
        }
        Ok(Self::Name(s.to_lowercase()))
    }

    fn matches(&self, info: &wgpu::AdapterInfo) -> bool {
        match self {
            Self::Auto => true,
            Self::Name(n) => info.name.to_lowercase().contains(n),
            Self::Index(_) | Self::Cpu => true,
            Self::Runtime { api, .. } => info.backend == *api,
        }
    }
}

/// Discrete, then integrated, then virtual. A CPU adapter is not a GPU.
fn device_class(kind: wgpu::DeviceType) -> u8 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

/// A GPU whose own memory it renders and computes from — the only kind worth
/// stopping the probe walk at.  A software (CPU) adapter still lists and still
/// runs, but the tier below it may expose a real GPU, so it must not end the
/// walk.
fn is_real_gpu(kind: wgpu::DeviceType) -> bool {
    device_class(kind) <= 2
}

fn rank(info: &wgpu::AdapterInfo) -> (u8, u8) {
    (device_class(info.device_type), api_rank(info.backend))
}

/// Whether this OS's native compute API is Metal (an Apple platform).
const APPLE_NATIVE: bool = cfg!(any(target_os = "macos", target_os = "ios"));

/// The runtimes in the order [`rank`] prefers them on this OS.
///
/// Metal is the OS compute API on Apple platforms, where Vulkan needs a
/// portability layer, so the order is platform-specific; everywhere else Vulkan
/// is the native one.  Dx12 is the compatibility tier on Windows
/// ([`compat_backends`]) and `Gl` is always last — it is the fallback tier
/// ([`fallback_backends`]), probed only when no native backend exposes a real
/// GPU.
pub const API_RANK_ORDER: [wgpu::Backend; 5] = if APPLE_NATIVE {
    [
        wgpu::Backend::Metal,
        wgpu::Backend::Vulkan,
        wgpu::Backend::Dx12,
        wgpu::Backend::Gl,
        wgpu::Backend::BrowserWebGpu,
    ]
} else {
    [
        wgpu::Backend::Vulkan,
        wgpu::Backend::Metal,
        wgpu::Backend::Dx12,
        wgpu::Backend::Gl,
        wgpu::Backend::BrowserWebGpu,
    ]
};

/// Where `api` sits in [`API_RANK_ORDER`]; a backend the order does not know
/// sorts after every one it does.
pub fn api_rank(api: wgpu::Backend) -> u8 {
    API_RANK_ORDER
        .iter()
        .position(|known| *known == api)
        .unwrap_or(API_RANK_ORDER.len()) as u8
}

/// The native compute backends of this OS, best first.
///
/// `Gl` is deliberately absent.  On Windows the GL backend is WGL: creating its
/// `Instance` starts a hidden-window helper thread and loads `opengl32.dll` plus
/// the vendor's *OpenGL* ICD (Intel's `igxelpgicd64.dll`, for example) even when
/// nothing ever drives it.  That load must not happen in a Vulkan or Metal run:
/// a `Device` keeps the whole `wgpu_core::Global` — and with it every backend its
/// instance initialized — alive for the life of the process, so a stray GL
/// instance is not a local cost.  GL is still offered, one tier down.
pub fn primary_backends() -> &'static [wgpu::Backend] {
    if APPLE_NATIVE {
        // Metal is the OS compute API there; Vulkan needs a portability layer.
        &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// The OS compatibility backend: D3D12 on Windows, where the default `wgpu`
/// features give a compute driver for every vendor.  Nowhere else — Vulkan and
/// Metal already are the native path.
pub fn compat_backends() -> &'static [wgpu::Backend] {
    if cfg!(target_os = "windows") {
        &[wgpu::Backend::Dx12]
    } else {
        &[]
    }
}

/// The last-resort tier: probed only when no tier above it exposed a real GPU.
pub fn fallback_backends() -> &'static [wgpu::Backend] {
    &[wgpu::Backend::Gl]
}

/// One probing tier: the backends to try, in this order, each in its own
/// single-backend `wgpu::Instance`.  A tier is only reached when every tier above
/// it exposed nothing but software adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendTier {
    pub backends: Vec<wgpu::Backend>,
}

/// Which backends to initialize for `selector`, best tier first.
///
/// A pinned runtime (`--device vulkan`, `vulkan:1`, `metal`, `gl:2`, …) gets
/// exactly that one backend, so nothing else is ever initialized.  Everything
/// else — `auto` (the default), `cpu`, `#N`, a name substring — walks the native
/// tier, then the OS compatibility tier, then `Gl`.  Pure, so the tiering is
/// testable without a GPU.
pub fn backend_plan(selector: Option<&DeviceSelector>) -> Vec<BackendTier> {
    match selector {
        Some(DeviceSelector::Runtime { api, .. }) => vec![BackendTier {
            backends: vec![*api],
        }],
        // An empty tier (`compat_backends` off Windows) is not a tier.
        _ => [primary_backends(), compat_backends(), fallback_backends()]
            .into_iter()
            .filter(|backends| !backends.is_empty())
            .map(|backends| BackendTier {
                backends: backends.to_vec(),
            })
            .collect(),
    }
}

/// Human-readable plan, e.g. `vulkan/metal, then dx12, then gl`.
fn plan_label(plan: &[BackendTier]) -> String {
    plan.iter()
        .map(|tier| {
            tier.backends
                .iter()
                .map(|api| runtime_name(*api))
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect::<Vec<_>>()
        .join(", then ")
}

/// Enumerate one backend's adapters, in an `Instance` that initializes that
/// backend and no other.
///
/// A default `Instance` enables every runtime this build has, and creating it is
/// where the loaders of those runtimes get loaded: **127 ms** on this machine
/// against **20 ms** for a Vulkan-only instance, and D3D12's own enumeration is
/// another **924 ms** on top.  Here the flags and backend options stay the
/// defaults and only `backends` is narrowed, so a probe costs its own backend and
/// nothing else.
///
/// The instance comes back with its adapters because it has to outlive them (an
/// `Adapter` needs the driver context it was enumerated from).  Handing it back
/// instead of keeping it in a long-lived struct is what lets a losing backend be
/// torn down — driver state and all — before the next backend is initialized.
fn probe_backend(backend: wgpu::Backend) -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from(backend);
    let backends = desc.backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// Every adapter a tier walk found, with the instances that own them.
///
/// The instances are kept because each `Adapter` was enumerated from one.  A
/// `Device`/`Queue` shares that same `wgpu_core::Global`, so this is what keeps a
/// probed backend's driver loaded until the device is dropped.
pub struct ProbedAdapters {
    _instances: Vec<wgpu::Instance>,
    /// Plan order: tier by tier, [`probe_backend`] order within a tier.
    pub adapters: Vec<wgpu::Adapter>,
}

/// One tier's probe result: the adapters found, with the instances that own
/// them, and whether any of them is a real GPU.
struct TierProbe {
    _instances: Vec<wgpu::Instance>,
    adapters: Vec<wgpu::Adapter>,
}

impl TierProbe {
    fn has_real_gpu(&self) -> bool {
        self.adapters
            .iter()
            .any(|adapter| is_real_gpu(adapter.get_info().device_type))
    }
}

/// Probe one tier, best backend first, stopping at the first backend that
/// exposes a real GPU.
///
/// A backend that found nothing is dropped -- with the driver it loaded --
/// before the next backend is initialized.  Stopping inside the tier is what
/// keeps an Apple Metal run from also initializing Vulkan (and MoltenVK) once
/// Metal has already produced the GPU `auto` would pick: later backends in the
/// same tier rank lower, so they cannot change that pick.
fn probe_tier(tier: &BackendTier) -> TierProbe {
    let mut instances: Vec<wgpu::Instance> = Vec::new();
    let mut adapters: Vec<wgpu::Adapter> = Vec::new();
    for &backend in &tier.backends {
        let (instance, found) = probe_backend(backend);
        if found.is_empty() {
            // Nothing here: drop the instance -- and the driver it loaded --
            // before the next backend is initialized.
            drop(instance);
            continue;
        }
        let real_gpu = found
            .iter()
            .any(|adapter| is_real_gpu(adapter.get_info().device_type));
        instances.push(instance);
        adapters.extend(found);
        if real_gpu {
            break;
        }
    }
    TierProbe {
        _instances: instances,
        adapters,
    }
}

/// Walk `plan`, stopping at the first tier that exposes a real GPU.
///
/// Every backend gets its own `wgpu::Instance`, and one that found nothing is
/// dropped — with the driver it loaded — before the next backend is initialized.
/// That is what keeps a Vulkan run from ever loading the WGL loader or the D3D12
/// driver: the tier below is only initialized when the tier above exposed no
/// real GPU, which is exactly the iGPU-only laptop and Apple Silicon case where
/// `DiscreteGpu` alone would walk on into D3D12 (~1 s) and GL.  Within a tier,
/// [`probe_tier`] stops at the first backend that exposes a real GPU.
fn probe_plan(plan: &[BackendTier]) -> ProbedAdapters {
    let mut instances: Vec<wgpu::Instance> = Vec::new();
    let mut adapters: Vec<wgpu::Adapter> = Vec::new();
    for tier in plan {
        let probe = probe_tier(tier);
        let real_gpu = probe.has_real_gpu();
        instances.extend(probe._instances);
        adapters.extend(probe.adapters);
        if real_gpu {
            break;
        }
    }
    ProbedAdapters {
        _instances: instances,
        adapters,
    }
}

/// Every adapter the unpinned tier plan exposes, with the instances that own
/// them.
///
/// The probe binaries (`src/main.rs`, `src/bin/*.rs`) choose from this so they
/// choose from the same list `auto` would, and so a Vulkan or Metal adapter never
/// costs them a D3D12 stall or a WGL instance.
pub fn probe_adapters_tiered() -> ProbedAdapters {
    probe_plan(&backend_plan(None))
}

fn list_names(adapters: &[wgpu::Adapter]) -> String {
    let mut names = Vec::new();
    push_names(&mut names, adapters);
    names.join(", ")
}

fn push_names(out: &mut Vec<String>, adapters: &[wgpu::Adapter]) {
    for adapter in adapters {
        let info = adapter.get_info();
        let i = out.len();
        out.push(format!(
            "#{i} {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        ));
    }
}

type OpenedDevice = (
    wgpu::AdapterInfo,
    wgpu::Limits,
    wgpu::Device,
    wgpu::Queue,
);

/// Try every candidate in rank order until one opens.  `announce` prints the
/// skip line; it is on when another adapter (or another tier) will still be
/// tried after a failure.
async fn try_open_adapters(
    candidates: &[&wgpu::Adapter],
    announce: bool,
    opened: &mut Option<OpenedDevice>,
    skipped: &mut Option<anyhow::Error>,
) {
    for adapter in candidates {
        let info = adapter.get_info();
        let features = adapter.features();
        let limits = adapter.limits();
        match adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("qwen3-asr-wgpu"),
                // `BUFFER_BINDING_ARRAY` is what lets one batched dispatch
                // reach every slot's own buffer (`Xs[wgid.z]`) instead of
                // packing the slots into one allocation and re-deriving a
                // stride in every kernel -- see `shaders::gemv_batch_slots`.
                required_features: features
                    & (wgpu::Features::TIMESTAMP_QUERY
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                        | wgpu::Features::SUBGROUP
                        | wgpu::Features::BUFFER_BINDING_ARRAY
                        | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
                        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
                        | wgpu::Features::SHADER_F16
                        | wgpu::Features::PIPELINE_CACHE),
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
        {
            Ok((device, queue)) => {
                *opened = Some((info, limits, device, queue));
                return;
            }
            Err(e) => {
                if announce {
                    eprintln!(
                        "qwen3-asr: skip {} ({:?}, {:?}): {e:#}",
                        info.name, info.backend, info.device_type
                    );
                }
                *skipped = Some(e.into());
            }
        }
    }
}

/// Select from the combined tier-walk list for a pinned selector: a raw
/// `#index` or a runtime (`vulkan:1`).  `Auto` and name searches walk tier by
/// tier in [`Gpu::new_with`].
fn select_candidates<'a>(
    selector: &DeviceSelector,
    adapters: &'a [wgpu::Adapter],
) -> Result<Vec<&'a wgpu::Adapter>> {
    match selector {
        DeviceSelector::Index(i) => {
            let adapter = adapters.get(*i).ok_or_else(|| {
                anyhow::anyhow!(
                    "device #{i} does not exist ({} adapter(s) visible: {})",
                    adapters.len(),
                    list_names(adapters)
                )
            })?;
            Ok(vec![adapter])
        }
        DeviceSelector::Runtime { index, .. } => {
            let mut hits: Vec<&wgpu::Adapter> = adapters
                .iter()
                .filter(|a| selector.matches(&a.get_info()))
                .collect();
            if hits.is_empty() {
                bail!(
                    "no adapter matching {selector:?} (visible: {})",
                    list_names(adapters)
                );
            }
            hits.sort_by_key(|a| rank(&a.get_info()));
            let adapter = hits.get(*index).copied().ok_or_else(|| {
                anyhow::anyhow!(
                    "that runtime has {} device(s), index {index} is out of range",
                    hits.len()
                )
            })?;
            Ok(vec![adapter])
        }
        DeviceSelector::Auto | DeviceSelector::Name(_) | DeviceSelector::Cpu => {
            unreachable!("pinned selectors only: {selector:?}")
        }
    }
}

/// One enumerated adapter — everything you need to *choose* a device, and to
/// know whether it can run this engine at all, without creating one.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub driver_info: String,
    /// `max_storage_buffer_binding_size` — the limit the tiling exists for.
    pub max_binding_bytes: u64,
    pub max_workgroup_storage: u32,
    pub subgroup: bool,
    /// The adapter's promised subgroup width range.  Kernels that fold lane xors
    /// need `32..=32`; anything else must take the shared-memory path.
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub timestamps: bool,
    /// PCI ids — information for the listing, never a selector.
    pub vendor_id: u32,
    pub device_id: u32,
}

impl DeviceInfo {
    /// One line, same shape as [`Gpu::describe`].
    pub fn describe(&self) -> String {
        let sg = if !self.subgroup {
            "none".to_string()
        } else if self.subgroup_min == self.subgroup_max {
            self.subgroup_min.to_string()
        } else {
            format!("{}..{}", self.subgroup_min, self.subgroup_max)
        };
        format!(
            "{} ({:?}, {:?}) | {} {} | wg workgroup storage {} B, binding {} MiB, subgroup {sg}",
            self.name,
            self.backend,
            self.device_type,
            self.driver,
            self.driver_info,
            self.max_workgroup_storage,
            self.max_binding_bytes / (1024 * 1024),
        )
    }

    fn from_adapter(a: &wgpu::Adapter) -> Self {
        let i = a.get_info();
        let l = a.limits();
        let f = a.features();
        Self {
            name: i.name,
            backend: i.backend,
            device_type: i.device_type,
            driver: i.driver,
            driver_info: i.driver_info,
            max_binding_bytes: l.max_storage_buffer_binding_size,
            max_workgroup_storage: l.max_compute_workgroup_storage_size,
            subgroup: f.contains(wgpu::Features::SUBGROUP),
            subgroup_min: i.subgroup_min_size,
            subgroup_max: i.subgroup_max_size,
            timestamps: f.contains(wgpu::Features::TIMESTAMP_QUERY),
            vendor_id: i.vendor,
            device_id: i.device,
        }
    }
}

/// Every adapter the [`DeviceSelector::Auto`] tier walk exposes, in probe order —
/// the order [`DeviceSelector::Index`] indexes into.  Tiers are walked until one
/// exposes a real GPU, so this is the list `auto` picks from when a device in it
/// opens (an `Auto` open failure falls through to the lower tiers), and it never
/// initializes D3D12 or GL on a machine whose native backend is enough.  Note
/// this is one entry per *(device, graphics API)* pair: the same physical GPU
/// appears once per API it is reachable through.
pub async fn list_devices() -> Vec<DeviceInfo> {
    probe_plan(&backend_plan(None))
        .adapters
        .iter()
        .map(DeviceInfo::from_adapter)
        .collect()
}

/// One selectable target, named the way [`DeviceSelector::parse`] wants it:
/// `vulkan:0`, `dx12:1`, …  This is the user-facing list — the runtime is the
/// axis, the vendor and device class are *information*, because a card of one
/// vendor is reachable through several runtimes and those are different code
/// paths.
#[derive(Debug, Clone)]
pub struct DeviceTarget {
    /// `<runtime>:<index>`, e.g. `vulkan:1` — feed it back via `--device`.
    pub spec: String,
    pub info: DeviceInfo,
    /// True when [`DeviceSelector::Auto`] would pick this target.
    pub is_default: bool,
}

impl DeviceTarget {
    /// `vulkan:0  NVIDIA P104-100 (NVIDIA, dGPU, driver 572.75) binding 2047 MiB, subgroup 32`
    pub fn describe(&self) -> String {
        let sg = if !self.info.subgroup {
            "no subgroup".to_string()
        } else if self.info.subgroup_min == self.info.subgroup_max {
            format!("subgroup {}", self.info.subgroup_min)
        } else {
            format!("subgroup {}..{}", self.info.subgroup_min, self.info.subgroup_max)
        };
        format!(
            "{}{:<10} {} ({}, {}, driver {}) binding {} MiB, {sg}",
            if self.is_default { "* " } else { "  " },
            self.spec,
            self.info.name,
            vendor_label(self.info.vendor_id),
            self.info.device_type_str(),
            self.info.driver,
            self.info.max_binding_bytes / (1024 * 1024),
        )
    }
}

impl DeviceInfo {
    fn device_type_str(&self) -> &'static str {
        match self.device_type {
            wgpu::DeviceType::DiscreteGpu => "dGPU",
            wgpu::DeviceType::IntegratedGpu => "iGPU",
            wgpu::DeviceType::VirtualGpu => "vGPU",
            wgpu::DeviceType::Cpu => "CPU",
            _ => "other",
        }
    }
}

fn vendor_label(id: u32) -> &'static str {
    match id {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x1414 => "Microsoft",
        _ => "other",
    }
}

/// The user-facing device list: every adapter the [`DeviceSelector::Auto`] tier
/// walk exposes, named `<runtime>:<index>`, with the runtime's devices ordered
/// discrete-before-integrated (so the index is stable), and the whole list
/// ordered by [`rank`] with the default marked.
pub async fn list_targets() -> Vec<DeviceTarget> {
    let probe = probe_plan(&backend_plan(None));
    let mut infos: Vec<DeviceInfo> = probe.adapters.iter().map(DeviceInfo::from_adapter).collect();
    infos.sort_by_key(|d| (rank_of(d), d.name.clone()));

    let mut per_runtime: std::collections::HashMap<wgpu::Backend, usize> =
        std::collections::HashMap::new();
    let mut targets: Vec<DeviceTarget> = Vec::new();
    for info in infos {
        let api = info.backend;
        let n = *per_runtime.entry(api).or_insert(0);
        per_runtime.insert(api, n + 1);
        targets.push(DeviceTarget {
            spec: format!("{}:{n}", runtime_name(api)),
            info,
            is_default: false,
        });
    }
    if let Some(first) = targets.first_mut() {
        first.is_default = true;
    }
    targets
}

/// The name users type for a runtime (and what `warn`/`skip` messages say).
pub fn runtime_name(api: wgpu::Backend) -> &'static str {
    RUNTIMES
        .iter()
        .find(|(_, b)| *b == api)
        .map(|(n, _)| *n)
        .unwrap_or("other")
}

fn rank_of(d: &DeviceInfo) -> (u8, u8) {
    (device_class(d.device_type), api_rank(d.backend))
}

impl Gpu {
    /// Enumerate adapters and pick one.  `prefer` matches a case-insensitive
    /// substring of the adapter name (e.g. `"nvidia"`, `"intel"`); without it
    /// Auto tries discrete, then integrated, then a virtual GPU, and skips CPU adapters.
    ///
    /// Shorthand for [`Gpu::new_with`] with [`DeviceSelector::Name`] / `Auto`.
    pub async fn new(prefer: Option<&str>) -> Result<Self> {
        let sel = match prefer {
            Some(p) => DeviceSelector::parse(p)?,
            None => DeviceSelector::Auto,
        };
        Self::new_with(sel).await
    }

    /// The explicit form: choose a runtime (`vulkan`, `dx12`, `metal`, `gl`) and
    /// which device of it, or a raw index / name.
    ///
    /// `Auto` walks the OS-native tier first and only falls through to the
    /// compatibility tier (D3D12 on Windows) and GL when no device above opens;
    /// within a tier it stops at the first backend that exposes a real GPU.  A
    /// named adapter searches tiers in the same order until its name matches.
    ///
    /// Shorthand: `Gpu::new(Some("vulkan:1"))`.
    pub async fn new_with(selector: DeviceSelector) -> Result<Self> {
        if selector == DeviceSelector::Cpu {
            bail!(
                "DeviceSelector::Cpu is the host backend, not a wgpu device — \
                 use WgpuAsr::load_on(.., DeviceSelector::Cpu) or `transcribe --cpu-dec`"
            );
        }
        // One backend per `wgpu::Instance`, and only the tiers the plan needs: a
        // losing backend's instance — and the driver it loaded — is dropped while
        // probing.  Once `request_device` succeeds, the device's
        // `wgpu_core::Global` keeps the winning backend loaded.
        let plan = backend_plan(Some(&selector));
        let mut probe_time = std::time::Duration::ZERO;
        let mut open_time = std::time::Duration::ZERO;
        let mut opened: Option<OpenedDevice> = None;
        let mut skipped: Option<anyhow::Error> = None;
        let mut visible: Vec<String> = Vec::new();

        match &selector {
            // `Auto` and a name search walk tier by tier: a tier whose devices
            // do not open (or do not match the name) must not hide a usable
            // device in the tier below.  Within a tier, `Auto` tries every real
            // GPU, discrete first; a name takes its best match.
            DeviceSelector::Auto | DeviceSelector::Name(_) => {
                let by_name = matches!(&selector, DeviceSelector::Name(_));
                for tier in &plan {
                    let t_probe = std::time::Instant::now();
                    let probe = probe_tier(tier);
                    probe_time += t_probe.elapsed();
                    push_names(&mut visible, &probe.adapters);
                    let mut hits: Vec<&wgpu::Adapter> = probe
                        .adapters
                        .iter()
                        .filter(|a| {
                            if by_name {
                                selector.matches(&a.get_info())
                            } else {
                                is_real_gpu(a.get_info().device_type)
                            }
                        })
                        .collect();
                    if hits.is_empty() {
                        continue;
                    }
                    hits.sort_by_key(|a| rank(&a.get_info()));
                    let candidates: Vec<&wgpu::Adapter> = if by_name {
                        vec![hits[0]]
                    } else {
                        hits
                    };
                    let t_open = std::time::Instant::now();
                    try_open_adapters(
                        &candidates,
                        !by_name || candidates.len() > 1,
                        &mut opened,
                        &mut skipped,
                    )
                    .await;
                    open_time += t_open.elapsed();
                    if opened.is_some() {
                        break;
                    }
                    if by_name {
                        // A named adapter is pinned to its best match: an open
                        // failure is the answer, not a reason to try a lower tier.
                        break;
                    }
                }
            }
            DeviceSelector::Index(_) | DeviceSelector::Runtime { .. } => {
                let t_probe = std::time::Instant::now();
                let probe = probe_plan(&plan);
                probe_time = t_probe.elapsed();
                if probe.adapters.is_empty() {
                    bail!(
                        "no wgpu adapters found (selector {selector:?}, probed {}); try listing them first",
                        plan_label(&plan)
                    );
                }
                let candidates = select_candidates(&selector, &probe.adapters)?;
                let t_open = std::time::Instant::now();
                try_open_adapters(
                    &candidates,
                    candidates.len() > 1,
                    &mut opened,
                    &mut skipped,
                )
                .await;
                open_time = t_open.elapsed();
            }
            DeviceSelector::Cpu => unreachable!("rejected above"),
        }
        crate::load_trace::note_dur("gpu: instance + enumerate", probe_time);
        crate::load_trace::note_dur("gpu: request_device", open_time);

        let Some((info, limits, device, queue)) = opened else {
            if let Some(e) = skipped {
                return Err(e.context("request_device"));
            }
            if visible.is_empty() {
                bail!(
                    "no wgpu adapters found (selector {selector:?}, probed {}); try listing them first",
                    plan_label(&plan)
                );
            }
            let hint = if matches!(&selector, DeviceSelector::Auto) {
                String::new()
            } else {
                format!(" matching {selector:?}")
            };
            bail!("no adapter{hint} (visible: {})", visible.join(", "));
        };

        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            eprintln!("[wgpu uncaptured error] {e}");
        }));

        // Only use the features the device actually granted.  `fallback: true`
        // makes a stale or foreign cache blob a miss rather than a failure.
        let enabled_features = device.features();
        let (pipeline_cache, pipeline_cache_path) =
            match pipeline_cache_path(&info).filter(|_| enabled_features.contains(wgpu::Features::PIPELINE_CACHE)) {
                Some(path) => {
                    let seed = std::fs::read(&path).ok();
                    // SAFETY: the blob is driver-produced opaque data from our
                    // own adapter-keyed cache.  `fallback: true` means an old
                    // or incompatible blob is ignored, not trusted as-is.
                    let cache = unsafe {
                        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                            label: Some("pipeline_cache"),
                            data: seed.as_deref(),
                            fallback: true,
                        })
                    };
                    (Some(cache), Some(path))
                }
                None => (None, None),
            };

        Ok(Self {
            device,
            queue,
            info,
            limits,
            features: enabled_features,
            pipeline_cache,
            pipeline_cache_path,
        })
    }

    /// Persist compiled pipelines so the next process starts warm.
    ///
    /// Silent on success: only `QASR_LOAD_TRACE=1` prints the timing.  Callers
    /// treat an error as best-effort and continue.
    pub fn save_pipeline_cache(&self) -> Result<()> {
        let t = std::time::Instant::now();
        let result = (|| {
            let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
                return Ok(());
            };
            let Some(data) = cache.get_data() else { return Ok(()) };
            if data.is_empty() || std::fs::read(path).ok().as_deref() == Some(data.as_slice()) {
                return Ok(());
            }
            let file_name = path.file_name().context("pipeline cache path has no file name")?;
            let dir = path.parent().context("pipeline cache path has no parent")?;
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
            let mut tmp = path.clone();
            let name = format!(
                "{}.tmp-{}-{:?}",
                file_name.to_string_lossy(),
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            );
            tmp.set_file_name(name);
            std::fs::write(&tmp, &data).with_context(|| format!("write {}", tmp.display()))?;
            if std::fs::rename(&tmp, path).is_err() {
                // Windows rename cannot replace an existing file; a direct
                // write is still better than losing the cache.
                std::fs::write(path, &data).with_context(|| format!("write {}", path.display()))?;
                let _ = std::fs::remove_file(&tmp);
            }
            Ok(())
        })();
        crate::load_trace::note("gpu: save_pipeline_cache", t);
        result
    }

    /// Whether the device supports native f16 arithmetic in shaders.
    pub fn has_f16(&self) -> bool {
        self.features.contains(wgpu::Features::SHADER_F16)
    }

    /// Whether the device supports WGSL subgroup builtins.
    pub fn has_subgroups(&self) -> bool {
        self.features.contains(wgpu::Features::SUBGROUP)
    }

    /// Whether the shipped 32-lane XOR-butterfly reductions are valid.
    pub fn subgroup32(&self) -> bool {
        self.has_subgroups()
            && self.info.subgroup_min_size == 32
            && self.info.subgroup_max_size == 32
    }

    /// Which subgroup reduction shape this device can use.
    pub fn subgroup_mode(&self) -> crate::shaders::SubgroupMode {
        subgroup_mode(self.has_subgroups(), self.info.subgroup_min_size, self.info.subgroup_max_size)
    }

    /// Whether to build native-f16 GEMMs.  `QASR_F16_KERNEL=0` disables them.
    pub fn use_f16_kernel(&self) -> bool {
        f16_kernel_enabled(self.has_f16(), std::env::var("QASR_F16_KERNEL").ok())
    }

    /// Whether short prefills should use the 64×64 GEMM tile on this device.
    ///
    /// A non-f16 GPU is kept on the 128×128 tile unless the override explicitly
    /// asks for 64×64; f16-capable devices switch automatically up to 512 rows.
    pub fn use_tile64(&self, m: usize) -> bool {
        tile64_enabled(self.has_f16(), m, std::env::var("QASR_TILE64").ok())
    }

    /// Whether the device can run the binding-array batch decode kernels.
    /// `QASR_BINDING_ARRAY=0` disables them for A/B testing.
    pub fn supports_binding_array(&self) -> bool {
        binding_array_supported(
            self.features,
            self.limits.max_binding_array_elements_per_shader_stage,
            std::env::var("QASR_BINDING_ARRAY").ok(),
        )
    }

    /// One-line description for logs and reports.
    pub fn describe(&self) -> String {
        format!(
            "{} ({:?}, {:?}) | {} {} | wg workgroup storage {} B, maxStorageBufferBindingSize {} MiB",
            self.info.name,
            self.info.backend,
            self.info.device_type,
            self.info.driver,
            self.info.driver_info,
            self.limits.max_compute_workgroup_storage_size,
            self.limits.max_storage_buffer_binding_size / (1024 * 1024),
        )
    }

    /// Storage buffer sized `bytes` rounded up to a 16-byte multiple.
    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 15) & !15;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 15) & !15;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Runtime-sized deferred write (queue ordering makes it visible to work
    /// submitted afterwards).  For multi-megabyte *load-time* transfers use
    /// [`Gpu::uploader`] instead — deferred staging must be bounded.
    pub fn upload(&self, buf: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buf, 0, data);
    }

    /// [`Gpu::upload`] at an explicit offset — for uniform buffers carrying one
    /// cfg per dispatch slot (see `decoder::prefill`'s slab cfgs).
    pub fn write_at(&self, buf: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.queue.write_buffer(buf, offset, data);
    }

    /// Submit an empty command buffer and wait for the queue to drain.  This
    /// retires every deferred `write_buffer` copy and frees their staging.
    pub fn flush(&self) -> Result<()> {
        self.pump()?;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll for flush")?;
        Ok(())
    }

    /// Submit without waiting.
    ///
    /// `queue.write_buffer` only *stages* its copies; they do not start moving
    /// until the next submission.  A load that stages a whole model and submits
    /// once therefore leaves the bus idle through every conversion and every
    /// memcpy and then pays the entire transfer at the end — the pump is what
    /// lets the DMA of one chunk run against the host preparing the next.
    pub fn pump(&self) -> Result<()> {
        let enc = self.device.create_command_encoder(&Default::default());
        self.queue.submit([enc.finish()]);
        Ok(())
    }

    /// Start a bulk upload session (load-time weight transfer).
    pub fn uploader(&self) -> BulkUpload<'_> {
        BulkUpload { gpu: self, pending: 0 }
    }

    /// [`Self::readback`] from a byte offset: a batched caller can pull one
    /// item's rows out of a shared buffer without moving the rest.
    pub fn readback_at(&self, buf: &wgpu::Buffer, offset: u64, bytes: u64) -> Result<Vec<u8>> {
        Ok(self.readback_span(buf, offset, bytes)?.0)
    }

    /// [`Self::readback`] plus the offset it started at, so a caller that reads
    /// several spans can hand them out in order.
    fn readback_span(&self, buf: &wgpu::Buffer, offset: u64, bytes: u64) -> Result<(Vec<u8>, u64)> {
        let size = (bytes + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_at"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, offset, &staging, 0, size.max(4));
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let out = {
            let d = slice.get_mapped_range()?;
            d[..bytes as usize].to_vec()
        };
        staging.unmap();
        Ok((out, offset))
    }

    pub fn readback(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let size = (bytes + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size.max(4));
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll for readback")?;
        rx.recv().context("map callback dropped")?.context("map buffer")?;
        let mut data = slice.get_mapped_range()?.to_vec();
        staging.unmap();
        data.truncate(bytes as usize);
        Ok(data)
    }

    /// Compile a WGSL module + compute pipeline, surfacing validation errors
    /// instead of letting them turn into an opaque panic later.  `layout`
    /// attaches an explicit pipeline layout — required whenever one bind group
    /// is shared across other pipelines, because wgpu's implicit layouts are
    /// pipeline-exclusive.
    pub fn pipeline(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
        layout: Option<&wgpu::PipelineLayout>,
    ) -> Result<wgpu::ComputePipeline> {
        let source = assemble_wgsl("", wgsl);
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: self.pipeline_cache.as_ref(),
        });
        let err = pollster::block_on(guard.pop());
        if let Some(e) = err {
            bail!("pipeline {label} failed validation: {e}");
        }
        Ok(pipe)
    }

    /// Build several pipelines at once, keyed by label.
    ///
    /// Every job is independent — same device, no shared bind group — and the
    /// expensive part is the backend compiling the pipeline (naga's HLSL/SPIR-V
    /// round trip plus the driver's own shader compiler), which runs on the
    /// calling thread and holds no lock.  So this is the one load stage that
    /// scales with cores, and on DX12 it is *the* load stage: **24 shaders take
    /// 6.4 s one at a time and 1.15 s across the pool** (6.4 s / 397 ms per
    /// shader, measured; Vulkan: 567 ms → 11 ms).  Weights are not involved.
    ///
    /// Returns the first error in job order, with the label of the pipeline it
    /// belongs to, so a bad shader still reads like the sequential version.
    pub fn pipelines(
        &self,
        jobs: &[PipeJob<'_>],
    ) -> Result<std::collections::HashMap<String, wgpu::ComputePipeline>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        if jobs.is_empty() {
            return Ok(std::collections::HashMap::new());
        }
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(jobs.len());
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::OnceLock<Result<wgpu::ComputePipeline>>> =
            (0..jobs.len()).map(|_| std::sync::OnceLock::new()).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let built = self
                        .pipeline(job.label, &job.wgsl, job.entry, job.layout)
                        .with_context(|| format!("build pipeline {}", job.label));
                    let _ = slots[i].set(built);
                });
            }
        });
        let mut out = std::collections::HashMap::with_capacity(jobs.len());
        for (slot, job) in slots.into_iter().zip(jobs) {
            let pipe = slot
                .into_inner()
                .expect("every job is picked up by a worker")?;
            anyhow::ensure!(
                out.insert(job.label.to_string(), pipe).is_none(),
                "duplicate pipeline label {:?}",
                job.label
            );
        }
        Ok(out)
    }
}

/// Where the pipeline cache for this adapter lives: one file per
/// (vendor, device, backend, driver) under the user's cache directory.
fn pipeline_cache_path(info: &wgpu::AdapterInfo) -> Option<std::path::PathBuf> {
    let root = std::env::var_os("QASR_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from))
        .or_else(|| std::env::var_os("XDG_CACHE_HOME").map(std::path::PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .or_else(|| Some(std::env::temp_dir()))?;
    let field = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
                    || c.is_whitespace()
                {
                    '_'
                } else {
                    c
                }
            })
            .collect()
    };
    let key = format!(
        "{:04x}-{:04x}-{:?}-{}-{}",
        info.vendor,
        info.device,
        info.backend,
        field(&info.driver),
        field(&info.driver_info)
    );
    Some(root.join("qwen3-asr-wgpu").join(format!("{key}.pipeline_cache")))
}

/// Classify subgroup width without touching a GPU.
fn subgroup_mode(has_subgroups: bool, min: u32, max: u32) -> crate::shaders::SubgroupMode {
    use crate::shaders::SubgroupMode;
    if !has_subgroups {
        SubgroupMode::None
    } else if min == 32 && max == 32 {
        SubgroupMode::Warp32
    } else if min >= 32 && min.is_multiple_of(32) && max >= min && max.is_multiple_of(32) {
        SubgroupMode::Warp64
    } else {
        SubgroupMode::Generic
    }
}

/// Whether the f16 kernels are enabled, for a capability value and env override.
fn f16_kernel_enabled(has_f16: bool, override_value: Option<String>) -> bool {
    match override_value
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("0" | "off" | "no" | "false") => false,
        _ => has_f16,
    }
}

/// Whether short prefills use the 64×64 tile, from capability and env override.
fn tile64_enabled(has_f16: bool, m: usize, override_value: Option<String>) -> bool {
    match override_value
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("1" | "on" | "yes" | "true") => true,
        Some("0" | "off" | "no" | "false") => false,
        _ => has_f16 && m <= 512,
    }
}

/// Whether binding-array batch decode is usable, for pure capability values.
fn binding_array_supported(
    features: wgpu::Features,
    max_elements: u32,
    override_value: Option<String>,
) -> bool {
    if let Some("0" | "off" | "no" | "false") = override_value
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref() { return false }
    features.contains(
        wgpu::Features::BUFFER_BINDING_ARRAY
            | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
    ) && max_elements >= crate::decoder::MAX_BATCH as u32
}

/// Put WGSL `enable` directives ahead of the prelude.
///
/// WGSL requires module-scope `enable` directives before declarations; a
/// shader generator may emit them at the top of its own source while a prelude
/// begins with a function definition.
pub(crate) fn assemble_wgsl(prelude: &str, wgsl: &str) -> String {
    let mut rest = wgsl;
    let mut enables = String::new();
    loop {
        let trim = rest.trim_start_matches([' ', '\t', '\r', '\n']);
        if !trim.starts_with("enable ") {
            break;
        }
        let Some(end) = trim.find(';') else { break };
        let (directive, tail) = trim.split_at(end + 1);
        enables.push_str(directive.trim());
        enables.push('\n');
        rest = tail;
    }
    format!("{enables}{prelude}{rest}")
}

/// One compute pipeline for [`Gpu::pipelines`].
///
/// The WGSL is owned because the shader generators return a fresh `String` per
/// call and the batch outlives the expression that produced it.
pub struct PipeJob<'a> {
    pub label: &'a str,
    pub wgsl: String,
    pub entry: &'a str,
    pub layout: Option<&'a wgpu::PipelineLayout>,
}

impl<'a> PipeJob<'a> {
    pub fn new(
        label: &'a str,
        wgsl: String,
        entry: &'a str,
        layout: Option<&'a wgpu::PipelineLayout>,
    ) -> Self {
        Self {
            label,
            wgsl,
            entry,
            layout,
        }
    }
}

const STAGING_BUDGET: u64 = 256 << 20;

/// Load-time upload session with bounded outstanding staging.
///
/// Route every model-load transfer through one of these (`Gpu::uploader`);
/// runtime-sized writes (rope tables, token slots, KV seeding) stay on the
/// deferred [`Gpu::upload`] path, where queue ordering already guarantees
/// visibility and the volumes are tiny.
pub struct BulkUpload<'a> {
    gpu: &'a Gpu,
    pending: u64,
}

impl<'a> BulkUpload<'a> {
    /// Allocate a 16B-padded storage buffer (as [`Gpu::storage`]).
    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.gpu.storage(label, bytes)
    }

    /// Allocate a uniform buffer (as [`Gpu::uniform`]).
    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.gpu.uniform(label, bytes)
    }

    /// Stage `data` into `buf`.  Pieces larger than the budget are split so a
    /// single staging buffer can never exceed it.
    ///
    /// Every [`STAGING_BUDGET`] bytes the staged copies are *submitted* — not
    /// waited on — so their DMA runs while the caller converts and stages the
    /// next chunk.  Without that the whole transfer lands on the final
    /// [`Self::finish`]: measured, that is 3.9 s against 3.3 s for the same
    /// 0.6 B model, because the bus sits idle through every conversion and
    /// every staging memcpy.  The budget is what bounds how much can be in
    /// flight.
    pub fn upload(&mut self, buf: &wgpu::Buffer, data: &[u8]) -> Result<()> {
        self.upload_at(buf, 0, data)
    }

    /// [`Self::upload`] at an explicit offset — so a fused matrix (`q|k|v`,
    /// `gate|up`) can be written part by part instead of being concatenated on
    /// the host first.  The offset must be a multiple of 4 (wgpu's copy
    /// alignment); every f16 row is a multiple of 2, and every call site here
    /// passes whole matrices.
    pub fn upload_at(&mut self, buf: &wgpu::Buffer, offset: u64, data: &[u8]) -> Result<()> {
        anyhow::ensure!(offset.is_multiple_of(4), "upload offset {offset} is not 4-byte aligned");
        let budget = (STAGING_BUDGET as usize).max(1);
        let mut off = offset;
        for piece in data.chunks(budget) {
            if self.pending + piece.len() as u64 > STAGING_BUDGET {
                self.pump()?;
            }
            let t = std::time::Instant::now();
            self.gpu.queue.write_buffer(buf, off, piece);
            crate::load_trace::transfer::add_write(
                t.elapsed().as_nanos() as u64,
                piece.len() as u64,
            );
            self.pending += piece.len() as u64;
            off += piece.len() as u64;
        }
        Ok(())
    }

    /// Allocate a storage buffer and fill it from `pieces`, each `(offset, bytes)`.
    ///
    /// The pieces come straight out of [`crate::weights`] in the layout the
    /// kernels want, so a fused matrix is never materialised twice: an f16
    /// checkpoint contributes its own mapped bytes, a bf16 one a single
    /// narrowing pass into the destination layout.
    pub fn upload_pieces(
        &mut self,
        label: &str,
        pieces: &[(u64, bytes::Bytes)],
    ) -> Result<wgpu::Buffer> {
        let total: u64 = pieces.iter().map(|(_, b)| b.len() as u64).sum();
        let buf = self.storage(label, total);
        for (off, data) in pieces {
            self.upload_at(&buf, *off, data)?;
        }
        Ok(buf)
    }

    /// Retire whatever is still staged.  Call before the first real dispatch.
    pub fn finish(mut self) -> Result<()> {
        if self.pending > 0 {
            self.flush()?;
        }
        Ok(())
    }

    /// Submit the staged copies without waiting for them.
    fn pump(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        self.gpu.pump()?;
        crate::load_trace::transfer::add_submit(t.elapsed().as_nanos() as u64);
        self.pending = 0;
        Ok(())
    }

    /// Submit and wait — the last one, where the transfer really is the wait.
    fn flush(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        self.gpu.flush()?;
        crate::load_trace::transfer::add_wait(t.elapsed().as_nanos() as u64);
        self.pending = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::SubgroupMode;

    fn binding_features() -> wgpu::Features {
        wgpu::Features::BUFFER_BINDING_ARRAY
            | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
    }

    #[test]
    fn assemble_wgsl_hoists_single_enable_above_prelude() {
        let out = assemble_wgsl("fn prelude() {}\n", "enable f16;\nfn main() {}\n");
        assert_eq!(out, "enable f16;\nfn prelude() {}\n\nfn main() {}\n");
    }

    #[test]
    fn assemble_wgsl_hoists_multiple_enables_above_prelude() {
        let out = assemble_wgsl(
            "fn prelude() {}\n",
            "\n  enable f16;\n enable wgpu_binding_array;\n\nfn main() {}\n",
        );
        assert_eq!(
            out,
            "enable f16;\nenable wgpu_binding_array;\nfn prelude() {}\n\n\nfn main() {}\n"
        );
    }

    #[test]
    fn assemble_wgsl_leaves_plain_wgsl_unchanged() {
        let out = assemble_wgsl("fn prelude() {}\n", "fn main() {}\n");
        assert_eq!(out, "fn prelude() {}\nfn main() {}\n");
    }

    #[test]
    fn assemble_wgsl_works_with_empty_prelude() {
        let out = assemble_wgsl("", "enable f16;\nfn main() {}\n");
        assert_eq!(out, "enable f16;\n\nfn main() {}\n");
    }

    #[test]
    fn subgroup_mode_classifies_widths() {
        assert_eq!(subgroup_mode(false, 8, 16), SubgroupMode::None);
        assert_eq!(subgroup_mode(true, 32, 32), SubgroupMode::Warp32);
        assert_eq!(subgroup_mode(true, 64, 64), SubgroupMode::Warp64);
        assert_eq!(subgroup_mode(true, 32, 64), SubgroupMode::Warp64);
        assert_eq!(subgroup_mode(true, 8, 16), SubgroupMode::Generic);
        assert_eq!(subgroup_mode(true, 16, 32), SubgroupMode::Generic);
        assert_eq!(subgroup_mode(true, 8, 32), SubgroupMode::Generic);
    }

    #[test]
    fn supports_binding_array_requires_all_features_and_limit() {
        let n = crate::decoder::MAX_BATCH as u32;
        assert!(!binding_array_supported(
            wgpu::Features::empty(),
            n,
            None
        ));
        assert!(!binding_array_supported(
            wgpu::Features::BUFFER_BINDING_ARRAY
                | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY,
            n,
            None
        ));
        assert!(!binding_array_supported(
            binding_features() - wgpu::Features::BUFFER_BINDING_ARRAY,
            n,
            None
        ));
        assert!(!binding_array_supported(
            binding_features() - wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY,
            n,
            None
        ));
        assert!(!binding_array_supported(
            binding_features()
                - wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            n,
            None
        ));
        assert!(!binding_array_supported(binding_features(), n - 1, None));
        assert!(binding_array_supported(binding_features(), n, None));
        assert!(!binding_array_supported(
            binding_features(),
            n,
            Some(" 0 ".to_string())
        ));
    }

    #[test]
    fn use_f16_kernel_respects_capability_and_override() {
        assert!(!f16_kernel_enabled(false, None));
        assert!(f16_kernel_enabled(true, None));
        assert!(!f16_kernel_enabled(true, Some("0".to_string())));
        assert!(!f16_kernel_enabled(true, Some(" OFF ".to_string())));
        assert!(f16_kernel_enabled(true, Some("1".to_string())));
        assert!(!f16_kernel_enabled(false, Some("1".to_string())));
    }

    #[test]
    fn tile64_enabled_respects_override_capability_and_length() {
        for v in ["1", "on", "YES", " true "] {
            assert!(tile64_enabled(false, 4096, Some(v.to_string())));
            assert!(tile64_enabled(true, 64, Some(v.to_string())));
        }
        for v in ["0", "off", "no", "FALSE"] {
            assert!(!tile64_enabled(true, 64, Some(v.to_string())));
            assert!(!tile64_enabled(false, 4096, Some(v.to_string())));
        }
        for v in [None, Some("auto".to_string()), Some("other".to_string())] {
            assert!(!tile64_enabled(false, 64, v.clone()));
            assert!(!tile64_enabled(false, 513, v.clone()));
            assert!(tile64_enabled(true, 512, v.clone()));
            assert!(!tile64_enabled(true, 513, v));
        }
    }

    #[test]
    fn auto_orders_discrete_before_integrated() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, VirtualGpu};
        assert!(device_class(DiscreteGpu) < device_class(IntegratedGpu));
        assert!(device_class(IntegratedGpu) < device_class(VirtualGpu));
        assert!(device_class(VirtualGpu) < device_class(Cpu));
    }

    #[test]
    fn gpu_is_a_backend_not_an_adapter_name() {
        assert!(DeviceSelector::parse("gpu").is_err());
        assert_eq!(DeviceSelector::parse("auto").unwrap(), DeviceSelector::Auto);
        assert_eq!(DeviceSelector::parse("cpu").unwrap(), DeviceSelector::Cpu);
        assert_eq!(
            DeviceSelector::parse("vulkan:1").unwrap(),
            DeviceSelector::Runtime {
                api: wgpu::Backend::Vulkan,
                index: 1
            }
        );
    }

    // --- backend tiers --------------------------------------------------
    //
    // Which backends get a `wgpu::Instance` is pure policy, and the policy is
    // what keeps an unused OpenGL instance (and its vendor ICD) from being
    // loaded and pinned for the life of the process.  No GPU is touched below.

    /// The plan as `[backends per tier]`, for readable assertions.
    fn tiers(plan: &[BackendTier]) -> Vec<Vec<wgpu::Backend>> {
        plan.iter().map(|tier| tier.backends.clone()).collect()
    }

    #[test]
    fn primary_tier_is_os_ordered_and_native_only() {
        let apple = cfg!(any(target_os = "macos", target_os = "ios"));
        let expected: &[wgpu::Backend] = if apple {
            // Metal is the OS compute API there; Vulkan needs a portability layer.
            &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
        } else {
            &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
        };
        assert_eq!(primary_backends(), expected);
        // Neither fallback nor compat backend may be probed first.
        assert!(!primary_backends().contains(&wgpu::Backend::Gl));
        assert!(!primary_backends().contains(&wgpu::Backend::Dx12));
        // The probing order has to agree with the `--device` ranking, or the
        // adapter `auto` picks would not be `#0`.
        let ranks: Vec<u8> = primary_backends()
            .iter()
            .map(|api| api_rank(*api))
            .collect();
        assert!(ranks.windows(2).all(|pair| pair[0] < pair[1]), "{ranks:?}");
    }

    #[test]
    fn compat_tier_is_dx12_on_windows_only() {
        let expected: &[wgpu::Backend] = if cfg!(target_os = "windows") {
            &[wgpu::Backend::Dx12]
        } else {
            &[]
        };
        assert_eq!(compat_backends(), expected);
        assert!(!compat_backends().contains(&wgpu::Backend::Gl));
    }

    #[test]
    fn fallback_tier_is_gl_alone_and_last() {
        assert_eq!(fallback_backends(), &[wgpu::Backend::Gl]);
        for selector in [
            None,
            Some(&DeviceSelector::Auto),
            Some(&DeviceSelector::Index(3)),
        ] {
            let plan = tiers(&backend_plan(selector));
            assert!(plan.len() >= 2, "native tier plus fallback: {plan:?}");
            assert_eq!(plan.last().unwrap(), &vec![wgpu::Backend::Gl], "{plan:?}");
            let earlier = &plan[..plan.len() - 1];
            assert!(
                earlier
                    .iter()
                    .all(|tier| !tier.contains(&wgpu::Backend::Gl)),
                "GL is only ever the last tier: {plan:?}"
            );
        }
        // GL never outranks a native backend.
        for api in primary_backends() {
            assert!(api_rank(*api) < api_rank(wgpu::Backend::Gl), "{api:?}");
        }
    }

    #[test]
    fn explicit_runtime_pins_the_plan_to_that_backend_alone() {
        for api in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Metal,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
        ] {
            let plan = backend_plan(Some(&DeviceSelector::Runtime { api, index: 1 }));
            assert_eq!(tiers(&plan), vec![vec![api]], "{api:?}");
        }
    }

    #[test]
    fn unpinned_selectors_share_the_tier_plan() {
        let default = backend_plan(None);
        let mut expected = vec![primary_backends().to_vec()];
        expected.extend(compat_backends().iter().map(|api| vec![*api]));
        expected.push(vec![wgpu::Backend::Gl]);
        assert_eq!(tiers(&default), expected, "native, compat, fallback");
        for selector in [
            DeviceSelector::Auto,
            DeviceSelector::Cpu,
            DeviceSelector::Index(2),
            DeviceSelector::Name("nvidia".to_string()),
        ] {
            assert_eq!(
                tiers(&backend_plan(Some(&selector))),
                tiers(&default),
                "{selector:?}"
            );
        }
    }

    #[test]
    fn no_backend_is_probed_twice() {
        let pinned_gl = DeviceSelector::Runtime {
            api: wgpu::Backend::Gl,
            index: 0,
        };
        for plan in [
            backend_plan(None),
            backend_plan(Some(&DeviceSelector::Auto)),
            backend_plan(Some(&pinned_gl)),
        ] {
            let mut seen: Vec<wgpu::Backend> = Vec::new();
            for tier in &plan {
                assert!(!tier.backends.is_empty(), "empty tier probes nothing");
                for api in &tier.backends {
                    assert!(!seen.contains(api), "{api:?} probed twice in {plan:?}");
                    seen.push(*api);
                }
            }
        }
    }

    #[test]
    fn api_rank_is_os_ordered() {
        let (metal, vulkan) = (
            api_rank(wgpu::Backend::Metal),
            api_rank(wgpu::Backend::Vulkan),
        );
        if cfg!(any(target_os = "macos", target_os = "ios")) {
            assert_eq!(metal, 0, "Metal is first on macOS/iOS");
            assert!(metal < vulkan, "{metal} vs {vulkan}");
        } else {
            assert_eq!(vulkan, 0, "Vulkan is first everywhere else");
            assert!(vulkan < metal, "{vulkan} vs {metal}");
        }
        assert!(api_rank(wgpu::Backend::Dx12) > api_rank(wgpu::Backend::Metal));
        assert!(api_rank(wgpu::Backend::Gl) > api_rank(wgpu::Backend::Dx12));
        // A backend the order does not know sorts after every one it does.
        assert_eq!(api_rank(wgpu::Backend::Noop), API_RANK_ORDER.len() as u8);
    }

    #[test]
    fn real_gpu_is_discrete_integrated_or_virtual() {
        for kind in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
        ] {
            assert!(is_real_gpu(kind), "{kind:?} stops the tier walk");
        }
        // A software adapter does not: the tier below may still expose a GPU.
        for kind in [wgpu::DeviceType::Cpu, wgpu::DeviceType::Other] {
            assert!(!is_real_gpu(kind), "{kind:?} walks on");
        }
    }
}
