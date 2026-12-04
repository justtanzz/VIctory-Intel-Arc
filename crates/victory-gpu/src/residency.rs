//! Host-RAM/commit and local-VRAM residency admission (`pareto-residency`),
//! calibrated for 8 GB VRAM / 8 MB L2 GPUs (Intel Arc A580 on Windows 10)
//! as well as 32 GiB host-RAM systems.
//!
//! Tracks both:
//! - Host physical RAM & Windows commit headroom (`GlobalMemoryStatusEx`),
//!   ported from `_ref_cgbj/crates/victory-gpu/src/residency.rs`, with
//!   500 ms backoff after `E_OUTOFMEMORY`.
//! - Local VRAM residency ceiling (`6.6 GiB` soft / `7.0 GiB` hard on `<= 8.5 GiB`
//!   cards, further capped to `min(ceiling, dxgi_budget - 256 MiB)` to leave
//!   Windows 10 DWM + driver headroom), accounting for CPU-Visible VRAM buffers
//!   inside the same overall VRAM budget.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

pub(crate) const MIB: u64 = 1 << 20;
pub(crate) const GIB: u64 = 1 << 30;

/// Dedicated VRAM floor below which an adapter uses shared host RAM (e.g. Arc iGPU).
const SHARED_IGPU_MAX: u64 = 1_536 * MIB; // 1.5 GiB
/// Dedicated VRAM threshold for 6 GB class GPUs (e.g. Intel Arc A310 4 GB / A380 6 GB).
const CLASS_6GB_MAX: u64 = 6_656 * MIB; // 6.5 GiB
/// Dedicated VRAM threshold below which the 8 GB class profile (Arc A580/A750/A770 8 GB) activates.
const CLASS_8GB_MAX: u64 = 8_704 * MIB; // 8.5 GiB
/// Dedicated VRAM threshold for 10–12 GB class GPUs (e.g. Intel Arc B570 10 GB / B580 12 GB).
const CLASS_12GB_MAX: u64 = 13_312 * MIB; // 13.0 GiB
/// Default soft residency ceiling on 8 GB class cards (6.6 GiB).
const DEFAULT_8GB_SOFT_MIB: u64 = 6_758;
/// Default hard residency ceiling on 8 GB class cards (7.0 GiB).
const DEFAULT_8GB_HARD_MIB: u64 = 7_168;
/// Safety reserve subtracted from DXGI local budget for Win10/11 DWM + driver overhead.
const DXGI_DWM_RESERVE: u64 = 256 * MIB;
/// Default CPU-Visible VRAM write-only dynamic buffer quota on non-Intel 8 GB cards (256 MiB).
const DEFAULT_CPU_VISIBLE_VRAM_MIB: u64 = 256;
/// Default Intel XeSS-SR XMX weight + scratch heap reserve (256 MiB) when
/// `xessGetProperties` / DXGI delta cannot observe full permanent weights yet.
#[cfg(feature = "xess")]
const DEFAULT_XESS_VRAM_RESERVE_MIB: u64 = 256;

/// Detected Intel GPU architecture family (or non-Intel).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntelGpuFamily {
    /// Intel Arc Alchemist discrete/mobile (Xe-HPG: A310, A380, A580, A750, A770).
    ArcAlchemist,
    /// Intel Arc Battlemage discrete (Xe2-HPG: B570, B580).
    ArcBattlemage,
    /// Intel Arc / Xe integrated graphics sharing system memory (Meteor/Lunar/Arrow Lake).
    ArcIntegrated,
    /// Other Intel graphics adapter.
    OtherIntel,
    /// Non-Intel adapter (AMD, NVIDIA, Microsoft WARP, etc.).
    NonIntel,
}

impl IntelGpuFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArcAlchemist => "arc-alchemist",
            Self::ArcBattlemage => "arc-battlemage",
            Self::ArcIntegrated => "arc-igpu",
            Self::OtherIntel => "intel-other",
            Self::NonIntel => "non-intel",
        }
    }
}

/// Hardware VRAM scaling tier dynamically selected from adapter VRAM & model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVramTier {
    /// Integrated / shared-VRAM GPU (`< 1.5 GiB` dedicated, e.g. Arc iGPU).
    SharedIgpu,
    /// 4–6 GB discrete GPU (`1.5..=6.5 GiB`, e.g. Arc A310 / A380 6 GB).
    Tier6Gb,
    /// 8 GB discrete GPU (`6.5..=8.5 GiB`, e.g. Arc A580 / A750 / A770 8 GB).
    Tier8Gb,
    /// 10–12 GB discrete GPU (`8.5..=13.0 GiB`, e.g. Arc B570 10 GB / B580 12 GB).
    Tier12Gb,
    /// 16+ GB discrete GPU (`> 13.0 GiB`, e.g. Arc A770 16 GB).
    Tier16GbPlus,
}

impl GpuVramTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SharedIgpu => "shared-igpu",
            Self::Tier6Gb => "6gb",
            Self::Tier8Gb => "8gb",
            Self::Tier12Gb => "12gb",
            Self::Tier16GbPlus => "16gb+",
        }
    }

    /// True for memory-constrained tiers (`<= 8.5 GiB` dedicated or shared iGPU)
    /// that use compact pool blocks and aggressive spare reclamation.
    pub const fn is_compact(self) -> bool {
        matches!(self, Self::SharedIgpu | Self::Tier6Gb | Self::Tier8Gb)
    }

    /// Default number of top mips to drop on large world textures (`VICTORY_TEXTURE_DROP_MIPS=auto`).
    pub fn default_drop_mips(self) -> u32 {
        self.default_drop_mips_for(tight_host_ram())
    }

    pub const fn default_drop_mips_for(self, tight_ram: bool) -> u32 {
        if tight_ram {
            return 2;
        }
        match self {
            Self::SharedIgpu | Self::Tier6Gb | Self::Tier8Gb => 2,
            // No 4K textures at the moment: 2K keeps the CPU detile/upload
            // queue from backing up (30k deferred textures crashed a run).
            Self::Tier12Gb | Self::Tier16GbPlus => 1,
        }
    }

    /// Default maximum texture dimension preserved when dropping mips (`VICTORY_TEXTURE_MAX_DIM=auto`).
    pub fn default_max_tex_dim(self) -> u64 {
        self.default_max_tex_dim_for(tight_host_ram())
    }

    pub const fn default_max_tex_dim_for(self, tight_ram: bool) -> u64 {
        if tight_ram {
            return 1024;
        }
        match self {
            Self::SharedIgpu | Self::Tier6Gb | Self::Tier8Gb => 1024,
            Self::Tier12Gb | Self::Tier16GbPlus => 2048,
        }
    }

    /// Default bindless world-texture VRAM budget in MiB (`VICTORY_TEXTURE_BUDGET_MB=auto`).
    pub fn default_texture_budget_mb(self) -> u64 {
        self.default_texture_budget_mb_for(tight_host_ram(), limited_host_ram())
    }

    pub const fn default_texture_budget_mb_for(self, tight_ram: bool, limited_ram: bool) -> u64 {
        if tight_ram {
            return match self {
                Self::SharedIgpu => 1536,
                Self::Tier6Gb => 1792,
                Self::Tier8Gb => 2816,
                Self::Tier12Gb => 5120,
                Self::Tier16GbPlus => 8192,
            };
        }
        match self {
            Self::SharedIgpu => {
                if limited_ram {
                    1792
                } else {
                    2816
                }
            }
            Self::Tier6Gb => 2200,
            Self::Tier8Gb => 3200,
            Self::Tier12Gb => 6400,
            Self::Tier16GbPlus => 10240,
        }
    }

    /// Default title-buffer VRAM mirror cap in MiB (`VICTORY_CARD_BUFFERS_MB=auto`).
    pub fn default_card_buffers_mb(self) -> u64 {
        self.default_card_buffers_mb_for(tight_host_ram())
    }

    pub const fn default_card_buffers_mb_for(self, tight_ram: bool) -> u64 {
        if tight_ram {
            return match self {
                Self::SharedIgpu => 256,
                Self::Tier6Gb => 384,
                Self::Tier8Gb | Self::Tier12Gb | Self::Tier16GbPlus => 512,
            };
        }
        match self {
            Self::SharedIgpu => 256,
            Self::Tier6Gb => 384,
            Self::Tier8Gb => 768,
            Self::Tier12Gb => 1024,
            Self::Tier16GbPlus => 1536,
        }
    }

    /// Default non-buffer title window VRAM mirror cap in MiB (`VICTORY_CARD_WINDOWS_MB=auto`).
    pub fn default_card_windows_mb(self) -> u64 {
        self.default_card_windows_mb_for(tight_host_ram())
    }

    pub const fn default_card_windows_mb_for(self, tight_ram: bool) -> u64 {
        if tight_ram {
            return match self {
                Self::SharedIgpu => 0,
                Self::Tier6Gb | Self::Tier8Gb | Self::Tier12Gb | Self::Tier16GbPlus => 128,
            };
        }
        match self {
            Self::SharedIgpu => 0,
            Self::Tier6Gb => 128,
            Self::Tier8Gb => 256,
            Self::Tier12Gb => 384,
            Self::Tier16GbPlus => 512,
        }
    }

    /// Default empty staging upload blocks kept (`VICTORY_STAGING_KEPT=auto`).
    pub fn default_staging_kept(self) -> usize {
        if tight_host_ram() {
            return 1;
        }
        if limited_host_ram() {
            return match self {
                Self::SharedIgpu => 2,
                Self::Tier6Gb | Self::Tier8Gb => 4,
                Self::Tier12Gb | Self::Tier16GbPlus => 8,
            };
        }
        match self {
            Self::SharedIgpu => 4,
            Self::Tier6Gb => 6,
            Self::Tier8Gb => 8,
            Self::Tier12Gb => 12,
            Self::Tier16GbPlus => 16,
        }
    }

    /// Default staging upload block size in MiB (`VICTORY_STAGING_BLOCK_MB=auto`).
    pub fn default_staging_block_mb(self) -> u64 {
        if tight_host_ram() {
            return 4;
        }
        if limited_host_ram() {
            return 8;
        }
        match self {
            Self::SharedIgpu | Self::Tier6Gb | Self::Tier8Gb => 8,
            Self::Tier12Gb | Self::Tier16GbPlus => 16,
        }
    }
}

/// Pure classifier mapping `(vendor_id, device_id, dedicated_bytes)` to [`IntelGpuFamily`].
pub(crate) fn classify_intel_family(
    vendor_id: u32,
    device_id: u32,
    dedicated_bytes: u64,
) -> IntelGpuFamily {
    if vendor_id != 0x8086 {
        return IntelGpuFamily::NonIntel;
    }
    match device_id {
        // Intel Arc Alchemist DG2 (A310, A380, A580, A750, A770, Pro A-series, mobile A-series)
        0x5690..=0x56FF => IntelGpuFamily::ArcAlchemist,
        // Intel Arc Battlemage BMG-G21 / Xe2 discrete (B570, B580, Pro B-series)
        0xE200..=0xE2FF => IntelGpuFamily::ArcBattlemage,
        // Meteor Lake / Arrow Lake / Lunar Lake / Panther Lake Arc iGPUs
        0x7D40..=0x7D6F | 0x64A0..=0x64FF | 0xB080..=0xB0FF => IntelGpuFamily::ArcIntegrated,
        _ if dedicated_bytes > 0 && dedicated_bytes <= SHARED_IGPU_MAX => {
            IntelGpuFamily::ArcIntegrated
        }
        _ => IntelGpuFamily::OtherIntel,
    }
}

/// Pure classifier mapping `(dedicated_bytes, shared_bytes)` to [`GpuVramTier`].
pub(crate) fn classify_vram_tier(dedicated_bytes: u64, shared_bytes: u64) -> GpuVramTier {
    if dedicated_bytes == 0 {
        if shared_bytes > 0 {
            return GpuVramTier::SharedIgpu;
        }
        return GpuVramTier::Tier8Gb;
    }
    if dedicated_bytes <= SHARED_IGPU_MAX {
        GpuVramTier::SharedIgpu
    } else if dedicated_bytes <= CLASS_6GB_MAX {
        GpuVramTier::Tier6Gb
    } else if dedicated_bytes <= CLASS_8GB_MAX {
        GpuVramTier::Tier8Gb
    } else if dedicated_bytes <= CLASS_12GB_MAX {
        GpuVramTier::Tier12Gb
    } else {
        GpuVramTier::Tier16GbPlus
    }
}

static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

static ADAPTER_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static ADAPTER_SHARED_BYTES: AtomicU64 = AtomicU64::new(0);
static ADAPTER_VENDOR_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static ADAPTER_DEVICE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static XESS_VRAM_RESERVE_BYTES: AtomicU64 = AtomicU64::new(0);
static VRAM_PRESSURED: AtomicBool = AtomicBool::new(false);
static VRAM_CRITICAL: AtomicBool = AtomicBool::new(false);
static VRAM_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
/// Live bytes allocated in CPU-Visible VRAM (counted inside the overall VRAM ceiling).
static CPU_VISIBLE_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// Probes the primary hardware DXGI adapter once if D3D12 device creation has not
/// populated `ADAPTER_VRAM_BYTES` yet (e.g. when `run.rs` queries `recommended_ffx_scale`
/// before the title creates its D3D12 device). Skipped under `#[cfg(test)]` so unit
/// tests remain deterministic regardless of the build machine's GPU.
#[cfg(not(test))]
fn ensure_adapter_probed() {
    use std::sync::Once;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory4, IDXGIFactory6,
    };
    use windows::core::Interface;

    static PROBE: Once = Once::new();
    if ADAPTER_VRAM_BYTES.load(Ordering::Relaxed) != 0
        || ADAPTER_SHARED_BYTES.load(Ordering::Relaxed) != 0
    {
        return;
    }
    PROBE.call_once(|| {
        if ADAPTER_VRAM_BYTES.load(Ordering::Relaxed) != 0 {
            return;
        }
        // SAFETY: standard read-only DXGI adapter enumeration.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory4>() }) else {
            return;
        };
        let mut best: Option<(u32, u32, u64, u64)> = None;
        if let Ok(f6) = factory.cast::<IDXGIFactory6>() {
            let mut idx = 0;
            while let Ok(adapter) = unsafe {
                f6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    idx,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            } {
                idx += 1;
                if let Ok(desc) = unsafe { adapter.GetDesc1() }
                    && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0
                {
                    best = Some((
                        desc.VendorId,
                        desc.DeviceId,
                        desc.DedicatedVideoMemory as u64,
                        desc.SharedSystemMemory as u64,
                    ));
                    break;
                }
            }
        }
        if best.is_none() {
            let mut idx = 0;
            while let Ok(adapter) = unsafe { factory.EnumAdapters1(idx) } {
                idx += 1;
                if let Ok(desc) = unsafe { adapter.GetDesc1() }
                    && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0
                {
                    let cand = (
                        desc.VendorId,
                        desc.DeviceId,
                        desc.DedicatedVideoMemory as u64,
                        desc.SharedSystemMemory as u64,
                    );
                    if best.is_none_or(|b| cand.2 > b.2) {
                        best = Some(cand);
                    }
                }
            }
        }
        if let Some((vendor, device, dedicated, shared)) = best
            && ADAPTER_VRAM_BYTES.load(Ordering::Relaxed) == 0
        {
            set_adapter_details(vendor, device, dedicated, shared);
        }
    });
}

#[cfg(test)]
fn ensure_adapter_probed() {}

/// Records the active adapter's PCI IDs and dedicated/shared memory sizes.
pub(crate) fn set_adapter_details(
    vendor_id: u32,
    device_id: u32,
    dedicated_bytes: u64,
    shared_bytes: u64,
) {
    if vendor_id != 0 {
        ADAPTER_VENDOR_ID.store(vendor_id, Ordering::Relaxed);
    }
    if device_id != 0 {
        ADAPTER_DEVICE_ID.store(device_id, Ordering::Relaxed);
    }
    if dedicated_bytes > 0 {
        ADAPTER_VRAM_BYTES.store(dedicated_bytes, Ordering::Relaxed);
    }
    if shared_bytes > 0 {
        ADAPTER_SHARED_BYTES.store(shared_bytes, Ordering::Relaxed);
    }
}

/// Records the active adapter's dedicated VRAM size (`DXGI_ADAPTER_DESC1::DedicatedVideoMemory`).
#[allow(dead_code)]
pub(crate) fn set_adapter_vram(dedicated_bytes: u64) {
    if dedicated_bytes > 0 {
        ADAPTER_VRAM_BYTES.store(dedicated_bytes, Ordering::Relaxed);
    }
}

/// Active hardware VRAM tier (probing DXGI early if needed).
pub fn active_vram_tier() -> GpuVramTier {
    ensure_adapter_probed();
    classify_vram_tier(
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        ADAPTER_SHARED_BYTES.load(Ordering::Relaxed),
    )
}

/// Active Intel GPU architecture family (probing DXGI early if needed).
pub fn active_intel_family() -> IntelGpuFamily {
    ensure_adapter_probed();
    classify_intel_family(
        ADAPTER_VENDOR_ID.load(Ordering::Relaxed),
        ADAPTER_DEVICE_ID.load(Ordering::Relaxed),
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
    )
}

/// True when the active adapter is a memory-constrained (`<= 8.5 GiB` or shared iGPU) GPU.
pub(crate) fn is_8gb_class() -> bool {
    ensure_adapter_probed();
    let vram = ADAPTER_VRAM_BYTES.load(Ordering::Relaxed);
    let shared = ADAPTER_SHARED_BYTES.load(Ordering::Relaxed);
    if vram == 0 && shared == 0 {
        return false;
    }
    classify_vram_tier(vram, shared).is_compact()
}

/// Default XeSS-SR VRAM safety reserve in bytes (`256 MiB`).
#[cfg(feature = "xess")]
pub(crate) fn default_xess_vram_reserve() -> u64 {
    DEFAULT_XESS_VRAM_RESERVE_MIB * MIB
}

/// Optional explicit XeSS VRAM reserve override in bytes (`VICTORY_XESS_VRAM_RESERVE_MB`).
fn configured_xess_vram_reserve() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_XESS_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb * MIB)
    })
}

/// Records the active Intel XeSS VRAM reserve (`xessGetProperties` heaps + DXGI init delta).
#[cfg(feature = "xess")]
pub(crate) fn set_xess_vram_reserve(reserve_bytes: u64) {
    if reserve_bytes > 0 {
        XESS_VRAM_RESERVE_BYTES.store(reserve_bytes, Ordering::Relaxed);
    }
}

/// Effective XeSS VRAM reserve in bytes (`VICTORY_XESS_VRAM_RESERVE_MB` or measured/fallback).
pub(crate) fn xess_vram_reserve() -> u64 {
    configured_xess_vram_reserve().unwrap_or_else(|| XESS_VRAM_RESERVE_BYTES.load(Ordering::Relaxed))
}

/// Optional explicit VRAM ceiling override in bytes (`VICTORY_VRAM_CEILING_MB`).
fn configured_vram_ceiling() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_VRAM_CEILING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb >= 1024)
            .map(|mb| mb * MIB)
    })
}

/// Whether R1 physical-VRAM drain and pool-slack accounting are enabled
/// (`VICTORY_VRAM_R1=1` by default; `0` reverts `resource::room` / `let_go_idle`
/// to the previous formula).
pub(crate) fn vram_r1_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_R1").is_none_or(|v| v != "0"))
}

/// Pure helper computing `(soft_ceiling, hard_ceiling)` in bytes for a given
/// DXGI local budget, dedicated adapter VRAM, XeSS reserve, and optional explicit override.
///
/// - On `<= 8.5 GiB` GPUs (Arc A580): preserves the `6.6 GiB` / `7.0 GiB` profile
///   (and `85% / 89%` of `dedicated_vram - xess_reserve` when XeSS is active),
///   always clamped to `dxgi_budget - 256 MiB`.
/// - On `> 8.5 GiB` GPUs (Arc B580 12 GB, Arc A770 16 GB): scales dynamically to
///   `88% / 92%` of `(dedicated_vram - xess_reserve)`, clamped to `dxgi_budget - 256 MiB`
///   without artificial 7 GiB clamping.
pub(crate) fn compute_vram_ceilings_for(
    dxgi_budget: u64,
    dedicated_vram: u64,
    xess_reserve: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    let safe_dxgi = if dxgi_budget > 2 * DXGI_DWM_RESERVE {
        dxgi_budget.saturating_sub(DXGI_DWM_RESERVE)
    } else {
        dxgi_budget
    };
    let clamp_dxgi = |v: u64| if safe_dxgi > 0 { v.min(safe_dxgi) } else { v };
    if let Some(override_hard) = override_bytes {
        let hard = clamp_dxgi(override_hard);
        let soft = clamp_dxgi((override_hard / 100).saturating_mul(94));
        return (soft, hard);
    }
    let avail_vram = dedicated_vram.saturating_sub(xess_reserve);
    if dedicated_vram > 0 && dedicated_vram <= SHARED_IGPU_MAX {
        // Shared-VRAM iGPU (e.g. Intel Arc iGPU with 128–512 MiB carveout):
        // size residency against DXGI local/shared budget rather than a 6.6 GiB dGPU target.
        if safe_dxgi > 0 {
            let soft = (safe_dxgi / 100).saturating_mul(78);
            let hard = (safe_dxgi / 100).saturating_mul(86);
            (soft.min(hard), hard)
        } else {
            (2_560 * MIB, 3_072 * MIB)
        }
    } else if dedicated_vram > SHARED_IGPU_MAX && dedicated_vram <= CLASS_6GB_MAX {
        // 4–6 GB discrete GPU (e.g. Intel Arc A310 4 GB / A380 6 GB):
        let soft = (avail_vram / 100).saturating_mul(83);
        let hard = (avail_vram / 100).saturating_mul(88);
        let hard_clamped = clamp_dxgi(hard);
        (clamp_dxgi(soft).min(hard_clamped), hard_clamped)
    } else if dedicated_vram > CLASS_6GB_MAX && dedicated_vram <= CLASS_8GB_MAX {
        let (soft, hard) = if xess_reserve > 0 {
            (
                (avail_vram / 100).saturating_mul(85),
                (avail_vram / 100).saturating_mul(89),
            )
        } else {
            (DEFAULT_8GB_SOFT_MIB * MIB, DEFAULT_8GB_HARD_MIB * MIB)
        };
        // Keep 8 GB soft ceiling <= 92% of DXGI budget so a ~300 MiB soft-to-hard
        // cushion stays below DXGI 100% even when Win10 reports a tight ~7000 MiB budget.
        let soft_dxgi = if dxgi_budget > 0 {
            soft.min((dxgi_budget / 100).saturating_mul(92))
        } else {
            soft
        };
        let hard_clamped = clamp_dxgi(hard);
        (clamp_dxgi(soft_dxgi).min(hard_clamped), hard_clamped)
    } else if avail_vram > 0 {
        let soft = (avail_vram / 100).saturating_mul(88);
        let hard = (avail_vram / 100).saturating_mul(92);
        (clamp_dxgi(soft), clamp_dxgi(hard))
    } else if safe_dxgi > 0 {
        // Fallback if dedicated VRAM was unavailable: leave 256 MiB DWM headroom, soft at 90%.
        ((safe_dxgi / 100).saturating_mul(90), safe_dxgi)
    } else {
        (DEFAULT_8GB_SOFT_MIB * MIB, DEFAULT_8GB_HARD_MIB * MIB)
    }
}

/// Pure helper computing `(soft_ceiling, hard_ceiling)` in bytes without extra XeSS reserve.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compute_vram_ceilings(
    dxgi_budget: u64,
    dedicated_vram: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    compute_vram_ceilings_for(dxgi_budget, dedicated_vram, 0, override_bytes)
}

/// Effective `(soft_ceiling, hard_ceiling)` in bytes for the active adapter,
/// dynamically scaling from dedicated VRAM minus active XeSS reserve.
pub(crate) fn vram_ceilings(dxgi_budget: u64) -> (u64, u64) {
    ensure_adapter_probed();
    compute_vram_ceilings_for(
        dxgi_budget,
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        xess_vram_reserve(),
        configured_vram_ceiling(),
    )
}

/// Effective local VRAM budget used for texture admission (`min(soft, dxgi - 256 MiB)`).
pub(crate) fn effective_vram_soft_ceiling(dxgi_budget: u64) -> u64 {
    vram_ceilings(dxgi_budget).0
}

/// Fallback soft ceiling when DXGI video memory query is unavailable.
pub(crate) fn fallback_vram_soft_ceiling() -> u64 {
    effective_vram_soft_ceiling(0)
}

static CPU_VISIBLE_VRAM_PEAK: AtomicU64 = AtomicU64::new(0);
static CPU_VISIBLE_VRAM_ALLOCS: AtomicU64 = AtomicU64::new(0);
static CPU_VISIBLE_VRAM_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Configured quota for write-only CPU-Visible VRAM buffers (`VICTORY_CPU_VISIBLE_VRAM_MB`,
/// default `0` on Intel Arc where `igdext` CPU-visible heaps inflate `Shared` and corrupt
/// streamed textures, `256 MiB` on non-Intel 8 GB cards, `512 MiB` on larger non-Intel cards).
pub(crate) fn cpu_visible_vram_quota() -> u64 {
    static QUOTA: OnceLock<u64> = OnceLock::new();
    *QUOTA.get_or_init(|| {
        ensure_adapter_probed();
        if let Some(mb) = std::env::var("VICTORY_CPU_VISIBLE_VRAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            return mb * MIB;
        }
        if ADAPTER_VENDOR_ID.load(Ordering::Relaxed) == 0x8086 {
            return 0;
        }
        if is_8gb_class() {
            DEFAULT_CPU_VISIBLE_VRAM_MIB * MIB
        } else {
            512 * MIB
        }
    })
}

/// Live bytes currently allocated in CPU-Visible VRAM.
pub(crate) fn cpu_visible_vram_used() -> u64 {
    CPU_VISIBLE_VRAM_BYTES.load(Ordering::Relaxed)
}

/// Tracks a new CPU-Visible VRAM allocation; returns false if quota or overall VRAM ceiling
/// would be exceeded (caller falls back to `UPLOAD` + `DEFAULT`).
pub(crate) fn reserve_cpu_visible_vram(bytes: u64, video_memory: Option<[u64; 4]>) -> bool {
    let quota = cpu_visible_vram_quota();
    if bytes == 0 || quota == 0 || upload_refused() || vram_critical() {
        return false;
    }
    if let Some([dxgi_budget, used, ..]) = video_memory {
        let soft = effective_vram_soft_ceiling(dxgi_budget);
        if used.saturating_add(bytes) > soft {
            return false;
        }
    }
    let prev = CPU_VISIBLE_VRAM_BYTES.fetch_add(bytes, Ordering::Relaxed);
    let new_used = prev.saturating_add(bytes);
    if new_used > quota {
        CPU_VISIBLE_VRAM_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        return false;
    }
    CPU_VISIBLE_VRAM_PEAK.fetch_max(new_used, Ordering::Relaxed);
    true
}

/// Releases a previously reserved CPU-Visible VRAM byte count.
pub(crate) fn release_cpu_visible_vram(bytes: u64) {
    let _ = CPU_VISIBLE_VRAM_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

pub(crate) fn note_cpu_visible_vram_alloc() {
    CPU_VISIBLE_VRAM_ALLOCS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_cpu_visible_vram_fallback() {
    CPU_VISIBLE_VRAM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// `(live_bytes, peak_bytes, alloc_count, fallback_count)` for CPU-Visible VRAM.
pub(crate) fn cpu_visible_vram_stats() -> (u64, u64, u64, u64) {
    (
        CPU_VISIBLE_VRAM_BYTES.load(Ordering::Relaxed),
        CPU_VISIBLE_VRAM_PEAK.load(Ordering::Relaxed),
        CPU_VISIBLE_VRAM_ALLOCS.load(Ordering::Relaxed),
        CPU_VISIBLE_VRAM_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// Called on any D3D12 resource/heap allocation error to trigger a 500 ms upload backoff on OOM.
pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh upload pool block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    if !bake && vram_critical() {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    allow_staging_growth_with_pending(bake, 0)
}

pub(crate) fn allow_staging_growth_with_pending(bake: bool, pending: u64) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now).saturating_sub(pending), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

/// True on `<= 16 GB` physical RAM systems where host-RAM pools must stay tight
/// to avoid Windows page-file thrashing.
pub(crate) fn tight_host_ram() -> bool {
    static TIGHT: OnceLock<bool> = OnceLock::new();
    *TIGHT.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 16 * GIB + 512 * MIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Computes `(vram_pressured, vram_critical)` with hysteresis against BOTH
/// physical DXGI Dedicated usage (`raw_used`, which includes committed pool/tile
/// heaps and XeSS weights) and pool-slack-adjusted `accounted` usage so fragmented
/// heap slack can never hide a real DXGI overflow while avoiding eviction churn.
fn next_vram_pressure(
    was_pressured: bool,
    was_critical: bool,
    raw_used: u64,
    accounted: u64,
    soft_ceiling: u64,
    hard_ceiling: u64,
) -> (bool, bool) {
    if soft_ceiling == 0 || hard_ceiling == 0 {
        return (false, false);
    }
    let critical = if was_critical {
        raw_used >= soft_ceiling || accounted >= soft_ceiling
    } else {
        raw_used >= hard_ceiling || accounted >= hard_ceiling
    };
    let enter = (soft_ceiling / 100).saturating_mul(92);
    let leave = (soft_ceiling / 100).saturating_mul(84);
    let pressured = critical
        || if was_pressured {
            raw_used >= enter || accounted >= leave
        } else {
            raw_used >= soft_ceiling || accounted >= enter
        };
    (pressured, critical)
}

/// Idle eviction policy `(idle_ms, max_evict_bytes)` calibrated for 8 GB VRAM
/// (`6.6 GiB` soft / `7.0 GiB` hard) vs larger cards.
pub(crate) fn vram_keep_for_with_xess(
    dxgi_budget: u64,
    used: u64,
    dedicated_vram: u64,
    xess_reserve: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const KEPT_8GB_MS: u64 = 60_000;
    const GENTLE_8GB_MS: u64 = 15_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;

    let (soft, hard) =
        compute_vram_ceilings_for(dxgi_budget, dedicated_vram, xess_reserve, override_bytes);
    if soft == 0 || hard == 0 {
        return (IDLE_MS, u64::MAX);
    }
    if dedicated_vram > 0 && dedicated_vram <= CLASS_8GB_MAX {
        // 8 GB Arc A580: avoid premature idle churn below 95% of `soft` (~6.27 GiB)
        // where tile/pool heaps cannot collapse, then ramp eviction cleanly at soft/hard.
        let warn_line = (soft / 100).saturating_mul(95);
        let target_line = (soft / 100).saturating_mul(90);
        if used < warn_line {
            (KEPT_8GB_MS, u64::MAX)
        } else if used < soft {
            (GENTLE_8GB_MS, used.saturating_sub(target_line))
        } else if used < hard {
            (IDLE_MS, used.saturating_sub(target_line))
        } else {
            (SHORT_MS, used.saturating_sub(target_line))
        }
    } else {
        let share = |percent: u64| hard / 100 * percent;
        if used < share(88) {
            (KEPT_MS, u64::MAX)
        } else if used < share(95) {
            (IDLE_MS, used.saturating_sub(share(85)))
        } else {
            (SHORT_MS, used.saturating_sub(share(85)))
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn vram_keep_for(
    dxgi_budget: u64,
    used: u64,
    dedicated_vram: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    vram_keep_for_with_xess(dxgi_budget, used, dedicated_vram, 0, override_bytes)
}

pub(crate) fn vram_keep(dxgi_budget: u64, used: u64) -> (u64, u64) {
    vram_keep_for_with_xess(
        dxgi_budget,
        used,
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        xess_vram_reserve(),
        configured_vram_ceiling(),
    )
}

/// Eviction plan for title-filled host textures under the R1 physical-VRAM policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrainPlan {
    pub(crate) idle_ms: u64,
    pub(crate) target_bytes: u64,
    pub(crate) drain: bool,
    pub(crate) empties_only: bool,
}

/// Candidate idle host texture evaluated by [`drain_order`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrainCandidate {
    pub(crate) at: usize,
    pub(crate) block: Option<usize>,
    pub(crate) bytes: u64,
    pub(crate) idle_ticks: u64,
}

/// Pure R1 drain planner against physical DXGI `physical_used` and `(soft, hard)`
/// ceilings (which already incorporate `xess_reserve`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_plan_for(
    dxgi_budget: u64,
    physical_used: u64,
    kept: u64,
    usable_free: u64,
    pending_reclaim: u64,
    sparse_holes: u64,
    sparse_threshold: u64,
    dedicated_vram: u64,
    xess_reserve: u64,
    override_bytes: Option<u64>,
) -> DrainPlan {
    let (soft, hard) =
        compute_vram_ceilings_for(dxgi_budget, dedicated_vram, xess_reserve, override_bytes);
    let wanted = physical_used.saturating_add(kept);
    if soft > 0 && wanted > soft {
        let idle_ms = if physical_used >= hard { 1_000 } else { 2_500 };
        let target_bytes = (wanted - soft).saturating_sub(pending_reclaim);
        return DrainPlan {
            idle_ms,
            target_bytes,
            drain: true,
            empties_only: false,
        };
    }
    if soft > 0
        && physical_used <= soft
        && u128::from(physical_used) * 100 >= u128::from(soft) * 80
        && sparse_holes >= sparse_threshold
    {
        return DrainPlan {
            idle_ms: 5_000,
            target_bytes: (sparse_holes / 2).min(64 << 20),
            drain: true,
            empties_only: true,
        };
    }
    let (idle_ms, target_bytes) = vram_keep_for_with_xess(
        dxgi_budget,
        physical_used.saturating_sub(usable_free).saturating_add(kept),
        dedicated_vram,
        xess_reserve,
        override_bytes,
    );
    DrainPlan {
        idle_ms,
        target_bytes,
        drain: false,
        empties_only: false,
    }
}

/// Active-adapter wrapper for [`drain_plan_for`].
pub(crate) fn drain_plan(
    dxgi_budget: u64,
    physical_used: u64,
    kept: u64,
    usable_free: u64,
    pending_reclaim: u64,
    sparse_holes: u64,
) -> DrainPlan {
    let dedicated = ADAPTER_VRAM_BYTES.load(Ordering::Relaxed);
    let sparse_threshold = if dedicated > 0 && dedicated <= CLASS_8GB_MAX {
        64 * MIB
    } else {
        256 * MIB
    };
    drain_plan_for(
        dxgi_budget,
        physical_used,
        kept,
        usable_free,
        pending_reclaim,
        sparse_holes,
        sparse_threshold,
        dedicated,
        xess_vram_reserve(),
        configured_vram_ceiling(),
    )
}

/// Orders drain candidates across size-tiered blocks (`block_sizes`), returning
/// `(at, credit_bytes)` pairs:
/// - Priority 0: candidates that empty an entire pool block `b`, ordered by
///   `(live_by_block[b], b, Reverse(idle_ticks))`; credit is each candidate's
///   proportional share of `block_sizes[b]` (at least `c.bytes`).
/// - Priority 1: non-pooled (`block == None`), ordered by `Reverse(idle_ticks)`;
///   credit is `c.bytes`.
/// - Priority 2: remaining pooled candidates, ordered by block occupancy in
///   eighths `(live_by_block[b] * 8 / block_sizes[b].max(1))` ascending then
///   `Reverse(idle_ticks)`; credit is `c.bytes`.
///
/// When `empties_only` is true, only Priority 0 candidates are returned.
pub(crate) fn drain_order(
    candidates: &[DrainCandidate],
    live_by_block: &[u64],
    block_sizes: &[u64],
    empties_only: bool,
) -> Vec<(usize, u64)> {
    use std::cmp::Reverse;

    let mut evictable = vec![0u64; live_by_block.len()];
    for c in candidates {
        if let Some(b) = c.block
            && let Some(sum) = evictable.get_mut(b)
        {
            *sum = sum.saturating_add(c.bytes);
        }
    }
    let empties = |b: usize| {
        live_by_block
            .get(b)
            .is_some_and(|&live| live > 0 && evictable.get(b).is_some_and(|&ev| ev >= live))
    };

    let mut keyed: Vec<((u8, u64, usize, Reverse<u64>), usize, u64)> = candidates
        .iter()
        .filter_map(|c| match c.block {
            Some(b) if empties(b) => {
                let live = live_by_block[b];
                let block_size = block_sizes.get(b).copied().unwrap_or(0);
                let credit = ((u128::from(c.bytes) * u128::from(block_size)) / u128::from(live))
                    .max(u128::from(c.bytes))
                    .min(u128::from(u64::MAX)) as u64;
                Some(((0, live, b, Reverse(c.idle_ticks)), c.at, credit))
            }
            None if !empties_only => Some(((1, 0, 0, Reverse(c.idle_ticks)), c.at, c.bytes)),
            Some(b) if !empties_only => {
                let live = live_by_block.get(b).copied().unwrap_or(0);
                let block_size = block_sizes.get(b).copied().unwrap_or(0).max(1);
                let eighths = live.saturating_mul(8) / block_size;
                Some(((2, eighths, 0, Reverse(c.idle_ticks)), c.at, c.bytes))
            }
            _ => None,
        })
        .collect();
    keyed.sort_by_key(|item| item.0);
    keyed.into_iter().map(|(_, at, credit)| (at, credit)).collect()
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh(video_memory: Option<[u64; 4]>) {
    if let Some([dxgi_budget, used, ..]) = video_memory {
        let (soft, hard) = vram_ceilings(dxgi_budget);
        // Subtract capped reusable texture-pool and tile-heap credit, while passing
        // physical DXGI `used` into `next_vram_pressure` so fragmented pool/tile heaps
        // can never mask real Dedicated VRAM overflow past `hard`.
        let accounted = used
            .saturating_sub(crate::pool::texture_room())
            .saturating_sub(crate::tiles::free_bytes());
        VRAM_HEADROOM.store(hard.saturating_sub(used), Ordering::Relaxed);
        let was_vram = vram_pressured();
        let was_critical = vram_critical();
        let (now_pressured, now_critical) =
            next_vram_pressure(was_vram, was_critical, used, accounted, soft, hard);
        VRAM_CRITICAL.store(now_critical, Ordering::Relaxed);
        VRAM_PRESSURED.store(now_pressured, Ordering::Relaxed);
        if now_pressured != was_vram || now_critical != was_critical {
            if now_pressured {
                tracing::warn!(
                    frame = crate::frame::current(),
                    vram_used_mib = used >> 20,
                    vram_accounted_mib = accounted >> 20,
                    dxgi_budget_mib = dxgi_budget >> 20,
                    soft_ceiling_mib = soft >> 20,
                    hard_ceiling_mib = hard >> 20,
                    xess_reserve_mib = xess_vram_reserve() >> 20,
                    pool_committed_mib = crate::pool::committed_bytes() >> 20,
                    pool_held_mib = crate::pool::held_bytes() >> 20,
                    tile_heaps_mib = crate::tiles::pool_heap_bytes() >> 20,
                    tile_given_mib = crate::tiles::given_total() >> 20,
                    cpu_visible_vram_mib = cpu_visible_vram_used() >> 20,
                    game_filled_gpu_texture_mib = crate::resource::KINDS[1]
                        .load(Ordering::Relaxed)
                        .saturating_add(crate::tiles::given_total())
                        >> 20,
                    critical = now_critical,
                    "local VRAM pressure: throttling texture prefetch and reclaiming idle blocks"
                );
            } else {
                tracing::info!(
                    vram_used_mib = used >> 20,
                    vram_accounted_mib = accounted >> 20,
                    soft_ceiling_mib = soft >> 20,
                    "local VRAM pressure cleared"
                );
            }
        }
    }

    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1]
                    .load(Ordering::Relaxed)
                    .saturating_add(crate::tiles::given_total())
                    >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                "host memory pressure cleared"
            );
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

pub(crate) fn vram_pressured() -> bool {
    VRAM_PRESSURED.load(Ordering::Relaxed)
}

pub(crate) fn vram_critical() -> bool {
    VRAM_CRITICAL.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// Opt-in (`KLBF_EMERGENCY_RECLAIM=1`, off by default) emergency memory pressure
/// signal: triggers when free OS commit drops under 2.5 GiB or shared GPU
/// memory reaches 88% of its DXGI budget.
pub(crate) fn emergency_pressure(shared: Option<(u64, u64)>) -> bool {
    let shared_full = shared
        .is_some_and(|(budget, used)| budget > 0 && u128::from(used) * 100 >= u128::from(budget) * 88);
    sample_commit(crate::host::coarse_ms()) < 2560 * MIB || shared_full
}

/// Effective idle timeout (ms) for host-RAM caches (staging buffers, loose
/// shadow windows), calibrated for `<= 32 GiB` hosts and OS commit headroom.
pub(crate) fn ram_idle_ms() -> u64 {
    let avail = headroom().or_else(crate::host::available_physical_ram);
    let Some(avail) = avail else {
        return 10_000;
    };
    if limited_host_ram() {
        if avail < 3 * GIB {
            2_000
        } else if avail < 6 * GIB {
            5_000
        } else {
            10_000
        }
    } else {
        crate::host::ram_idle_ms(Some(avail))
    }
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(
    bytes: u64,
    pressure: bool,
    critical: bool,
    limited: bool,
    staging: u64,
) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    #[test]
    fn arc_a580_8gb_ceilings_clamp_to_6_6_and_7_0_gib_minus_dwm_reserve() {
        // Typical Win10 Arc A580: 8192 MiB dedicated, 7329 MiB DXGI budget.
        // Soft stays <= 92% of DXGI budget (6742 MiB); hard clamps to DXGI - 256 MiB (7073 MiB).
        let (soft, hard) = compute_vram_ceilings(7329 * MIB, 8192 * MIB, None);
        assert_eq!(soft, (7329 * MIB / 100) * 92);
        assert_eq!(hard, (7329 - 256) * MIB);

        // When DXGI budget is generous (e.g. 7600 MiB), soft=6758 MiB and hard=7168 MiB.
        let (soft2, hard2) = compute_vram_ceilings(7600 * MIB, 8192 * MIB, None);
        assert_eq!(soft2, 6758 * MIB);
        assert_eq!(hard2, 7168 * MIB);

        // When DXGI budget is tight (e.g. 6800 MiB), soft caps at 92% (6256 MiB) while hard
        // stays at 6800 - 256 = 6544 MiB, preserving a ~288 MiB soft-to-hard hysteresis band.
        let (soft3, hard3) = compute_vram_ceilings(6800 * MIB, 8192 * MIB, None);
        assert_eq!(soft3, (6800 * MIB / 100) * 92);
        assert_eq!(hard3, (6800 - 256) * MIB);
        assert!(soft3 < hard3);

        // Explicit override still respects DXGI - 256 MiB safety margin.
        let (soft4, hard4) = compute_vram_ceilings(7329 * MIB, 8192 * MIB, Some(6400 * MIB));
        assert_eq!(hard4, 6400 * MIB);
        assert_eq!(soft4, (6400 * MIB / 100) * 94);

        // Tight Win10 DXGI budget (e.g. 5981 MiB on 8 GB Arc A580) with explicit 7168 MiB
        // override must not double-penalize soft below safe_dxgi = 5725 MiB.
        let (soft5, hard5) = compute_vram_ceilings(5981 * MIB, 8098 * MIB, Some(7168 * MIB));
        assert_eq!(hard5, (5981 - 256) * MIB);
        assert_eq!(soft5, (5981 - 256) * MIB);
    }

    #[test]
    fn raw_vram_overflow_triggers_critical_despite_pool_slack_with_hysteresis() {
        // Live A580 telemetry scenario: 8098 MiB VRAM, 7000 MiB DXGI budget, 256 MiB XeSS.
        let (soft, hard) = compute_vram_ceilings_for(7000 * MIB, 8098 * MIB, 256 * MIB, None);
        assert_eq!(soft, (7000 * MIB / 100) * 92); // 6440 MiB (92.0%)
        assert_eq!(hard, (7000 - 256) * MIB); // 6744 MiB (96.3%)

        // Even if fragmented pool/tile slack lowers `accounted` to 6360 MiB, physical DXGI
        // `raw_used = 7229 MiB >= hard` MUST trip `critical = true`!
        let (p1, c1) = next_vram_pressure(false, false, 7229 * MIB, 6360 * MIB, soft, hard);
        assert!(p1 && c1);

        // While dropping back down through the hysteresis band (6550 MiB, between soft & hard),
        // `critical` stays latched until raw_used clears below `soft` (6440 MiB).
        let (p2, c2) = next_vram_pressure(true, true, 6550 * MIB, 6450 * MIB, soft, hard);
        assert!(p2 && c2);

        // Once sparse heaps collapse and `raw_used` drops below `soft` (6350 MiB), `critical`
        // clears cleanly and does NOT re-trigger until `raw_used >= hard` (6744 MiB).
        let (p3, c3) = next_vram_pressure(true, true, 6350 * MIB, 6250 * MIB, soft, hard);
        assert!(p3 && !c3);
        let (p4, c4) = next_vram_pressure(true, false, 6600 * MIB, 6500 * MIB, soft, hard);
        assert!(p4 && !c4, "must not re-enter critical inside hysteresis band");
    }

    #[test]
    fn arc_a580_vram_keep_evicts_aggressively_past_soft_and_hard_ceilings() {
        let budget = 7500 * MIB;
        let vram = 8192 * MIB;
        // Below 95% of 6.6 GiB (~6.27 GiB): retain 60 s (no premature 5 s churn cliff).
        assert_eq!(vram_keep_for(budget, 5000 * MIB, vram, None), (60_000, u64::MAX));
        assert_eq!(vram_keep_for(budget, 6200 * MIB, vram, None), (60_000, u64::MAX));
        // Between 95% of soft (~6.27 GiB) and soft (6.6 GiB): 15 s gentle reclaim.
        let (ms_mid, bytes_mid) = vram_keep_for(budget, 6500 * MIB, vram, None);
        assert_eq!(ms_mid, 15_000);
        assert!(bytes_mid > 0);
        // Between soft (6.6 GiB) and hard (7.0 GiB): 5 s idle eviction.
        let (ms_high, bytes_high) = vram_keep_for(budget, 6900 * MIB, vram, None);
        assert_eq!(ms_high, 5_000);
        assert!(bytes_high > 0);
        // At/above 7.0 GiB hard ceiling: 1.5 s critical eviction.
        let (ms_crit, bytes_crit) = vram_keep_for(budget, 7200 * MIB, vram, None);
        assert_eq!(ms_crit, 1_500);
        assert!(bytes_crit > 0);
    }

    #[test]
    fn cpu_visible_vram_reservation_stays_within_overall_vram_ceiling() {
        let prev_vram = ADAPTER_VRAM_BYTES.swap(8192 * MIB, Ordering::Relaxed);
        let prev_used = CPU_VISIBLE_VRAM_BYTES.swap(0, Ordering::Relaxed);
        let prev_crit = VRAM_CRITICAL.swap(false, Ordering::Relaxed);

        // With plenty of room under 6.6 GiB soft ceiling, reservation succeeds.
        assert!(reserve_cpu_visible_vram(64 * MIB, Some([7500 * MIB, 4000 * MIB, 0, 0])));
        assert_eq!(cpu_visible_vram_used(), 64 * MIB);

        // If adding `bytes` would push total VRAM past 6.6 GiB soft ceiling, refuse!
        assert!(!reserve_cpu_visible_vram(64 * MIB, Some([7500 * MIB, 6720 * MIB, 0, 0])));
        assert_eq!(cpu_visible_vram_used(), 64 * MIB);

        // Release brings usage back to 0.
        release_cpu_visible_vram(64 * MIB);
        assert_eq!(cpu_visible_vram_used(), 0);

        note_cpu_visible_vram_alloc();
        note_cpu_visible_vram_fallback();
        let (live, peak, allocs, fallbacks) = cpu_visible_vram_stats();
        assert_eq!(live, 0);
        assert!(peak >= 64 * MIB);
        assert!(allocs >= 1);
        assert!(fallbacks >= 1);

        ADAPTER_VRAM_BYTES.store(prev_vram, Ordering::Relaxed);
        CPU_VISIBLE_VRAM_BYTES.store(prev_used, Ordering::Relaxed);
        VRAM_CRITICAL.store(prev_crit, Ordering::Relaxed);
    }

    #[test]
    fn dynamic_vram_ceilings_account_for_xess_and_do_not_clamp_12_to_16gb_cards() {
        // 8 GB Arc A580 with 256 MiB XeSS reserve keeps ~6.6 GiB / ~6.9 GiB target.
        let (soft_8g, hard_8g) =
            compute_vram_ceilings_for(7600 * MIB, 8192 * MIB, 256 * MIB, None);
        assert_eq!(soft_8g, (7936 * MIB / 100) * 85); // 6745 MiB (~6.59 GiB)
        assert_eq!(hard_8g, (7936 * MIB / 100) * 89); // 7063 MiB (~6.90 GiB)

        // 12 GB Arc B580 (12288 MiB dedicated, ~11400 MiB DXGI budget, 256 MiB XeSS):
        // scales dynamically well past 7 GiB instead of artificial 8 GB clamping.
        let (soft_12g, hard_12g) =
            compute_vram_ceilings_for(11_400 * MIB, 12_288 * MIB, 256 * MIB, None);
        assert_eq!(soft_12g, (12_032 * MIB / 100) * 88); // ~10.34 GiB
        assert_eq!(hard_12g, (12_032 * MIB / 100) * 92); // ~10.81 GiB
        assert!(hard_12g > 10 * GIB && hard_12g <= (11_400 - 256) * MIB);

        // 16 GB Arc A770 (16384 MiB dedicated, ~15400 MiB DXGI budget, 320 MiB XeSS):
        let (soft_16g, hard_16g) =
            compute_vram_ceilings_for(15_400 * MIB, 16_384 * MIB, 320 * MIB, None);
        assert_eq!(soft_16g, (16_064 * MIB / 100) * 88); // ~13.80 GiB
        assert_eq!(hard_16g, (16_064 * MIB / 100) * 92); // ~14.43 GiB
        assert!(hard_16g > 14 * GIB && hard_16g <= (15_400 - 256) * MIB);
    }

    #[test]
    fn emergency_pressure_checks_shared_gpu_memory_and_commit() {
        assert!(emergency_pressure(Some((4096 * MIB, 3605 * MIB)))); // >= 88%
        assert!(emergency_pressure(Some((1000 * MIB, 880 * MIB)))); // exact 88%
        let _ = emergency_pressure(Some((16_384 * MIB, 1024 * MIB)));
    }

    #[test]
    fn r1_drain_plan_triggers_above_soft_ignoring_sparse_holes_and_subtracts_only_pending() {
        let budget = 7600 * MIB;
        let dedicated = 8192 * MIB;
        let xess = 256 * MIB;
        let (soft, hard) = compute_vram_ceilings_for(budget, dedicated, xess, None);

        // Above `soft` with huge sparse holes (2 GiB) and usable_free (512 MiB):
        // physical drain MUST still activate, ignore holes, subtract ONLY `pending_reclaim`,
        // and NOT double-subtract `xess`.
        let physical_used = soft + 300 * MIB;
        let kept = 100 * MIB;
        let pending = 150 * MIB;
        let plan = drain_plan_for(
            budget,
            physical_used,
            kept,
            512 * MIB,
            pending,
            2048 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(
            plan,
            DrainPlan {
                idle_ms: 2_500,
                target_bytes: 250 * MIB,
                drain: true,
                empties_only: false,
            }
        );

        // When pending_reclaim already covers `wanted - soft`, target_bytes clamps to 0.
        let covered = drain_plan_for(
            budget,
            physical_used,
            kept,
            0,
            500 * MIB,
            0,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(
            covered,
            DrainPlan {
                idle_ms: 2_500,
                target_bytes: 0,
                drain: true,
                empties_only: false,
            }
        );

        // At/above `hard`, idle_ms drops to 1_000 ms.
        let crit = drain_plan_for(
            budget,
            hard + 50 * MIB,
            0,
            512 * MIB,
            20 * MIB,
            1024 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(crit.idle_ms, 1_000);
        assert!(crit.drain && !crit.empties_only);
        assert_eq!(crit.target_bytes, (hard + 50 * MIB - soft) - 20 * MIB);

        // Between 80% and 100% of `soft` with high sparse holes >= threshold: empties_only activates.
        let eighty_five = (soft / 100) * 85;
        let evac = drain_plan_for(
            budget,
            eighty_five,
            0,
            0,
            0,
            100 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(
            evac,
            DrainPlan {
                idle_ms: 5_000,
                target_bytes: 50 * MIB,
                drain: true,
                empties_only: true,
            }
        );
        let evac_capped = drain_plan_for(
            budget,
            eighty_five,
            0,
            0,
            0,
            200 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(evac_capped.target_bytes, 64 * MIB);

        // Below 80% of `soft` or sparse_holes < threshold: falls back to non-drain keep plan.
        let low = drain_plan_for(
            budget,
            (soft / 100) * 79,
            0,
            0,
            0,
            200 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert!(!low.drain && !low.empties_only);
        let few_holes = drain_plan_for(
            budget,
            eighty_five,
            0,
            0,
            0,
            60 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert!(!few_holes.drain && !few_holes.empties_only);
    }

    #[test]
    fn r1_drain_order_handles_mixed_size_tiers_whole_blocks_standalone_and_sparsest() {
        let block_sizes = [4 * MIB, 16 * MIB, 4 * MIB, 16 * MIB];
        // Block 0 (4 MiB): 1 MiB live, both 512 KiB candidates -> empties!
        // Block 1 (16 MiB): 2 MiB live, single 2 MiB candidate -> empties!
        // Block 2 (4 MiB): 2 MiB live (4/8 full), 1 MiB candidate -> partial.
        // Block 3 (16 MiB): 3 MiB live (1/8 full), 1 MiB candidate -> partial, sparser than Block 2!
        let live_by_block = [MIB, 2 * MIB, 2 * MIB, 3 * MIB];
        let c = |at, block, bytes, idle_ticks| DrainCandidate {
            at,
            block,
            bytes,
            idle_ticks,
        };
        let candidates = [
            c(1, Some(0), 512 << 10, 10),
            c(2, Some(0), 512 << 10, 20),
            c(3, Some(1), 2 * MIB, 5),
            c(4, None, 4 * MIB, 5),
            c(5, None, 2 * MIB, 30),
            c(6, Some(2), MIB, 100),
            c(7, Some(3), MIB, 50),
        ];

        let order = drain_order(&candidates, &live_by_block, &block_sizes, false);
        let ats: Vec<usize> = order.iter().map(|&(at, _)| at).collect();
        // Priority 0: Block 0 (1 MiB live, older first: 2 then 1), Block 1 (2 MiB live: 3);
        // Priority 1: standalone older first (5 then 4);
        // Priority 2: sparsest in eighths (Block 3 at 1/8 = 7, then Block 2 at 4/8 = 6).
        assert_eq!(ats, [2, 1, 3, 5, 4, 7, 6]);
        // Whole-block collapse credits proportional share of each tier's block size.
        assert_eq!(order[0].1, 2 * MIB);
        assert_eq!(order[1].1, 2 * MIB);
        assert_eq!(order[2].1, 16 * MIB);
        assert_eq!(order[3].1, 2 * MIB);
        assert_eq!(order[4].1, 4 * MIB);
        assert_eq!(order[5].1, MIB);
        assert_eq!(order[6].1, MIB);

        let empties = drain_order(&candidates, &live_by_block, &block_sizes, true);
        assert_eq!(empties, [(2, 2 * MIB), (1, 2 * MIB), (3, 16 * MIB)]);
    }

    #[test]
    fn intel_gpu_family_and_vram_tiers_cover_arc_lineup() {
        // Intel Arc Alchemist A380 6 GB, A580 8 GB, A770 16 GB:
        assert_eq!(
            classify_intel_family(0x8086, 0x56A5, 6_144 * MIB),
            IntelGpuFamily::ArcAlchemist
        );
        assert_eq!(
            classify_intel_family(0x8086, 0x56A2, 8_192 * MIB),
            IntelGpuFamily::ArcAlchemist
        );
        assert_eq!(
            classify_intel_family(0x8086, 0x56A0, 16_258 * MIB),
            IntelGpuFamily::ArcAlchemist
        );
        // Intel Arc Battlemage B570 10 GB / B580 12 GB:
        assert_eq!(
            classify_intel_family(0x8086, 0xE20B, 12_288 * MIB),
            IntelGpuFamily::ArcBattlemage
        );
        // Intel Arc iGPU (Meteor/Lunar/Arrow Lake):
        assert_eq!(
            classify_intel_family(0x8086, 0x7D55, 128 * MIB),
            IntelGpuFamily::ArcIntegrated
        );
        assert_eq!(
            classify_intel_family(0x10DE, 0x2684, 24_576 * MIB),
            IntelGpuFamily::NonIntel
        );

        // Tier mapping & scaling presets across 128 MiB iGPU -> 6 GB -> 8 GB -> 10/12 GB -> 16 GB:
        let igpu = classify_vram_tier(128 * MIB, 16_384 * MIB);
        let t6 = classify_vram_tier(6_144 * MIB, 16_384 * MIB);
        let t8 = classify_vram_tier(8_192 * MIB, 16_384 * MIB);
        let t10 = classify_vram_tier(10_240 * MIB, 16_384 * MIB);
        let t12 = classify_vram_tier(12_288 * MIB, 16_384 * MIB);
        let t16 = classify_vram_tier(16_258 * MIB, 16_384 * MIB);
        assert_eq!(igpu, GpuVramTier::SharedIgpu);
        assert_eq!(t6, GpuVramTier::Tier6Gb);
        assert_eq!(t8, GpuVramTier::Tier8Gb);
        assert_eq!(t10, GpuVramTier::Tier12Gb);
        assert_eq!(t12, GpuVramTier::Tier12Gb);
        assert_eq!(t16, GpuVramTier::Tier16GbPlus);

        assert_eq!(t8.default_drop_mips_for(false), 2);
        assert_eq!(t12.default_drop_mips_for(false), 1);
        assert_eq!(t16.default_drop_mips_for(false), 1);
        assert_eq!(t16.default_drop_mips_for(true), 2);
        assert_eq!(t8.default_max_tex_dim_for(false), 1024);
        assert_eq!(t12.default_max_tex_dim_for(false), 2048);
        assert_eq!(t16.default_max_tex_dim_for(false), 2048);
        assert_eq!(t16.default_max_tex_dim_for(true), 1024);
        assert!(t6.default_texture_budget_mb_for(false, false) < t8.default_texture_budget_mb_for(false, false));
        assert!(t8.default_texture_budget_mb_for(false, false) < t12.default_texture_budget_mb_for(false, false));
        assert!(t12.default_texture_budget_mb_for(false, false) < t16.default_texture_budget_mb_for(false, false));
        assert_eq!(t8.default_texture_budget_mb_for(true, true), 2816);
        assert_eq!(t12.default_texture_budget_mb_for(true, true), 5120);
        assert_eq!(t16.default_texture_budget_mb_for(true, true), 8192);
        assert_eq!(igpu.default_card_windows_mb_for(false), 0);
        assert!(t16.default_card_buffers_mb_for(false) > t8.default_card_buffers_mb_for(false));
        assert_eq!(t16.default_card_buffers_mb_for(true), 512);
        assert_eq!(t16.default_card_windows_mb_for(true), 128);

        // 6 GB Arc A380 and shared iGPU ceilings stay safely below physical budget:
        let (soft_6g, hard_6g) = compute_vram_ceilings_for(5_500 * MIB, 6_144 * MIB, 256 * MIB, None);
        assert!(soft_6g < hard_6g && hard_6g <= (5_500 - 256) * MIB);
        let (soft_igpu, hard_igpu) =
            compute_vram_ceilings_for(7_200 * MIB, 128 * MIB, 256 * MIB, None);
        assert!(soft_igpu < hard_igpu && hard_igpu <= (7_200 - 256) * MIB);
    }
}
