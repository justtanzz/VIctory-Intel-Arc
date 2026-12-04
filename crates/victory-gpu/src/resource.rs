//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels starting from `base`.
    pub(crate) fn at_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels = d.mip_levels.saturating_sub(base as u16).max(1);
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// Whether `format` is a DXGI `*_TYPELESS` format.
/// `D3D12_FEATURE_FORMAT_SUPPORT` returns zeroed support flags for typeless formats,
/// so `host_texture` must preserve `RTV | UAV` flags on typeless resources.
pub(crate) const fn is_typeless(format: u32) -> bool {
    matches!(
        format,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97
    )
}

/// Cached `D3D12_FEATURE_DATA_FORMAT_SUPPORT` `(Support1, Support2)` for `format`
/// on the host D3D12 device. Queried at most once per `DXGI_FORMAT`.
#[cfg(windows)]
pub(crate) fn format_support(format: u32) -> Option<(u32, u32)> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    static CACHE: OnceLock<Mutex<HashMap<u32, (u32, u32)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&cached) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&format) {
        return Some(cached);
    }
    let host = crate::host::host()?;
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: a plain query into our own initialized structure.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    let pair = if asked.is_ok() {
        (support.Support1.0 as u32, support.Support2.0 as u32)
    } else {
        (0, 0)
    };
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(format, pair);
    Some(pair)
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G6R5 (85), B5G5R5A1 (86), B4G4R4A4 (115), and
/// B8G8R8X8 (88/93); a host that refuses either use (Intel Arc / NVIDIA)
/// refused the whole texture, so every pass that wrote it drew nothing.
/// There 8-bit RGBA/BGRA stands in: the same channels in the same order,
/// every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    // (title format, stand-in format, requires typed UAV in addition to RTV)
    const STAND_INS: [(u32, u32, bool); 6] = [
        (85, 28, true),  // B5G6R5_UNORM -> R8G8B8A8_UNORM
        (86, 28, true),  // B5G5R5A1_UNORM -> R8G8B8A8_UNORM
        (115, 28, true), // B4G4R4A4_UNORM -> R8G8B8A8_UNORM
        (67, 10, true),  // R9G9B9E5_SHAREDEXP -> R16G16B16A16_FLOAT
        (88, 28, true),  // B8G8R8X8_UNORM -> R8G8B8A8_UNORM
        (93, 91, false), // B8G8R8X8_UNORM_SRGB -> B8G8R8A8_UNORM_SRGB (typeless 90 supports RTV|UAV)
    ];
    let Some(i) = STAND_INS.iter().position(|&(f, _, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 6]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to, need_uav)| {
                let Some((support1, _)) = format_support(f) else {
                    return false;
                };
                let required = if need_uav {
                    (D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                        | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) as u32
                } else {
                    D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 as u32
                };
                let refused = support1 & required != required;
                if refused {
                    tracing::info!(
                        format = f,
                        stand_in = to,
                        "the host does not support RTV/UAV on this format: a stand-in is used"
                    );
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    let (host, twin) = hosted(this, true)?;
    if twin.is_some() {
        host.note_read();
    }
    twin
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| {
        host.note_read();
        unsafe { &*std::ptr::from_ref(&t.colour.texture) }
    })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane.as_ref().map(|p| {
        host.note_read();
        unsafe { &*std::ptr::from_ref(&p.texture) }
    })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, 0, false))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, 0, false)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    if is_demoted_d32(this) {
        return Some(40); // DXGI_FORMAT_D32_FLOAT
    }
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let (mip, slice) = (index % mips, index / mips);
    if slice >= slices {
        return None;
    }
    let (element, block) = element(desc.format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format: desc.format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(PITCH)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
    #[cfg(windows)]
    fsr_output: std::sync::OnceLock<Option<Box<crate::ffx::rgb9e5::Output>>>,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    pub(crate) bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// First title mip present at host mip 0 (`VICTORY_TEXTURE_DROP_MIPS`).
    pub(crate) base: u32,
    /// True when backed by a reused placed pool range or after an aliasing
    /// barrier: must be initialized (`Clear`, full `Copy`, or `DiscardResource`)
    /// to preserve ULC compression metadata.
    pub(crate) needs_init: std::sync::atomic::AtomicBool,
    /// Block index inside `pool::TEXTURES` when pooled (`None` if committed/twin).
    pub(crate) pool_block: Option<u32>,
    /// Title `ID3D12Resource` handle (`0` for internal twins), used to notify
    /// `descriptor::make_waiting` once the first GPU upload completes.
    pub(crate) title_resource: usize,
    /// Smallest title mip index whose GPU upload has completed (`u32::MAX` while
    /// unuploaded for title-filled textures; `0` for GPU-owned RT/DS/UAV).
    pub(crate) gpu_mips: std::sync::atomic::AtomicU32,
    /// Present when backed by `CreateReservedResource` + `UpdateTileMappings` (`crate::tiles`).
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// Unique monotonic ID to prevent ABA pointer reuse in `texture::ahead`.
    pub(crate) serial: u64,
    /// First-upload state on the COPY queue (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Permanently true once any shader read, UAV, copy/resolve source, alias,
    /// twin, texback, or present access touches this host texture.
    ever_read: std::sync::atomic::AtomicBool,
    /// Number of full-rect clears recorded on this host texture.
    full_clears: std::sync::atomic::AtomicU32,
    /// Number of passes that bound this host texture without a full clear
    /// (or as read-only depth), requiring contents to be preserved across passes.
    unpreserved_passes: std::sync::atomic::AtomicU32,
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// Policy for demoting unused depth-stencil textures (`D32S8`/`D24S8`) to
/// single-plane `D32_FLOAT` (`VICTORY_DEPTH_DROP_STENCIL`).
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DepthDropStencil {
    /// Disabled (`VICTORY_DEPTH_DROP_STENCIL=0` for A/B testing).
    Off,
    /// Demote to `D32_FLOAT` by default on `<= 8.5 GiB` VRAM; safely promote
    /// back to depth-stencil if any draw/clear/view ever touches stencil.
    Auto,
    /// Always keep demoted to `D32_FLOAT` (`VICTORY_DEPTH_DROP_STENCIL=force`).
    Force,
}

#[cfg(windows)]
pub(crate) fn depth_drop_stencil_mode() -> DepthDropStencil {
    static MODE: std::sync::OnceLock<DepthDropStencil> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_DEPTH_DROP_STENCIL")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false") => DepthDropStencil::Off,
        Some("force" | "1") => DepthDropStencil::Force,
        Some("auto") => DepthDropStencil::Auto,
        _ => {
            if crate::residency::is_8gb_class() {
                DepthDropStencil::Auto
            } else {
                DepthDropStencil::Off
            }
        }
    })
}

/// Whether ULC preservation optimizations (`OptimizedClearValue` synthesis,
/// optimal initial states, eliding parasitic texture `-> COMMON` barriers)
/// are enabled (`VICTORY_ULC_OPT=0` disables).
#[cfg(windows)]
pub(crate) fn ulc_opt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ULC_OPT").is_none_or(|v| v != "0"))
}

/// Configured number of top mips to drop on large title-filled 2D mipmapped
/// textures (`VICTORY_TEXTURE_DROP_MIPS`, default `auto` by VRAM tier: `2` on
/// `<= 8.5 GiB` / iGPU, `1` on `10–12 GiB`, `0` on `16+ GiB`).
#[cfg(windows)]
pub(crate) fn drop_mips_setting() -> u32 {
    static DROP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *DROP.get_or_init(|| {
        if let Ok(raw) = std::env::var("VICTORY_TEXTURE_DROP_MIPS") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto")
                && let Ok(v) = trimmed.parse::<u32>()
            {
                return v.min(4);
            }
        }
        crate::residency::active_vram_tier().default_drop_mips()
    })
}

/// Maximum target dimension preserved when `VICTORY_TEXTURE_DROP_MIPS` trims
/// top mips (`VICTORY_TEXTURE_MAX_DIM` / `VICTORY_MAX_TEX_DIM`, default `auto`
/// by VRAM tier: `1024` on `<= 8.5 GiB`, `2048` on `10–12 GiB`, `4096` on `16+ GiB`).
#[cfg(windows)]
fn drop_mips_max_dim() -> u64 {
    static MAX_DIM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX_DIM.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAX_DIM")
            .or_else(|_| std::env::var("VICTORY_MAX_TEX_DIM"))
            .ok()
            .and_then(|s| {
                let t = s.trim();
                if t.is_empty() || t.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    t.parse::<u64>().ok()
                }
            })
            .filter(|&v| v >= 128)
            .unwrap_or_else(|| crate::residency::active_vram_tier().default_max_tex_dim())
    })
}

/// Computes how many top mips to drop for `desc` under `drop` with the default
/// `1024` target dimension floor.
#[cfg(all(windows, test))]
fn drop_mips_base_for(desc: &ResourceDesc, drop: u32) -> u32 {
    drop_mips_base_with_max_dim(desc, drop, 1024)
}

#[cfg(windows)]
fn drop_mips_base_with_max_dim(desc: &ResourceDesc, drop: u32, max_dim: u64) -> u32 {
    const TEXTURE_2D: u32 = 3;
    const MIN_DROPPED_SIDE: u64 = 128;
    if drop == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 2
        || desc.sample_count > 1
        || desc.width.max(u64::from(desc.height)) <= max_dim
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = drop.min(u32::from(desc.mip_levels).saturating_sub(1));
    let ok_side = |side: u64| side >= MIN_DROPPED_SIDE && side.is_multiple_of(block);
    while base > 0 {
        let w = desc.width >> base;
        let h = u64::from(desc.height) >> base;
        if w.max(h) >= max_dim && ok_side(w) && ok_side(h) {
            break;
        }
        base -= 1;
    }
    base
}

/// Opt-in extra top mip drop (`VICTORY_TEXTURE_MIP_DROP=0..3`, off `0` by default).
/// Never stacks atop active `VICTORY_TEXTURE_DROP_MIPS` / `VICTORY_TEXTURE_MAX_DIM=1024`,
/// and never drops textures with `< 5` mip levels.
#[cfg(windows)]
fn texture_mip_drop() -> u32 {
    static DROP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *DROP.get_or_init(|| {
        if let Ok(raw) = std::env::var("VICTORY_TEXTURE_MIP_DROP") {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                return u32::from(crate::residency::active_vram_tier().is_compact());
            }
            if let Ok(v) = trimmed.parse::<u32>() {
                return v.min(3);
            }
        }
        0
    })
}

#[cfg(windows)]
fn opt_in_mip_drop_base_with(desc: &ResourceDesc, active_drop: u32, opt_in_drop: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    const MIN_DROPPED_SIDE: u64 = 128;
    const MIN_MIPS_FOR_OPT_IN: u16 = 5;
    if active_drop > 0
        || opt_in_drop == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels < MIN_MIPS_FOR_OPT_IN
        || desc.sample_count > 1
        || desc.width < 1024
        || u64::from(desc.height) < 1024
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = opt_in_drop.min(u32::from(desc.mip_levels).saturating_sub(2));
    let ok_side = |side: u64| side >= MIN_DROPPED_SIDE && side.is_multiple_of(block);
    while base > 0 {
        let w = desc.width >> base;
        let h = u64::from(desc.height) >> base;
        if ok_side(w) && ok_side(h) {
            break;
        }
        base -= 1;
    }
    base
}

#[cfg(windows)]
fn force_mip_drop_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        match std::env::var("VICTORY_TEXTURE_FORCE_MIP_DROP")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "on" | "true") => true,
            Some("auto") => crate::residency::active_vram_tier().is_compact(),
            _ => false,
        }
    })
}

#[cfg(windows)]
fn force_mip_min_dim() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_FORCE_MIN_DIM")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(512)
    })
}

/// Forced extra mip drop (`VICTORY_TEXTURE_FORCE_MIP_DROP=1` + `VICTORY_TEXTURE_MIP_DROP`):
/// shrinks heavy streamed >= 1K mip-mapped 2D world textures down to `min_dim` (default `512`)
/// even when `VICTORY_TEXTURE_DROP_MIPS > 0`, while preserving UI/atlases (`mip_levels < 6`),
/// small textures (`< 512`), `BC6H` HDR lightmaps, 3D volumes, and cubemaps/arrays.
#[cfg(windows)]
fn forced_mip_drop_base_with(
    desc: &ResourceDesc,
    active_base: u32,
    extra_drop: u32,
    min_dim: u64,
) -> u32 {
    const TEXTURE_2D: u32 = 3;
    const MIN_DROPPED_SIDE: u64 = 128;
    const MIN_MIPS_FOR_FORCE: u16 = 6;
    if extra_drop == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels < MIN_MIPS_FOR_FORCE
        || desc.sample_count > 1
        || is_hdr_lightmap_format(desc.format)
        || desc.width.min(u64::from(desc.height)) < min_dim
    {
        return active_base;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return active_base;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return active_base;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = active_base
        .saturating_add(extra_drop)
        .min(4)
        .min(u32::from(desc.mip_levels).saturating_sub(2));
    let ok_side = |side: u64| side >= MIN_DROPPED_SIDE && side.is_multiple_of(block);
    while base > active_base {
        let w = desc.width >> base;
        let h = u64::from(desc.height) >> base;
        if w.max(h) >= min_dim && ok_side(w) && ok_side(h) {
            break;
        }
        base -= 1;
    }
    base.max(active_base)
}

#[cfg(windows)]
fn adaptive_mip_drop_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_TEXTURE_ADAPTIVE_MIP")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false")
        )
    })
}

/// Adaptive mip drop tier based on live world-texture budget utilization:
/// - `< 65%` and unpressured: `(0, 512)` (keep 1024px crisp for characters/hero/key assets)
/// - `65%..82%` or `vram_pressured`: `(1, 512)` (drop +1 mip down to 512px)
/// - `>= 82%` or `vram_critical`: `(2, 256)` (drop +2 mips down to 256px for background world)
#[cfg(windows)]
fn adaptive_mip_tier(filled: u64, budget: u64, pressured: bool, critical: bool) -> (u32, u64) {
    if budget == 0 {
        return (0, 512);
    }
    let pct = filled.saturating_mul(100) / budget;
    if critical || pct >= 82 {
        (2, 256)
    } else if pressured || pct >= 65 {
        (1, 512)
    } else {
        (0, 512)
    }
}

#[cfg(windows)]
fn drop_mips_base(desc: &ResourceDesc) -> u32 {
    let active_drop = drop_mips_setting();
    let base = drop_mips_base_with_max_dim(desc, active_drop, drop_mips_max_dim());
    let extra = texture_mip_drop();
    let forced_base = if force_mip_drop_enabled() && extra > 0 {
        forced_mip_drop_base_with(desc, base, extra, force_mip_min_dim())
    } else {
        base
    };
    if adaptive_mip_drop_enabled() {
        let budget = texture_budget_bytes().unwrap_or_else(|| {
            (crate::residency::fallback_vram_soft_ceiling() / 100).saturating_mul(45)
        });
        let filled = KINDS[1]
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_add(crate::tiles::given_total());
        let (adapt_extra, adapt_min_dim) = adaptive_mip_tier(
            filled,
            budget,
            crate::residency::vram_pressured(),
            crate::residency::vram_critical(),
        );
        if adapt_extra > 0 {
            return forced_mip_drop_base_with(desc, base, adapt_extra, adapt_min_dim).max(forced_base);
        }
    }
    if forced_base > base {
        return forced_base;
    }
    if base > 0 || active_drop > 0 {
        return base;
    }
    opt_in_mip_drop_base_with(desc, active_drop, extra)
}

#[cfg(windows)]
fn can_demote_depth_to_d32_for(
    desc: &ResourceDesc,
    mode: DepthDropStencil,
    stencil_used: bool,
) -> bool {
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    let eligible = desc.dimension != BUFFER
        && desc.flags & DEPTH != 0
        && desc.sample_count <= 1
        && matches!(desc.format, 19 | 20 | 44 | 45 | 118 | 119 | 120);
    if !eligible {
        return false;
    }
    match mode {
        DepthDropStencil::Off => false,
        // Depth-stencil textures created with `ALLOW_UNORDERED_ACCESS` (`flags & 6 == 6`)
        // carry a stencil colour twin (e.g. tiled lighting compute passes writing stencil masks):
        // never auto-demote them away from depth-stencil.
        DepthDropStencil::Auto => !stencil_used && (desc.flags & UNORDERED == 0),
        DepthDropStencil::Force => true,
    }
}

/// Checks whether a render-target or depth-stencil texture's row pitch and
/// height satisfy Intel Xe-HPG's 128B × 64-row ULC fast-clear tile alignment.
#[cfg(all(windows, test))]
fn ulc_fast_clear_aligned(desc: &ResourceDesc) -> bool {
    let Some((bytes, block)) = element(pc_format(desc.format)) else {
        return false;
    };
    let row_bytes = desc.width.div_ceil(block.max(1)).saturating_mul(bytes);
    row_bytes >= 128
        && row_bytes.is_multiple_of(128)
        && desc.height >= 64
        && desc.height.is_multiple_of(64)
}

/// Computes the host `D3D12_CLEAR_VALUE` (`[u32; 5]`) for `d`.
/// Never emits a typeless format (which causes `CreateCommittedResource` to fail),
/// and synthesizes a default clear value (Reverse-Z `depth = 0.0`, color `[0; 4]`)
/// ONLY when `d.format` is non-typeless and `VICTORY_ULC_OPT` is active.
#[cfg(windows)]
fn ulc_clear_value(
    d: &ResourceDesc,
    raw_clear: Option<[u32; 5]>,
    demote_d32: bool,
    ulc_opt: bool,
) -> Option<[u32; 5]> {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & (TARGET | DEPTH) == 0 {
        return None;
    }
    if let Some(mut value) = raw_clear {
        value[0] = if demote_d32 {
            40 // DXGI_FORMAT_D32_FLOAT
        } else {
            pc_format(value[0])
        };
        if d.flags & (TARGET | UNORDERED) != 0 && !is_typeless(value[0]) {
            value[0] = target_format(value[0]);
        }
        if is_typeless(value[0]) {
            if d.flags & DEPTH != 0 {
                value[0] = match value[0] {
                    19 => 20, // D32_FLOAT_S8X24_UINT
                    39 => 40, // D32_FLOAT
                    44 => 45, // D24_UNORM_S8_UINT
                    53 => 55, // D16_UNORM
                    _ => return None,
                };
            } else if !is_typeless(d.format) {
                value[0] = d.format;
            } else {
                return None;
            }
        }
        return Some(value);
    }
    if !ulc_opt || is_typeless(d.format) {
        return None;
    }
    if d.flags & DEPTH != 0 {
        // Reverse-Z default clear value (depth = 0.0, stencil = 0) preserves ULC fast-clear.
        Some([d.format, 0.0f32.to_bits(), 0, 0, 0])
    } else if d.flags & TARGET != 0 {
        Some([d.format, 0, 0, 0, 0])
    } else {
        None
    }
}

/// Optimal ULC-friendly initial `D3D12_RESOURCE_STATES` when the title passes
/// `COMMON` (`0`), avoiding immediate `COMMON -> RT/DS/UAV` transitions.
/// Title-filled textures start in `COMMON` (`0`) so `D3D12_COMMAND_LIST_TYPE_COPY`
/// (`texture::ahead`) can implicitly promote them to `COPY_DEST` and decay back
/// to `COMMON` for bindless SRV implicit promotion.
#[cfg(windows)]
fn optimal_initial_state(d: &ResourceDesc, title_state: u32, _filled: bool, ulc_opt: bool) -> u32 {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    let legal = crate::host::legal_for(d.flags, crate::host::texture_state(title_state));
    if legal != 0 || !ulc_opt {
        return legal;
    }
    if d.flags & DEPTH != 0 {
        0x10 // D3D12_RESOURCE_STATE_DEPTH_WRITE
    } else if d.flags & TARGET != 0 {
        0x4 // D3D12_RESOURCE_STATE_RENDER_TARGET
    } else if d.flags & UNORDERED != 0 {
        0x8 // D3D12_RESOURCE_STATE_UNORDERED_ACCESS
    } else {
        0
    }
}

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// Set once any pipeline, DSV clear, SRV, or UAV touches this texture's stencil plane.
    stencil_used: std::sync::atomic::AtomicBool,
    /// True while the live host copy is demoted to single-plane `D32_FLOAT` (`R32_TYPELESS`).
    demoted_d32: std::sync::atomic::AtomicBool,
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if same && let Some(copy) = made_copy(other) {
        copy.note_read();
    }
    same.then_some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// Whether `this` is currently demoted to single-plane `D32_FLOAT` via
/// `VICTORY_DEPTH_DROP_STENCIL`.
#[cfg(windows)]
pub(crate) fn is_demoted_d32(this: This) -> bool {
    !this.is_null() && resource(this).host.demoted_d32.load(std::sync::atomic::Ordering::Acquire)
}

/// Marks that the title used the stencil plane of `this` (via stencil-enabled
/// PSO, `ClearDepthStencilView` with `STENCIL`, or a stencil SRV/UAV).
/// Under `VICTORY_DEPTH_DROP_STENCIL=auto`, promotes a live demoted D32 copy
/// back to full depth-stencil and returns `true` so callers can rebind DSVs.
#[cfg(windows)]
pub(crate) fn mark_stencil_used(this: This) -> bool {
    use std::sync::atomic::Ordering;
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let first = !r.host.stencil_used.swap(true, Ordering::AcqRel);
    if !r.host.demoted_d32.load(Ordering::Acquire)
        || depth_drop_stencil_mode() != DepthDropStencil::Auto
    {
        return false;
    }
    let old = {
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if !r.host.demoted_d32.swap(false, Ordering::AcqRel) {
            return false;
        }
        made.take()
    };
    if let Some((host, twin)) = old {
        crate::host::retire(host);
        if let Some(twin) = twin {
            crate::host::retire(twin);
        }
        if first {
            tracing::info!(
                resource = ?this,
                format = r.desc.format,
                width = r.desc.width,
                height = r.desc.height,
                "promoting demoted D32 depth texture back to full depth-stencil on stencil use"
            );
        }
        crate::descriptor::host::bump_eviction_epoch();
        crate::descriptor::texture_made(this as usize, None);
        return true;
    }
    false
}

/// Marks a texture's live host copy as needing ULC initialization (e.g. after an
/// aliasing barrier).
#[cfg(windows)]
pub(crate) fn mark_needs_init(this: This) {
    if let Some(copy) = made_copy(this) {
        copy.needs_init.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let demote_d32 = can_demote_depth_to_d32_for(
            &r.desc,
            depth_drop_stencil_mode(),
            r.host.stencil_used.load(Acquire),
        );
        let base = drop_mips_base(&r.desc);
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        const TEXTURE_2D: u32 = 3;
        let host_mips = u32::from(r.desc.mip_levels).saturating_sub(base);
        let mut tiled_made = None;
        if fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && host_mips > 1
            && r.desc.sample_count <= 1
            && r.host.placed.load(Relaxed)
            && crate::tiles::wanted()
        {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            if bytes >= crate::tiles::floor()
                && texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
            {
                let start = r.data() as u64;
                let (first_viewed, has_next) =
                    crate::descriptor::host::placed_mip_hint(start, start.saturating_add(bytes));
                let partly = has_next
                    || first_viewed.is_some_and(|first| first > base)
                    || !crate::texture::committed(r.data().cast_const(), bytes as usize);
                if partly
                    && let Some((reserved, state)) = host_texture_reserved(&r.desc, r.host.state, base)
                    && let Some(host_ctx) = crate::host::host()
                    && let Some(tiled) = crate::tiles::Tiled::make(&host_ctx.device, &reserved, host_mips)
                {
                    tiled_made = Some((reserved, state, tiled));
                }
            }
        }
        let (texture, initial_state, reused_placed, pool_block, tiled) = match tiled_made {
            Some((t, s, tiled)) => (t, s, false, None, Some(tiled)),
            None => match host_texture_ex(&r.desc, r.host.state, clear, r.data() as usize, base, demote_d32) {
                HostTextureResult::Made(t, s, r, block) => (t, s, r, block, None),
                HostTextureResult::Deferred => return None,
                HostTextureResult::Failed => {
                    r.host.refused.store(true, Relaxed);
                    return None;
                }
            },
        };
        let twin_desc = if demote_d32 {
            let mut td = r.desc;
            td.format = 39; // R32_TYPELESS: single-plane D32 depth twin, no R8 stencil or `through`
            td
        } else {
            r.desc
        };
        let twin = twin_texture(&twin_desc, &texture);
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                demoted_d32 = demote_d32,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        r.host.demoted_d32.store(demote_d32, Release);
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, initial_state, base, tiled),
            None => HostTexture::new(texture, initial_state, base, reused_placed),
        };
        host.pool_block = pool_block;
        host.title_resource = this as usize;
        host.filled = fills(&r.desc);
        if host.filled {
            host.gpu_mips.store(u32::MAX, Relaxed);
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        let host = std::sync::Arc::new(host);
        *made = Some((host.clone(), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize, Some(&host));
    }
    r.host.used.store(crate::host::moment(), Relaxed);
    made.clone()
}

/// The host copy of title texture `this` if it is already made, without creating it.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Pure helper for [`targets_room_kept`]: reserves VRAM for unallocated render
/// targets only before world entry (unless overridden via `VICTORY_CARD_ROOM_FOR_TARGETS_MB`).
/// Once the 3D world is live (`in_world == true`), all render targets are already
/// allocated and included in DXGI `used`, so holding a phantom reserve would
/// double-count them and starve the bindless texture queue on 8 GB GPUs.
#[cfg(windows)]
fn targets_room_kept_for(most: u64, targets: u64, in_world: bool, explicit: bool) -> u64 {
    if in_world && !explicit {
        return 0;
    }
    most.saturating_sub(targets)
}

/// VRAM bytes reserved ahead of speculative bindless texture uploads so
/// render targets and depth buffers created on world entry fit below the
/// local VRAM ceiling (`VICTORY_CARD_ROOM_FOR_TARGETS_MB`, default `1024 MiB`
/// on 8 GB GPUs, `3072 MiB` on larger GPUs; automatically drops to `0` once
/// the 3D world is live unless explicitly overridden).
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static CONFIG: std::sync::OnceLock<(u64, bool)> = std::sync::OnceLock::new();
    let &(most, explicit) = CONFIG.get_or_init(|| {
        let default_mb = if crate::residency::is_8gb_class() { 1024 } else { 3072 };
        match std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            Some(mb) => (mb.min(8192) << 20, true),
            None => (default_mb << 20, false),
        }
    });
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    targets_room_kept_for(most, targets, crate::host::in_world(), explicit)
}

#[cfg(windows)]
fn klbf_8gb_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KLBF_8GB_SAFE").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
fn room_percent_override() -> Option<u64> {
    static PERCENT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        if let Some(pct) = std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|p| p.clamp(50, 97))
        {
            return Some(pct);
        }
        klbf_8gb_safe().then_some(65)
    })
}

#[cfg(windows)]
fn texture_floor_bytes(effective_soft: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    if crate::residency::is_8gb_class() {
        effective_soft.map_or(GIB, |soft| GIB.min(soft / 6))
    } else {
        2 * GIB
    }
}

/// Whether allocating one more texture pool/tile heap of `new_block_bytes` fits
/// under the active VRAM residency ceiling, including other in-progress creations.
#[cfg(windows)]
pub(crate) fn block_room_for(
    memory: Option<[u64; 4]>,
    pending: u64,
    new_block_bytes: u64,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some([budget, used, ..]) = memory else {
        return true;
    };
    let (soft, hard) = crate::residency::vram_ceilings(budget);
    let ceiling = match room_percent_override() {
        Some(pct) => (budget / 100).saturating_mul(pct).min(hard),
        None => soft,
    };
    let filled = KINDS[1].load(Relaxed).saturating_add(crate::tiles::given_total());
    let growth = pending.saturating_add(new_block_bytes);
    if used.saturating_add(growth) > hard {
        return false;
    }
    if filled < texture_floor_bytes(Some(ceiling)) {
        return true;
    }
    let accounted = used
        .saturating_add(crate::shadow::card_room_kept())
        .saturating_add(targets_room_kept());
    accounted.saturating_add(growth) <= ceiling
}

/// Whether allocating one more default-sized texture pool block fits under the active
/// VRAM residency ceiling, including other in-progress heap creations.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn block_room(memory: Option<[u64; 4]>, pending: u64) -> bool {
    block_room_for(memory, pending, crate::pool::block_bytes())
}

pub(crate) fn texture_budget_bytes() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if let Ok(raw) = std::env::var("VICTORY_TEXTURE_BUDGET_MB") {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                return Some(crate::residency::active_vram_tier().default_texture_budget_mb() << 20);
            }
            if let Ok(mb) = trimmed.parse::<u64>() {
                return (mb > 0).then_some(mb << 20);
            }
        }
        None
    })
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): calibrated
/// to `residency::effective_vram_soft_ceiling` (`6.6 GiB` / `dxgi - 256 MiB`
/// on 8 GB Arc A580, dynamic scaling on 12–16 GB cards).
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let filled = KINDS[1].load(Relaxed).saturating_add(crate::tiles::given_total());
    if let Some(limit) = texture_budget_bytes()
        && filled >= limit
    {
        return false;
    }
    let fallback_ok = || {
        if filled < texture_floor_bytes(None) {
            return true;
        }
        let dynamic_fallback = (crate::residency::fallback_vram_soft_ceiling() / 100)
            .saturating_mul(75)
            .max(4 << 30);
        filled < dynamic_fallback
    };
    let Some([budget, used, ..]) = memory else {
        return fallback_ok();
    };
    let (soft, hard) = crate::residency::vram_ceilings(budget);
    let limit = match room_percent_override() {
        Some(pct) => (budget / 100).saturating_mul(pct).min(hard),
        None => soft,
    };
    if crate::residency::vram_r1_enabled() {
        if used >= hard {
            return false;
        }
        if filled < texture_floor_bytes(Some(limit)) {
            return true;
        }
        let (usable_pool, _) = crate::pool::room_parts();
        let usable_room = usable_pool.saturating_add(crate::tiles::free_bytes());
        let kept = crate::shadow::card_room_kept().saturating_add(targets_room_kept());
        used.saturating_add(kept) < limit.saturating_add(usable_room)
    } else {
        if filled < texture_floor_bytes(Some(limit)) {
            return true;
        }
        let accounted = used
            .saturating_sub(crate::pool::texture_room())
            .saturating_sub(crate::tiles::free_bytes())
            .saturating_add(crate::shadow::card_room_kept())
            .saturating_add(targets_room_kept());
        accounted < limit
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more, calibrated to `residency::drain_plan` (R1 physical drain
/// and whole-block collapse order) or `residency::vram_keep` (`VICTORY_VRAM_R1=0`),
/// and purges unmapped/idle `PLACED_TEXTURES` wrapper entries to prevent
/// unbounded host RAM growth. `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    let plan = if crate::residency::vram_r1_enabled() {
        match memory {
            Some([budget, used, ..]) => {
                let pool_usage = crate::pool::usage();
                let usable_free = pool_usage
                    .usable_credit()
                    .saturating_add(crate::tiles::free_bytes());
                let kept = crate::shadow::card_room_kept().saturating_add(targets_room_kept());
                crate::residency::drain_plan(
                    budget,
                    used,
                    kept,
                    usable_free,
                    pool_usage.pending_reclaim,
                    pool_usage.sparse_holes,
                )
            }
            None => crate::residency::DrainPlan {
                idle_ms: crate::host::vram_idle_ms(None),
                target_bytes: u64::MAX,
                drain: false,
                empties_only: false,
            },
        }
    } else {
        let (idle_ms, most) = match memory {
            Some([budget, used, ..]) => {
                let accounted = used
                    .saturating_sub(crate::pool::texture_room())
                    .saturating_sub(crate::pool::resting_bytes())
                    .saturating_sub(crate::tiles::free_bytes())
                    .saturating_add(crate::shadow::card_room_kept())
                    .saturating_add(targets_room_kept());
                crate::residency::vram_keep(budget, accounted)
            }
            None => (crate::host::vram_idle_ms(None), u64::MAX),
        };
        crate::residency::DrainPlan {
            idle_ms,
            target_bytes: most,
            drain: false,
            empties_only: false,
        }
    };
    let (idle_ms, most) = (plan.idle_ms, plan.target_bytes);
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut given, mut first) = (0u64, 0u64, 0u64, None);
    let all = textures();
    let mut ordered: Vec<(usize, Option<u64>)> = Vec::new();
    if plan.drain && most > 0 {
        let now_ticks = crate::host::moment() & 0xffff_ffff;
        let mut candidates: Vec<crate::residency::DrainCandidate> = Vec::new();
        for &at in all.iter() {
            // SAFETY: a texture leaves the table before it is freed, under the
            // lock held here (`Drop for Resource`).
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used == 0
                || !fills(&r.desc)
                || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                || crate::texture::host_wrote(at)
            {
                continue;
            }
            let Ok(made) = r.host.made.try_lock() else {
                continue;
            };
            let Some((host, _)) = made.as_ref() else {
                continue;
            };
            // Skip textures held by a descriptor slot or command list so `drain_order`
            // never treats a pinned block as collapsible (critical for `empties_only`
            // and accurate collapse credit during physical drain).
            if std::sync::Arc::strong_count(host) > 1
                || crate::host::references(&host.texture) > 1
            {
                continue;
            }
            candidates.push(crate::residency::DrainCandidate {
                at,
                block: host.pool_block.map(|b| b as usize),
                bytes: host.resident_bytes(),
                idle_ticks: now_ticks.saturating_sub(used & 0xffff_ffff),
            });
        }
        if !candidates.is_empty() {
            let (live_by_block, block_sizes) = crate::pool::block_layout();
            ordered = crate::residency::drain_order(
                &candidates,
                &live_by_block,
                &block_sizes,
                plan.empties_only,
            )
            .into_iter()
            .map(|(at, credit)| (at, Some(credit)))
            .collect();
        }
    } else if !plan.drain && most != u64::MAX && most > 0 {
        let mut by_age: Vec<(u64, usize)> = Vec::new();
        for &at in all.iter() {
            // SAFETY: a texture leaves the table before it is freed, under the
            // lock held here (`Drop for Resource`).
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
        ordered = by_age.into_iter().map(|(_, at)| (at, None)).collect();
    }
    let iter_all = if !plan.drain && most == u64::MAX {
        Some(all.iter().copied().map(|at| (at, None)))
    } else {
        None
    };
    let iter_ordered = ordered.into_iter();
    let mut retired: Vec<std::sync::Arc<HostTexture>> = Vec::new();
    if most > 0 {
        for (at, credit) in iter_all.into_iter().flatten().chain(iter_ordered) {
            if most != u64::MAX && given >= most {
                break;
            }
            // SAFETY: a texture leaves the table before it is freed, under the
            // lock held here (`Drop for Resource`).
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used == 0
                || !fills(&r.desc)
                || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                || crate::texture::host_wrote(at)
            {
                continue;
            }
            let gone = {
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                let idle = made.as_ref().is_some_and(|(host, _)| {
                    crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                        && std::sync::Arc::strong_count(host) == 1
                        && crate::host::references(&host.texture) == 1
                });
                if idle {
                    // Under the lock: the next use must not find the staging
                    // state of the texture let go (it says "uploaded").
                    crate::texture::unstage(at as This);
                    made.take()
                } else {
                    None
                }
            };
            if let Some((host, _)) = gone {
                let freed = host.resident_bytes();
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(freed, Relaxed);
                went += 1;
                bytes += freed;
                given += credit.unwrap_or(freed);
                if first.is_none() {
                    first = Some(at);
                }
                retired.push(host);
            }
        }
    }
    drop(all);
    for host in retired {
        crate::host::retire(host);
    }
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
    purge_stale_placed();
}

/// Minimum texture footprint (bytes) eligible for live bindless LRU eviction
/// (`VICTORY_BINDLESS_EVICT_MIN_KB`, default `512` KiB) so small textures,
/// UI icons/atlases, LUTs, and lightmaps are never dropped while live.
#[cfg(windows)]
pub(crate) fn bindless_evict_min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_BINDLESS_EVICT_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512)
            .saturating_mul(1024)
    })
}

#[cfg(windows)]
fn is_hdr_lightmap_format(format: u32) -> bool {
    matches!(pc_format(format), 94..=96)
}

#[cfg(windows)]
pub(crate) fn is_heavy_world_texture_desc(desc: &ResourceDesc, bytes: u64, min_bytes: u64) -> bool {
    const TEXTURE_2D: u32 = 3;
    bytes >= min_bytes
        && fills(desc)
        && desc.dimension == TEXTURE_2D
        && desc.depth_or_array_size == 1
        && desc.mip_levels >= 4
        && !is_hdr_lightmap_format(desc.format)
}

/// Checks whether a bindless texture slot represents a heavy, reloadable 2D
/// streamed world texture safe for live eviction (protecting UI, small LUTs,
/// lightmaps, 3D volumes, cubemaps/arrays, render targets, depth, and UAVs).
#[cfg(windows)]
pub(crate) fn is_heavy_bindless_view(view: &crate::descriptor::View, bytes: u64, min_bytes: u64) -> bool {
    if bytes < min_bytes {
        return false;
    }
    match view {
        crate::descriptor::View::Placed(false, resource_words, _) => {
            if resource_words[0] == BUFFER {
                return false;
            }
            // SAFETY: 56 bytes in `ResourceDesc` layout.
            let d = unsafe { resource_words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            is_heavy_world_texture_desc(&d, bytes, min_bytes)
        }
        crate::descriptor::View::Shader(ptr, _) => {
            if *ptr == 0 {
                return false;
            }
            let all = textures();
            if !all.contains(ptr) {
                return false;
            }
            // SAFETY: `ptr` is live while `TEXTURES` lock is held.
            let r = unsafe { &*(*ptr as *const Resource) };
            !crate::texture::host_wrote(*ptr) && is_heavy_world_texture_desc(&r.desc, bytes, min_bytes)
        }
        _ => false,
    }
}

/// Target key for detaching `HostTexture` wrappers outside `Made`/`KeptSlots`
/// and returning them for retirement strictly outside `TEXTURES`/`PLACED_TEXTURES`.
#[cfg(windows)]
pub(crate) enum EvictCopyTarget {
    Placed(u64, [u32; 14]),
    Direct(usize),
}

/// Attempts to detach `HostTexture` from `r` while `host_wrote` is false,
/// `fills(&r.desc)` holds, and all remaining COM references belong strictly
/// to `r.host.made` plus `held_raws` already removed from `KeptSlots`.
#[cfg(windows)]
fn try_take_evicted_host_copy(at: usize, held_raws: &[usize]) -> Option<std::sync::Arc<HostTexture>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    // SAFETY: caller holds `TEXTURES` or `PLACED_TEXTURES` proving `at` is live.
    let r = unsafe { &*(at as *const Resource) };
    if !fills(&r.desc) || crate::texture::host_wrote(at) {
        return None;
    }
    let gone = {
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let take = made.as_ref().is_some_and(|(host, _)| {
            let raw = host.texture.as_raw() as usize;
            let our_held = held_raws.iter().filter(|&&p| p == raw).count() as u32;
            std::sync::Arc::strong_count(host) == 1
                && crate::host::references(&host.texture) == 1 + our_held
        });
        if take {
            crate::texture::unstage(at as This);
            made.take()
        } else {
            None
        }
    };
    if let Some((host, _)) = gone {
        r.host.gone.store(true, Relaxed);
        KINDS[2].fetch_add(1, Relaxed);
        KINDS[3].fetch_add(host.resident_bytes(), Relaxed);
        Some(host)
    } else {
        None
    }
}

/// Detaches underlying `HostTexture`s for evicted bindless views whose only
/// remaining COM references were those just taken from `HostHeap.kept`
/// (`held_raws`), returning them so the caller can invoke `host::retire`
/// strictly outside `TEXTURES`, `PLACED_TEXTURES`, and `KeptSlots`.
#[cfg(windows)]
pub(crate) fn take_evicted_host_copies(
    targets: &[EvictCopyTarget],
    held_raws: &[usize],
) -> Vec<std::sync::Arc<HostTexture>> {
    let mut retired = Vec::new();
    let mut placed_targets = Vec::new();
    let mut direct_targets = Vec::new();
    for target in targets {
        match target {
            EvictCopyTarget::Placed(addr, desc) => placed_targets.push((*addr, *desc)),
            EvictCopyTarget::Direct(ptr) => direct_targets.push(*ptr),
        }
    }
    if !placed_targets.is_empty() {
        let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        for (addr, desc) in placed_targets {
            if let Some(&ptr) = map.get(&(addr, desc))
                && let Some(host) = try_take_evicted_host_copy(ptr, held_raws)
            {
                retired.push(host);
            }
        }
    }
    if !direct_targets.is_empty() {
        let all = textures();
        for ptr in direct_targets {
            if all.contains(&ptr)
                && let Some(host) = try_take_evicted_host_copy(ptr, held_raws)
            {
                retired.push(host);
            }
        }
    }
    retired
}

/// Reclaims idle, unmapped wrapper `Resource` objects from `PLACED_TEXTURES`
/// whose host copy has already been released, preventing unbounded host RAM
/// growth across streamed worlds.
#[cfg(windows)]
fn purge_stale_placed() {
    use std::sync::atomic::Ordering::Relaxed;
    let (idle_ms, idle_frames) = if crate::residency::pressured() {
        (5_000, 10)
    } else {
        (30_000, 60)
    };
    let mut dropped: Vec<usize> = Vec::new();
    {
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        map.retain(|_, &mut ptr| {
            // SAFETY: `PLACED_TEXTURES` exclusively owns this `Box<Resource>`.
            let r = unsafe { &*(ptr as *const Resource) };
            let used = r.host.used.load(Relaxed);
            let reclaim = fills(&r.desc)
                && used != 0
                && crate::host::long_ago(used, idle_ms, idle_frames)
                && !crate::texture::host_wrote(ptr)
                && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
                && !crate::texture::committed(r.data().cast_const(), 1);
            if reclaim {
                dropped.push(ptr);
                false
            } else {
                true
            }
        });
    }
    let count = dropped.len();
    for ptr in dropped {
        // SAFETY: removed from `PLACED_TEXTURES` above; dropped outside all
        // locks (`Drop for Resource` cleans up `TEXTURES`, `STAGING`, `VIEWS`).
        unsafe { drop(Box::from_raw(ptr as *mut Resource)) };
    }
    if count > 0 {
        tracing::debug!(count, "purged stale unmapped PLACED_TEXTURES wrappers");
    }
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                let host_bytes = host.resident_bytes();
                count[kind] += 1;
                count[kind + 1] += host_bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host_bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host_bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
static NEXT_HOST_TEXTURE_SERIAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

#[cfg(windows)]
impl HostTexture {
    fn new(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        base: u32,
        needs_init: bool,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            base,
            needs_init: std::sync::atomic::AtomicBool::new(needs_init),
            pool_block: None,
            title_resource: 0,
            gpu_mips: std::sync::atomic::AtomicU32::new(0),
            tiled: None,
            serial: NEXT_HOST_TEXTURE_SERIAL.fetch_add(1, Relaxed),
            ahead: crate::texture::ahead::fresh(),
            ever_read: std::sync::atomic::AtomicBool::new(false),
            full_clears: std::sync::atomic::AtomicU32::new(0),
            unpreserved_passes: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        base: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            base,
            needs_init: std::sync::atomic::AtomicBool::new(false),
            pool_block: None,
            title_resource: 0,
            gpu_mips: std::sync::atomic::AtomicU32::new(0),
            tiled: Some(tiled),
            serial: NEXT_HOST_TEXTURE_SERIAL.fetch_add(1, Relaxed),
            ahead: crate::texture::ahead::fresh(),
            ever_read: std::sync::atomic::AtomicBool::new(false),
            full_clears: std::sync::atomic::AtomicU32::new(0),
            unpreserved_passes: std::sync::atomic::AtomicU32::new(0),
        }
    }

    #[inline]
    pub(crate) fn is_filled(&self) -> bool {
        self.filled
    }

    #[inline]
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.tiled.as_ref().map_or(self.bytes, |t| t.given_bytes())
    }

    #[inline]
    pub(crate) fn mips_ready(&self, wanted_first: u32) -> bool {
        if !self.filled {
            return true;
        }
        if let Some(tiled) = self.tiled.as_ref() {
            return tiled.mips_ready(wanted_first.saturating_sub(self.base));
        }
        self.gpu_mips.load(std::sync::atomic::Ordering::Acquire)
            <= wanted_first.max(self.base)
    }

    #[inline]
    pub(crate) fn note_gpu_uploaded(&self, first: u32) -> u32 {
        self.gpu_mips.fetch_min(first, std::sync::atomic::Ordering::Release)
    }

    /// Permanently disqualifies this host texture from `ENDING_ACCESS_TYPE_DISCARD`
    /// once any shader read, UAV, copy/resolve source, alias, twin, texback, or
    /// present accesses it.
    #[inline]
    pub(crate) fn note_read(&self) {
        if !self.ever_read.load(std::sync::atomic::Ordering::Relaxed) {
            self.ever_read.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Records a full-rect RT/DS clear on this host texture.
    #[inline]
    pub(crate) fn note_full_clear(&self) {
        if self.full_clears.load(std::sync::atomic::Ordering::Relaxed) < 1_000_000 {
            self.full_clears.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Records that this host texture was bound in a render pass without a full
    /// clear (or as read-only depth), requiring contents to survive across passes.
    #[inline]
    pub(crate) fn note_bound_without_clear(&self) {
        if self.unpreserved_passes.load(std::sync::atomic::Ordering::Relaxed) < 1_000_000 {
            self.unpreserved_passes.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Returns `true` only when this host texture has never been read externally,
    /// has been full-cleared at least 3 times, and has never been bound without
    /// a clear (making `ENDING_ACCESS_TYPE_DISCARD` provably safe).
    #[inline]
    pub(crate) fn is_proven_transient(&self) -> bool {
        !self.ever_read.load(std::sync::atomic::Ordering::Acquire)
            && self.full_clears.load(std::sync::atomic::Ordering::Acquire) >= 3
            && self.unpreserved_passes.load(std::sync::atomic::Ordering::Acquire) == 0
    }

    #[cfg(test)]
    pub(crate) fn new_tiled_for_test(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        let mut h = HostTexture::new_tiled(texture, 0, 0, tiled);
        h.filled = true;
        h.gpu_mips.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        KINDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        h
    }
}

#[cfg(all(windows, test))]
pub(crate) fn wrap_test_host_texture(copy: std::sync::Arc<HostTexture>) -> This {
    let desc = ResourceDesc {
        dimension: 3, // TEXTURE_2D
        alignment: 0,
        width: 512,
        height: 512,
        depth_or_array_size: 1,
        mip_levels: 10,
        format: 28, // R8G8B8A8_UNORM
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_at_address(
        std::ptr::null(),
        0x7f00_0000_0000,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    *resource(out).host.made.lock().unwrap_or_else(|e| e.into_inner()) = Some((copy, None));
    out
}

#[cfg(all(windows, test))]
pub(crate) fn drop_test_host_texture(this: This) {
    crate::object::release(this);
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    if wanted == 0x800 {
        host.note_read();
    }
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource(
    this: This,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let host = host_copy(this)?;
    Some(host.texture.clone())
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

#[cfg(windows)]
pub(crate) fn rgb9e5_fsr_output(this: This) -> Option<&'static crate::ffx::rgb9e5::Output> {
    let resource = resource(this);
    if !resource.desc.rgb9e5_fsr_candidate() {
        return None;
    }
    let texture = host_copy(this)?;
    resource
        .fsr_output
        .get_or_init(|| crate::ffx::rgb9e5::Output::new(&texture.texture).map(Box::new))
        .as_deref()
}

#[cfg(windows)]
impl ResourceDesc {
    fn rgb9e5_fsr_candidate(&self) -> bool {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
        self.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32
            && self.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32
            && self.depth_or_array_size == 1
            && self.mip_levels == 1
            && self.sample_count == 1
            && self.flags & 0xf == 0x5
    }
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
enum HostTextureResult {
    Made(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32, bool, Option<u32>),
    Deferred,
    Failed,
}

#[cfg(all(windows, test))]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title_address: usize,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    match host_texture_ex(desc, state, clear, title_address, 0, false) {
        HostTextureResult::Made(t, _, _, _) => Some(t),
        HostTextureResult::Deferred | HostTextureResult::Failed => None,
    }
}

#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false)
        .map(|(host, _)| host)
        .filter(|host| host.tiled.is_some())
}

#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled.as_ref()?.first_shown()
}

#[cfg(windows)]
fn host_texture_reserved(
    desc: &ResourceDesc,
    state: u32,
    base: u32,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    let host = crate::host::host()?;
    let mut d = desc.at_level(base);
    d.alignment = 0;
    d.flags &= 0xf;
    d.format = pc_format(d.format);
    if d.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32 {
        return None;
    }
    d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
    let initial_state = optimal_initial_state(&d, state, true, ulc_opt_enabled());
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: `d` matches `D3D12_RESOURCE_DESC` with 64 KiB tile swizzle and no clear value.
    unsafe {
        host.device
            .CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(initial_state as i32),
                None,
                &mut texture,
            )
            .ok()?;
    }
    let texture = texture?;
    crate::host::name(&texture, || {
        format!("texture {}x{} f{} base {} (reserved)", d.width, d.height, d.format, base)
    });
    Some((texture, initial_state))
}

/// Full host texture creation with mip dropping (`base`), D32 stencil demotion
/// (`demote_d32`), ULC `OptimizedClearValue` synthesis, optimal initial states,
/// and 16 MiB placed-heap pooling for title-filled textures.
#[cfg(windows)]
fn host_texture_ex(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title_address: usize,
    base: u32,
    demote_d32: bool,
) -> HostTextureResult {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return HostTextureResult::Failed;
    }
    let Some(host) = crate::host::host() else {
        return HostTextureResult::Failed;
    };
    let mut d = desc.at_level(base);
    d.layout = 0;
    // Always use standard 64 KiB alignment (0) so RT/DS resources preserve ULC
    // fast-clear metadata; never request 4 KiB small alignment on RT/DS.
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if demote_d32 {
        d.format = if d.flags & DENY_SHADER_RESOURCE == 0 {
            39 // DXGI_FORMAT_R32_TYPELESS
        } else {
            40 // DXGI_FORMAT_D32_FLOAT
        };
    } else {
        d.format = pc_format(d.format);
        const TARGET: u32 = 1;
        if d.flags & (TARGET | UNORDERED) != 0 && !is_typeless(d.format) {
            d.format = target_format(d.format);
        }
        if d.flags & DENY_SHADER_RESOURCE == 0
            && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
        {
            d.format = typeless;
        }
    }
    const TARGET: u32 = 1;
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM (preserving RTV | UAV on the
    // typeless resource).
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        if d.format == 93 {
            // B8G8R8X8_TYPELESS (92) lacks UAV on Intel Arc; promote to B8G8R8A8_TYPELESS (90).
            d.format = 90;
        } else {
            d.format = family(d.format);
        }
    }
    // Cache format support for typed (non-typeless, non-RGB9E5) RTV/UAV resources;
    // never strip RTV | UAV from typeless resources (whose FORMAT_SUPPORT is 0 in D3D12).
    if d.flags & (TARGET | UNORDERED) != 0
        && !is_typeless(d.format)
        && d.format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32
        && let Some((support1, _)) = format_support(d.format)
    {
        if d.flags & TARGET != 0
            && support1 & (D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 as u32) == 0
        {
            tracing::debug!(format = d.format, "stripping unsupported RTV flag on typed host texture");
            d.flags &= !TARGET;
        }
        if d.flags & UNORDERED != 0
            && support1 & (D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 as u32) == 0
        {
            tracing::debug!(format = d.format, "stripping unsupported UAV flag on typed host texture");
            d.flags &= !UNORDERED;
        }
    }
    let raw_clear = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value (5 words).
        unsafe { clear.cast::<[u32; 5]>().read_unaligned() }
    });
    let ulc_opt = ulc_opt_enabled();
    let clear_value = ulc_clear_value(&d, raw_clear, demote_d32, ulc_opt);
    let is_filled = fills(desc);
    let initial_state = optimal_initial_state(&d, state, is_filled, ulc_opt);
    // Title-filled non-RT/DS/UAV textures are sub-allocated from 16 MiB pooled
    // `DEFAULT` heaps (`CreatePlacedResource`) to eliminate OS heap overhead.
    if is_filled
        && d.sample_count <= 1
        && clear_value.is_none()
        && d.format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
    {
        // SAFETY: `d` matches `D3D12_RESOURCE_DESC` layout and has no RT/DS/UAV flags.
        match unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(initial_state as i32),
            )
        } {
            crate::pool::TextureAlloc::Pooled(t, reused, block_idx) => {
                crate::host::name(&t, || {
                    format!(
                        "texture {}x{} f{} flags {:#x} base {} (pooled)",
                        d.width, d.height, d.format, d.flags, base
                    )
                });
                return HostTextureResult::Made(t, initial_state, reused, u32::try_from(block_idx).ok());
            }
            crate::pool::TextureAlloc::BudgetFull => {
                crate::residency::note_staging_deferred();
                return HostTextureResult::Deferred;
            }
            crate::pool::TextureAlloc::Fallback => {}
        }
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let allocate = |d: &ResourceDesc, init_state: u32, clear: Option<&[u32; 5]>| {
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: the description and clear value have the host layout.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                std::ptr::from_ref(d).cast(),
                D3D12_RESOURCE_STATES(init_state as i32),
                clear.map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }?;
        if let Some(t) = &texture {
            host.set_residency_priority(t, !is_filled);
            crate::host::name(t, || {
                format!(
                    "texture {}x{} f{} flags {:#x} base {}",
                    d.width, d.height, d.format, d.flags, base
                )
            });
        }
        Ok::<_, windows::core::Error>(texture)
    };
    if d.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32 {
        let (support1, support2) = format_support(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32)
            .map_or((0i32, 0i32), |(s1, s2)| (s1 as i32, s2 as i32));
        static LOGGED_RGB9E5: std::sync::Once = std::sync::Once::new();
        LOGGED_RGB9E5.call_once(|| {
            tracing::info!(
                rtv = support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 != 0,
                typed_uav = support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0,
                typed_store = support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0,
                "RGB9E5 host format support"
            );
        });
        let writable = support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 != 0
            && support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
            && support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0;
        let use_fallback = !writable && desc.rgb9e5_fsr_candidate() && crate::ffx::enabled();
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        static WRITABLE_REJECTED: AtomicBool = AtomicBool::new(false);
        if !use_fallback || !WRITABLE_REJECTED.load(Relaxed) {
            match allocate(&d, initial_state, clear_value.as_ref()) {
                Ok(Some(texture)) => return HostTextureResult::Made(texture, initial_state, false, None),
                Ok(None) => return HostTextureResult::Failed,
                Err(e) => {
                    crate::residency::allocation_error(&e);
                    static REPORTED: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
                    let code = e.code().0;
                    let mut reported = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
                    if !reported.contains(&code) {
                        reported.push(code);
                        tracing::warn!(hresult = %format_args!("{code:#010x}"), desc = ?d, title_address, "no host RGB9E5 texture with title flags");
                    }
                }
            }
            if !use_fallback {
                return HostTextureResult::Failed;
            }
            WRITABLE_REJECTED.store(true, Relaxed);
        }
        d.flags = 0;
        let fallback_state = optimal_initial_state(&d, state, false, ulc_opt);
        match allocate(&d, fallback_state, None) {
            Ok(Some(texture)) => HostTextureResult::Made(texture, fallback_state, false, None),
            Ok(None) => HostTextureResult::Failed,
            Err(e) => {
                crate::residency::allocation_error(&e);
                static FAILED: std::sync::Once = std::sync::Once::new();
                FAILED.call_once(|| tracing::warn!(hresult = ?e.code(), desc = ?d, title_address, "no copyable host RGB9E5 texture"));
                HostTextureResult::Failed
            }
        }
    } else {
        match allocate(&d, initial_state, clear_value.as_ref()) {
            Ok(Some(texture)) => HostTextureResult::Made(texture, initial_state, false, None),
            Ok(None) => HostTextureResult::Failed,
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, desc = ?d, "no host texture");
                HostTextureResult::Failed
            }
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            stencil_used: std::sync::atomic::AtomicBool::new(false),
            demoted_d32: std::sync::atomic::AtomicBool::new(false),
        },
        #[cfg(windows)]
        fsr_output: std::sync::OnceLock::new(),
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Width, height and format of texture `this` (`None` for a buffer), for `crate::texback`.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), title address and byte size, for `crate::texback`.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

#[cfg(all(windows, test))]
pub(crate) fn test_texture_2d(w: u64, h: u32, format: u32, sample_count: u32, flags: u32) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: w,
        height: h,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count,
        sample_quality: 0,
        layout: 0,
        flags,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    type Known = crate::turbo::FastMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        let mut known = known.borrow_mut();
        if let Some(&cached) = known.get(&(*desc, first)) {
            return cached;
        }
        const MAX_CACHED: usize = 16_384;
        if known.len() >= MAX_CACHED {
            known.clear();
        }
        // SAFETY: 56 bytes in the description's layout.
        let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
        let computed = if first == 0 || d.dimension == BUFFER {
            placed_bytes(desc)
        } else {
            placed_bytes(desc).map(|whole| {
                let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                    return whole;
                };
                let bytes = t.planes[0].layout.bytes_from(first);
                bytes.next_multiple_of(t.alignment.max(1)).min(whole)
            })
        };
        known.insert((*desc, first), computed);
        computed
    })
}

/// The first mip a placed texture's view shows: matches both `TEXTURE2D` (4)
/// and single-slice `TEXTURE2DARRAY` (5) views (word 4 is `MostDetailedMip`
/// in both). Multi-slice arrays and other dimensions return `0`.
#[cfg(windows)]
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    const TEXTURE_2D_ARRAY_VIEW: u32 = 5;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        [_, TEXTURE_2D_ARRAY_VIEW, _, _, first, _, first_slice, array_size, ..]
            if array_size <= 1 || (first_slice == 0 && array_size == u32::MAX) =>
        {
            first.min(15)
        }
        _ => 0,
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

/// The texture resource for a placed unordered-access view (`CreatePlacedUnorderedAccessViewX`)
/// at `address` with resource description `desc` (14 `u32` words). Reuses an existing
/// writable target in `TARGETS_AT` at `address` when geometry and format family match;
/// otherwise creates/reuses a `PLACED_TEXTURES` entry with `ALLOW_UNORDERED_ACCESS`.
#[cfg(windows)]
pub(crate) fn unordered_texture_at(address: u64, desc: &[u32; 14]) -> Option<(This, bool)> {
    const UNORDERED: u32 = 4;
    const DEPTH: u32 = 2;
    if address == 0 {
        return None;
    }
    // SAFETY: 56 bytes in `ResourceDesc` layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    {
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&other) = targets.get(&address) {
            let o = resource(other as This);
            let compat = o.desc.dimension == d.dimension
                && o.desc.width == d.width
                && o.desc.height == d.height
                && o.desc.mip_levels == d.mip_levels
                && o.desc.depth_or_array_size == d.depth_or_array_size
                && (o.desc.flags & (UNORDERED | DEPTH) != 0)
                && family(pc_format(o.desc.format)) == family(pc_format(d.format));
            if compat {
                return Some((other as This, true));
            }
        }
    }
    let mut words = *desc;
    words[12] |= UNORDERED;
    texture_at(address, &words).map(|r| (r, false))
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                &host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(&host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(&host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(&host_depth, dest, source)]);
            l.CopyResource(twin, &host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(&host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(&host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(&host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(&host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            &host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(&host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn typeless_detection_and_host_format_promotion() {
        // Common typeless formats must be identified so RTV | UAV flags are preserved.
        for f in [9u32, 19, 27, 39, 44, 90, 92] {
            assert!(is_typeless(f), "expected format {f} to be typeless");
        }
        for f in [10u32, 28, 67, 85, 86, 87, 88, 91, 93, 115] {
            assert!(!is_typeless(f), "expected format {f} to be typed");
        }
        #[cfg(windows)]
        if crate::host::host().is_some() {
            // R8G8B8A8_UNORM (28) always supports RTV | UAV; typeless 27 preserves both flags.
            let (s1, _) = format_support(28).expect("R8G8B8A8_UNORM support");
            assert_ne!(s1, 0);
            let mut desc = ResourceDesc {
                dimension: 3, // TEXTURE_2D
                alignment: 0,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 27, // R8G8B8A8_TYPELESS
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags: 1 | 4, // ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS
            };
            let tex = host_texture(&desc, 0, std::ptr::null(), 0)
                .expect("typeless texture with RTV | UAV must succeed");
            // SAFETY: live ID3D12Resource.
            let got = unsafe { tex.GetDesc() };
            assert_eq!(got.Format.0 as u32, 27);
            assert!(got.Flags.contains(
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            ));
            assert!(got.Flags.contains(
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            ));

            // B5G5R5A1_UNORM (86) with RTV | UAV must either succeed natively or promote to 28.
            desc.format = 86;
            let tex16 = host_texture(&desc, 0, std::ptr::null(), 0)
                .expect("B5G5R5A1_UNORM with RTV | UAV must create via promotion");
            // SAFETY: live ID3D12Resource.
            let got16 = unsafe { tex16.GetDesc() };
            assert_eq!(got16.Format.0 as u32, target_format(86));
        }
    }

    #[cfg(windows)]
    #[test]
    fn drop_mips_skips_mipless_and_enforces_128_floor() {
        let make = |w: u64, h: u32, mips: u16, format: u32, flags: u32| ResourceDesc {
            dimension: 3, // TEXTURE_2D
            alignment: 0,
            width: w,
            height: h,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        };
        // 4096x4096 BC7 (98) mipmapped world texture: drops 2 mips (4096 -> 1024).
        let world4k = make(4096, 4096, 13, 98, 0);
        assert_eq!(drop_mips_base_for(&world4k, 2), 2);
        let dropped4k = world4k.at_level(2);
        assert_eq!((dropped4k.width, dropped4k.height, dropped4k.mip_levels), (1024, 1024, 11));

        // 2048x2048 BC7 (98) world texture caps cleanly at 1024x1024 (drops 1 mip, not 2).
        let world2k = make(2048, 2048, 12, 98, 0);
        assert_eq!(drop_mips_base_for(&world2k, 2), 1);
        let dropped2k = world2k.at_level(1);
        assert_eq!((dropped2k.width, dropped2k.height, dropped2k.mip_levels), (1024, 1024, 11));

        // 1024x1024, 512x512, and 256x256 2D UI/loading sprite atlases stay 100% sharp (0 mips dropped).
        assert_eq!(drop_mips_base_for(&make(1024, 1024, 11, 98, 0), 2), 0);
        assert_eq!(drop_mips_base_for(&make(512, 512, 10, 98, 0), 2), 0);
        assert_eq!(drop_mips_base_for(&make(256, 256, 9, 98, 0), 2), 0);

        // 128x128 UI/LUT texture must never drop below 128x128.
        assert_eq!(drop_mips_base_for(&make(128, 128, 8, 98, 0), 2), 0);

        // Textures without mip chains (`MipLevels <= 2`) are always skipped (UI / LUT).
        assert_eq!(drop_mips_base_for(&make(2048, 2048, 1, 28, 0), 2), 0);
        assert_eq!(drop_mips_base_for(&make(2048, 2048, 2, 98, 0), 2), 0);

        // Render targets / UAV textures are never dropped.
        assert_eq!(drop_mips_base_for(&make(2048, 2048, 12, 28, 1), 2), 0);
    }

    #[cfg(windows)]
    #[test]
    fn ulc_clear_value_skips_typeless_and_uses_reverse_z_zero() {
        let make = |format: u32, flags: u32| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1280,
            height: 768,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        };
        // Non-typeless depth buffer without title clear value synthesizes Reverse-Z 0.0.
        let d32 = make(40, 2);
        assert_eq!(ulc_clear_value(&d32, None, false, true), Some([40, 0.0f32.to_bits(), 0, 0, 0]));
        // Typeless depth buffer without title clear value MUST NOT synthesize a typeless clear value.
        let r32_typeless = make(39, 2);
        assert_eq!(ulc_clear_value(&r32_typeless, None, false, true), None);
        // Typeless render target without title clear value MUST NOT synthesize a clear value.
        let rgba_typeless = make(27, 1);
        assert_eq!(ulc_clear_value(&rgba_typeless, None, false, true), None);
        // Typed render target synthesizes zero clear value when ULC opt is on.
        let rgba = make(28, 1);
        assert_eq!(ulc_clear_value(&rgba, None, false, true), Some([28, 0, 0, 0, 0]));
        assert_eq!(ulc_clear_value(&rgba, None, false, false), None);
        // Demoted D32 rewrites a title D32S8 clear value's format to D32_FLOAT (40).
        assert_eq!(
            ulc_clear_value(&r32_typeless, Some([20, 0.0f32.to_bits(), 0, 0, 0]), true, true),
            Some([40, 0.0f32.to_bits(), 0, 0, 0]),
        );
        // 1280x768 RGBA8 (5120B row pitch, 768 rows) satisfies 128B x 64-row ULC fast-clear alignment.
        assert!(ulc_fast_clear_aligned(&rgba));
    }

    #[cfg(windows)]
    #[test]
    fn depth_drop_stencil_policy_respects_mode_and_stencil_use() {
        let d32s8 = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1280,
            height: 720,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 20, // D32_FLOAT_S8X24_UINT
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 2, // ALLOW_DEPTH_STENCIL
        };
        assert!(!can_demote_depth_to_d32_for(&d32s8, DepthDropStencil::Off, false));
        assert!(can_demote_depth_to_d32_for(&d32s8, DepthDropStencil::Auto, false));
        assert!(!can_demote_depth_to_d32_for(&d32s8, DepthDropStencil::Auto, true));
        assert!(can_demote_depth_to_d32_for(&d32s8, DepthDropStencil::Force, true));
        // Depth-stencil with `ALLOW_UNORDERED_ACCESS` (stencil colour twin) stays undemoted in Auto.
        let mut d32s8_uav = d32s8;
        d32s8_uav.flags = 2 | 4;
        assert!(!can_demote_depth_to_d32_for(&d32s8_uav, DepthDropStencil::Auto, false));
    }

    #[cfg(windows)]
    #[test]
    fn targets_room_kept_drops_to_zero_in_world_without_double_counting() {
        let mib = 1u64 << 20;
        // Pre-world: reserves remaining unallocated target bytes up to `most`.
        assert_eq!(targets_room_kept_for(1024 * mib, 300 * mib, false, false), 724 * mib);
        assert_eq!(targets_room_kept_for(1024 * mib, 1200 * mib, false, false), 0);
        // Once 3D world is live: targets are already allocated inside DXGI `used` -> 0 reserve.
        assert_eq!(targets_room_kept_for(1024 * mib, 900 * mib, true, false), 0);
        // Explicit env override is still honored even in-world.
        assert_eq!(targets_room_kept_for(1536 * mib, 900 * mib, true, true), 636 * mib);
    }

    #[cfg(windows)]
    #[test]
    fn opt_in_texture_mip_drop_never_stacks_and_skips_small_mip_chains() {
        let tex = ResourceDesc {
            dimension: 3, // Texture2D
            alignment: 0,
            width: 2048,
            height: 2048,
            depth_or_array_size: 1,
            mip_levels: 10,
            format: 71, // BC1_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };

        // Double guard #1: never stacks when active VICTORY_TEXTURE_DROP_MIPS > 0.
        assert_eq!(opt_in_mip_drop_base_with(&tex, 2, 2), 0);

        // Double guard #2: skips textures with mip_levels < 5 even if active_drop == 0.
        let mut few_mips = tex;
        few_mips.mip_levels = 4;
        assert_eq!(opt_in_mip_drop_base_with(&few_mips, 0, 2), 0);

        // Works when explicitly enabled and active_drop == 0 with >= 5 mip levels.
        assert_eq!(opt_in_mip_drop_base_with(&tex, 0, 1), 1);
    }

    #[cfg(windows)]
    #[test]
    fn heavy_world_texture_filter_protects_ui_lightmaps_volumes_and_targets() {
        let min = 512u64 << 10;
        let base = ResourceDesc {
            dimension: 3, // Texture2D
            alignment: 0,
            width: 2048,
            height: 2048,
            depth_or_array_size: 1,
            mip_levels: 10,
            format: 77, // BC3_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        assert!(is_heavy_world_texture_desc(&base, 4 << 20, min));
        assert!(!is_heavy_world_texture_desc(&base, 256 << 10, min));

        let mut low_mip = base;
        low_mip.mip_levels = 1; // UI atlas / single-mip lightmap
        assert!(!is_heavy_world_texture_desc(&low_mip, 8 << 20, min));

        let mut volume = base;
        volume.dimension = TEXTURE_3D;
        assert!(!is_heavy_world_texture_desc(&volume, 4 << 20, min));

        let mut array = base;
        array.depth_or_array_size = 6; // cubemap / array
        assert!(!is_heavy_world_texture_desc(&array, 4 << 20, min));

        let mut hdr_lightmap = base;
        hdr_lightmap.format = 95; // DXGI_FORMAT_BC6H_UF16
        assert!(!is_heavy_world_texture_desc(&hdr_lightmap, 4 << 20, min));

        let mut target = base;
        target.flags = 1; // ALLOW_RENDER_TARGET
        assert!(!is_heavy_world_texture_desc(&target, 4 << 20, min));
    }

    #[cfg(windows)]
    #[test]
    fn forced_mip_drop_shrinks_world_textures_to_512_and_protects_ui_lightmaps() {
        let tex = |w: u64, h: u32, mips: u16, format: u32| ResourceDesc {
            dimension: 3, // TEXTURE_2D
            alignment: 0,
            width: w,
            height: h,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        // Streamed 1K/2K/4K world textures with >= 6 mips drop down to 512 on top of active drop=2.
        let t1024 = tex(1024, 1024, 11, 71);
        let b1024 = drop_mips_base_with_max_dim(&t1024, 2, 1024);
        assert_eq!(b1024, 0);
        assert_eq!(forced_mip_drop_base_with(&t1024, b1024, 1, 512), 1);

        let t2048 = tex(2048, 2048, 12, 71);
        let b2048 = drop_mips_base_with_max_dim(&t2048, 2, 1024);
        assert_eq!(b2048, 1);
        assert_eq!(forced_mip_drop_base_with(&t2048, b2048, 1, 512), 2);

        let t4096 = tex(4096, 4096, 13, 71);
        let b4096 = drop_mips_base_with_max_dim(&t4096, 2, 1024);
        assert_eq!(b4096, 2);
        assert_eq!(forced_mip_drop_base_with(&t4096, b4096, 1, 512), 3);

        // UI sprite atlases (< 6 mips), 512x512 textures, and BC6H HDR lightmaps stay untouched.
        assert_eq!(forced_mip_drop_base_with(&tex(1024, 1024, 1, 87), 0, 1, 512), 0);
        assert_eq!(forced_mip_drop_base_with(&tex(512, 512, 10, 71), 0, 1, 512), 0);
        assert_eq!(forced_mip_drop_base_with(&tex(1024, 1024, 11, 95), 0, 1, 512), 0);

        // Adaptive tiers scale 1024 -> 1024 (<65%), 512 (65..82%), 256 (>=82%) while protecting UI/HDR.
        let budget = 2816u64 << 20;
        assert_eq!(adaptive_mip_tier(1500 << 20, budget, false, false), (0, 512));
        assert_eq!(adaptive_mip_tier(2000 << 20, budget, false, false), (1, 512));
        assert_eq!(adaptive_mip_tier(1500 << 20, budget, true, false), (1, 512));
        assert_eq!(adaptive_mip_tier(2400 << 20, budget, false, false), (2, 256));
        assert_eq!(adaptive_mip_tier(1500 << 20, budget, false, true), (2, 256));
        assert_eq!(forced_mip_drop_base_with(&t1024, b1024, 2, 256), 2);
        assert_eq!(forced_mip_drop_base_with(&t4096, b4096, 2, 256), 4);
        assert_eq!(forced_mip_drop_base_with(&tex(256, 256, 9, 71), 0, 2, 256), 0);
    }

    #[cfg(windows)]
    #[test]
    fn first_mip_matches_texture2d_and_single_slice_texture2darray() {
        // TEXTURE2D (dim 4): word 4 is MostDetailedMip, clamped at 15.
        assert_eq!(first_mip(&[98, 4, 5768, 0, 3, 7, 0, 0, 0, 0]), 3);
        assert_eq!(first_mip(&[98, 4, 5768, 0, 99, 7, 0, 0, 0, 0]), 15);
        // TEXTURE2DARRAY (dim 5): single slice (`ArraySize == 1`, `0`, or `first==0 && MAX`) matches.
        assert_eq!(first_mip(&[98, 5, 5768, 0, 4, 6, 0, 1, 0, 0]), 4);
        assert_eq!(first_mip(&[98, 5, 5768, 0, 2, 8, 0, u32::MAX, 0, 0]), 2);
        assert_eq!(first_mip(&[98, 5, 5768, 0, 5, 5, 0, 0, 0, 0]), 5);
        // Multi-slice TEXTURE2DARRAY (`ArraySize > 1`) returns 0 (whole array).
        assert_eq!(first_mip(&[98, 5, 5768, 0, 4, 6, 0, 6, 0, 0]), 0);
        // Non-2D views (e.g. BUFFER=1, TEXTURE3D=8, TEXTURECUBE=9) return 0.
        assert_eq!(first_mip(&[39, 1, 5768, 0, 4, 6, 0, 1, 0, 0]), 0);
        assert_eq!(first_mip(&[98, 9, 5768, 0, 4, 6, 0, 1, 0, 0]), 0);

        // Thread-local cache in `placed_bytes_from` returns consistent values across calls.
        let desc = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 99, 1, 0, 0x105, 0, 0];
        let a = placed_bytes_from(&desc, 3);
        let b = placed_bytes_from(&desc, 3);
        assert_eq!(a, Some(0x2000));
        assert_eq!(a, b);
    }
}
