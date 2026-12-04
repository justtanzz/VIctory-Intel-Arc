//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    pub(crate) container: Vec<u8>,
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// Shared shader container for `bytes` if already registered.
#[cfg(windows)]
fn find_shader(hash: &[u8; 32]) -> Option<Arc<Shader>> {
    SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(hash).cloned())
}

/// Snapshot of all registered shaders and their full content hashes.
#[cfg(windows)]
fn all_shaders() -> Vec<([u8; 32], Arc<Shader>)> {
    SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|map| map.iter().map(|(&h, s)| (h, Arc::clone(s))).collect())
        .unwrap_or_default()
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader::new(stage, bytes))
        })
        .clone()
}

impl Shader {
    pub(crate) fn new(stage: &'static str, bytes: &[u8]) -> Shader {
        Shader {
            stage,
            hash: blake3::hash(bytes).to_hex()[..16].to_owned(),
            container: bytes.to_vec(),
            #[cfg(windows)]
            ambient: (stage == "compute")
                .then(|| crate::ambient::role(bytes))
                .flatten(),
            #[cfg(windows)]
            translated: OnceLock::new(),
        }
    }
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Ok(Translated { host, used, stores })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). One that cannot be made turns the
/// builder off for the rest of the run.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made.
    off: bool,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: false,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs from here on.
#[cfg(windows)]
pub(crate) fn builder_off(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if !b.off {
        b.off = true;
        tracing::warn!(why, "the ray-tracing structure builder is turned off for the rest of the run: its stages run all or none");
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing = b.pipelines.iter().filter(|p| !make::now(p)).count();
    if missing > 0 {
        b.off = true;
        tracing::warn!(
            missing,
            of = b.pipelines.len(),
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
static FIRST_BINDS_PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Drains the count of pipelines bound for the first time since the previous check
/// (used by `host::world_single_submit_active` to detect scene-transition PSO bursts
/// before submitting a multi-list batch that could exceed the 2s WDDM TDR).
#[cfg(windows)]
pub(crate) fn take_first_binds() -> u64 {
    FIRST_BINDS_PENDING.swap(0, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    let frame = crate::frame::current();
    #[cfg(windows)]
    if let Some(t) = p.host.trace_entry() {
        t.note_bind(frame);
    }
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    FIRST_BINDS_PENDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

#[cfg(windows)]
pub(crate) fn note_trace_exec(
    this: This,
    frame: u64,
    bound_targets: impl FnOnce() -> Option<String>,
) {
    if !this.is_null()
        && let Some(t) = pipeline(this).host.trace_entry()
    {
        t.note_exec(frame, bound_targets);
    }
}

#[cfg(windows)]
pub(crate) fn note_trace_drop(
    this: This,
    bind_fail: bool,
    reason: &str,
    bound_targets: impl FnOnce() -> Option<String>,
) {
    if !this.is_null()
        && let Some(t) = pipeline(this).host.trace_entry()
    {
        t.note_drop(bind_fail, reason, bound_targets);
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(windows)]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(windows)]
fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Option<Vec<String>>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        std::env::var_os("VICTORY_SKIP_PIPELINES")
            .map(|value| parse_skip_hashes(&value.to_string_lossy()))
    });
    let shader = match hashes {
        Some(hashes) => shaders.iter().find(|shader| hashes.contains(&shader.hash)),
        // AMD RDNA4 can hang while compiling this shader.
        None => shaders
            .iter()
            .find(|shader| shader.stage == "compute" && shader.hash == "39f0e9aeb156a61c")
            .filter(|_| crate::host::host().is_some_and(|host| host.is_amd())),
    };
    shader.map(|shader| shader.hash.as_str())
}

#[cfg(windows)]
pub(crate) fn is_skipped(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let p = pipeline(this);
    skipped_shader(&p.shaders).is_some() || library::crashed(&p.host.key) || library::bad(&p.host.key)
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some((None, "no pipeline set".to_owned()))
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| (None, format!("skipped shader {hash}")))
            .or_else(|| library::crashed(&p.host.key).then(|| {
                (Some("driver_refused"), "crashed the driver in a pre-build".to_owned())
            }))
            .or_else(|| library::bad(&p.host.key).then(|| (None, "listed in warm-bad.txt".to_owned())))
            .or_else(|| make::left_out_reason(&p.shaders).map(|reason| (None, reason.to_owned())))
            .or_else(|| make::missing(&p.host).map(|(category, detail)| (Some(category), detail)))
    };
    if let Some((category, why)) = why {
        note_reason(category, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    note_reason(None, why);
}

#[cfg(all(windows, feature = "diagnostics"))]
fn note_reason(category: Option<&str>, why: String) {
    crate::capture::op(0, || match category {
        Some(category) => format!("DROPPED {category}: {why}"),
        None => format!("DROPPED {why}"),
    });
    let why = category.map_or(why, str::to_owned);
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    // SAFETY: the title passes `size` bytes of shader code.
    code_of(code).map(|bytes| shader(stage, unsafe { &*bytes }))
}

/// The bytes a stage's bytecode names, if any.
fn code_of(code: &Bytecode) -> Option<*const [u8]> {
    (!code.code.is_null() && code.size != 0).then(|| std::ptr::slice_from_raw_parts(code.code, code.size))
}

#[cfg(windows)]
pub(crate) struct Origin {
    pub(crate) slot: &'static str,
    pub(crate) detail: String,
    pub(crate) state_note: String,
    pub(crate) sample_fallback: bool,
    pub(crate) console_topo: Option<i32>,
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    hand_out_with_origin(
        shaders,
        #[cfg(windows)]
        graphics,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

fn hand_out_with_origin(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    #[cfg(windows)] origin: Option<Origin>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = {
        let key = make::key(&shaders, graphics.as_deref());
        let (box_origin, eager_trace) = if precompiled::trace_enabled() {
            let o = origin.unwrap_or_else(|| {
                let detail = shaders
                    .iter()
                    .map(|s| format!("{}:{}", s.stage, s.hash))
                    .collect::<Vec<_>>()
                    .join("+");
                let state_note = graphics.as_deref().map_or_else(String::new, |g| {
                    format!(
                        "topo={} nrt={} dsv={}",
                        g.topology.0, g.targets.NumRenderTargets, g.depth_format.0
                    )
                });
                Origin {
                    slot: if graphics.is_some() { "0x2b0" } else { "0x58" },
                    detail,
                    state_note,
                    sample_fallback: false,
                    console_topo: None,
                }
            });
            let eager = matches!(o.slot, "0x1c8" | "0x218").then(|| {
                precompiled::trace_register(
                    o.slot,
                    &key,
                    &o.detail,
                    &o.state_note,
                    o.sample_fallback,
                    o.console_topo,
                )
            }).flatten();
            (Some(Box::new(o)), eager)
        } else {
            (None, None)
        };
        Arc::new(make::Pending::new_traced(
            shaders.clone(),
            graphics,
            box_origin,
            eager_trace,
        ))
    };
    // A skipped shader's pipeline is never drawn with: not prewarmed either,
    // even if an earlier run's early-pipelines.txt lists it.
    #[cfg(windows)]
    if skipped_shader(&shaders).is_none() && !library::crashed(&host.key) && !library::bad(&host.key) {
        make::early(&host);
    }
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a whole stream.
    let stream = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    #[allow(unused_variables)]
    let (shaders, graphics) = read_stream(stream, copy);
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

#[cfg(windows)]
type Graphics = host::GraphicsState;
#[cfg(not(windows))]
type Graphics = ();

/// A stream's shaders (each made by `shader` from its stage and bytecode)
/// and graphics state. Its pointers (shader code, input elements) must be
/// valid: the title's own, or the pre-build's.
fn read_stream(
    stream: &[u8],
    shader: impl Fn(&'static str, &Bytecode) -> Option<Arc<Shader>>,
) -> (Vec<Arc<Shader>>, Graphics) {
    let mut shaders = Vec::new();
    #[allow(unused_mut, clippy::let_unit_value)]
    let mut graphics = Graphics::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32::from_le_bytes(stream[at..at + 4].try_into().expect("4 bytes"));
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at + size > stream.len() {
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*stream.as_ptr().add(at + 8).cast::<Bytecode>() };
            shaders.extend(shader(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, stream.as_ptr().add(at))
        };
        at += size;
    }
    (shaders, graphics)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod blob_cache;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod precompiled;
#[cfg(windows)]
mod sampler_order;

#[cfg(windows)]
pub(crate) fn log_precompiled_telemetry() {
    precompiled::log_telemetry();
}

/// Returns `true` while pipeline workers are actively compiling PSOs or within
/// `cooldown_ms` after the most recent driver PSO compilation (world-entry warm burst).
#[cfg(windows)]
pub(crate) fn warming_recently(cooldown_ms: u64) -> bool {
    make::warming_recently(cooldown_ms)
}

/// Summary counters for Intel per-PSO `Get Cached Blob` disk cache.
#[cfg(windows)]
pub(crate) fn blob_cache_stats() -> [u64; 6] {
    blob_cache::stats()
}

/// Monotonic pipeline counts `[loaded_from_library, newly_compiled, early_queued]`.
#[cfg(windows)]
pub(crate) fn library_counts() -> [u64; 3] {
    [
        library::LOADED.load(std::sync::atomic::Ordering::Relaxed),
        library::MADE.load(std::sync::atomic::Ordering::Relaxed),
        library::EARLY.load(std::sync::atomic::Ordering::Relaxed),
    ]
}

/// Marks offline prebuild mode so Intel `Get Cached Blob` waits for Stage-2 ISA blobs.
#[cfg(windows)]
pub fn set_prebuild_mode(on: bool) {
    blob_cache::set_prebuild_mode(on);
}

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
    precompiled::dump_trace(true);
}

/// [`save_pipeline_cache`], then the library opened again from the saved
/// file, which lets go of every pipeline stored into it (the pre-build's).
/// No pipeline may be made meanwhile.
pub fn save_and_reopen_pipeline_cache() {
    library::save_and_reopen();
}

/// The pre-build (`victory translate --cache --pipelines`): a title
/// pipeline made ahead of a run into the pipeline library
/// (`use_pipeline_cache`), by the code a run makes it with, so the run
/// loads it from there under the same name (upstream 9c58a1c).
#[cfg(windows)]
pub struct Prebuild {
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<host::GraphicsState>>,
}

// SAFETY: as `make::Pending`: the graphics state's input elements point
// into its own names, and it is only read.
#[cfg(windows)]
unsafe impl Send for Prebuild {}

#[cfg(windows)]
impl Prebuild {
    /// The pipeline a creation stream describes, as the title passes it.
    ///
    /// # Safety
    /// The stream's pointers point at live shader code and input elements.
    pub unsafe fn graphics(stream: &[u8]) -> Prebuild {
        // Shaders of their own: a pre-build must not keep every container.
        let own = |stage, code: &Bytecode| {
            // SAFETY: the caller's pointers.
            code_of(code).map(|b| Arc::new(Shader::new(stage, unsafe { &*b })))
        };
        let (shaders, graphics) = read_stream(stream, own);
        Prebuild { shaders, graphics: Some(Box::new(graphics)) }
    }

    /// The compute pipeline of a container.
    pub fn compute(container: &[u8]) -> Prebuild {
        Prebuild { shaders: vec![Arc::new(Shader::new("compute", container))], graphics: None }
    }

    /// What a run lists the pipeline by (its early list).
    pub fn key(&self) -> String {
        make::key(&self.shaders, self.graphics.as_deref())
    }

    /// Its shaders, as `stage hash` (the hashes `VICTORY_SKIP_PIPELINES` takes).
    pub fn shaders(&self) -> String {
        let s: Vec<String> = self.shaders.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
        s.join(", ")
    }

    /// The shader `VICTORY_SKIP_PIPELINES` (or the built-in list) skips, if any.
    pub fn skipped(&self) -> Option<String> {
        skipped_shader(&self.shaders).map(str::to_owned)
    }

    /// Makes the host pipeline, or finds it in the library; why not if it
    /// gets none.
    pub fn make(&self) -> Result<(), String> {
        if let Some(reason) = make::left_out_reason(&self.shaders) {
            return Err(reason.to_owned());
        }
        // Without the run's log lines per shader and pipeline.
        let quiet = tracing::Dispatch::none();
        // Translate all stages in parallel before taking the serialized Intel IGC lock.
        for s in &self.shaders {
            let ok = tracing::dispatcher::with_default(&quiet, || s.translated().is_some());
            if !ok {
                return Err(format!("{} shader does not translate", s.stage));
            }
        }
        let _igc = make::igc_lock();
        let _active = ActiveIgcGuard::enter(self.key(), self.shaders());
        let made = tracing::dispatcher::with_default(&quiet, || {
            host::HostPipeline::new(&self.shaders, self.graphics.as_deref())
        });
        match made {
            Some(_) => Ok(()),
            None => Err("the host refuses it".into()),
        }
    }
}

/// Tracks the single pipeline currently inside host driver / Intel IGC compilation
/// during pre-build so the watchdog can identify a hung compilation without false
/// positives from workers waiting on `IGC_LOCK`.
#[cfg(windows)]
static ACTIVE_IGC: Mutex<Option<(String, String, std::time::Instant)>> = Mutex::new(None);

#[cfg(windows)]
struct ActiveIgcGuard;

#[cfg(windows)]
impl ActiveIgcGuard {
    fn enter(key: String, shaders: String) -> Self {
        *ACTIVE_IGC.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, shaders, std::time::Instant::now()));
        Self
    }
}

#[cfg(windows)]
impl Drop for ActiveIgcGuard {
    fn drop(&mut self) {
        *ACTIVE_IGC.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Returns `(pipeline_key, shaders_desc, elapsed)` for the pipeline currently
/// compiling inside the host driver during pre-build, if any.
#[cfg(windows)]
pub fn active_igc_status() -> Option<(String, String, std::time::Duration)> {
    ACTIVE_IGC
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|(k, s, since)| (k.clone(), s.clone(), since.elapsed()))
}

/// Host pipelines made, and loaded from the library, since the start.
#[cfg(windows)]
pub fn pipeline_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (library::MADE.load(Relaxed), library::LOADED.load(Relaxed))
}

/// Whether an earlier run drew or dispatched with the title pipeline `key`
/// (also loads the early list, which a save writes back).
#[cfg(windows)]
pub fn wanted_early(key: &str) -> bool {
    library::wanted_early(key)
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    #[cfg(windows)]
    pub(super) fn pipeline_graphics_for_test(p: This) -> Option<host::GraphicsState> {
        pipeline(p).host.graphics.as_deref().cloned()
    }

    #[cfg(windows)]
    pub(super) fn pipeline_stages_for_test(p: This) -> Vec<&'static str> {
        pipeline(p).shaders.iter().map(|s| s.stage).collect()
    }

    /// Minimal valid Xbox DXBC container embedding `code` for `stage` under
    /// `DXIL` (`XDAT` + zlib `XBCH` + `FSSM`) so [`victory_shader::native_programs`]
    /// extracts its 24-byte `program_id`.
    #[cfg(windows)]
    pub(super) fn test_dxbc_with_native_id(stage: victory_shader::HwStage, code: &[u8]) -> Vec<u8> {
        use victory_shader::HwStage;
        let slot_off = match stage {
            HwStage::Ls => 0x08usize,
            HwStage::Hs => 0x10,
            HwStage::Es => 0x18,
            HwStage::Gs => 0x20,
            HwStage::Vs => 0x28,
            HwStage::Ps => 0x30,
            HwStage::Ms => 0x48,
            HwStage::Cs => 0x60,
        };
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        const RECORD_SIZE: u64 = 0x54;
        const STAGE_DATA: usize = 0x14c + 8 * (4 + 10 * 10 * 4);
        let mut payload = 6u64.to_le_bytes().to_vec();
        payload.resize(0x68, 0);
        for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        let rec_off = payload.len() as u64;
        payload[slot_off..slot_off + 8].copy_from_slice(&rec_off.to_le_bytes());
        let code_at = rec_off + RECORD_SIZE + STAGE_DATA as u64;
        payload.extend_from_slice(&code_at.to_le_bytes());
        payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.resize(rec_off as usize + 0x50, 0);
        payload.extend_from_slice(&(28u32 | (31u32 << 20)).to_le_bytes());
        let mut stage_data = vec![0u8; STAGE_DATA];
        for mrt in 0..8 {
            let at = 0x14c + mrt * (4 + 10 * 10 * 4);
            stage_data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        payload.extend_from_slice(&stage_data);
        payload.extend_from_slice(code);

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);

        let mut zbuf = vec![0u8; zlib_rs::compress_bound(fssm.len())];
        let (stream, rc) =
            zlib_rs::compress_slice(&mut zbuf, &fssm, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let mut xbch = b"XBCH".to_vec();
        xbch.extend_from_slice(&3u32.to_le_bytes());
        xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        xbch.extend_from_slice(stream);

        let mut dxil = vec![0u8; 0x18];
        dxil.extend_from_slice(b"XDAT");
        dxil.extend_from_slice(&1u32.to_le_bytes());
        dxil.extend_from_slice(&0x24u32.to_le_bytes());
        let entry_off = (dxil.len() + 12) as u32;
        dxil.extend_from_slice(&0x0du32.to_le_bytes());
        dxil.extend_from_slice(&entry_off.to_le_bytes());
        dxil.extend_from_slice(&(xbch.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&xbch);

        let part_off = 0x24u32;
        let total = part_off as usize + 8 + dxil.len();
        let mut dxbc = b"DXBC".to_vec();
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&(total as u32).to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_off.to_le_bytes());
        dxbc.extend_from_slice(b"DXIL");
        dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&dxil);
        dxbc
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}
