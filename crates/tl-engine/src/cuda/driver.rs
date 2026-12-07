//! The thinnest possible layer over NVIDIA's driver: load `libcuda` and `libnvrtc` at run time, compile
//! kernel source to PTX, allocate device memory, copy to and from it, and launch kernels.
//!
//! Nothing is linked at build time, so the same binary runs on a machine without a GPU (it just reports
//! that there is none). The two libraries are looked up in `TL_CUDA_LIB_DIR` first and on the loader path
//! after that. Kernels are compiled from source by NVRTC when the engine starts, which is also what makes
//! swapping a kernel while the engine runs possible.
//!
//! Every call here needs the context to be current on the calling thread; [`Device::make_current`] does
//! that and is cheap, so each public entry point of the backend calls it first.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;
use parking_lot::Mutex;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type NvrtcProgram = *mut c_void;

/// An address in device memory.
pub type DevicePtr = u64;

const ATTRIBUTE_COMPUTE_MAJOR: c_int = 75;
const ATTRIBUTE_COMPUTE_MINOR: c_int = 76;

/// The driver entry points the backend uses, resolved once.
struct Api {
    init: unsafe extern "C" fn(c_uint) -> CuResult,
    device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    device_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    device_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    primary_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    primary_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    synchronize: unsafe extern "C" fn() -> CuResult,
    module_load: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    module_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    mem_alloc: unsafe extern "C" fn(*mut DevicePtr, usize) -> CuResult,
    mem_free: unsafe extern "C" fn(DevicePtr) -> CuResult,
    copy_to_device: unsafe extern "C" fn(DevicePtr, *const c_void, usize) -> CuResult,
    copy_to_host: unsafe extern "C" fn(*mut c_void, DevicePtr, usize) -> CuResult,
    copy_on_device: unsafe extern "C" fn(DevicePtr, DevicePtr, usize) -> CuResult,
    mem_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,

    nvrtc_create: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    nvrtc_compile: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int,
    nvrtc_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int,
    nvrtc_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int,
    nvrtc_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int,
    nvrtc_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int,
    nvrtc_destroy: unsafe extern "C" fn(*mut NvrtcProgram) -> c_int,

    // The libraries stay loaded for as long as the function pointers above are used.
    _libraries: Vec<Library>,
}

/// Open a library from `TL_CUDA_LIB_DIR` if it is there, else from the loader path.
fn open(names: &[&str]) -> Result<Library> {
    let directory = std::env::var_os("TL_CUDA_LIB_DIR").map(PathBuf::from);
    let mut last = None;
    for name in names {
        let mut candidates = Vec::new();
        if let Some(directory) = &directory {
            candidates.push(directory.join(name));
        }
        candidates.push(PathBuf::from(name));
        for candidate in candidates {
            // SAFETY: loading a shared library runs its initialisers; these are NVIDIA's own libraries,
            // named by the operator, and nothing else is loaded from this path.
            match unsafe { Library::new(&candidate) } {
                Ok(library) => return Ok(library),
                Err(error) => last = Some(anyhow!("{}: {error}", candidate.display())),
            }
        }
    }
    Err(last.unwrap_or_else(|| anyhow!("no library name was given")))
}

macro_rules! symbol {
    ($library:expr, $name:literal) => {{
        // SAFETY: the symbol is a C function of the driver with exactly the signature of the field it is
        // stored in (checked against cuda.h / nvrtc.h); the library outlives the pointer (see `_libraries`).
        let symbol = unsafe { $library.get(concat!($name, "\0").as_bytes()) }
            .with_context(|| format!("the driver has no symbol {}", $name))?;
        *symbol
    }};
}

impl Api {
    fn load() -> Result<Self> {
        let cuda = open(&["libcuda.so.1", "libcuda.so"])
            .context("no NVIDIA driver library (libcuda) on this machine")?;
        // NVRTC opens its builtins library by name; loading it first by path lets that lookup succeed
        // when the libraries live in a private folder that is not on the loader path.
        let builtins = open(&[
            "libnvrtc-builtins.so.13.2",
            "libnvrtc-builtins.so.13.1",
            "libnvrtc-builtins.so.13.0",
            "libnvrtc-builtins.so.12.9",
            "libnvrtc-builtins.so.12.8",
            "libnvrtc-builtins.so",
        ])
        .ok();
        let nvrtc = open(&["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]).context(
            "no CUDA runtime compiler (libnvrtc); set TL_CUDA_LIB_DIR to the folder that holds it",
        )?;
        let api = Self {
            init: symbol!(cuda, "cuInit"),
            device_get: symbol!(cuda, "cuDeviceGet"),
            device_name: symbol!(cuda, "cuDeviceGetName"),
            device_attribute: symbol!(cuda, "cuDeviceGetAttribute"),
            primary_retain: symbol!(cuda, "cuDevicePrimaryCtxRetain"),
            primary_release: symbol!(cuda, "cuDevicePrimaryCtxRelease_v2"),
            set_current: symbol!(cuda, "cuCtxSetCurrent"),
            synchronize: symbol!(cuda, "cuCtxSynchronize"),
            module_load: symbol!(cuda, "cuModuleLoadData"),
            module_unload: symbol!(cuda, "cuModuleUnload"),
            module_function: symbol!(cuda, "cuModuleGetFunction"),
            mem_alloc: symbol!(cuda, "cuMemAlloc_v2"),
            mem_free: symbol!(cuda, "cuMemFree_v2"),
            copy_to_device: symbol!(cuda, "cuMemcpyHtoD_v2"),
            copy_to_host: symbol!(cuda, "cuMemcpyDtoH_v2"),
            copy_on_device: symbol!(cuda, "cuMemcpyDtoD_v2"),
            mem_info: symbol!(cuda, "cuMemGetInfo_v2"),
            launch: symbol!(cuda, "cuLaunchKernel"),
            error_string: symbol!(cuda, "cuGetErrorString"),
            nvrtc_create: symbol!(nvrtc, "nvrtcCreateProgram"),
            nvrtc_compile: symbol!(nvrtc, "nvrtcCompileProgram"),
            nvrtc_ptx_size: symbol!(nvrtc, "nvrtcGetPTXSize"),
            nvrtc_ptx: symbol!(nvrtc, "nvrtcGetPTX"),
            nvrtc_log_size: symbol!(nvrtc, "nvrtcGetProgramLogSize"),
            nvrtc_log: symbol!(nvrtc, "nvrtcGetProgramLog"),
            nvrtc_destroy: symbol!(nvrtc, "nvrtcDestroyProgram"),
            _libraries: builtins.into_iter().chain([cuda, nvrtc]).collect(),
        };
        Ok(api)
    }

    fn check(&self, result: CuResult, what: &str) -> Result<()> {
        if result == 0 {
            return Ok(());
        }
        let mut text: *const c_char = std::ptr::null();
        // SAFETY: `text` receives a pointer to a static string owned by the driver, or stays null.
        unsafe { (self.error_string)(result, &mut text) };
        let message = if text.is_null() {
            "unknown error".to_string()
        } else {
            // SAFETY: a non-null result of cuGetErrorString is a NUL-terminated static string.
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        };
        bail!("{what} failed: {message} (CUDA error {result})")
    }
}

/// One argument of a kernel launch.
#[derive(Debug, Clone, Copy)]
pub enum Arg {
    /// A device address (or 0 for a null pointer).
    Ptr(DevicePtr),
    /// A 32-bit signed integer.
    Int(i32),
    /// A 32-bit float.
    Float(f32),
}

/// A compiled kernel, ready to launch.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    function: CuFunction,
}

// SAFETY: a kernel handle is an opaque driver object, usable from any thread whose context is current.
unsafe impl Send for Kernel {}
// SAFETY: as above; the handle is never mutated.
unsafe impl Sync for Kernel {}

/// A kernel that can be replaced while the engine runs: launches read whichever kernel is current.
#[derive(Debug)]
pub struct KernelCell {
    function: std::sync::atomic::AtomicPtr<c_void>,
}

impl KernelCell {
    /// A cell holding `kernel`.
    pub fn new(kernel: Kernel) -> Self {
        Self {
            function: std::sync::atomic::AtomicPtr::new(kernel.function),
        }
    }

    /// The kernel currently in the cell.
    pub fn get(&self) -> Kernel {
        Kernel {
            function: self.function.load(std::sync::atomic::Ordering::Acquire),
        }
    }

    /// Replace the kernel.
    pub fn set(&self, kernel: Kernel) {
        self.function
            .store(kernel.function, std::sync::atomic::Ordering::Release);
    }
}

/// A loaded module: the kernels compiled from one source text.
pub struct Module {
    device: Arc<Device>,
    module: CuModule,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Module").finish_non_exhaustive()
    }
}

impl Module {
    /// Look a kernel up by its (unmangled) name.
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let name_c = CString::new(name)?;
        let mut function: CuFunction = std::ptr::null_mut();
        // SAFETY: `self.module` is a live module handle and `name_c` a NUL-terminated string.
        let result = unsafe {
            (self.device.api.module_function)(&mut function, self.module, name_c.as_ptr())
        };
        self.device
            .api
            .check(result, &format!("looking up kernel {name}"))?;
        Ok(Kernel { function })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.device.make_current().is_ok() {
            // SAFETY: the handle came from cuModuleLoadData and is unloaded exactly once.
            unsafe { (self.device.api.module_unload)(self.module) };
        }
    }
}

/// The GPU: one device, its primary context, and a pool of reusable scratch memory.
pub struct Device {
    api: Api,
    device: CuDevice,
    context: CuContext,
    name: String,
    compute: (i32, i32),
    /// Free scratch blocks by size, reused across forwards so a forward allocates nothing once warm.
    pool: Mutex<HashMap<usize, Vec<DevicePtr>>>,
}

// SAFETY: a module handle is an opaque driver object; it is only used with its device's context current.
unsafe impl Send for Module {}
// SAFETY: as above; looking a kernel up does not mutate the module.
unsafe impl Sync for Module {}

// SAFETY: the raw handles are driver objects that may be used from any thread once the context has been
// made current on it, which every entry point does; the pool is behind a mutex.
unsafe impl Send for Device {}
// SAFETY: as above; the driver's API is thread safe for a context current on several threads.
unsafe impl Sync for Device {}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("name", &self.name)
            .field("compute", &self.compute)
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Open GPU `ordinal` and make its primary context current on this thread.
    pub fn open(ordinal: u32) -> Result<Arc<Self>> {
        let api = Api::load()?;
        // SAFETY: plain driver calls with valid out-pointers; errors are checked after each.
        unsafe {
            api.check((api.init)(0), "starting the CUDA driver")?;
            let mut device: CuDevice = 0;
            api.check(
                (api.device_get)(&mut device, ordinal as c_int),
                &format!("opening GPU {ordinal}"),
            )?;
            let mut name = [0 as c_char; 128];
            api.check(
                (api.device_name)(name.as_mut_ptr(), name.len() as c_int, device),
                "reading the GPU's name",
            )?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut major = 0;
            let mut minor = 0;
            api.check(
                (api.device_attribute)(&mut major, ATTRIBUTE_COMPUTE_MAJOR, device),
                "reading the GPU's compute capability",
            )?;
            api.check(
                (api.device_attribute)(&mut minor, ATTRIBUTE_COMPUTE_MINOR, device),
                "reading the GPU's compute capability",
            )?;
            let mut context: CuContext = std::ptr::null_mut();
            api.check(
                (api.primary_retain)(&mut context, device),
                "creating the GPU context",
            )?;
            if let Err(error) = api.check((api.set_current)(context), "selecting the GPU context") {
                (api.primary_release)(device);
                return Err(error);
            }
            Ok(Arc::new(Self {
                api,
                device,
                context,
                name,
                compute: (major, minor),
                pool: Mutex::new(HashMap::new()),
            }))
        }
    }

    /// The GPU's product name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Make the context current on the calling thread.
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.context` is the retained primary context.
        let result = unsafe { (self.api.set_current)(self.context) };
        self.api.check(result, "selecting the GPU context")
    }

    /// Free and total device memory, in bytes.
    pub fn memory(&self) -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: two valid out-pointers.
        let result = unsafe { (self.api.mem_info)(&mut free, &mut total) };
        self.api.check(result, "reading GPU memory")?;
        Ok((free, total))
    }

    /// Wait for every launched kernel to finish.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: no arguments; the context is current.
        let result = unsafe { (self.api.synchronize)() };
        self.api.check(result, "waiting for the GPU")
    }

    /// Compile CUDA source to a module. `name` labels the source in compiler messages.
    pub fn compile(self: &Arc<Self>, name: &str, source: &str, fast_math: bool) -> Result<Module> {
        let source_c = CString::new(source).context("kernel source contains a NUL byte")?;
        let name_c = CString::new(name)?;
        let arch = CString::new(format!(
            "--gpu-architecture=sm_{}{}",
            self.compute.0, self.compute.1
        ))?;
        // Contraction into fused multiply-adds is off unless asked for: the activation quantisers are
        // discontinuous, and with it off they round exactly as the CPU reference does.
        let fmad = CString::new(if fast_math {
            "--fmad=true"
        } else {
            "--fmad=false"
        })?;
        let standard = CString::new("--std=c++17")?;
        let options = [arch.as_ptr(), fmad.as_ptr(), standard.as_ptr()];
        let mut program: NvrtcProgram = std::ptr::null_mut();
        // SAFETY: every pointer is a live NUL-terminated string or a valid out-pointer; the program is
        // destroyed on every path below.
        unsafe {
            let created = (self.api.nvrtc_create)(
                &mut program,
                source_c.as_ptr(),
                name_c.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
            if created != 0 {
                bail!("the CUDA compiler refused {name} (NVRTC error {created})");
            }
            let compiled =
                (self.api.nvrtc_compile)(program, options.len() as c_int, options.as_ptr());
            let mut log_size = 0usize;
            (self.api.nvrtc_log_size)(program, &mut log_size);
            let mut log = vec![0u8; log_size.max(1)];
            (self.api.nvrtc_log)(program, log.as_mut_ptr().cast());
            let log = String::from_utf8_lossy(&log)
                .trim_end_matches('\0')
                .trim()
                .to_string();
            if compiled != 0 {
                (self.api.nvrtc_destroy)(&mut program);
                bail!("compiling {name} failed (NVRTC error {compiled}):\n{log}");
            }
            if !log.is_empty() {
                tracing::debug!("compiler messages for {name}:\n{log}");
            }
            let mut size = 0usize;
            (self.api.nvrtc_ptx_size)(program, &mut size);
            let mut ptx = vec![0u8; size.max(1)];
            (self.api.nvrtc_ptx)(program, ptx.as_mut_ptr().cast());
            (self.api.nvrtc_destroy)(&mut program);
            let mut module: CuModule = std::ptr::null_mut();
            let loaded = (self.api.module_load)(&mut module, ptx.as_ptr().cast());
            self.api.check(loaded, &format!("loading {name}"))?;
            Ok(Module {
                device: Arc::clone(self),
                module,
            })
        }
    }

    /// Allocate `bytes` of device memory that is freed when the buffer is dropped.
    pub fn alloc(self: &Arc<Self>, bytes: usize) -> Result<Buffer> {
        let ptr = self.raw_alloc(bytes.max(4))?;
        Ok(Buffer {
            device: Arc::clone(self),
            ptr,
            bytes,
        })
    }

    fn raw_alloc(&self, bytes: usize) -> Result<DevicePtr> {
        let mut ptr: DevicePtr = 0;
        // SAFETY: a valid out-pointer and a non-zero size.
        let result = unsafe { (self.api.mem_alloc)(&mut ptr, bytes) };
        self.api
            .check(result, &format!("allocating {bytes} bytes on the GPU"))?;
        Ok(ptr)
    }

    /// Allocate a buffer holding `data`.
    pub fn upload<T: bytemuck::Pod>(self: &Arc<Self>, data: &[T]) -> Result<Buffer> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buffer = self.alloc(bytes.len())?;
        self.write(buffer.ptr, bytes)?;
        Ok(buffer)
    }

    /// Copy host bytes to device memory at `ptr`.
    pub fn write(&self, ptr: DevicePtr, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: the caller owns `bytes.len()` bytes at `ptr` (every caller passes a buffer it sized).
        let result = unsafe { (self.api.copy_to_device)(ptr, bytes.as_ptr().cast(), bytes.len()) };
        self.api.check(result, "copying to the GPU")
    }

    /// Copy `count` values from device memory at `ptr`. Waits for the kernels that write them.
    pub fn read<T: bytemuck::Pod + Default + Clone>(
        &self,
        ptr: DevicePtr,
        count: usize,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::default(); count];
        if count == 0 {
            return Ok(out);
        }
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        // SAFETY: the caller owns `count` values at `ptr`; the destination is exactly that large.
        let result =
            unsafe { (self.api.copy_to_host)(bytes.as_mut_ptr().cast(), ptr, bytes.len()) };
        self.api.check(result, "copying from the GPU")?;
        Ok(out)
    }

    /// Copy `bytes` bytes between two device addresses.
    pub fn copy(&self, dst: DevicePtr, src: DevicePtr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: the caller owns both ranges and they do not overlap.
        let result = unsafe { (self.api.copy_on_device)(dst, src, bytes) };
        self.api.check(result, "copying on the GPU")
    }

    /// Launch `kernel` over `grid` blocks of `block` threads.
    pub fn launch(
        &self,
        kernel: Kernel,
        grid: (u32, u32),
        block: u32,
        arguments: &[Arg],
    ) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        // Each argument lives in its own 8-byte cell; the driver reads as many bytes as the kernel's
        // parameter is wide.
        let mut cells: Vec<u64> = arguments
            .iter()
            .map(|argument| match argument {
                Arg::Ptr(ptr) => *ptr,
                Arg::Int(value) => u64::from(*value as u32),
                Arg::Float(value) => u64::from(value.to_bits()),
            })
            .collect();
        let mut pointers: Vec<*mut c_void> = cells
            .iter_mut()
            .map(|cell| (cell as *mut u64).cast())
            .collect();
        // SAFETY: `pointers` holds one valid pointer per kernel parameter, in order, each to a cell at
        // least as wide as the parameter (little-endian, so the low bytes are the value).
        let result = unsafe {
            (self.api.launch)(
                kernel.function,
                grid.0,
                grid.1,
                1,
                block,
                1,
                1,
                0,
                std::ptr::null_mut(),
                pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.api.check(result, "launching a kernel")
    }

    /// Take a scratch block of at least `bytes` from the pool (or allocate one).
    fn scratch(&self, bytes: usize) -> Result<(DevicePtr, usize)> {
        let size = bytes.max(4096).next_power_of_two();
        if let Some(ptr) = self.pool.lock().get_mut(&size).and_then(Vec::pop) {
            return Ok((ptr, size));
        }
        Ok((self.raw_alloc(size)?, size))
    }

    /// Give every pooled scratch block back to the driver.
    pub fn trim(&self) {
        let blocks: Vec<DevicePtr> = self
            .pool
            .lock()
            .drain()
            .flat_map(|(_, list)| list)
            .collect();
        for ptr in blocks {
            // SAFETY: each pointer came from cuMemAlloc and is freed exactly once.
            unsafe { (self.api.mem_free)(ptr) };
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the context is retained once in `open` and released once here.
        unsafe {
            if (self.api.set_current)(self.context) == 0 {
                for (_, list) in self.pool.get_mut().drain() {
                    for ptr in list {
                        (self.api.mem_free)(ptr);
                    }
                }
            }
            (self.api.primary_release)(self.device);
        }
    }
}

/// Device memory owned for as long as this value lives.
pub struct Buffer {
    device: Arc<Device>,
    ptr: DevicePtr,
    bytes: usize,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl Buffer {
    /// The buffer's device address.
    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    /// The buffer's size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.device.make_current().is_ok() {
            // A kernel queued before an error may still read this memory; wait for it. Buffers are
            // weights and sequence state, freed rarely, so the wait costs nothing in a forward pass.
            let _ = self.device.synchronize();
            // SAFETY: allocated by cuMemAlloc in `Device::alloc`, freed exactly once.
            unsafe { (self.device.api.mem_free)(self.ptr) };
        }
    }
}

/// Scratch memory for one stretch of work: every block goes back to the pool when the frame is dropped.
///
/// Kernels run in launch order, so a block may be handed to a later frame while earlier kernels are still
/// queued: by the time the later kernel writes it, the earlier ones have finished with it.
pub struct Frame<'a> {
    device: &'a Device,
    blocks: Vec<(DevicePtr, usize)>,
}

impl<'a> Frame<'a> {
    /// An empty frame on `device`.
    pub fn new(device: &'a Device) -> Self {
        Self {
            device,
            blocks: Vec::new(),
        }
    }

    /// Scratch room for `count` 32-bit values.
    pub fn words(&mut self, count: usize) -> Result<DevicePtr> {
        let block = self.device.scratch(count.max(1) * 4)?;
        self.blocks.push(block);
        Ok(block.0)
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        let mut pool = self.device.pool.lock();
        for (ptr, size) in self.blocks.drain(..) {
            pool.entry(size).or_default().push(ptr);
        }
    }
}
