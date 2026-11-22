//! Optional wgpu compute path for the local variance pass of the density map.
//!
//! Enable with `cargo build --features gpu`. If no compatible adapter is
//! available, or if device creation/readback fails, callers transparently use
//! the existing CPU SAT implementation.

use bytemuck::{Pod, Zeroable};
use image::RgbImage;
use std::sync::mpsc;
use std::sync::{Mutex, MutexGuard};
use wgpu::util::DeviceExt;

/// Device-side objects reused across computations.
///
/// Creating a wgpu instance, a device and a compute pipeline costs tens of
/// milliseconds; a preview recomputes the density map on every parameter
/// change, so they are created once and kept here.
struct GpuContext {
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Some native drivers do not support creating several devices/instances at the
/// same time in different threads. The Rayon/Rust tests run several
/// computations in parallel: holding this mutex for the whole computation
/// serializes driver access while the shader keeps its internal parallelism.
/// The `Option` also lets a lost device be dropped and recreated by the next
/// call instead of failing forever.
static GPU: Mutex<Option<GpuContext>> = Mutex::new(None);

/// Instance restricted to the backends that reliably expose compute shaders.
///
/// The GL backend is left out: drivers such as NVIDIA in GL 3.3 mode expose a
/// GL adapter that cannot create a compute-capable device, and wgpu prefers it
/// over a perfectly usable Vulkan adapter (hardware or software, e.g. lavapipe
/// in CI). The GUI keeps GL as a fallback for presentation; the compute path
/// does not need it.
fn compute_instance() -> wgpu::Instance {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::PRIMARY;
    wgpu::Instance::new(descriptor)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    radius: i32,
    sensitivity: f32,
}

/// Returns `true` when a compute-capable device can actually be created.
///
/// The context is created (and cached) here instead of only requesting an
/// adapter: an adapter that cannot create a device would otherwise make the
/// parity tests try to run and fail. The CPU/GPU parity tests rely on this to
/// disable themselves cleanly without a GPU.
pub fn gpu_available() -> bool {
    lock_context().is_some_and(|guard| guard.is_some())
}

/// wgpu `block_on`: the instance must be "pumped" in the background, otherwise
/// `request_adapter`/`request_device` never complete their future.
fn block_on_pumped<F: Future>(instance: &wgpu::Instance, fut: F) -> F::Output {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let instance = Arc::new(instance.clone());
    let stop = Arc::new(AtomicBool::new(false));
    let pump = {
        let instance = Arc::clone(&instance);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                instance.poll_all(false);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        })
    };
    let result = pollster::block_on(fut);
    stop.store(true, Ordering::Relaxed);
    let _ = pump.join();
    instance.poll_all(true);
    result
}

fn request_adapter_on(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    block_on_pumped(
        instance,
        instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }),
    )
    .ok()
}

/// GPU path without the opt-in condition: it always computes (returns `None`
/// only when the device or the readback fails). Used by the CPU/GPU parity
/// tests; the pipeline, for its part, goes through `compute_density_map`
/// (opt-in).
pub fn compute_density_map_raw(src: &RgbImage, sensitivity: f32) -> Option<Vec<f32>> {
    let raw = compute_raw_variance(src)?;
    Some(super::density::normalize_variance(raw, sensitivity))
}

/// Computes the raw local variance values on the GPU and normalizes them using
/// the same curve as the CPU implementation.
pub(crate) fn compute_density_map(src: &RgbImage, sensitivity: f32) -> Option<Vec<f32>> {
    // Explicit opt-in as long as GPU driver coverage is not tested in CI.
    // Without this variable, the historical CPU/SAT path stays exact.
    std::env::var_os("POINTIMG_GPU")?;
    let raw = compute_raw_variance(src)?;
    if std::env::var_os("POINTIMG_GPU_DEBUG").is_some() {
        let min = raw.iter().copied().fold(f32::INFINITY, f32::min);
        let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        eprintln!("gpu density raw min={min} max={max} len={}", raw.len());
    }
    Some(super::density::normalize_variance(raw, sensitivity))
}

/// Locks the cached GPU context, creating it on first use.
fn lock_context() -> Option<MutexGuard<'static, Option<GpuContext>>> {
    let mut guard = GPU.lock().ok()?;
    if guard.is_none() {
        *guard = create_context();
    }
    Some(guard)
}

fn create_context() -> Option<GpuContext> {
    let instance = compute_instance();
    let adapter = request_adapter_on(&instance)?;
    let device_result: Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> =
        block_on_pumped(
            &instance,
            adapter.request_device(&wgpu::DeviceDescriptor::default()),
        );
    let (device, queue) = device_result.ok()?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pointimg density shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pointimg density bindings"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pointimg density pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pointimg density pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    Some(GpuContext {
        instance,
        device,
        queue,
        pipeline,
        bind_group_layout,
    })
}

fn compute_raw_variance(src: &RgbImage) -> Option<Vec<f32>> {
    let (width, height) = src.dimensions();
    if width == 0 || height == 0 {
        return Some(Vec::new());
    }

    let mut guard = lock_context()?;
    let result = guard
        .as_ref()
        .and_then(|context| compute_variance(context, src));
    if result.is_none() {
        // A lost device or a failed readback must not poison later
        // computations: rebuild everything on the next call.
        *guard = None;
    }
    result
}

fn compute_variance(context: &GpuContext, src: &RgbImage) -> Option<Vec<f32>> {
    let (width, height) = src.dimensions();
    let device = &context.device;
    let queue = &context.queue;

    let packed: Vec<u32> = src
        .pixels()
        .map(|p| u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16))
        .collect();
    let output_size = (width as u64) * (height as u64) * 4;
    let params = Params {
        width,
        height,
        radius: 4,
        sensitivity: 0.0,
    };

    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pointimg density input"),
        contents: bytemuck::cast_slice(&packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pointimg density output"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pointimg density readback"),
        size: output_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pointimg density params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pointimg density bind group"),
        layout: &context.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pointimg density encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pointimg density pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&context.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, output_size);
    queue.submit(Some(encoder.finish()));

    let (sender, receiver) = mpsc::sync_channel(1);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    // `poll_all(true)` does not guarantee that the map_async callback has been
    // fired at this point: loop until it is received, otherwise `recv()` blocks
    // forever.
    let map_result = loop {
        context.instance.poll_all(false);
        match receiver.try_recv() {
            Ok(r) => break Some(r),
            Err(mpsc::TryRecvError::Disconnected) => break None,
            Err(mpsc::TryRecvError::Empty) => {
                std::thread::sleep(std::time::Duration::from_millis(2))
            }
        }
    };
    map_result.and_then(|r| r.ok())?;
    context.instance.poll_all(true);
    let view = staging.slice(..).get_mapped_range().ok()?;
    let result = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.unmap();
    Some(result)
}
