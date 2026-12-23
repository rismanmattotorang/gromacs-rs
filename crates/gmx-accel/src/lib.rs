// SPDX-License-Identifier: LGPL-2.1-or-later
//! Access to graphics cards (layer L0, SPECS §7, ADR 0012).
//!
//! A [`Device`] is a card with one queue of work. [`Buffer`]s are memory on it, a [`Kernel`] is a
//! compiled program, and a [`Stream`] collects copies and kernels that run in order once it is
//! submitted. The processor goes on meanwhile and waits for an [`Event`] or for data that it
//! asked for ([`Readback`]).
//!
//! This is the portable class **P** of SPECS §7.1: kernels are written in WGSL and run on every
//! card with Vulkan or Metal, and on a processor with a software implementation of Vulkan such as
//! Mesa's, which is how they are tested without a card.
//!
//! All faults of a card come back as `Internal` errors, as upstream: no card, too little memory, a kernel that does not compile, a
//! card that is lost.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::channel;

use bytemuck::Pod;
use gmx_core::{GmxError, GmxResult};

/// What a device can do (SPECS §7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Runs portable kernels.
    Portable,
    /// Runs them on the processor, for tests.
    Software,
}

/// Who made a card, from its number on the PCI bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    /// NVIDIA.
    Nvidia,
    /// AMD.
    Amd,
    /// Intel.
    Intel,
    /// Apple.
    Apple,
    /// Another one, or the processor.
    Other,
}

impl Vendor {
    /// The maker with the number `id` on the PCI bus.
    #[must_use]
    pub fn of(id: u32) -> Self {
        match id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            _ => Self::Other,
        }
    }

    /// Its name in lower case, as `GMX_ACCEL_VENDOR` takes it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Amd => "amd",
            Self::Intel => "intel",
            Self::Apple => "apple",
            Self::Other => "other",
        }
    }
}

/// A card that was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Its number among the cards of the machine, real ones first.
    pub id: usize,
    /// Its name.
    pub name: String,
    /// The interface that it is reached through, such as Vulkan.
    pub interface: String,
    /// What it can do.
    pub class: Class,
    /// Who made it.
    pub vendor: Vendor,
    /// Its driver with the version, as far as the driver tells.
    pub driver: String,
}

fn failed(what: &str, why: impl std::fmt::Display) -> GmxError {
    GmxError::Internal(format!("{what}: {why}"))
}

/// The cards of the machine, real ones first and otherwise in the order of the driver.
fn adapters() -> Vec<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let mut all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    all.sort_by_key(|a| match a.get_info().device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::VirtualGpu => 1,
        wgpu::DeviceType::Other => 2,
        wgpu::DeviceType::Cpu => 3,
    });
    all
}

fn describe(id: usize, adapter: &wgpu::Adapter) -> DeviceInfo {
    let info = adapter.get_info();
    let class = match info.device_type {
        wgpu::DeviceType::Cpu => Class::Software,
        _ => Class::Portable,
    };
    let driver = format!("{} {}", info.driver, info.driver_info).trim().to_owned();
    DeviceInfo {
        id,
        name: info.name,
        interface: info.backend.to_string(),
        class,
        vendor: Vendor::of(info.vendor),
        driver,
    }
}

/// The devices of the machine. None is no error.
#[must_use]
pub fn devices() -> Vec<DeviceInfo> {
    adapters().iter().enumerate().map(|(id, a)| describe(id, a)).collect()
}

/// Those of `all` that tests are to run on: all, or with `GMX_ACCEL_VENDOR` set to the name
/// of a maker ([`Vendor::name`]) or to `software` only those, so that a machine with cards of
/// two makers can test one at a time. Each keeps its number.
#[must_use]
pub fn chosen(all: Vec<DeviceInfo>, wanted: Option<&str>) -> Vec<DeviceInfo> {
    let Some(wanted) = wanted else { return all };
    let wanted = wanted.to_ascii_lowercase();
    all.into_iter()
        .filter(|d| match d.class {
            Class::Software => wanted == "software",
            Class::Portable => wanted == d.vendor.name(),
        })
        .collect()
}

/// [`devices`] as far as `GMX_ACCEL_VENDOR` wants them ([`chosen`]), for tests.
#[must_use]
pub fn devices_for_tests() -> Vec<DeviceInfo> {
    chosen(devices(), std::env::var("GMX_ACCEL_VENDOR").ok().as_deref())
}

/// A function in WGSL, `add_to_` and the name of a buffer, that adds to a number in it which
/// others add to as well. The buffer has elements `atomic<f32>` if the card is to add them
/// itself ([`Device::adds_floats`]), or `atomic<u32>` with the bits of the numbers.
#[must_use]
pub fn addition(to: &str, native: bool) -> String {
    if native {
        return format!("fn add_to_{to}(at: u32, v: f32) {{ atomicAdd(&{to}[at], v); }}\n");
    }
    format!(
        "fn add_to_{to}(at: u32, v: f32) {{
            if (v == 0.0) {{ return; }}
            var old = atomicLoad(&{to}[at]);
            loop {{
                let sum = bitcast<u32>(bitcast<f32>(old) + v);
                let r = atomicCompareExchangeWeak(&{to}[at], old, sum);
                if (r.exchanged) {{ break; }}
                old = r.old_value;
            }}
        }}\n"
    )
}

/// A card that is ready for work.
#[derive(Debug, Clone)]
pub struct Device {
    info: DeviceInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: wgpu::Limits,
    /// Set once the driver has given the card up.
    lost: Arc<AtomicBool>,
}

/// The number of the next stream of the program.
static NEXT_STREAM: AtomicU64 = AtomicU64::new(0);

/// How a kernel uses a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// A small set of constants, `var<uniform>`.
    Constants,
    /// `var<storage, read>`.
    Read,
    /// `var<storage, read_write>`.
    Write,
}

impl Device {
    /// Opens a card by its number in [`devices`].
    ///
    /// # Errors
    /// `Internal` when it is not there or refuses.
    pub fn open(id: usize) -> GmxResult<Self> {
        let adapters = adapters();
        let Some(adapter) = adapters.get(id) else {
            return Err(failed("no such device", id));
        };
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("gromacs-rs"),
            // All that the card has: default limits stop at buffers of 128 MB.
            required_limits: adapter.limits(),
            required_features: adapter.features() & wgpu::Features::SHADER_FLOAT32_ATOMIC,
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|e| failed("the device refuses", e))?;
        // Without this an error outside of a scope would end the program.
        device.on_uncaptured_error(Arc::new(|_| ()));
        let lost = Arc::new(AtomicBool::new(false));
        let tell = Arc::clone(&lost);
        device.set_device_lost_callback(move |_, _| tell.store(true, Ordering::Release));
        Ok(Self { info: describe(id, adapter), limits: device.limits(), device, queue, lost })
    }

    /// What it is.
    #[must_use]
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The largest buffer in bytes that a kernel can use.
    #[must_use]
    pub fn largest_buffer(&self) -> u64 {
        self.limits.max_buffer_size.min(self.limits.max_storage_buffer_binding_size)
    }

    /// The largest size of constants in bytes ([`Self::constants`]). Some cards allow as much
    /// as for any buffer.
    #[must_use]
    pub fn largest_constants(&self) -> u64 {
        self.limits.max_buffer_size.min(self.limits.max_uniform_buffer_binding_size)
    }

    /// The largest number of groups of a kernel along each dimension.
    #[must_use]
    pub fn most_groups(&self) -> u32 {
        self.limits.max_compute_workgroups_per_dimension
    }

    /// The same card with no more than `most` groups along each dimension, so that tests can
    /// see what happens with systems that are too large for them.
    #[must_use]
    pub fn with_most_groups(mut self, most: u32) -> Self {
        let limit = &mut self.limits.max_compute_workgroups_per_dimension;
        *limit = most.clamp(1, *limit);
        self
    }

    /// Whether kernels can use `atomic<f32>`, which WGSL has not of its own.
    #[must_use]
    pub fn adds_floats(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_FLOAT32_ATOMIC)
    }

    /// Runs `work`, and gives the first error that the card has with it.
    fn checked<T>(&self, what: &str, work: impl FnOnce() -> T) -> GmxResult<T> {
        if self.lost.load(Ordering::Acquire) {
            return Err(failed(what, "the device is lost"));
        }
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let out = work();
        let errors = [internal, validation, memory].map(|scope| pollster::block_on(scope.pop()));
        match errors.into_iter().flatten().next() {
            Some(e) => Err(failed(what, e)),
            None => Ok(out),
        }
    }

    /// Memory for `len` elements, all zero.
    ///
    /// # Errors
    /// `Internal` when it is larger than the card allows or has.
    pub fn buffer<T: Pod>(&self, label: &str, len: usize) -> GmxResult<Buffer<T>> {
        use wgpu::BufferUsages as Use;
        let uses = Use::STORAGE | Use::COPY_DST | Use::COPY_SRC;
        self.memory(label, len, uses, self.largest_buffer())
    }

    /// Memory of at most `largest` bytes.
    fn memory<T: Pod>(
        &self,
        label: &str,
        len: usize,
        usage: wgpu::BufferUsages,
        largest: u64,
    ) -> GmxResult<Buffer<T>> {
        // No buffer may be empty, and copies are of whole words.
        let bytes = (len.max(1) as u64).checked_mul(size_of::<T>() as u64).filter(|&bytes| {
            bytes > 0 && bytes <= largest && bytes.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        });
        let Some(size) = bytes else {
            let each = size_of::<T>();
            return Err(failed(
                "no buffer of this size",
                format!("{label}, {len} of {each} bytes"),
            ));
        };
        let buffer = self.checked(label, || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        })?;
        Ok(Buffer { buffer, len, of: PhantomData })
    }

    /// Constants for kernels. Their size is a multiple of 16 bytes.
    ///
    /// # Errors
    /// `Internal` for another size, or one that is too large.
    pub fn constants<T: Pod>(&self, label: &str, data: &[T]) -> GmxResult<Buffer<T>> {
        let bytes = size_of_val(data);
        if bytes == 0 || !bytes.is_multiple_of(16) {
            return Err(failed("no constants of this size", format!("{label}, {bytes}")));
        }
        let uses = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let buffer = self.memory(label, data.len(), uses, self.largest_constants())?;
        self.upload(&buffer, data)?;
        Ok(buffer)
    }

    /// Copies data to the start of a buffer. It is there for all streams submitted later.
    ///
    /// # Errors
    /// `InvalidInput` for more data than fit; `Internal` for errors of the card.
    pub fn upload<T: Pod>(&self, to: &Buffer<T>, data: &[T]) -> GmxResult<()> {
        if data.len() > to.len {
            return Err(GmxError::InvalidInput(format!(
                "{} elements do not fit into a buffer of {}",
                data.len(),
                to.len
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        self.checked("upload", || {
            self.queue.write_buffer(&to.buffer, 0, bytemuck::cast_slice(data));
        })
    }

    /// Compiles a kernel from WGSL. `access` says how it uses its buffers, which are the
    /// bindings 0, 1 … of group 0. `constants` sets values that the source declares with
    /// `override`.
    ///
    /// # Errors
    /// `Internal` with the message of the compiler.
    pub fn kernel(
        &self,
        source: &str,
        entry: &str,
        access: &[Access],
        constants: &[(&str, f64)],
    ) -> GmxResult<Kernel> {
        let kind = |access| match access {
            Access::Constants => wgpu::BufferBindingType::Uniform,
            Access::Read => wgpu::BufferBindingType::Storage { read_only: true },
            Access::Write => wgpu::BufferBindingType::Storage { read_only: false },
        };
        let entries: Vec<_> = access
            .iter()
            .enumerate()
            .map(|(i, &access)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: kind(access),
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let mut messages = String::new();
        let module = self
            .checked(entry, || {
                let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(entry),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let info = pollster::block_on(module.get_compilation_info());
                for m in info.messages {
                    messages.push_str(m.message.trim());
                    messages.push('\n');
                }
                module
            })
            .map_err(|e| if messages.is_empty() { e } else { failed(entry, messages) })?;
        self.checked(entry, || {
            let bindings = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &entries,
            });
            let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&bindings)],
                ..Default::default()
            });
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    // Kernels write to the memory of a workgroup before they read it.
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            });
            Kernel { pipeline, bindings, access: access.to_vec(), name: entry.to_owned() }
        })
    }

    /// Work that starts when it is submitted.
    #[must_use]
    pub fn stream(&self) -> Stream<'_> {
        Stream {
            device: self,
            id: NEXT_STREAM.fetch_add(1, Ordering::Relaxed),
            encoder: self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default()),
        }
    }

    fn wait(&self, submission: Option<wgpu::SubmissionIndex>) -> GmxResult<()> {
        let what = "waiting for the device";
        if self.lost.load(Ordering::Acquire) {
            return Err(failed(what, "the device is lost"));
        }
        // `poll` has no error for a lost device: it panics.
        let wait = wgpu::PollType::Wait { submission_index: submission, timeout: None };
        match catch_unwind(AssertUnwindSafe(|| self.device.poll(wait))) {
            Ok(Ok(_)) if !self.lost.load(Ordering::Acquire) => Ok(()),
            Ok(Err(e)) => Err(failed(what, e)),
            Ok(Ok(_)) | Err(_) => {
                self.lost.store(true, Ordering::Release);
                Err(failed(what, "the device is lost"))
            }
        }
    }
}

/// Memory on a card for elements of one type.
#[derive(Debug)]
pub struct Buffer<T> {
    buffer: wgpu::Buffer,
    len: usize,
    of: PhantomData<T>,
}

impl<T> Buffer<T> {
    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The buffer as an argument of a kernel.
    #[must_use]
    pub fn arg(&self) -> Arg<'_> {
        Arg(&self.buffer)
    }
}

/// An argument of a kernel.
#[derive(Debug, Clone, Copy)]
pub struct Arg<'a>(&'a wgpu::Buffer);

/// A compiled program.
#[derive(Debug)]
pub struct Kernel {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroupLayout,
    access: Vec<Access>,
    name: String,
}

/// Work in order.
#[derive(Debug)]
pub struct Stream<'a> {
    device: &'a Device,
    id: u64,
    encoder: wgpu::CommandEncoder,
}

impl Stream<'_> {
    /// Sets a buffer to zero.
    pub fn clear<T>(&mut self, buffer: &Buffer<T>) {
        self.encoder.clear_buffer(&buffer.buffer, 0, None);
    }

    /// Runs a kernel with so many groups along each dimension.
    ///
    /// # Errors
    /// `InvalidInput` for another number of arguments than the kernel has, or too many groups;
    /// `Internal` when a buffer does not fit its use.
    pub fn run(&mut self, kernel: &Kernel, args: &[Arg<'_>], groups: [u32; 3]) -> GmxResult<()> {
        let most = self.device.most_groups();
        if args.len() != kernel.access.len() || groups.iter().any(|&g| g > most) {
            return Err(GmxError::InvalidInput(format!(
                "kernel {}: {} arguments for {}, {groups:?} groups of at most {most}",
                kernel.name,
                args.len(),
                kernel.access.len()
            )));
        }
        let entries: Vec<_> = args
            .iter()
            .enumerate()
            .map(|(i, arg)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: arg.0.as_entire_binding(),
            })
            .collect();
        let device = self.device;
        device.checked(&kernel.name, || {
            let group = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&kernel.name),
                layout: &kernel.bindings,
                entries: &entries,
            });
            let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        })
    }

    /// Copies a buffer as it is at this point for the processor to read.
    ///
    /// # Errors
    /// `Internal` when there is no memory for it.
    pub fn read<T: Pod>(&mut self, from: &Buffer<T>) -> GmxResult<Readback<T>> {
        let device = self.device;
        let size = from.buffer.size();
        let copy = device.checked("reading back", || {
            let copy = device.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("reading back"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.encoder.copy_buffer_to_buffer(&from.buffer, 0, &copy, 0, size);
            copy
        })?;
        Ok(Readback { copy, len: from.len, stream: self.id, of: PhantomData })
    }

    /// Submits the work.
    ///
    /// # Errors
    /// `Internal` when the card refuses it.
    pub fn submit(self) -> GmxResult<Event> {
        let device = self.device;
        let submission = device
            .checked("submitting work", || device.queue.submit([self.encoder.finish()]))?
            .ok_or_else(|| failed("submitting work", "the device is lost"))?;
        Ok(Event { device: device.clone(), submission, stream: self.id })
    }
}

/// The end of work that was submitted.
#[derive(Debug)]
pub struct Event {
    device: Device,
    submission: wgpu::SubmissionIndex,
    stream: u64,
}

impl Event {
    /// Waits for it.
    ///
    /// # Errors
    /// `Internal` when the card is lost.
    pub fn wait(&self) -> GmxResult<()> {
        self.device.wait(Some(self.submission.clone()))
    }
}

/// Data on their way back from a card.
#[derive(Debug)]
pub struct Readback<T> {
    copy: wgpu::Buffer,
    len: usize,
    stream: u64,
    of: PhantomData<T>,
}

impl<T: Pod> Readback<T> {
    /// Waits for them. `event` is the end of the stream that they were asked for in.
    ///
    /// # Errors
    /// `InvalidInput` for the event of another stream; `Internal` when the card is lost.
    pub fn wait(self, event: &Event) -> GmxResult<Vec<T>> {
        if event.stream != self.stream {
            return Err(GmxError::InvalidInput("the data were asked for in another stream".into()));
        }
        let (tell, told) = channel();
        self.copy.map_async(wgpu::MapMode::Read, .., move |r| {
            // The other end is there until the answer has come or the wait has failed.
            let _ = tell.send(r.is_ok());
        });
        event.wait()?;
        if !matches!(told.try_recv(), Ok(true)) {
            return Err(failed("reading back", "the data did not arrive"));
        }
        let bytes = self.copy.get_mapped_range(..).map_err(|e| failed("reading back", e))?;
        let mut out = vec![T::zeroed(); self.len];
        let wanted = self.len * size_of::<T>();
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(&bytes[..wanted]);
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A card that is taken away gives errors from then on, and the program goes on.
    #[test]
    fn a_lost_device_is_an_error_everywhere() {
        fn internal<T>(r: GmxResult<T>) {
            assert!(matches!(r, Err(GmxError::Internal(_))));
        }
        for info in devices() {
            let device = Device::open(info.id).unwrap();
            let buffer = device.buffer::<u32>("b", 4).unwrap();
            let mut early = device.stream();
            let read = early.read(&buffer).unwrap();
            let event = early.submit().unwrap();
            let late = device.stream();

            device.device.destroy();
            // The callback comes with the next look at the device.
            let _ = event.wait();
            internal(event.wait());
            internal(read.wait(&event));
            internal(late.submit());
            internal(device.buffer::<u32>("b", 4));
            internal(device.constants("c", &[0_u32; 4]));
            internal(device.upload(&buffer, &[1]));
            internal(device.kernel("", "main", &[], &[]));
            // Another one can be opened.
            Device::open(info.id).unwrap().buffer::<u32>("b", 4).unwrap();
        }
    }
}
