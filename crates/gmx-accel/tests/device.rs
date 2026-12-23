// SPDX-License-Identifier: LGPL-2.1-or-later
//! Buffers, kernels and streams on every device of the machine. Without one the tests pass and
//! say so, unless `GMX_ACCEL_REQUIRED` is set.
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stderr)]

use gmx_accel::{Access, Device, devices_for_tests};
use gmx_core::GmxError;

fn on_all(test: impl Fn(&Device)) {
    let all = devices_for_tests();
    if all.is_empty() {
        assert!(std::env::var_os("GMX_ACCEL_REQUIRED").is_none(), "there is no device");
        eprintln!("there is no device: nothing was tested");
    }
    for info in all {
        let device = Device::open(info.id).unwrap();
        assert_eq!(*device.info(), info);
        test(&device);
    }
}

const SOURCE: &str = "
override FACTOR: u32;
@group(0) @binding(0) var<uniform> add: vec4<u32>;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read_write> b: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&a)) { b[id.x] = b[id.x] * FACTOR + a[id.x] + add.y; }
}";
const USES: [Access; 3] = [Access::Constants, Access::Read, Access::Write];

#[test]
fn kernels_of_a_stream_run_in_order() {
    on_all(|device| {
        let n = 1001;
        let a = device.buffer::<u32>("a", n).unwrap();
        let b = device.buffer::<u32>("b", n).unwrap();
        let add = device.constants("add", &[0_u32, 7, 0, 0]).unwrap();
        let kernel = device.kernel(SOURCE, "main", &USES, &[("FACTOR", 3.0)]).unwrap();
        let data: Vec<u32> = (0..n as u32).collect();
        device.upload(&a, &data).unwrap();
        let args = [add.arg(), a.arg(), b.arg()];

        let mut stream = device.stream();
        let zero = stream.read(&b).unwrap();
        stream.run(&kernel, &args, [251, 1, 1]).unwrap();
        let once = stream.read(&b).unwrap();
        stream.run(&kernel, &args, [251, 1, 1]).unwrap();
        let first = stream.submit().unwrap();
        // A second stream goes on where the first one stops.
        let mut stream = device.stream();
        let twice = stream.read(&b).unwrap();
        stream.clear(&b);
        let cleared = stream.read(&b).unwrap();
        let second = stream.submit().unwrap();

        let value = |f: fn(u32) -> u32| (0..n as u32).map(f).collect::<Vec<_>>();
        assert_eq!(cleared.wait(&second).unwrap(), value(|_| 0));
        assert_eq!(twice.wait(&second).unwrap(), value(|i| 4 * (i + 7)));
        assert_eq!(once.wait(&first).unwrap(), value(|i| i + 7));
        assert_eq!(zero.wait(&first).unwrap(), value(|_| 0));
    });
}

#[test]
fn an_upload_replaces_the_start_of_a_buffer() {
    on_all(|device| {
        let b = device.buffer::<[f32; 3]>("b", 4).unwrap();
        assert!(b.len() == 4 && !b.is_empty());
        device.upload(&b, &[[1.0, 2.0, 3.0]; 4]).unwrap();
        device.upload(&b, &[[-0.0, f32::INFINITY, 1e-42]]).unwrap();
        device.upload(&b, &[]).unwrap();
        let mut stream = device.stream();
        let read = stream.read(&b).unwrap();
        let got = read.wait(&stream.submit().unwrap()).unwrap();
        assert_eq!(got[0].map(f32::to_bits), [-0.0, f32::INFINITY, 1e-42].map(f32::to_bits));
        assert_eq!(got[1..], [[1.0, 2.0, 3.0]; 3]);

        let empty = device.buffer::<u32>("empty", 0).unwrap();
        assert!(empty.is_empty());
        let mut stream = device.stream();
        let read = stream.read(&empty).unwrap();
        assert!(read.wait(&stream.submit().unwrap()).unwrap().is_empty());
    });
}

#[test]
fn faults_are_errors_and_the_device_goes_on() {
    fn internal<T>(r: Result<T, GmxError>) -> String {
        match r {
            Err(GmxError::Internal(m)) => m,
            Err(e) => panic!("another error: {e:?}"),
            Ok(_) => panic!("no error"),
        }
    }
    fn invalid<T>(r: Result<T, GmxError>) {
        assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    }
    internal(Device::open(usize::MAX));
    on_all(|device| {
        let small = device.buffer::<u32>("small", 2).unwrap();
        invalid(device.upload(&small, &[1, 2, 3]));
        internal(device.buffer::<u8>("not whole words", 3));
        internal(device.buffer::<u32>("too large", device.largest_buffer() as usize / 4 + 1));
        internal(device.buffer::<u64>("more than there are numbers", 1 << 61));
        internal(device.buffer::<[u32; 0]>("nothing", 4));
        // More constants than the card takes, where that is not more than fits in memory
        // here: Apple's cards take as much as for any buffer.
        let most = device.largest_constants();
        if most < 1 << 31 {
            internal(device.constants("too many", &vec![0_u32; most as usize / 4 + 4]));
        }
        internal(device.constants("not 16 bytes", &[1_u32]));
        internal(device.constants::<u32>("none", &[]));

        let wrong = internal(device.kernel("fn main( {", "main", &[], &[]));
        assert!(wrong.starts_with("main: ") && wrong.contains("wgsl:1:"), "{wrong}");
        internal(device.kernel(SOURCE, "other", &USES, &[("FACTOR", 1.0)]));
        // A constant without a value, and one binding too few.
        internal(device.kernel(SOURCE, "main", &USES, &[]));
        internal(device.kernel(SOURCE, "main", &USES[..2], &[("FACTOR", 1.0)]));

        let kernel = device.kernel(SOURCE, "main", &USES, &[("FACTOR", 1.0)]).unwrap();
        let add = device.constants("add", &[0_u32, 7, 0, 0]).unwrap();
        let b = device.buffer::<u32>("b", 2).unwrap();
        let mut stream = device.stream();
        invalid(stream.run(&kernel, &[add.arg(), small.arg()], [1; 3]));
        let args = [add.arg(), small.arg(), b.arg()];
        invalid(stream.run(&kernel, &args, [device.most_groups() + 1, 1, 1]));
        // A storage buffer is no set of constants.
        internal(stream.run(&kernel, &[small.arg(), small.arg(), b.arg()], [1; 3]));

        let mut stream = device.stream();
        stream.run(&kernel, &args, [1; 3]).unwrap();
        let read = stream.read(&b).unwrap();
        assert_eq!(read.wait(&stream.submit().unwrap()).unwrap(), [7, 7]);

        // Data of a stream that was never submitted.
        let read = device.stream().read(&b).unwrap();
        invalid(read.wait(&device.stream().submit().unwrap()));
    });
}

/// `GMX_ACCEL_VENDOR` leaves the cards of one maker, or the device that is the processor, and
/// each keeps its number.
#[test]
fn devices_are_chosen_by_maker() {
    use gmx_accel::{Class, DeviceInfo, Vendor, chosen};
    let device = |id, pci, class| DeviceInfo {
        id,
        name: String::new(),
        interface: String::new(),
        class,
        vendor: Vendor::of(pci),
        driver: String::new(),
    };
    let all = vec![
        device(0, 0x10DE, Class::Portable),
        device(1, 0x1002, Class::Portable),
        device(2, 0x8086, Class::Portable),
        device(3, 0x106B, Class::Portable),
        device(4, 0x1234, Class::Portable),
        device(5, 0x10005, Class::Software),
        // A driver that runs on the processor can carry the number of a maker of cards.
        device(6, 0x10DE, Class::Software),
    ];
    let ids = |wanted: Option<&str>| -> Vec<usize> {
        chosen(all.clone(), wanted).iter().map(|d| d.id).collect()
    };
    assert_eq!(ids(None), [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(ids(Some("nvidia")), [0]);
    assert_eq!(ids(Some("NVIDIA")), [0]);
    assert_eq!(ids(Some("amd")), [1]);
    assert_eq!(ids(Some("intel")), [2]);
    assert_eq!(ids(Some("apple")), [3]);
    assert_eq!(ids(Some("other")), [4]);
    assert_eq!(ids(Some("software")), [5, 6]);
    assert_eq!(ids(Some("none")), Vec::<usize>::new());
    assert_eq!(Vendor::of(0x1022), Vendor::Amd);
}
