# Testing on machines with graphics cards

Everything that runs on a card is written once, as kernels in WGSL that `wgpu` hands to the
driver of the card (ADR 0012): through Vulkan on Linux and Windows for cards of NVIDIA, AMD and
Intel, through Metal on Apple machines. There is no code for one maker only. What has been
missing is a machine with a card: so far the kernels ran on Mesa's software device, which shows
that they compute the right numbers but not how fast, and not what the drivers of real cards
do with them. This page is what to do on such a machine.

## What the machine needs

- Linux with the maker's driver and its Vulkan part. `vulkaninfo --summary` (package
  `vulkan-tools`) lists the cards that will be seen.
  - NVIDIA: the proprietary driver, version 535 or later.
  - AMD: Mesa's RADV (in `mesa-vulkan-drivers`), version 23 or later. AMD's own AMDVLK works
    too; if both are installed both appear as devices of the same card.
- Rust as `rust-toolchain.toml` says, a C++ compiler and CMake only if the oracle is to be
  built (it is not needed for what follows).
- For times: a run input file. P1 of SPECS §14.1 is the public benchmark `benchMEM`; save its
  file as `target/bench/systems/benchMEM.tpr`, or pass any file with `--system`.

## One command

```sh
cargo xtask gpu                       # all real cards of the machine
cargo xtask gpu --vendor nvidia       # those of one maker: nvidia, amd, intel, apple, other
cargo xtask gpu --vendor amd --system target/bench/systems/benchPEP.tpr --steps 2000
cargo xtask gpu --gromacs /opt/gromacs-2027/bin/gmx   # next to a build of GROMACS for the card
cargo xtask gpu --vendor software --no-tests          # without a card, to try the command
```

It does three things and writes `target/gpu/report.md`, which is what to send back:

1. **Lists the devices** with maker, interface, driver, the largest buffer, and whether the
   card adds floating-point numbers atomically itself (otherwise kernels do it with a loop of
   compare and exchange, which is slower).
2. **Runs the tests** that compare each kernel on the card with the processor: buffers and
   streams (`gmx-accel`), short-range forces and pruning (`gmx-nbnxm`), PME (`gmx-pme`),
   bonded forces (`gmx-bonded`), LINCS and SETTLE (`gmx-constraints`), whole steps
   (`gmx-integrate`), and whole runs with every division of the work (`gmx-cli`). The output of
   each is in `target/gpu/<maker>-<package>-<test>.log`. A failure does not stop the rest.
3. **Times whole runs** with more and more of the step on the card (`-nb gpu`, then
   `-pme gpu`, `-bonded gpu`, `-update gpu`), against the run on the processor alone, and
   with `--gromacs` the same for GROMACS. The gate of Phase 5 is the speed of GROMACS on P1
   and P3-h on both makers' cards.

The exit status is a failure if any test or run failed.

## By hand

```sh
cargo run --release -p gmx-accel --example devices      # the list, with tabs
GMX_ACCEL_REQUIRED=1 GMX_ACCEL_VENDOR=nvidia cargo test --release -p gmx-nbnxm --test gpu
gmx mdrun -s topol.tpr -nb gpu -pme gpu -bonded gpu -update gpu -gpu_id 0
```

- `GMX_ACCEL_REQUIRED=1` makes a test fail that finds no device, instead of passing without
  having tested anything.
- `GMX_ACCEL_VENDOR` restricts tests to the devices of one maker, or with `software` to the
  processor. Without it tests of kernels run on every device, and tests of whole steps and
  runs on the first, which is a real card if there is one.
- `-gpu_id` takes the number of the list. Real cards come first.

## What to expect, and what to report

- Results on a card differ from the processor in the last bits, because sums are in another
  order; the tests allow what the same difference between two kernels for processors is
  (T1 and T2 of SPECS §13.2). A test that fails by more than that is a defect of a kernel or
  of a driver, and the log has the numbers.
- A driver can refuse a kernel that the software device takes (limits on buffers, bindings or
  groups differ). That shows as an error that names the kernel.
- `-nb auto` stays with the processor until it is known on which cards the card is faster
  (docs/phase5-plan.md): the times of this command are what decides that.
- If the WGSL kernels turn out slower than GROMACS's, the plan's next step is to measure a
  kernel written for the card's own interface against them, which needs an ADR first.
