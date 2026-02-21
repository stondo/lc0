# Contributing to lc0: ARM + Blackwell Support

This folder contains two pull requests ready for submission to [LeelaChessZero/lc0](https://github.com/LeelaChessZero/lc0).

## Overview

Both PRs fix real bugs discovered while running lc0 on the HP ZGX Nano G1n (NVIDIA GB10 Grace Blackwell Superchip, AArch64 + Blackwell sm_121).

| PR | Fix | File | Impact |
|----|-----|------|--------|
| **PR #1** | AArch64 NEON flag | `meson.build` | All AArch64 Linux builds |
| **PR #2** | Blackwell `__launch_bounds__` | `winograd_helper.inc` | All Blackwell GPUs (sm_120/sm_121) |

## Submission Workflow

### Prerequisites

1. Fork [LeelaChessZero/lc0](https://github.com/LeelaChessZero/lc0) on GitHub
2. Clone your fork and set up remotes:
   ```bash
   git clone https://github.com/YOUR_USERNAME/lc0.git
   cd lc0
   git remote add upstream https://github.com/LeelaChessZero/lc0.git
   git fetch upstream
   ```

### PR #1: AArch64 NEON Fix

```bash
# Create branch from upstream master
git checkout -b fix/aarch64-neon-flag upstream/master

# Apply the change to meson.build (see pr-01-aarch64-neon-fix/DESCRIPTION.md for details)
# The diff is in pr-01-aarch64-neon-fix/patch.diff

git apply contributions/pr-01-aarch64-neon-fix/patch.diff
git add meson.build
git commit -m "fix: use correct AArch64 NEON/FP16 flags in meson.build

Replace -mfpu=neon (ARMv7-only) with -march=armv8.2-a+fp16+simd for
AArch64 targets. On AArch64, NEON is part of the base ISA and -mfpu=neon
is either ignored or rejected depending on the toolchain.

Tested on NVIDIA GB10 Grace Blackwell (ARMv9.2, Cortex-X925/A725)
with GCC 13 and CUDA 13.0."

git push origin fix/aarch64-neon-flag
```

Then create the PR on GitHub using the template in `pr-01-aarch64-neon-fix/DESCRIPTION.md`.

### PR #2: Blackwell Launch Bounds Fix

```bash
# Create branch from upstream master
git checkout -b fix/blackwell-winograd-launch-bounds upstream/master

# Apply the change
git apply contributions/pr-02-blackwell-launch-bounds/patch.diff
git add src/neural/backends/cuda/winograd_helper.inc
git commit -m "fix: add __launch_bounds__ to winograd kernels for Blackwell

InputTransform_kernel and OutputTransform_kernel exceed Blackwell
sm_121 per-block resource limits without explicit launch bounds,
causing 'too many resources requested for launch' at runtime.

Adding __launch_bounds__(1024) constrains register allocation and
fixes the crash. No impact on pre-Blackwell architectures.

Tested on NVIDIA GB10 (sm_121) with T78 and BT4-1740 networks."

git push origin fix/blackwell-winograd-launch-bounds
```

Then create the PR on GitHub using the template in `pr-02-blackwell-launch-bounds/DESCRIPTION.md`.

## Notes

- Both PRs should target the `master` branch (not `release/0.32`)
- lc0 uses GPLv3 with NVIDIA linking exception — no CLA required
- The project uses Meson build system — test changes with `meson setup build && ninja -C build`
- CircleCI runs on push; expect macOS ARM (M1) and Linux x86_64 CI checks
- There is currently no Linux AArch64 CI, so these changes rely on manual testing with documented results
