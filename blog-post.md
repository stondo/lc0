---
title: "Running Leela Chess Zero on NVIDIA Grace Blackwell: From Build Failures to 2,583 NPS"
date: 2026-02-21
draft: false
tags: ["chess", "ai", "arm", "nvidia", "blackwell", "lc0", "cuda", "open-source"]
categories: ["Engineering"]
description: "How I got lc0 running on the HP ZGX Nano G1n (NVIDIA GB10 Grace Blackwell Superchip) — fixing ARM build bugs, Blackwell kernel crashes, and benchmarking against the largest transformer networks."
---

The HP ZGX Nano G1n is a 1.25 kg desktop machine with 128 GB of unified memory, 20 ARM cores, and a Blackwell GPU delivering 1,000 TOPS. I wanted to run [Leela Chess Zero](https://lczero.org/) on it. What I didn't expect was that getting there would require fixing bugs in the engine itself.

This post covers the journey: what broke, what I fixed, and what the performance looks like. Both fixes are being contributed back upstream.

<!--more-->

## The Hardware

The HP ZGX Nano G1n packages the NVIDIA GB10 Grace Blackwell Superchip into a 150mm x 150mm x 51mm form factor:

| Spec | Detail |
|------|--------|
| **CPU** | 20-core ARMv9.2 (10x Cortex-X925 + 10x Cortex-A725) |
| **GPU** | NVIDIA Blackwell, 6,144 CUDA cores, 5th-gen Tensor Cores |
| **Memory** | 128 GB LPDDR5x unified, 273 GB/s bandwidth |
| **Compute** | sm_121 (Blackwell), CUDA 13.0 |
| **OS** | DGX OS 7 (Ubuntu 24.04 LTS, aarch64) |
| **TDP** | 140W |
| **Weight** | 1.25 kg |

The unified memory architecture is key: CPU and GPU share the same 128 GB pool with no PCIe copy latency. That's a significant advantage for workloads that move data between host and device.

## Problem 1: The ARM Build Bug

lc0 uses the Meson build system. The ARM detection code looked like this:

```meson
if ['arm', 'aarch64'].contains(host_machine.cpu_family())
  if get_option('neon')
    add_project_arguments(cc.get_supported_arguments(['-mfpu=neon']), ...
    add_project_link_arguments(cc.get_supported_arguments(['-mfpu=neon']), ...
  endif
endif
```

The `-mfpu=neon` flag is an **ARMv7-only** flag. On AArch64, NEON is part of the base instruction set — passing `-mfpu=neon` to the compiler is at best ignored, at worst an error depending on the toolchain. On the Grace CPU's ARMv9.2 cores, it's meaningless.

The fix separates AArch64 from ARMv7:

```meson
if host_machine.cpu_family() == 'aarch64'
  # NEON is always available on AArch64; -mfpu=neon is invalid here.
  # Use -march=armv8.2-a+fp16+simd for explicit FP16 SIMD on Cortex-X925/A725.
  if not get_option('native_arch')
    add_project_arguments(cc.get_supported_arguments(
      ['-march=armv8.2-a+fp16+simd']), language : 'cpp')
  endif
else
  # ARMv7: -mfpu=neon is correct here
  add_project_arguments(cc.get_supported_arguments(
    ['-mfpu=neon']), language : 'cpp')
endif
```

When `native_arch=true` (the default), `-march=native` handles everything. When cross-compiling or when `native_arch=false`, we explicitly request `armv8.2-a+fp16+simd` to enable FP16 SIMD instructions. The ARMv7 path keeps its original `-mfpu=neon` flag.

## Problem 2: Blackwell Kernel Launch Crash

After building successfully, running lc0 with the CUDA backend crashed:

```
CUDA error: too many resources requested for launch
```

This is a known class of issues with NVIDIA Blackwell (sm_120/sm_121). The Blackwell architecture has different resource limits per SM compared to previous generations. The same issue hit PyTorch ([#150266](https://github.com/pytorch/pytorch/issues/150266)) and other CUDA codebases.

The culprit was in lc0's Winograd convolution kernels in `winograd_helper.inc`. Two kernels — `InputTransform_kernel` and `OutputTransform_kernel` — launched with `C` (channel count) threads per block. For a T78 network with 320 channels, that's 320 threads, which sounds reasonable. But without explicit launch bounds, the CUDA compiler allocated too many registers per thread, exceeding Blackwell's per-block resource limits.

The fix:

```cuda
// Before:
__global__ void InputTransform_kernel(int N, int C, ...) {

// After:
__global__ __launch_bounds__(1024) void InputTransform_kernel(int N, int C, ...) {
```

`__launch_bounds__(1024)` tells the compiler: "this kernel will run with at most 1024 threads per block, so constrain your register allocation accordingly." Applied to both `InputTransform_kernel` and `OutputTransform_kernel`, this resolves the crash on Blackwell without affecting other architectures.

## Building lc0 on Grace Blackwell

With both fixes applied, the build command:

```bash
./build.sh release \
  -Dplain_cuda=true \
  -Dcudnn=false \
  -Dnative_cuda=true \
  -Dnative_arch=true \
  -Dblas=true \
  -Dopenblas=true \
  -Donnx=false \
  -Dgtest=false
```

Key flags:
- `-Dplain_cuda=true`: Use CUDA without cuDNN dependency
- `-Dnative_cuda=true`: Compile for native GPU architecture (sm_121)
- `-Dnative_arch=true`: Use `-march=native` for CPU (ARMv9.2 features)
- `-Dblas=true -Dopenblas=true`: Keep BLAS backend as fallback

## Benchmark Results

### T78 Network (320 channels, residual architecture)

Using `cuda-fp16` backend — **3x faster than fp32** on this hardware.

| Batch Size | Time (ms) | NPS |
|------------|-----------|-----|
| 1 | 9.4 | 107 |
| 8 | 9.2 | 871 |
| 16 | 10.7 | 1,494 |
| 32 | 14.3 | 2,234 |
| 40 | 16.2 | **2,466** |

### BT4-1740 Network (1024 filters, 15 blocks, 32 attention heads)

This is one of lc0's largest transformer networks at 382 MB. The attention-based architecture maps efficiently to Blackwell's tensor cores.

| Batch Size | Time (ms) | NPS |
|------------|-----------|-----|
| 1 | 3.96 | 252 |
| 8 | 4.60 | 1,741 |
| 16 | 7.02 | 2,281 |
| 24 | 9.29 | **2,583** |
| 32 | 12.52 | 2,557 |
| 64 | 27.66 | 2,314 |
| 128 | 64.72 | 1,978 |
| 256 | 134.76 | 1,900 |

Peak throughput of **2,583 NPS at batch 24** with the BT4 transformer is higher than the T78's peak (2,466 NPS at batch 40), despite the BT4 being a 3x larger network. The sweet spot for this hardware is batch 20-36, sustaining above 2,400 NPS.

### FP16 vs FP32

| Backend | T78 Peak NPS | Factor |
|---------|-------------|--------|
| cuda (fp32) | 745 | 1x |
| cuda-fp16 | 2,466 | **3.3x** |

On Blackwell, FP16 is the clear choice. The 5th-generation tensor cores are optimized for half-precision operations.

## What's Next

### cuDNN

The benchmarks above use `plain_cuda` (no cuDNN). Installing cuDNN 9+ and building with `-Dcudnn=true` should improve throughput further, as cuDNN can use optimized convolution algorithms selected at runtime.

### Unified Memory

The GB10 has unified CPU-GPU memory. lc0's CUDA backend currently uses `cudaMalloc` + `cudaMemcpy` for host-device transfers. On unified memory architectures, using `cudaMallocManaged` could eliminate copy overhead entirely. This would be a more invasive change but potentially a meaningful optimization for this class of hardware.

### Dual-Node Setup

I have a second HP ZGX Nano G1n. The machines have two QSFP+ 200 Gbps ConnectX-7 ports each. lc0 doesn't currently support distributed inference across multiple GPUs/nodes, but its multi-head search architecture could potentially be adapted for this. The network bandwidth is not the bottleneck — 200 Gbps is more than enough for position evaluation synchronization.

## Contributing Back

Both fixes are being submitted as pull requests to [LeelaChessZero/lc0](https://github.com/LeelaChessZero/lc0):

1. **AArch64 NEON fix** (`meson.build`): Fixes the use of `-mfpu=neon` (ARMv7-only) on AArch64 targets. Affects all AArch64 Linux builds.

2. **Blackwell `__launch_bounds__` fix** (`winograd_helper.inc`): Enables lc0 CUDA backend on Blackwell GPUs (sm_120/sm_121). Without this, lc0 crashes on any Blackwell GPU.

Both are minimal, targeted changes that fix real bugs without affecting behavior on existing hardware.

## Takeaways

- The NVIDIA Grace Blackwell platform is a viable chess engine workstation in a tiny form factor
- lc0's codebase is largely architecture-portable — two small fixes were all that was needed for ARM + Blackwell
- FP16 on tensor cores delivers 3.3x throughput over FP32 — always use `--backend=cuda-fp16`
- Transformer networks (BT4) achieve higher peak throughput than residual networks (T78) on Blackwell, likely due to better utilization of tensor core matrix operations
- 128 GB unified memory means batch sizes of 256+ are feasible without OOM concerns

The HP ZGX Nano G1n with lc0 running BT4-1740 at 2,583 NPS in a 140W, 1.25 kg package is a compelling setup for serious chess analysis.
