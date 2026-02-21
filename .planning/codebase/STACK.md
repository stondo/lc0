```markdown
# STACK.md

## Core Stack

- **Language**: C++20  
- **Build System**: Meson (`meson.build`, `meson_options.txt`) + Ninja (`ninja`)
- **Compiler Toolchain**: 
  - Host C/C++ compiler: `gcc` / `g++` (Ubuntu 24.04 default, likely GCC 13.x)
  - CUDA compiler: `nvcc` v13.0 at `/usr/local/cuda/bin/nvcc`
  - Additional tools: `git`, `ninja`, `cuda-compile-tools` (via `nvcc`)
- **Runtime**: 
  - OS: Ubuntu 24.04.4 LTS `aarch64`
  - Unified memory architecture: 128 GB LPDDR5x (CPU+GPU shared)
- **Key Architecture Support**:
  - AArch64 NEON: enabled via `-mfpu=neon` in `meson.build`, but **this is an ARMv7 flag and is ignored on AArch64**  
    → **Prescribe**: Replace with `-march=armv8-a+simd` or rely on `-march=native` (`-Dnative_arch=true`)
  - ARM SVE:可选 via `-march=native` (enabled when `native_arch=true`)

## Dependencies & Subprojects

| Component        | Status on GB10 | Required? | Notes |
|------------------|----------------|-----------|-------|
| CUDA Toolkit     | ✅ v13.0       | Required  | Includes `cuBLAS`, `cuDNN` headers may be missing |
| cuDNN            | ❌ Missing     | Optional (for `-Dcudnn=true`) | Install via NVIDIA cuDNN 8.9+ for CUDA 13 |
| OpenBLAS / Eigen | ✅ Available   | Required  | Used for `blas` backend (fallback / CPU inference) |
| cuBLAS           | ✅ Bundled in CUDA 13.0 | Required (for `plain_cuda=true` + CUDA backends) | Verified via `libcublas.so` |
| cuDNN            | ❌ Not installed | Required for `cudnn` backend | Must be installed separately |
| ONNX Runtime     | ?              | Optional (for `-Donnx=true`) | Not listed in available tools — verify if installed |
| TCMalloc / Jemalloc | Optional    | Recommended for 128GB RAM | Set via `-Dmalloc=tcmalloc` or `jemalloc` |

## Critical Configuration

| Option               | Prescribed Value      | Reason |
|----------------------|-----------------------|--------|
| `-Dplain_cuda=true`  | `true` (default)      | Use CUDA backend without cuDNN (if cuDNN unavailable) |
| `-Dcudnn=false`      | `true` only if cuDNN installed | Otherwise disable cuDNN to avoid build/link failures |
| `-Dcc_cuda=121`      | `121` (explicit)      | Explicit SM 12.1 target for GB10 (`sm_121` = `1210`) |
| `-Dnative_cuda=true` | `true` (safe default) | Let nvcc auto-detect `sm_121` on GB10 (verify `nvcc --version` supports it) |
| `-Dnative_arch=true` | `true`                | Enables SVE/NEON optimizations; avoids invalid `-mfpu=neon` flag |
| `-Dblas=true`        | `true`                | Required fallback CPU backend (uses OpenBLAS/Eigen) |
| `-Dmalloc`           | `tcmalloc`            | Recommended for 128GB unified RAM |

> 🛑 **Critical**: The `meson.build` uses `-mfpu=neon` unconditionally for AArch64 — **this is invalid and will fail**.  
> 🔧 **Prescribe fix**: Replace `-mfpu=neon` with no extra flag (NEON is always available in AArch64), or explicitly use `-march=armv8-a+simd`.

## Known Toolchain Gaps

| Gap                      | Fix |
|--------------------------|-----|
| `meson` build tool       | Not found → install via `apt install meson` (or use `build.sh` wrapper) |
| `cuDNN` dev headers      | Missing → download from [NVIDIA cuDNN](https://developer.nvidia.com/cudnn) (requires CUDA 13.x compatibility) |
| `onnxruntime`            | Not verified → if using `-Donnx=true`, must install `libonnxruntime.so` (e.g., `apt install libonnxruntime-dev`) |

## Build Script Guidance

Use `build.sh` with explicit flags:  
```bash
# Example build for GB10 (without cuDNN)
./build.sh release \
  -Dcudnn=false \
  -Dcc_cuda=121 \
  -Dnative_arch=true \
  -Dblas=true
```
Or rely on `-Dnative_cuda=true` instead of `-Dcc_cuda=121` **if** `nvcc` supports `-arch=native` on CUDA 13.0.
```

---
```markdown
# INTEGRATIONS.md

## Hardware Backend Integrations

| Backend | Status | Integration Path | Notes |
|---------|--------|------------------|-------|
| **CUDA (main)** | ✅ Primary | `src/neural/backends/cuda/` | Uses `network_cuda.cc`, `layers.cc`, `kernels.h`<br>→ Compiles kernels (`.cu`) via `nvcc` for `sm_121` |
| **cuDNN** | ⚠️ Conditional | `src/neural/backends/cuda/network_cudnn.cc` | Requires cuDNN v8.9+ for CUDA 13<br>Disabled if `libcudnn.so` missing |
| **cuBLAS** | ✅ Bundled | via `cu_blas` in `meson.build` | Used in CUDA backend for matrix ops<br>Auto-linked via CUDA 13.0 SDK |
| **OpenBLAS / Eigen** | ✅ Fallback | `src/neural/backends/blas/` | Used by `-Dblas=true` fallback backend<br>Implements Winograd conv, FC layers |
| **ONNX (CPU)** | ⚠️ Optional | `src/neural/backends/onnx/` | Requires `onnxruntime` installed<br>Supports `onnx-cpu`, `onnx-cuda`, `onnx-trt` backends |
| **OpenCL** | ❌ Not targeted | `src/neural/backends/opencl/` | AArch64 support unverified on GB10 (no NEON acceleration in OpenCL path) |
| **oneDNN** | ⚠️ Optional | `src/neural/backends/onednn/` | For Intel hardware only — not relevant on GB10 |

## Neural Network Runtime Path

```
 lc0 → Engine → Neural::NetworkFactory → BackendSelector
   → [CUDA (if enabled)] → cuBLAS + cuDNN (optional) + custom kernels
   → [BLAS fallback] → OpenBLAS/Eigen
   → [ONNX] → ONNX Runtime (CPU/CUDA/TRT)
```

## External Services & Protocols

| Integration | Purpose | Status |
|-------------|---------|--------|
| **UCI Protocol** | Standard chess engine interface | Fully implemented (`src/chess/uci*`) |
| **WebSockets (optional)** | Lc0’s internal `engine_loop` supports remote clients | Not used in headless build; only if `--ws` flag passed |
| **TensorRT** | (via ONNX backend) | Possible if `onnx-trt` enabled + TRT runtime installed |

## CUDA-Specific Integrations

| Feature | Integration Point | Notes |
|---------|-------------------|-------|
| **Unified Memory** | `src/neural/backends/cuda/cuda_common.h` | Leverages GB10’s 128 GB LPDDR5x unified RAM |
| **FP16 Support** | `fp16_kernels.cu`, `common_kernels.cu` | Compiles for `sm_121` — verify GB10 `nvcc` supports FP16 on 12.1 |
| **Cutlass** | `subprojects/cutlass/` (CMake-based) | Used for high-performance GEMMs<br>Target: `max_cuda >= 800` → supports `1210` |
| **cuDNN Kernels** | `network_cudnn.cc` | Uses cuDNN’s convolution, activation, softmax<br>**Fails to build if cuDNN headers missing** |

## Build-Time External Checks (via `meson.build`)

| Check | How It’s Detected | Failure Consequence |
|-------|-------------------|---------------------|
| `nvcc --version` | `cc_cuda.can_run()` | Disables CUDA backend if `nvcc` missing or broken |
| `-arch=native` support | `nvcc --help | grep -q '-arch=native'` | May fall back to `-arch=sm_121` if unsupported |
| `libcublas.so` | `cc.has_library('cublas')` | Required for `plain_cuda=true` |
| `libcudnn.so` | `cc.has_library('cudnn')` | Required only if `-Dcudnn=true` |
| `onnxruntime` | `cc.has_library('onnxruntime')` | Required for ONNX backends |
| `libopenblas` / `libeigen` | `cc.has_library('openblas')` | Required for `blas` backend |

> 🛑 **Critical Gap**: cuDNN is **not installed** on the target system, yet `meson_options.txt` defaults `-Dcudnn=false`.  
> ✅ Safe: Use `-Dcudnn=false` unless cuDNN is installed.

## No Webhooks / CI / Remote APIs

- LC0 runs as a local UCI engine — no external APIs or webhooks in core build.
- No custom CI integration; `build.sh` is the canonical build script.
```
