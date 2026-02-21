STRUCTURE.md  
================  

### Directory Layout & Responsibilities  

```
src/
├── main.cc                  # Entry point (UCI loop init)
├── engine.cc / engine.h     # Engine core (search + network lifecycle)
├── engine_loop.cc           # UCI command loop
├── chess/                   # Core chess logic
│   ├── board.h              # Position, moves, FEN
│   ├── uci.cc               # UCI command parsing
│   └── ... 
├── neural/                  # NN abstraction & backends
│   ├── network.h            # Pure virtual Network interface
│   ├── factory.cc/h         # Backend selection (factory pattern)
│   ├── loader.cc/h          # Load .pb weights
│   ├── inputs_outputs.h     # Prep inputs → GPU buffers (Unified mem aware)
│   ├── backend.h            # Backend metadata (e.g., max_batch)
│   ├── backends/
│   │   ├── shared/          # Common helpers (activation.cc, winograd_filter.cc)
│   │   ├── cuda/            # ✅ PRIMARY BACKEND FOR GB10
│   │   │   ├── network_cudnn.cc    # cuDNN backend (preferred if cuDNN available)
│   │   │   ├── network_cuda.cc     # Plain CUDA backend
│   │   │   ├── layers.cc           # Dense/residual layer implementations
│   │   │   ├── kernels.h           # Host-side kernel launch wrappers
│   │   │   ├── cuda_common.h       # Device detection, stream, error handling
│   │   │   ├── common_kernels.cu   # Policy/value heads (sm_121)
│   │   │   └── fp16_kernels.cu     # FP16 ops (residual blocks, etc.)
│   │   ├── blas/            # CPU fallback (OpenBLAS/Eigen)
│   │   ├── onnx/            # ONNX Runtime (CPU/GPU)
│   │   └── opencl/          # OpenCL (not recommended for GB10)
│   └── tables/              # Precomputed tables (e.g., policy map)
└── search/                  # MCTS engine
    ├── node.h               # Search tree node
    ├── mcts_search.cc       # Search loop (time controls, selection)
    └── ... 
└── utils/                   # Utilities
    ├── thread_pool.h        # Thread pool (critical for parallel search)
    ├── random.h             # RNG (for MCTS perturbations)
    └── fp16.h               # NEON/FP16 helpers (ARM: use intrinsics)
```

---

### Where to Add New Code  

| Task | Where to Add | Notes |
|------|--------------|-------|
| **ARM NEON optimization for input prep** | `src/utils/fp16.h`, `src/neural/inputs_outputs.h` | Use `#ifdef __aarch64__` + NEON intrinsics (`float16x8_t`) |
| **Blackwell-specific kernel tuning** | `src/neural/backends/cuda/kernels.h`, `fp16_kernels.cu` | Add `#if __CUDA_ARCH__ >= 1210` guards for `warp-level` optimizations |
| **New backend (e.g., SYCL)** | `src/neural/backends/sycl/` + register in `factory.cc` | Implement `NetworkSycl` → inherits `Network` |
| **Build option (e.g., `-Duse_fp16=true`)** | `meson_options.txt`, `meson.build`, `network.h` | Add to all backends’ `GetOptions()` |
| **Debug logging (GPU)** | `src/neural/backends/cuda/cuda_common.h` | Use `cudaGetErrorString()` + custom logger |

---

### Naming Conventions & Patterns  

| Pattern | Example | Reason |
|--------|---------|--------|
| **Backend classes** | `NetworkCudnn`, `NetworkBlas` | Suffix `Network<Backend>` + `src/neural/backends/*/network_*.cc` |
| **CUDA kernels** | `common_kernels.cu`, `fp16_kernels.cu` | Host dispatch in `kernels.h`; device impl in `.cu` |
| **ARM-specific code** | `#ifdef __aarch64__` + `#ifdef __ARM_NEON` | `fp16.h` uses `float16x8_t` for NEON vector ops |
| **Unified memory usage** | `cudaMallocManaged()` + `cudaMemAdvise` | Avoid `cudaMemcpy` in `inputs_outputs.h`/`cuda_common.h` |
| **Build options** | `-Dneon=true`, `-Dcc_cuda=121` | All defined in `meson_options.txt`; consumed in `meson.build` |

---

### Build System Integration Points  

#### `meson.build` — ARM/AArch64 Section (Lines ~240–260)  
**Fix location**:  
- Replace `-mfpu=neon` with `-march=armv8.2-a+fp16+simd` (AArch64)  
- Ensure `get_option('neon')` default is `true`  

#### `meson.build` — CUDA Section  
**Key options**:  
```meson
option('cudnn', type: 'boolean', value: false, description: 'Use cuDNN (if available)')
option('cc_cuda', type: 'string', value: '', description: 'CUDA compute capability (e.g., 121 for sm_121)')
option('native_cuda', type: 'boolean', value: true)
```
**Recommended for GB10**:  
```bash
-Dcudnn=true -Dcc_cuda=121 -Dnative_cuda=true
```

#### `build.sh` — Driver Script  
- Uses `meson setup builddir ...` → `ninja -C builddir`  
- Accepts `debug`/`release` build types  
- Sets `INSTALL_PREFIX` → `--prefix` to meson  

---

### CI / Testing Considerations for GB10  

- **No official AArch64 Linux CI** (only macOS ARM via CircleCI)  
- To test:  
  1. Run `./build.sh release`  
  2. Validate: `./lc0 bench` (uses default net, tests NN inference)  
  3. Check GPU usage: `nvidia-smi -l 1` during bench  
- **Known gaps**:  
  - cuDNN not installed by default → fallback to `plain_cuda`  
  - ONNX backends require `onnxruntime` (not in default deps)  

---

### Key Files for Modification  

| Goal | File | Action |
|------|------|--------|
| **Fix AArch64 NEON flag** | `meson.build` | Replace `-mfpu=neon` with `armv8.2-a+fp16+simd` |
| **Enable Blackwell kernel tuning** | `src/neural/backends/cuda/fp16_kernels.cu` | Add `#if __CUDA_ARCH__ >= 1210` branch |
| **Add FP16 input preproc** | `src/neural/inputs_outputs.h` | NEON-optimized pack/unpack using `vst1q_f16` |
| **Log GPU device info** | `src/neural/backends/cuda/cuda_common.h` | Print `cudaDeviceProp.name` at startup |

---
