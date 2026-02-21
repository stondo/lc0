ARCHITECTURE.md  
================  

### Overview  
LC0 v0.32 is a UCI chess engine that uses deep neural networks for move prediction and evaluation. Its architecture is modular, with a **pluggable backend system** for neural network inference. The core design separates *neural network execution* from *search logic* and *protocol handling*.

This document describes the high-level architecture for the GB10 (AArch64 + Blackwell GPU) target, emphasizing how components interact and where ARM/CUDA-specific adaptations are required.

---

### Core Architectural Layers  

| Layer | Responsibility | Key Files | Notes for GB10 |
|-------|----------------|-----------|----------------|
| **Entry & Control** | CLI, UCI parsing, engine lifecycle | `src/main.cc`, `src/engine.cc`, `src/engine_loop.cc` | No ARM-specific changes needed — pure C++/UCI logic |
| **Search (MCTS)** | Monte Carlo Tree Search, node management, time controls | `src/search/` | Thread-pooled via `utils/thread_pool.h`; no GPU coupling |
| **Neural Interface** | Unified API for NN inference (e.g., `Network::Forward()` ) | `src/neural/network.h`, `factory.h` | Decouples backend selection; `NetworkFactory` picks CUDA/BLAS/etc. |
| **Backend Abstraction** | Hardware-specific inference implementation | `src/neural/backends/*` | Critical for GB10: CUDA backend is primary; fallback to BLAS/OpenBLAS if needed |
| **Hardware Abstraction** | CUDA kernels, NEON intrinsics, fallback math | `src/neural/backends/cuda/kernels.h`, `layers.cc`, `shared/activation.cc` | Requires tuning for `sm_121`, unified memory, NEON vectorization |

---

### Neural Backend Selection Flow  

```mermaid
graph TD
    A[User specifies -Dplain_cuda=true? -Dcudnn=true? etc.] --> B{meson.build: `NetworkFactory::Create()`}
    B -->|If CUDA backend available & selected| C[CUDA Backend: `network_cudnn.cc` / `network_cuda.cc`]
    B -->|Else if cuDNN & CUDA enabled| D[CuDNN Backend: `network_cudnn.cc` — uses cuDNN kernels]
    B -->|Else if BLAS| E[BLAS Backend: `network_blas.cc` — Eigen/OpenBLAS]
    B -->|Else if ONNX| F[ONNX Runtime: CPU or CUDA]
    C --> G[Uses custom kernels (e.g., `fp16_kernels.cu`), CUBLAS, cuDNN]
    D --> G
    E --> H[Uses Eigen/OpenBLAS GEMM + Winograd conv]
    F --> I[Uses ONNX Runtime execution provider]
```

**Critical for GB10**:  
- Prefer `cudnn=true` if cuDNN v9+ (required for Blackwell) is installed — otherwise, fallback to plain CUDA (slower).  
- The `network_cudnn.cc` backend is preferred (uses optimized cuDNN convolutions and activations).  
- `sm_121` (compute 12.1) requires CUDA ≥13.0 — **this is satisfied**, but verify `-arch=native` works.

---

### Neural Network Forward Pass (AArch64+Blackwell)

1. **Input**: 112-bit position encoding → `InputsOutputs::InputsH2()`  
2. **Preprocessing** (ARM):  
   - `inputs_outputs.h` handles `fp16` conversion; NEON accelerates packing/unpacking (via `utils/fp16.h`)  
3. **GPU Launch** (`src/neural/backends/cuda/layers.cc`, `kernels.h`):  
   - Kernels compiled for `sm_121` via `nvcc -arch=sm_121` or `-arch=native`  
   - Unified memory (128GB LPDDR5x) eliminates explicit `cudaMemcpy` — copy-less kernel inputs/outputs  
4. **Kernel Execution**:  
   - `fp16_kernels.cu`: fused activation + quantized ops  
   - `common_kernels.cu`: policy head (attention), value head (tanh)  
   - `layers.cc`: dense, residual blocks — uses CUBLAS or cuDNN convolutions  
5. **Result Extraction**:  
   - Policy → move probabilities; Value → scalar eval  
   - Deserialized via `Network::Forward()` → search tree scoring  

---

### Key Abstractions & Design Patterns  

| Abstraction | Implementation | Purpose |
|-------------|----------------|---------|
| `Network` interface | `src/neural/network.h` | Pure virtual `Forward()` — hides backend details |
| `NetworkFactory` | `src/neural/factory.cc` | Factory pattern: selects backend via build-time options (`get_option('backend')`) |
| `BackendRegistry` | `src/neural/backend_registry.cc` | Runtime backend list (if multiple enabled); sorted by priority: CUDA > cuDNN > ONNX > BLAS |
| `InputsOutputs` | `src/neural/inputs_outputs.h` | Prepares CPU inputs → GPU buffers; uses unified memory on GB10 |
| `Kernels.h` | `src/neural/backends/cuda/kernels.h` | Host-side kernel wrappers; dispatches to device via `cuda_common.h` |

---

### Entry Point & Data Flow (UCI → NN Eval)

1. **`main()`** parses args → spawns `EngineLoop`  
2. **`EngineLoop`** receives UCI commands (`position`, `go`)  
3. **Search thread** calls `Network::Forward(pos)` (via `NetworkFactory`)  
4. **Backend (CUDA)**:  
   - Converts `Position` → 112-bit tensor  
   - Allocates unified memory buffer  
   - Launches CUDA kernels for residual tower + heads  
   - Returns `(policy[], value)`  
5. **Search**: scores nodes using policy/value → builds MCTS tree  
6. **UCI output**: bestmove once time/depth limit reached  

> ✅ All tensor I/O uses unified memory on GB10 — no PCIe copy latency.

---

### Critical CUDA Backend Considerations for GB10  

| Issue | Status | Recommendation |
|-------|--------|----------------|
| `sm_121` support | ✅ Supported (CUDA 13.0) | Use `-arch=native` or `-arch=sm_121` in `cc_cuda` option |
| `cuDNN` required? | ⚠️ Optional but recommended | Enable `-Dcudnn=true` *only if* cuDNN v9+ (Blackwell-aware) installed; otherwise fallback to `plain_cuda` |
| `cutlass` subproject | ✅ Enabled (`max_cuda >= 800` → `sm_121 = 1210`) | No changes needed |
| `fp16_kernels.cu` | ✅ Compatible | Compiles for `sm_121`; uses `__half` (native FP16 on Blackwell) |
| NEON fallback | ⚠️ Optional | Only used if CUDA unavailable; `-Dneon=true` is default, but `-mfpu=neon` is *invalid* on AArch64 — see `meson.build` fix below |

---

### Build-Time Fixes Needed  

**In `meson.build` (AArch64 NEON issue):**  
```diff
-  add_project_arguments(cc.get_supported_arguments(['-mfpu=neon']), language : 'cpp')
+  # NEON is guaranteed on AArch64; no flag needed. For GCC/Clang: rely on -march=native or explicit -march=armv8.2-a+fp16+simd
+  if host_machine.cpu_family() == 'aarch64'
+    add_project_arguments(cc.get_supported_arguments(['-march=armv8.2-a+fp16+simd']), language : 'cpp')
+  endif
```

**Why?**  
- `-mfpu=neon` is for *ARMv7*; AArch64 enables NEON by default.  
- Without `-march` hint, GCC may generate suboptimal code (e.g., no FP16 vector ops).  
- `+fp16+simd` ensures use of NEON FP16 instructions (critical for pre-GPU input prep).

---

### Deployment Notes for GB10  

- **Environment**: Ubuntu 24.04.4 LTS, CUDA 13.0 at `/usr/local/cuda`  
- **Build Command**:
  ```bash
  ./build.sh release -Dplain_cuda=true -Dcudnn=false -Dnative_cuda=true -Dnative_arch=true -Dneon=true
  ```
- **Fallback**: If cuDNN unavailable, use `-Dcudnn=false` — plain CUDA still works.  
- **Memory**: Unified 128GB LPDDR5x → no need for explicit memory pooling (simpler allocator in `cuda_common.cc`).

---
