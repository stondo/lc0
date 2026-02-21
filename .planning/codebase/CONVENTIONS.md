**CONVENTIONS.md**

Code conventions for the LC0 project (v0.32, release/0.32 branch), with focus on quality, portability, and maintainability across heterogeneous backends (CUDA, BLAS, OpenCL, ONNX). Adapted from project-specific patterns observed in the codebase.

---

### 1. **C++ Coding Style**

- **Standard**: C++20; prefer modern features (`std::span`, `consteval`, `concept`s, `std::format`) *only where supported by all target compilers* (gcc ≥ 13, clang ≥ 16).
- **Include guards**: Use `#pragma once` (not `#ifndef`).
- **Naming**:
  - Types (classes, structs, enums, typedefs): `PascalCase`, e.g., `SearchController`, `Position`, `CudnnBackend`.
  - Functions (methods, free functions): `camelCase`, e.g., `evaluatePosition`, `getLegalMoves`.
  - Member variables: `camelCase_` (trailing underscore), e.g., `num_threads_`, `current_depth_`.
  - Constants/macros: `kCamelCase`, e.g., `kDefaultBatchSize`, `kMaxSearchDepth`.
  - Namespaces: `lowercase`, e.g., `namespace lc0 { ... }`, `namespace cuda { ... }`.
- **File naming**: `snake_case.cc`, `snake_case.h`; e.g., `network_cudnn.cc`, `cuda_common.h`.

> **Exception**: NEON/SIMD intrinsics files (e.g., `src/utils/neon_utils.h`) may use `neon_utils.cc` (not `neonUtils.cc`), but still follow camelCase for symbols.

---

### 2. **Header & Source Organization**

- **One class per `.h/.cc` pair**, unless logically inseparable (e.g., `kernels.h/kernels.cu`).
- **Backends**: Each backend resides under `src/neural/backends/<name>/`, with a canonical file `network_<name>.cc` implementing `Network` interface.
- **Interface abstractions** (e.g., `neural/network.h`, `neural/backend.h`) define pure virtual interfaces; implementations are in backend-specific files.
- **No forward declarations in headers** unless strictly necessary for compilation time; prefer `#include` for clarity.

---

### 3. **Build System Conventions (Meson)**

- **`meson.build` must be idempotent and self-documenting**: every `add_project_arguments`, `dependency`, or `subproject` must be guarded by a meson option or a reliable probe (`cc.has_argument()`, `cc.compiles()`).
- **AArch64/ARM caveats**:
  - Do **not** emit `-mfpu=neon` for AArch64 — it is an ARMv7 flag and ignored/unsupported on gcc ≥ 7 for AArch64. Instead:
    - Rely on default NEON availability (`-march=armv8-a` or `-march=native`).
    - If explicitly needed: `add_project_arguments(['-march=armv8-a+simd'], ...)` — but prefer `native_arch` option.
  - `native_arch=true` → `-march=native` (on AArch64: enables SVE, NEON, CRC, etc.).
- **CUDA-specific flags**:
  - `cc_cuda` option: set to `"121"` or `"12.1"` to target Blackwell (`sm_121`) explicitly.
  - `native_cuda=true` → `-arch=native`, *only if nvcc supports it* (`nvcc --help` contains `-arch=native`). CUDA 13.0 *does* support this.
- **Build types**:
  - `--buildtype=debug` → `-g -O0 -DDEBUG`
  - `--buildtype=release` → `-O3 -DNDEBUG`
  - `--buildtype=plain` → no optimization flags added (for tuning or low-level kernel dev).

---

### 4. **Error Handling & Logging**

- **Exceptions**: Use `stdexcept` (`std::runtime_error`, `std::logic_error`) *only* for fatal or unrecoverable errors (e.g., CUDA out-of-memory, missing model file).
- **Non-fatal failures** (e.g., feature disabled, fallback selected): use `LOGF(Warn, "...")` from `src/utils/log.h`.
- **Logging macros**:
  ```cpp
  #include "src/utils/log.h"
  LOGF(Info, "Using %s backend", backend_name);
  LOGF(Warn, "cuDNN unavailable; falling back to plain CUDA");
  LOGF(Error, "Failed to load model %s: %s", path, err_msg);
  ```
- **Assertion style**: Prefer `CHECK(condition)` (from `src/utils/check.h`) over `assert()`, especially in release builds (CHECK is always enabled).
  ```cpp
  CHECK_NOTNULL(network_);
  CHECK_EQ(input_shape.size(), 4U);
  ```

---

### 5. **CUDA-Specific Conventions**

- **Kernels**: Use `.cu` for CUDA files; compile with `cc_cuda`. Group kernels in:
  - `kernels.h` (declarations, templates)
  - `kernels.cu` (definitions, `__global__`/`__device__`)
- **NVCC flags**:
  - `-Xcompiler -fPIC` (required for shared libs)
  - `-use_fast_math` (optional, controlled by `-Dfast_math=true`)
  - `-lineinfo` (debug builds only)
- **Header inclusion in `.cu` files**:
  - Only include headers declared in `meson.build` (`cuda_common.h`, `kernels.h`, `inputs_outputs.h`, etc.).
  - Avoid `std::` I/O in device code; use `printf` only for debugging (wrapped in `#if DEBUG`).
- **Memory management**: Prefer RAII (e.g., `CudaBuffer`, `CudaStream`) from `src/neural/backends/cuda/cuda_common.h`.

---

### 6. **Testing & Code Quality Enforcement**

- **CI pipeline**:
  - GitHub Actions for Linux/x86_64 (gcc, clang, CUDA).
  - CircleCI for macOS ARM (M1).
  - **Missing**: Linux AArch64 + GB10 (GB10-specific CI not yet present — manual verification required).
- **Static checks**:
  - `clang-tidy` with `.clang-tidy` (root), targeting C++20 and `-warnings-as-errors=*` for new code.
  - `cppcheck` with `--std=c++20` on `src/**/*.{cc,cu,h}`.

---

### 7. **Import & Dependency Policies**

- **Local headers**: Always use double-quotes, e.g., `#include "src/neural/backends/cuda/cuda_common.h"` — *never* angle brackets for project-local headers.
- **External deps**: Use Meson `dependency()` or `subproject()`, never hardcoded `pkg-config` or `find_package()` outside `meson.build`.
- **NEON intrinsics**:
  - Include via `#include <arm_neon.h>` — available by default on AArch64 (no `-mfpu=neon` needed).
  - Wrap in `#if defined(__aarch64__)` or `#if defined(__ARM_NEON)`.

---

### 8. **Versioning & Compatibility**

- **Compiler minimums** (enforced in `meson.build`):
  - gcc ≥ 12 (C++20)
  - clang ≥ 15 (C++20)
  - nvcc ≥ 12.3 (CUDA 12.3+, supports `-arch=native`, sm_121)
- **Backward compatibility**: Avoid features that break older CUDA toolkits unless guarded (`#if CUDA_VERSION >= 13000`).

---

**TESTING.md**

Testing strategy for LC0 v0.32, emphasizing quality assurance across CPU, GPU (CUDA), and backend diversity — with special attention to AArch64 and Blackwell (sm_121) support.

---

### 1. **Test Framework & Infrastructure**

- **Primary framework**: `googletest` (`gtest`), used via Meson subproject in `external/gtest`.
- **Test executable**: `src/test/lc0_test` — built only if `-Dtests=true` (default: `true`).
- **Run tests**:
  ```bash
  # After meson configure -Dtests=true
  ninja -C build test
  # Or explicitly:
  meson test -C build
  # Or direct run:
  build/src/test/lc0_test --gtest_filter="*Cuda*"  # run only CUDA tests
  ```

- **Test coverage** (enabled via `-Dcoverage=true`):
  ```bash
  meson configure -Dcoverage=true
  ninja -C build lc0_test
  ninja -C build coverage
  open build/meson-logs/coverage/index.html
  ```

---

### 2. **Test File Organization**

| Location                     | Purpose                                                  |
|------------------------------|----------------------------------------------------------|
| `src/test/*_test.cc`         | Unit tests (e.g., `position_test.cc`, `search_test.cc`) |
| `src/test/backends/*_test.cc`| Backend-specific tests (e.g., `cuda_test.cc`, `blas_test.cc`) |
| `src/test/neural/*_test.cc`  | Network model tests (forward pass, weights loading)     |
| `src/test/utils/*_test.cc`   | Utilities (thread pool, random, fp16, NEON helpers)    |
| `src/test/perftest.cc`       | Performance micro-benchmarks (e.g., movegen, eval speed) |

- **命名**: `component_test.cc` (e.g., `cuda_network_test.cc`, `fp16_test.cc`).
- **Location in `src/test/` matches `src/` hierarchy**, mirrored.

---

### 3. **Backend-Specific Test Patterns**

#### a. **CUDA Tests (`src/test/backends/cuda_test.cc`)**
```cpp
TEST(CudaTest, ForwardPass) {
  if (!CudaBackend::IsAvailable()) SKIP();
  auto backend = CudaBackend::Create(...
  auto network = backend->LoadNetwork(model_path);
  InputsOutputs io(network->GetBatchSize());
  // Fill io.inputs_, io.outputs_
  network->Run(io);
  // Check outputs (e.g., policy logits shape, value sign)
}
```
- **Guarded**: `SKIP()` if CUDA unavailable or GPU < sm_80.
- **Blackwell-specific**:
  - Run only if `cudaGetDeviceProperties().major == 12`.
  - Check for `sm_121` via `nvcc` detection in test setup:
    ```cpp
    if (nvcc_version < 13000) SKIP("Requires CUDA 13.0+ for sm_121");
    ```

#### b. **NEON/ARM Tests (`src/test/utils/neon_test.cc`)**
- **Platform guard**:
  ```cpp
  #if defined(__aarch64__)
  TEST(NEONTest, AccumulateFP16) {
    // Use arm_neon.h intrinsics: vaddq_f16, etc.
  }
  #else
  TEST(NEONTest, SkipOnNonARM) { SKIP(); }
  #endif
  ```
- **Compile only on AArch64**: `meson.build` wraps NEON tests in `if host_machine.cpu_family().contains('aarch64')`.

#### c. **BLAS Tests (`src/test/backends/blas_test.cc`)**
- Fallback tests: verify correctness vs. CUDA reference (e.g., winograd conv).
- Use Eigen or OpenBLAS test matrices (fixed seeds).

---

### 4. **Mocking & Isolation**

- **Mocking framework**: Google Mock (`gmock`), part of `gtest` subproject.
- **Usage** (e.g., `search_test.cc`):
  ```cpp
  class MockSearch : public Search {
    MOCK_METHOD(void, OnNewGame, (), (override));
    MOCK_METHOD(int, GetBestMove, (), (override));
  };
  TEST(SearchTest, BestMoveInCheckmate) {
    MockSearch mock;
    EXPECT_CALL(mock, GetBestMove()).WillOnce(Return(0x1234));
    // ...
  }
  ```

- **Backend mocking**: Create `FakeBackend` (in `src/test/backends/fake.cc`) to simulate GPU/CPU inference without external deps.

---

### 5. **Coverage Requirements**

| Component                | Target Coverage | Enforced on MR? |
|--------------------------|-----------------|-----------------|
| Core engine (`main`, `engine`, `search`) | ≥ 80%          | Yes (CI)        |
| Neural backends (each)   | ≥ 75%          | Yes (CI)        |
| Utils (thread pool, fp16)| ≥ 90%          | Yes             |
| CLI/UCI protocol         | ≥ 60%          | No (low impact) |
| AArch64 NEON-specific    | ≥ 95%          | Yes (A64-only)  |

- **CI checks**: `meson test --suite=coverage` fails if coverage < threshold (via `meson.build` `test_coverage()` helper).
- **Coverage reporting**:
  - `build/meson-logs/coverage-report.txt` (summary)
  - HTML diff: `build/meson-logs/coverage/index.html`

---

### 6. **CUDA/Blackwell-Specific CI (Manual for Now)**

Since GB10 (sm_121) AArch64 CI is *not yet automated*, the following manual steps must be run before release:

```bash
# 1. Build with CUDA 13.0, targeting Blackwell
./build.sh release -Dplain_cuda=true -Dnative_cuda=true

# 2. Run CUDA backend tests (skip if no GPU)
ninja -C build test && \
build/src/test/lc0_test --gtest_filter="Cuda*"

# 3. Verify kernel compilation for sm_121
grep -r "sm_121\|compute_121" build/meson-log.txt

# 4. Benchmark: run 1000 evaluations on fixed position
src/lc0 --benchmark --nodes=1000 --position=startpos
# Expect: avg eval time < 2ms on GB10 (typical for FP16)
```

- **Known failure mode**: If `network_cudnn.cc` fails to link with cuDNN, ensure `-Dcudnn=false` (cuDNN not available on GB10 yet).

---

### 7. **Performance Regression Testing**

- **Micro-benchmark suite**: `src/test/perftest.cc`
  - `PerfMovegen`: Generate all moves from startpos (10k iterations).
  - `PerfEval`: 10k forward passes on fixed model.
  - `PerfSearch`: 1000-node MCTS search, average nodes/sec.

- **Run**:
  ```bash
  ninja -C build perftest
  build/src/test/perftest --gtest_filter="*Eval*"
  ```

- **Regression policy**: If `nodes/sec` drops > 3% vs. baseline (last stable commit), CI alerts.

---

### 8. **Quality Gates**

| Gate | Trigger | Failure Action |
|------|---------|----------------|
| `meson test` (all) | `git push` | Block PR |
| Code coverage (core) | PR merges | Fail if < target |
| `clang-tidy` (new code) | PR | Fail if new warnings |
| ARM/AArch64 build | `./build.sh debug` | Fail if compilation errors |
| CUDA `sm_121` compile | `./build.sh release` | Fail if nvcc emits `-Woverloaded-virtual` or unknown arch |

---

> **Note for GB10 contributors**: Due to lack of automated CI, every PR touching CUDA or AArch64 must include a manual verification log (e.g., `ninja test` output, `nvidia-smi` output, eval timing) to be merged.
