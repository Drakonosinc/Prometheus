# Third-Party Licenses and Attributions

This repository includes modified upstream code and patches targeting third-party open-source projects. All original copyright notices and license terms remain intact below.

---

## 1. `ggml-org/llama.cpp`

- **Repository:** https://github.com/ggml-org/llama.cpp
- **Components in Prometheus:**
  - `core/llama_iouring_integration.patch` targets `ggml-org/llama.cpp` commit `0afb805b1` (`common/common.cpp`, `src/CMakeLists.txt`, `src/llama-context.cpp`, `src/llama-mmap.cpp`, `src/llama-model-loader.cpp`, `src/llama-model.cpp`).
  - `core/` and `tools/` integration patches extend `llama.cpp` and `ggml` runtime interfaces.
- **License:** MIT License

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. PrismML `llama.cpp` Fork (`origin/prism`)

- **Role in Prometheus:** Upstream base commit (`origin/prism` commit `d12ca13bb9f2136c8e03bfceccf20b06d115fc52`) targeted by the Branch A ternary (`PQ2_0` / `PTQ1_0`) optimization and profiling patches in `tools/` (`a4a_ext_sgemm_fusion.patch`, `a4b_tinyblas_ptq1_avx.patch`, `a4b_cpu_gdn_replay.patch`, `a4b_ts0_profiler.patch`).
- **License:** Derivative of `ggml-org/llama.cpp` (MIT License).
