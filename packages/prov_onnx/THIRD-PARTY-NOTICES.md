# Third-party notices — `prov_onnx`

## ONNX Runtime C API headers (v1.30.0)

The files under `third_party/` are verbatim copies of the ONNX Runtime C API
headers from `microsoft/onnxruntime` tag `v1.30.0`:

- `third_party/onnxruntime_c_api.h`
- `third_party/onnxruntime_ep_c_api.h`
- `third_party/onnxruntime_error_code.h`
- `third_party/onnxruntime-LICENSE`

They are vendored solely so `onnx_shim.c` reads the exact `OrtApi` function-table
offsets and `OrtApiBase` layout for `ORT_API_VERSION == 30`. The ONNX Runtime
shared library itself is **not** shipped or embedded; it is loaded at runtime via
`dlopen` only when the host provides it.

ONNX Runtime is licensed under the MIT License (Copyright (c) Microsoft
Corporation); see `third_party/onnxruntime-LICENSE` for the full text.
