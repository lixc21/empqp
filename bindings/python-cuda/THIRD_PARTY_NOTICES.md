# Third-Party Notices (`empqp-cuda`)

The original source code of `empqp-cuda` is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)**; see [`LICENSE`](LICENSE) for full terms.

## NVIDIA CUDA Toolkit Runtime (`cudart_static`)

Prebuilt `empqp-cuda` binary wheels statically link the NVIDIA CUDA Toolkit Runtime (`cudart_static`) from NVIDIA CUDA Toolkit 12.6.3 so that users do not need a matching host `libcudart` shared library installed.

- **Component:** NVIDIA CUDA Runtime static library (`cudart_static`)
- **Upstream Copyright:** Copyright (c) NVIDIA Corporation. All rights reserved.
- **License:** NVIDIA CUDA Toolkit End User License Agreement (EULA)
- **License URL:** <https://docs.nvidia.com/cuda/archive/12.6.3/eula/index.html>

Redistribution and use of prebuilt `empqp-cuda` binary wheels are subject to both `LICENSE` (for original `empqp-cuda` code) and the NVIDIA CUDA Toolkit EULA (for the statically linked NVIDIA runtime components).
