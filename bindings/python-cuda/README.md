# empqp-cuda

Prebuilt NVIDIA CUDA native library (`libempqp_cuda`) for the [`empqp`](https://pypi.org/project/empqp/) Python package.

## Installation

Install together with `empqp` via the `cuda` extra (installs `empqp-cuda` automatically on Linux `x86_64` and Windows `x86_64`):

```bash
pip install "empqp[cuda]"
# Or with PyTorch for differentiable GPU QP layers:
pip install "empqp[torch,cuda]"
```

Once installed, `empqp` discovers `empqp_cuda` automatically and verifies that its version matches `empqp`:

```python
import empqp
print("CUDA available:", empqp.is_cuda_available())
```

## Requirements & Architecture Coverage

- **Platforms:** Linux `x86_64` (`manylinux_2_28`) or Windows `x86_64`, Python 3.10+.
- **GPU architectures:** Prebuilt wheels compiled with CUDA Toolkit 12.6.3 include native SASS for `sm_75` (Turing), `sm_80`/`sm_86` (Ampere), `sm_89` (Ada), and `sm_90` (Hopper), plus forward-compatible `compute_75` PTX JIT for newer GPUs (including Blackwell; native Blackwell `sm_100`/`sm_120` SASS requires building from source with CUDA >= 12.8).
- **Driver:** A compatible NVIDIA GPU driver is required (`cudart_static` is statically linked, so no host `libcudart` shared library is needed).

## License & Third-Party Notice

Original `empqp-cuda` source code is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** (see `LICENSE`). Prebuilt binary wheels statically link the NVIDIA CUDA Toolkit Runtime (`cudart_static`), redistributed under the NVIDIA CUDA Toolkit EULA (see `THIRD_PARTY_NOTICES.md`).
