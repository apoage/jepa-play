# RO02 native GPU libraries · 27 December 2026

**No host upgrade requested.** Keep the production driver and system toolkit
in place. For repeatable experiments, the useful provisioning job is a stable,
read-only CUDA 12.9 runtime directory for research jobs. The working components
currently live in a disposable package cache. Cache eviction can break reuse.

## What worked

Leased single-device checks passed on a 64 GiB CMP 170HX and one 24 GiB
RTX 3090. Both compiled an FP32 convolution, matrix product and reverse-mode
gradient. The scalar was 82944 and the gradients were finite. The second 3090
was visible but untested. These checks cover single-device execution only.

| Component | Observed working version |
|---|---|
| Host Linux x86-64, glibc, libstdc++ | glibc 2.43, libstdc++.so.6.0.35 |
| Host NVIDIA driver, libcuda and NVML | 610.57.04 |
| System nvcc and default ptxas | 12.4.131 |
| Job runtime libcudart and CUPTI | 12.9.79 |
| Job ptxas, NVRTC and nvJitLink | 12.9.86 |
| cuDNN | 9.24.0.43 |
| cuBLAS and cuBLASLt | 12.9.2.10 |
| cuFFT | 11.4.1.4 |
| cuSOLVER | 11.7.5.82 |
| cuSPARSE | 12.5.10.65 |
| NCCL and NVSHMEM | 2.30.7 and 3.7.2 |

These are observed versions. Minimum versions and multi-GPU communication
remain untested. JAX 0.11.0 with matching CUDA 12 plugin and PJRT reported
CUDA 12090. The repository pins JAX 0.12.2 in [pyproject.toml](../pyproject.toml).
Require a separate parity check before treating these runtimes as interchangeable.

## Job isolation

Follow [RO02 rules](../AGENTS.md#remote-training-on-ro02) and the live house
rules. Use the wrapper and its lease. Select an available device in PCI bus
order. Keep the driver libraries on the host. For a manually selected runtime,
put its ptxas directory first on PATH and its library directories first on
LD_LIBRARY_PATH inside the job only. Keep the original directory layout for
cuDNN engines and compiler support files. Avoid global loader or shell changes.

With default search paths the CMP process mapped both system libcudart
12.4.127 and the runtime libcudart, plus system cuSPARSE and nvJitLink.
After job-local selection, /proc/self/maps showed only the selected runtime
for those three components on both GPUs. Verify actual mappings after any
change. The toolkit version alone does not establish which libraries loaded.

## Acceptance check

Inside the allocated job set JAX_PLATFORMS=cuda and
XLA_PYTHON_CLIENT_PREALLOCATE=false. Record nvidia-smi, nvcc --version and
ptxas --version. Run the following in the selected JAX runtime.

```python
import jax
import jax.numpy as jnp

assert len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu"
print(jax.devices()[0].device_kind)
x = jnp.ones((2, 16, 16, 8), dtype=jnp.float32)
k = jnp.ones((3, 3, 8, 16), dtype=jnp.float32)

def loss(k):
    y = jax.lax.conv_general_dilated(
        x, k, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    return jnp.mean(y @ y.swapaxes(-1, -2))

value, grad = jax.jit(jax.value_and_grad(loss))(k)
assert float(value) == 82944 and bool(jnp.all(jnp.isfinite(grad)))
with open("/proc/self/maps") as maps:
    paths = {line.split()[-1] for line in maps if ".so" in line}
for path in sorted(paths):
    if any(token in path for token in ("/libcu", "/libnv", "/libnccl")):
        print(path)
```
