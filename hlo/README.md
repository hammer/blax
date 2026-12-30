# Run a blax graph on XLA

This branch is a [Levanter port experiment](https://github.com/marin-community/marin-logbooks/issues/230) based on [upstream blax](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/README.md). It adds an optional Blood emitter and keeps the Metal path. Blood traces and differentiates the graph, then generates [StableHLO](https://openxla.org/stablehlo/spec). A small Python host uses the PJRT client in jaxlib to compile a trusted local module and run it. The host does not reconstruct the model in JAX.

## Try one projection

Start at the repository root with [Blood 0.0.24](https://github.com/anomalyco/blood/releases/tag/v0.0.24), Clang 18 and uv. Use Python 3.12. Keep the jaxlib version fixed because the client API and textual IR can change.

```sh
blood pkg fetch
blood check
blood test stablehlo_tests.blood
out=$(mktemp -d)
blood build hlo.main -o "$out/export"
"$out/export" "$out"
JAX_PLATFORMS=cpu uv run --no-project --python 3.12 --with 'jax[cpu]==0.11.1' python - "$out" <<'PY'
from pathlib import Path
import sys
import jax
import jax.numpy as jnp

device = jax.devices("cpu")[0]
module = (Path(sys.argv[1]) / "bf16.mlir").read_text()
run = device.client.compile_and_load(module, [device])
args = [jnp.ones(8), jnp.eye(3, 8), jnp.ones((4, 8)), jnp.zeros((4, 3))]
norm, projected, loss, *grads = run.execute(args)
print(projected, float(loss), [g.shape for g in grads])
PY
```

## What is implemented

- [`Graph.stablehlo`](../stablehlo.blood) emits a static, single-device graph. Array and scalar inputs, outputs and non-dot arithmetic use FP32. `DotType.BF16` converts each dot's inputs to BF16, requests a BF16 result and widens it to FP32. It applies to backward dots too. The backend chooses its internal accumulation strategy. `DotType.BF16ToF32` requests BF16 inputs with an FP32 result. There is no general dtype inference.
- Arithmetic, exp, log, sqrt, tanh, reduction by sum or maximum, less-than, selection, splat constants, transpose, reshape, broadcasting and matrix multiplication cover the examples. Unsupported nodes raise `HloError.Unsupported`. Avoid applying algebraic rewrites across precision boundaries. This subset targets ordinary finite inputs.
- [`Graph.masked_fold_hlo`](../stablehlo.blood) lowers a step with k outputs and matching first k inputs. It carries those values through a fixed number of iterations. Stack the remaining per-step arguments on a new leading axis, then append a boolean mask of that length. A false element skips the update. The module contains a loop and a runtime branch. Differentiate the step before emitting the fold. There is no general reverse-mode differentiation through the loop.
- [`Graph.weighted_mean_hlo`](../stablehlo.blood) takes a local graph with a nonnegative scalar weight as its first output. It sums weights and weighted means over one group of replicas. It returns the total weight and one global mean per remaining output. If all weights are zero, finite local values give zero. Use this for ordinary dense gradients. It assumes identically shaped buffers, the same order of collectives on each device and no divergence between replicas.
- [`Graph.global_bf16_hlo`](../stablehlo.blood) is a separate experiment for one terminal projection gradient. It requires the first output to be the same scalar sum node used to normalize the loss and its gradients. It replaces that count with the all-reduced count before use, requests an FP32 result from the weight-gradient dot, then either rounds once after summing the partial gradients (`AfterSum`) or keeps the FP32 sum (`KeepFP32`). It targets one full batch. It deliberately differs from weighting local means.
- [`hlo.main`](main.blood) creates two single-step diagnostics, six masked training programs, four replicated steps and a Snowball output-head replay. The diagnostic returns the normalized input, projection, mean square loss and its four gradients. The fold arguments are normalization scale, projection weights, running loss sum, input batches, targets and mask. It returns both updated parameters and the running sum.

See [the research record](https://github.com/marin-community/marin-logbooks/issues/230) for the comparison with Levanter, including the frozen fixture. Blood 0.0.24 needs a Mac to link the original Metal tests. The host uses jaxlib. There is no native PJRT binding or mesh partitioning. NVIDIA and TPU execution remain unverified.
