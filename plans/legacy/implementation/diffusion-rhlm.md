# Diffusion RHLM implementation contract

Status: ready to build. This file is the shared contract for the worker and
reviewer passes. Follow it exactly. Where this file says ASSUMPTION, implement
the stated choice and leave a short code comment naming it as an assumption.

## Goal

Add a diffusion variant of the RHLM autoencoder. Training keeps the normal
first pass (conditioned on a config time) to produce logits for the
cross-entropy loss, then runs a second forward pass where each cycle receives a
distorted version of the previous cycle's hidden state and predicts the
first-pass hidden as a denoising target. The summed MSE is returned as
`diffusion_loss`. Inference branches to a step-size-scaled denoising loop.

## Files to create (copy then rename)

Copy each source file, then rename. Do not modify the originals.

| Source | Target | Renames |
| --- | --- | --- |
| `src/models/rhlm_shape.py` | `src/models/diffusion_rhlm_shape.py` | `output_shape_for` -> `diffusion_output_shape_for` |
| `src/models/rhlm_tokenizer.py` | `src/models/diffusion_rhlm_tokenizer.py` | class `RHLMTokenizer` -> `DiffusionRHLMTokenizer` |
| `src/models/rhlm.py` | `src/models/diffusion_rhlm.py` | `RHLMConfig` -> `DiffusionRHLMConfig`; class `RH_LM` -> `DiffusionRHLM` |
| `src/training/strategies/text_sequence.py` | `src/training/strategies/inner_diffusion_text_sequence.py` | class `TextSequenceStrategy` -> `InnerDiffusionTextSequenceStrategy` |
| `src/config/experiments/rhlm.py` | `src/config/experiments/diffusion_rhlm.py` | imports, model, strategy, `experiment_name = "diffusion-rhlm"` |
| `src/config/experiment_configs/rhlm.py` | `src/config/experiment_configs/diffusion_rhlm.py` | imports, model config |

`src/config/experiment_configs/*` is gitignored except `__init__.py`, so the
copied config file is local-only. That is expected.

## Model config additions

`DiffusionRHLMConfig` keeps every existing field and adds:

```
n_steps: PositiveInt
t_first: int | None = None            # resolves to n_steps - 1
time_schedule: Literal["linear", "cosine"] = "cosine"
n_sampling_steps: PositiveInt | None = None   # resolves to n_steps
sampling_schedule: Literal["linear", "cosine"] = "cosine"
sampling_eta: float = 0.0
```

`Output` keeps `logits` and gains `diffusion_loss: Tensor | None = None`.

Time index convention: `0` is clean, `n_steps - 1` is maximum noise. The
first-pass time `t_first` is the highest step distance.

## Noise schedule

Add a helper that builds `alpha_bar` of shape `(n_steps,)`, monotone falling
from 1 at index 0. Register it as a buffer so it follows the module device.

Cosine (Nichol/Dhariwal): with `s = 0.008`,
`f(t) = cos(((t / (n_steps - 1)) + s) / (1 + s) * pi / 2) ** 2`,
`alpha_bar = f / f[0]`.
Linear: `alpha_bar[t] = 1 - t / (n_steps - 1)`.
Clamp to `[1e-8, 1.0]`.

Distortion (DDPM forward): `x_t = sqrt(alpha_bar[t]) * x + sqrt(1 - alpha_bar[t]) * eps`,
`eps ~ N(0, I)` with `torch.randn_like(x)`.

## Time embeddings

Each cycle has its own embedding table:
`nn.ModuleList([nn.Embedding(n_steps, d_model)])` of length `n_cycles`, one for
the encoder and one for the decoder. For cycle `i`, `time_emb = table[i](times[i])`
has shape `(d_model,)` and is added to that cycle's hidden state inside
`EncoderBlock.transform` and `DecoderBlock.forward` via a new optional
`time_emb` argument. Broadcasting over the batch and block axes is fine.

## `forward` dispatch

The caller-visible method is only a branch, per the user:

```
def forward(self, batch, times=None, step_sizes=None) -> Output:
    if self.training:
        return self._train_forward(batch, times)
    return self._inference_forward(batch, step_sizes=step_sizes)

def _train_forward(self, batch, times) -> Output: ...
def _inference_forward(self, batch, step_sizes=None) -> Output: ...
```

`times` is a long tensor of shape `(n_cycles,)` on the model device, one value
per cycle. `forward` keeps `batch` as its first argument so the `Model`
protocol and `tests/test_batch_conformance.py` stay satisfied.

## Training: encoder

Split the current `_encode` into a cycle-order core so the per-cycle states are
available as targets:

```
def _encode_cycles(self, x, mask=None, times=None, cross_inputs=None) -> list[Tensor]
```

- Returns one top-level hidden per cycle in cycle order, `[H_0, ..., H_{n-1}]`.
- `times=None` keeps the old no-time behavior.
- `cross_inputs`, when given, is a list of length `n_cycles`; cycle `i > 0`
  uses `cross_inputs[i]` as its cross-attention context instead of the running
  `emb[-1]`. `cross_inputs[0]` is ignored; cycle 0 reads `x` directly.
- `_encode(self, x, mask=None)` wraps it and returns `list(reversed(states))`
  for decode compatibility.

First pass: `targets = self._encode_cycles(x, mask, times=[t_first] * n)`.
`logits = self.decode(list(reversed(targets)))`, using the first-pass decode.

Second pass (teacher-forced, inputs only):

```
distorted_x = self._distort(x, times[0])
cross[i] = self._distort(targets[i - 1].detach(), times[i - 1])  for i in 1..n-1
preds = self._encode_cycles(distorted_x, mask, times=times, cross_inputs=cross)
enc_loss = sum(F.mse_loss(preds[i], targets[i].detach()) for i in range(n))
```

ASSET: the target is detached so the diffusion loss trains the denoiser, not
the first pass. The first pass is trained by the cross-entropy loss.

Targets are the matching first-pass hidden `H_i`; they are never distorted.
Cycle 0's second-pass input is the distorted embedded token sequence.

## Training: decoder

Mirror the encoder with the same forward/distort/forward pattern. Add a
cycle-order core for `decoder_cycles` that returns per-cycle decoder states and
accepts `times` and `cross_inputs`. The first pass produces the decoder
targets and the logits. The second pass distorts the previous decoder state to
form each cycle input and predicts the matching first-pass decoder target. Sum
the MSE into `dec_loss`. `diffusion_loss = enc_loss + dec_loss`.

## Inference: conditional DDIM

`sampling_eta = 0` gives deterministic DDIM. Build a strided timestep
subsequence of length `n_sampling_steps` from `n_steps - 1` down to `0`
(include both endpoints, unique, descending). `step_sizes` overrides the
subsequence when supplied.

Denoising variable: the token-level embedded sequence `x`. Seed with
`x_T = sqrt(alpha_bar[t0]) * x + sqrt(1 - alpha_bar[t0]) * randn_like(x)`.

For each consecutive pair `(t, t_prev)` in the schedule, run the second-pass
encoder chain with the current `x_t` as cycle 0 input and per-cycle times set
to `t`, take the model's clean estimate `x0_hat`, then apply

```
x_{t_prev} = sqrt(alpha_bar[t_prev]) * x0_hat
           + sqrt(1 - alpha_bar[t_prev]) * (x_t - sqrt(alpha_bar[t]) * x0_hat)
             / sqrt(1 - alpha_bar[t])
```

After the loop, decode the result to logits. ASSUMPTION: the clean estimate is
the final per-cycle hidden from the denoising chain, decoded through the
decoder with the current schedule time. Keep the estimate selection in one
small helper and document it; the reviewer must confirm it is consistent.

`n_sampling_steps` on the model config is the default; the strategy may
override it at runtime.

## Strategy

`inner_diffusion_text_sequence.py`:

- `DiffusionStrategyConfig(StrategyConfig)` adds `time_low: int = 1`,
  `time_high: int | None = None` (resolves to `model.cfg.n_steps - 1`),
  `time_sampler: Literal["uniform", "cosine_weighted"] = "uniform"`, and
  `n_sampling_steps: int | None = None`. The base `StrategyConfig` forbids
  extra fields, so the subclass is required.
- `InnerDiffusionTextSequenceStrategy` inherits the existing text strategy.
- `_sample_times()` returns a `(n_cycles,)` long tensor on device, one
  independent sample per cycle from `[time_low, time_high]`, using
  `time_sampler`. `uniform` draws uniform integers. `cosine_weighted` weights
  larger times by the cosine schedule slope.
- `training_step`: `times = self._sample_times()`; `out = self.model.forward(batch, times)`;
  `loss = self.loss_fn(out, batch)`; add `out.diffusion_loss` when present;
  then the existing accumulation/backward/optimizer logic. Log
  `diffusion_loss` as its own scalar.
- `validation_step`: `self.model.eval()` selects the inference path. Build
  the sampling override from `n_sampling_steps` when set and call
  `self.model.forward(batch, step_sizes=...)`. Keep the existing validation
  metrics and log the diffusion term when present.

## Wiring and registration

- Run the build helper so `src/models/__init__.py` exports `DiffusionRHLM`.
  From the repo root try `PYTHONPATH=src python -m utils.build_helper`, then
  confirm the generated block lists `DiffusionRHLM`.
- Add `InnerDiffusionTextSequenceStrategy` (and `DiffusionStrategyConfig`) to
  the manual imports in `src/training/strategies/__init__.py`.
- Add `"diffusion_rhlm.py"` to `MIGRATED` in `tests/test_batch_conformance.py`.
  Do not add a pytest function; the model smoke test lives in `__main__`.
- `config/experiments/diffusion_rhlm.py` imports the copied config, builds
  `DiffusionRHLM`, `CrossEntropyLoss`, `TextAutoencoderTracker`, and
  `InnerDiffusionTextSequenceStrategy` with `DiffusionStrategyConfig`, and
  sets `experiment_name = "diffusion-rhlm"`. Dataset, optimizer, scheduler,
  windows, and batch sizes stay as in the RHLM experiment.

## Model `__main__` smoke test

Append an `if __name__ == "__main__":` block to `diffusion_rhlm.py` that
builds a tiny CPU model (`n_cycles=2`, `block_widths=[2, 2]`, `d_model=16`,
`n_steps=8`, layers of `["GRU", "T"]`), runs `_train_forward` with a random
`times`, checks `logits` shape and that `diffusion_loss` is finite, then runs
`_inference_forward` and checks the logits shape. The user does not need it
wired into pytest.

## Constraints

- `mamba_ssm` is not installed. The smoke test must use `GRU`/`T` layers only,
  and any run needs a stub `mamba_ssm` module on `PYTHONPATH`. Do not add a
  hard dependency on mamba for the test path.
- No em dashes in files or comments. Straight quotes.
- Keep the originals untouched; this variant is additive.
- Success means the training forward returns finite `diffusion_loss` and
  correctly shaped logits, the strategy sums both losses before backward, the
  inference path returns correctly shaped logits, and `DiffusionRHLM` is
  importable from `models`.
