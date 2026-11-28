# Compute dtype policy

Promoted from the v2.4.0 compute-dtype proposal (plans/legacy/releases/v2.4.0 and
v2.4.1.md). This is the standing rule for any new dtype work.

- Dtypes are explicit end to end. No GradScaler anywhere in the training
  loop; fp16 ships with a warning, not an error, so it is offered but not
  recommended.
- The compute dtype is declared per experiment in a `NumericsConfig`
  (`config/numerics.py`), which also owns the fp32 precision and reduced
  precision reduction controls. `BaseStrategy` applies the process-global
  flags; experiments read `numerics.torch_dtype` for model and tracker
  construction.
- The precision and reduction fields default to `None`, meaning "leave
  torch's default in place": `apply` skips those setters. A concrete value
  opts the run into a non-default numeric contract. Only the fine-grained
  `torch.backends.*.fp32_precision` API is used; the legacy
  `torch.set_float32_matmul_precision` is not called, because mixing the two
  APIs triggers torch's mixed-API warning.
- `cudnn_fp32_precision` is applied before `cudnn_conv_fp32_precision`, so a
  conv-specific value overrides the all-ops value for conv. A conv value that
  differs from the all-ops value logs a warning, as does an IEEE all-ops
  value with a TF32 conv value (the conv ops stay TF32).
- Autocast is off by default. Strategies wrap their forward, loss, and any
  showcase generation in `numerics_context()`, which yields an explicitly
  autocast-disabled region when `autocast=False`. An experiment can set
  `autocast=True` to autocast to `autocast_dtype`, independent of the compute
  `dtype`; backward runs
  outside the region. `autocast_dtype="fp16"` warns because there is no
  GradScaler, and an autocast dtype that matches the compute dtype warns
  because autocast is likely a no-op.
- Params and big tensors (db buffer, stage-2 pool gather) live in the
  compute dtype; small, numerics-sensitive tensors (stage-1 top-k score
  matrix, the CLaRa softmax/log-mask loop) stay fp32. The log(mask + 1e-6)
  trick underflows in fp16 and loses too much in bf16.
- Unset precision fields are logged as MLflow params with the value
  `TORCH DEFAULT`, and `runtime.torch_version` is logged alongside them so
  the defaults resolve against a concrete torch build.
- Experiments not yet migrated to `NumericsConfig` still build from
  `RunContext.dtype`: train defaults it to bf16 and eval leaves it at fp32.
  A migrated experiment uses its declared dtype in eval too, so a resumed run
  keeps the original numerics. The `--dtype` CLI flag is gone; edit the
  experiment's `NumericsConfig` instead. Storing dtype in the checkpoint
  payload stays rejected.
