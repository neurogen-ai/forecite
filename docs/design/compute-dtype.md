# Compute dtype policy

Promoted from the v2.4.0 compute-dtype proposal (plans/releases/v2.4.0 and
v2.4.1.md). This is the standing rule for any new dtype work.

- Dtypes are explicit end to end. No autocast, no GradScaler anywhere in the
  training loop. Revisit only via a new proposal that asks for fp16
  training in earnest.
- The compute dtype is declared per experiment in a `NumericsConfig`
  (`config/numerics.py`), alongside the float32 matmul precision and
  `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`.
  `BaseStrategy` applies the process-global flags; experiments read
  `numerics.torch_dtype` for model and tracker construction.
- Params and big tensors (db buffer, stage-2 pool gather) live in the
  compute dtype; small, numerics-sensitive tensors (stage-1 top-k score
  matrix, the CLaRa softmax/log-mask loop) stay fp32. The log(mask + 1e-6)
  trick underflows in fp16 and loses too much in bf16.
- fp16 ships with a warning, not an error: the strategy has no GradScaler,
  so fp16 is offered but not recommended.
- Experiments not yet migrated to `NumericsConfig` still build from
  `RunContext.dtype`: train defaults it to bf16 and eval leaves it at fp32.
  A migrated experiment uses its declared dtype in eval too, so a resumed run
  keeps the original numerics. The `--dtype` CLI flag is gone; edit the
  experiment's `NumericsConfig` instead. Storing dtype in the checkpoint
  payload stays rejected.
