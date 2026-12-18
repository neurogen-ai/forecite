# Test design

This document defines how the suite is organised and what a good test looks
like. It replaces the per-symbol, per-ticket style that grew the suite to 115
files and 1,618 test functions.

The goal is fewer, larger tests that drive a module through its public surface
and assert observable behaviour. A test should describe a contract, not a line
of implementation.

## The problem we are fixing

Measured on the pre-refactor suite:

- 1618 test functions across 115 files, 32k lines of test code for 35k lines of
  source.
- 306 functions assert nothing, 426 assert one thing.
- Only 61 `parametrize` decorators, so permutations are written out by hand.
- 576 local fake and helper definitions, with the same three fakes copied
  between files.
- Six files for the text-sequence dataset, eight for image, six for Modal.
- Large modules with no behavioural test: losses, samplers, formaters, most
  trackers, and the models.

The suite runs clean in about 60 seconds. Runtime is not the problem. The
problem is that a reader cannot tell what a file owns, and a change to one
behaviour requires editing five near-identical tests.

## Test tiers

Every test belongs to one tier. Put it in the right one instead of adding
another file.

### 1. Context suites

One file per bounded context. Drive the module's public entry point end to end
against fakes at the process boundary. Assert return values, written files,
and recorded calls on the boundary objects. Use these for established,
stable modules: engine, preprocess pipeline, sources, image resolve, runtime
dispatch, CLI apps.

A context suite may cover several small modules when they only make sense
together. The image build context is one behaviour even though it touches
`source.py`, `dockerfile.py`, `manifest.py`, and `context.py`.

### 2. Module behaviour suites

One file per source module or small sub-module. Scenario tables over inputs
and expected outputs. This replaces the per-branch test sprawl. The module is
a black box: import public names, call public methods, assert public results.

### 3. Pure tables

Parsers, validators, and numeric functions become parametrized input/output
tables. One test function can cover twenty rows. `parse_metric_spec`, the
preprocess op parser, image config validation, and loss math belong here.

### 4. Pins

Packaging, wheel contents, release workflows, and import weight are structural
pins. Keep them separate under `tests/pins/` and leave them alone. They exist
to catch distribution drift, not to test module behaviour.

## Black-box rules

- Import public names only. Do not import private helpers such as
  `_run_byte_encoding`. If a private helper needs direct tests, expose a
  public seam or test it through its caller.
- Assert observable results: return values, raised exceptions, files written,
  and calls recorded on a fake boundary.
- Do not assert private attributes, internal counters, or call order that is
  not part of the contract. Call order is valid only when the order is the
  contract, for example checkpoint before eval.
- A test may inspect a real MLflow local store or a temp directory. It must not
  reach a network service.
- Fakes live in `tests/support/` when two suites need them. A single-suite fake
  may stay in that suite's file. Name support modules by owner, for example
  `tests/support/mlflow_fakes.py`, to avoid parallel edits.

## Tables over repetition

If two tests differ only by input and expected output, they are one
parametrized test. Use ids that name the scenario.

```python
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        pytest.param("val_loss", EarlyStopRule(...), id="defaults"),
        pytest.param("val_loss:t=0.2,p=3", EarlyStopRule(...), id="short-keys"),
        pytest.param(" val_loss : t = 0.2 ", EarlyStopRule(...), id="whitespace"),
    ],
)
def test_metric_spec_parses(spec: str, expected: EarlyStopRule) -> None:
    assert parse_metric_spec(spec, ...) == expected
```

Do not fold a named regression into an anonymous table. If a test exists
because a specific incident broke a specific run, keep it named and cite the
behaviour it protects.

## What a module suite contains

A good module suite usually has four kinds of cases:

1. Happy path. One representative call with the full expected output.
2. Scenario matrix. A table over the meaningful input axes.
3. Boundaries. Empty input, missing optional data, single row, limit values.
4. Failures. Each documented exception with its message and the condition that
   raises it.

The matrix is where most old tests should land. Boundaries and failures stay
explicit so a failure names the broken rule.

## Layout

Tests mirror the source packages. Keep file names unique across directories
because test modules are imported as packages under `tests/`.

```text
tests/
  support/
  training/
    test_engine.py
    test_early_stop.py
    test_strategies.py
    test_strategies_text.py
    test_tracking.py
    test_checkpointing.py
    test_resume.py
    test_losses.py
    test_pipeline.py
  data/
    test_datasets_text_sequence.py
    test_datasets_text_scalar.py
    test_datasets_ipc_cache.py
    test_datasets_truncation.py
    test_sources.py
    test_preprocess.py
    test_preprocess_cache.py
    test_preprocess_cli.py
    test_preprocess_cli_e2e.py
    test_preprocess_filters.py
    test_preprocess_list_ops.py
    test_preprocess_ops.py
    test_preprocess_text_ops.py
    test_embeddings.py
    test_tokenisers.py
  config/
    test_resolution.py
    test_experiment_configs.py
    test_tune_spec.py
  image/
    test_plan_resolve.py
    test_context.py
    test_wheels.py
    test_app.py
  runtime/
    test_dispatch.py
    test_modal.py
    test_mlflow_auth.py
    test_run_lifecycle.py
  apps/
    test_cli_train_eval.py
    test_cli_project.py
    test_cli_tune.py
  pins/
    test_packaging.py
    test_release.py
```

Deferred targets from the earlier layout: `tests/project/test_project.py`,
`tests/training/test_optimizers_schedulers.py`, `tests/data/test_samplers.py`,
`tests/data/test_formaters.py`, and dedicated CLI files for cache and image.
Those behaviours currently live in the nearest module suite.

Six root-level files remain outside this layout:
`test_auto_batch.py`, `test_model_batch_conformance.py`, `test_nan_inspector.py`,
`test_param_count.py`, `test_rhlm_shape.py`, and `test_rhlm_tokenizer.py`.
They are small, stable, and owned by no module directory yet.

## Grouping inside a file

Use plain classes to group related scenarios when a file covers more than one
capability. Classes are labels, not shared state.

```python
class TestReferenceSearch:
    def test_merges_predicates(self) -> None: ...
    def test_dedupes_runs(self) -> None: ...

class TestBaselineModes:
    @pytest.mark.parametrize(...)
    def test_baseline_for_mode(self, ...) -> None: ...
```

Do not use `unittest.TestCase`. Do not put state on the class that a later test
depends on.

## Fixtures and isolation

- Use function-scoped fixtures by default. Use `tmp_path` for files and a temp
  SQLite URI for MLflow.
- Never rely on another test's side effects or ordering.
- Keep the existing autouse isolation fixtures in `tests/conftest.py`:
  Rich color, project override, MLflow run, cache root.
- A fixture that builds a domain object belongs in `tests/support/builders.py`
  or the suite that owns the object, not in the global conftest.
- Prefer explicit constructor calls in the test or a small named builder over
  a deep fixture graph. A reader should see the input in the test.

## Coverage preservation

Consolidation must not lose behaviour. For every old test removed:

- Identify the behaviour it protects.
- Map it to the new test or table row that protects the same behaviour.
- Keep the old test if no new case protects it, even if that leaves a named
  test beside the table.
- Do not delete an assertion because the new happy path happens to pass.

The suite should gain coverage, not lose it. When in doubt, keep the case and
add it as a table row with a descriptive id.

## Validation

- A module suite must pass on its own:
  `python -m pytest tests/<area>/test_<module>.py -q`.
- Run the full suite before a context wave lands. The budget is two minutes on
  a developer machine.
- New end-to-end tests use `tmp_path`, local runtime, and fake MLflow. No
  network, no Modal, no S3.
- Do not add sleep-based tests or tests that depend on wall-clock timing beyond
  an existing contract.

## Production code is out of scope

Test refactors do not change `src/`. If a test reveals a bug, write the test
that exposes it, mark it `xfail` with the reason, and report it. Fixing the bug
is a separate change.

## Known gaps

These modules have no behavioural suite and should get one in a later wave:

- `data/samplers/*`
- `data/formaters/*`
- `training/tracking/ordinal_regression_tracker.py`
- `training/tracking/heteroscadastic_regression_tracker.py`
- `utils/registry.py`, `utils/export_parquet.py`, `utils/plusN_iterator.py`
- `image/identity.py`, `image/build.py`, `image/manifest.py`

Model forward contracts are deliberately deferred: they are expensive on CPU
and belong in a separate model-conformance wave.

Losses are in scope now. `training/losses/*` gets numeric input/output tables
for every shipped loss, including reduction, `ignore_index`, empty batch, NaN
propagation, and gradient flow.

## Current state

After the first consolidation pass the suite is 40 files and about 1,380 test
functions, with 181 parametrized tables. The full suite runs in about one
minute.

Known residuals from that pass:

- Shared builders and MLflow fakes are still repeated across suites. The next
  support pass should add `tests/support/builders.py` and
  `tests/support/mlflow_fakes.py` and migrate the duplicates.
- The Modal suite skips without the optional `modal` dependency, so it has no
  signal in the default environment. Either add it to the dev group or keep a
  stub package for tests.
- `training/test_tracking.py` and `runtime/test_modal.py` still reach a few
  private seams. Each needs a small public seam rather than more private
  patching.
- The project library suite and the separate cache and image CLI suites are
  deferred; their behaviours currently live in the nearest module suite.

## Migration rule

Delete a file only after its behaviour is represented in the new suite and the
old file passes no test that the new suite does not. Module-scoped commits:
one commit per module or bounded context, with the old files removed in the
same commit that adds the replacement.
