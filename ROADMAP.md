# Roadmap

Forward-looking plans for forecite, in planned execution order. Completed
versions live in [CHANGELOG.md](CHANGELOG.md); the authoritative
shipped-vs-pending status table is
[`plans/releases/README.md`](plans/releases/README.md), and each entry below
links its full plan doc there.

Near term: v2.6.0 shipped 2026-11-25 ([release record](plans/releases/v2.6.0.md)).
The next release is v2.7 production hardening ([plan 2.7](plans/releases/2.7.md)).

<details>
<summary><b>v2.x: Cloud runtime maturity &amp; production readiness</b></summary>

> <details>
> <summary><b>v2.6: Early stopping, dataset cache, byte encoding, and describe sampling</b></summary>
>
> - Describe lists every column at INFO, prints a random row sample (`--sample`/`-n`, `--char-limit`/`-cl`), and parses comma-separated or repeated `--column`
> - Preprocess leaves license filtering off by default and adds `--assign-id` dataset-wide row numbering
> - Byte-encoding op writes `pl.Binary` columns; dtype-aware tensor extractors and byte-length truncation read them
> - Shared Arrow IPC cache for columnar datasets, with a config-derived manifest, lifecycle logging, and a `cache` list/build/remove command
> - Engine-owned early stopping with repeatable per-metric specs, baseline modes and `align_to_best` selectors, auto-parent, and retroactive patience
> - Training and tracking speed-ups: NaN check on the logged loss scalar, H2D stream wait, incremental best-metric tags, ROUGE and BLEU at epoch boundaries
> - Local single-byte-level tokenizer and the RHAE recurrent hierarchical autoencoder
> - Modal training runs with `max_containers=1`
> - The Modal runtime tidy-up drafted as 2.6 was dissolved into the v2.5.0 consolidation
> - Status: shipped 2026-11-25 ([release record](plans/releases/v2.6.0.md))
>
> </details>
>
> <details>
> <summary><b>v2.7: Production deployment hardening</b></summary>
>
> - CI smoke tests (typecheck + tests per PR) with no Modal credentials
> - Central Modal image builder; pin deployed images via `[runtime.modal].image_tag`; deploy script + tag-based CI deploys
> - Secrets management: config carries secret *names* only, values never enter `config.toml`
> - `status` CLI command to follow spawned jobs by id, with dispatch retry on transient failure
> - Versioned data volumes; incremental preprocess runs over new raw partitions only
> - Opt-in scheduled retrain and web endpoints (severable cut point if the release slips)
> - Docs sweep and plan closeout
> - Status: not started
>
> </details>
>
> <details>
> <summary><b>v2.8: Distributed GPU training &amp; eval</b></summary>
>
> - Multi-GPU with one knob: `--gpus 2` locally, `train_gpu = "A10G:4"` on Modal
> - `world_size`/`rank` flow through `RunContext`; experiment files unchanged
> - DDP wrap with rank-0-only checkpoints, MLflow logging, and progress; epoch-boundary all-gather of metric stores
> - Single-process (`--gpus 1`) behaviour stays bit-for-bit identical
> - Status: not started; multi-node clusters are an explicit non-goal (v3.0 candidate)
>
> </details>
>
> <details>
> <summary><b>v2.9: Remote progress tracking</b></summary>
>
> - `Reporter` interface replaces the `progress=None` guards: spawned Modal runs batch progress updates and flush them to MLflow, so long detached train/eval runs are followable while executing
> - Status: plan file reconstructed after the original was lost (2026-06-05): review before executing
>
> </details>

</details>