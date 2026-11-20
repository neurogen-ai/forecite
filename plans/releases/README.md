# Plans

Forward-looking release plans live here, one file per version. Completed plans
move to `archive/` untouched. Ops guides belong in `docs/`.

## Numbering convention

Plan numbers match release versions. Minor releases may contain multiple
independent refactors only if they ship together; otherwise each gets its own
number. Patch releases (x.y.z) are reserved for fixes with no user-visible
contract change.

## Active plans

| Plan | Title | Status |
|------|-------|--------|
| [2.1](2.1.md) | Clean pipeline refactor: ordered step specs, per-column intensity controls, nested CLI | implemented (T0–T5); pending one manual `--runtime modal` dry run |
| [2.3](2.3.md) | Retrieval-forecast model, vector store dataset, experiment config | implemented (spec written retroactively) |
| [2.3.1](2.3.1.md) | MLflow logging fixes: train_ids feed, latched empty-store warning, eval tracking-URI order, tracking logger.exception swaps | folded into 2.4.0 (the implementing branches are cut on top of the 2.4.0 work); scope note in [v2.4.0 and v2.4.1.md](v2.4.0%20and%20v2.4.1.md) |
| [2.4](v2.4.0%20and%20v2.4.1.md) | Expanded query search strategy: candidate pool selection (nearest/random/mixed), independent corpus scope, compute dtype plumbing | ratified 2026-09-06; release doc written, candidate-strategy build outstanding |
| [2.4.2](v2.4.2.md) | Id-feed and tracking-store fixes: train_ids feed with NaN guard, latched empty-store warning | ratified 2026-09-07; synchronous-logging item struck 2026-09-09 (hang reproduced with it); owner venv suite + smoke test pending |
| [2.4.3](v2.4.3.md) | Candidate-strategy Gumbel sampling: on-device noise draw (random/mixed search speed), backend-only GUMBEL_TAU smoothing constant | implemented 2026-09-08; owner vetting pending, tau not config-exposed |
| [2.4.4](v2.4.4.md) | Preprocess embed/tokenise step execution restored; multi-column embed literal-alias fix | implemented 2026-09-09; regeneration of prior embed:/tokenise: datasets required |
| [2.5.0](v2.5.0.md) | CLI launch speed (lazy heavy imports, torch-free modal client paths) + experiment config refactor (family build helper, loader dedup, run seed, run-RNG gumbel draw, full-graph param logging, gumbel_tau, per-experiment config files) + tune app/grid sweeps (was v2.6a) + best-metric logging (was v2.6b) + model research line (B2/B3, RH_LM + inference encoder, RHLM classifier, EmbeddedTransformerClass, diffusion RHLM) + text-sequence training stack + MLflow auth (password + Cloudflare Access) + Modal runtime hardening (config-in-payload, volume single-sourcing, deploy helper, torch.compile, cross-version pickle and secret-spec fixes) + preprocess local model registry + C–G prune | ratified 2026-09-16; **posthumous record written 2026-09-17, extended 2026-11-20**: folds in the tune app + grid sweeps (was v2.6a), best-metric logging (was v2.6b), the model research line, the text-sequence training stack, the training-loop fixes, MLflow auth, the Modal runtime hardening, and the C–G prune; the Modal runtime tidy-up drafted as 2.6 is dissolved ([consolidation plan](plans/v2.5.0-consolidation.md)); lazy imports implemented: `import main` 7.44s → ~0.14s wall, torch-free Modal client path, both pinned by `tests/test_cli_import_weight.py` |
| [2.6](2.6.md) | Modal runtime tidy-up: logging cut to dispatch boundaries, wrapper inlining, single-sourced volume labels, one EVAL-naming owner, asserts to explicit raises; also carries the preprocess id-skip resume slice (proposal v2.11), the eval-compile/tokenise-path fixes from the 2026-09 audit, and Gumbel random-selection knobs (random proportion + tau; subsumes the rejected v2.10 random-share proposal) | drafted; not started |
| [2.6a](implementation/v2.6a.md) | tune app + grid sweeps over experiment config values | implemented; [implementation plan](implementation/v2.6a.md); the eval/resume config limitation (tuned values do not survive eval and resume rebuilds) is recorded in docs/apps.md |
| [2.7](2.7.md) | Production deployment hardening | not started |
| [2.8](2.8.md) | Distributed GPU training/eval | not started |
| [2.9](2.9.md) | Remote progress tracking for cloud runs | reconstructed after file loss; review before executing |

> **Rectification note (2026-09-17).** A filename renumber had left the
> drafted-plan files' internal "Plan X" headers one number behind (the file
> named 2.6.md still said "Plan 2.5", and so on down the line). All headers,
> cross-references, implementation-doc titles, and closeout branch names now
> match the filenames. The stale drafted-2.2 row is folded into the 2.5.0 row
> (the 2.2 doc was renamed to 2.5.0.md and its work shipped in that release).

## Archive

Shipped plans are in [`archive/`](archive/): 1.0 through 1.4, the 2.0 design
and implementation plans, the alternative-architecture proposal, and the
HuggingFace-backbone change overview.
