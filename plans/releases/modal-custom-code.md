# Neurogen 0.x proposal: custom code on Modal images

Status: proposed. Depends on 0.1.0. This doc presents a recommended shape plus
the alternatives and tradeoffs, so the owner can decide before implementation.
No security guardrails are included by owner decision (D14).

## 1. Goal

Let a user project with custom models, datasets, strategies, and tokenisers run
on Modal, not just builtins. In 0.1 the project resolves locally by direct
import, but `neurogen deploy` ships a builtin-only image. In 0.2 the deploy path
also packages and installs the project.

## 2. Starting point after 0.1

- The project is a real importable package with a `pyproject.toml` and a
  `neurogen.toml` marker.
- The CLI resolves the project root and imports experiments as
  `<package>.experiments.<name>`.
- `neurogen deploy` builds the neurogen wheel locally and deploys a shim app
  that installs that wheel plus pinned torch.
- No user project or project dependency reaches the container.

## 3. Recommended shape

Ship the project as a locally built wheel, install it into the image after the
neurogen wheel, and resolve its dependencies from the project's lock file.

Concretely:

1. `neurogen deploy` builds two wheels: `neurogen` and the user project.
2. Dependencies come from the project lock file (`uv.lock` if present,
   otherwise a generated `requirements.txt` from the project `pyproject.toml`).
3. The image installs, in order: base, pinned torch, project dependencies,
   the neurogen wheel, the project wheel.
4. Layer the image so code edits do not rebuild dependencies:
   - layer 1: base plus torch
   - layer 2: project dependencies plus the neurogen wheel
   - layer 3: the project wheel (rebuilds on every code change)
5. The remote app name is derived from the project name, with a
   `[tool.neurogen] modal_app` override. Builtin deployments keep the 0.1 app
   name.
6. After deploy, assert in-container `neurogen.__version__` and the project
   version match the client values carried in the job payload.
7. `neurogen deploy --with-project` opts in. Plain `neurogen deploy` stays
   builtin-only, matching 0.1.

## 4. Alternatives and tradeoffs

### 4.1 How the project reaches the image

| Option | How | Pros | Cons |
|---|---|---|---|
| A. Build a project wheel (recommended) | `python -m build` on the project, install the wheel | Reproducible, versioned, dependencies declared once, matches packaging standards | Needs a valid `pyproject.toml`; a mistake fails the whole deploy |
| B. Copy the project and `pip install .` in the image | `add_local_dir` then `pip install /root/project` | Works for any package, no local build step | Rebuilds and re-resolves on every deploy; slower; version derived at image build |
| C. Copy the project onto `PYTHONPATH` | `add_local_dir` plus `PYTHONPATH` | Works for loose module layouts, no packaging | No dependency install, no version, shadows other modules, diverges from local resolution |

Recommendation: A. It matches the local model (the project is a package), makes
version checks exact, and keeps dependency resolution in one place. B is the
fallback when a project has no `pyproject.toml`. C exists only for projects that
refuse packaging, and should be documented as unsupported.

### 4.2 Dependency resolution

| Option | Source | Pros | Cons |
|---|---|---|---|
| A. Lock file (recommended) | `uv.lock`, else generated `requirements.txt` | Reproducible, pinned, fast to install | Must be regenerated when deps change; uv lock format is specific |
| B. `pyproject.toml` constraints only | project metadata | Simple, always current | Unreproducible; resolver drift between local and image |
| C. Prebuilt image or user requirements | user supplied | Full control | Most manual; no single command |

Recommendation: A with a clear error when the lock file is missing and no
requirements file can be produced. The local venv is not the source of truth,
because it contains unrelated packages.

### 4.3 App naming and dispatch

`modal.Function.from_name` needs a stable name. Options:

| Option | Naming | Pros | Cons |
|---|---|---|---|
| A. Per-project app name (recommended) | derived from the project name, overridable | Isolates projects, clear ownership | More apps to manage |
| B. One shared app name | fixed `neurogen-data` for everything | Fewest apps, reuses dispatch | Two projects with different code collide |
| C. Per-deployment name | name plus hash or timestamp | No collisions | Dispatch by name breaks; callers cannot find the app |

Recommendation: A. Keep the builtin name unchanged so existing dispatch keeps
working, and give project deployments their own name.

### 4.4 Image layering and cache

| Option | Layout | Pros | Cons |
|---|---|---|---|
| A. Split layers (recommended) | deps and wheels separate from project source | Code edits skip dependency install | Slightly more image code |
| B. One layer | everything in one image build | Simplest code | Any code edit reinstalls dependencies, slow and wasteful |

Recommendation: A. Dependency and wheel installs are the expensive part and
change rarely.

## 5. Security and trust

By owner decision there are no guardrails. The project wheel, its
dependencies, and any code it imports run in the deployer's Modal account with
the deployer's secrets and volumes. This is the same trust model as running the
code locally, but it also means a malicious dependency or a mistyped package
name executes with the account's access.

The deploy command must state this plainly in `--help` and in the docs. The
command must not add its own allowlist, sandbox, or package vetting.

Alternatives considered and rejected:

- a module or package allowlist (does not fit arbitrary user models)
- running project code in a subprocess sandbox (the training loop needs the
  same process as the engine)
- a separate Modal workspace per user (out of scope for a single-owner tool)

## 6. Testing

- Local smoke: run an experiment that imports a custom model and one custom
  dataset, one step, assert metrics.
- Remote smoke: `neurogen deploy --with-project`, then a remote run that
  asserts the container loaded the project version and the custom class names.
- Fail-fast tests: missing lock file, project wheel build failure, version
  mismatch between client and container.
- Cache test: change only a model file and confirm the dependency layer is
  reused (observe the Modal build log or image hash).

## 7. Migration from 0.1

Additive. Projects generated by 0.1 already are packages with a
`pyproject.toml`, so no project changes are required. The only new behavior is
that `neurogen deploy` starts including the project when asked.

## 8. Risks

- Dependency conflicts between the project and the neurogen runtime, for
  example two torch versions. Resolve by installing the project after the
  runtime and treating a failed install as a deploy error.
- Image build time grows with project dependencies. Mitigated by layer A.
- Secrets exposure through arbitrary code. Accepted by D14; document it.
- Version skew between the two wheels and the job payload. Mitigated by the
  in-container assertions.
- Users expect the local venv to be copied. It is not; the lock file is the
  contract. Document this.

## 9. Open decisions for the owner

- Exact lock file policy if the project uses neither uv nor requirements.
- Whether `--with-project` should be automatic when a project is detected, or
  always explicit. Recommendation: explicit in 0.2, consider automatic in a
  later minor.
- Whether the project wheel should be cached by version across deploys.
