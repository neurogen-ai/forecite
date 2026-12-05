"""Modal runtime: volumes, image, GPU embedder, and remote job dispatch."""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import replace
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Triton reads this at import time, so set it before ``import modal`` (which
# may pull in torch/triton). 0 adopts the Triton 3.10 default (FP fusion
# disabled) and silences the 3.9 backward-compatibility warning; use 1 to keep
# fusion enabled instead.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import modal

from neurogen import __version__
from neurogen.config.credentials import dotenv_path
from neurogen.config.env import (
    Env,
    ModalRuntimeConfig,
    assert_staged_volume_matches_source,
    load_modal_runtime_section,
    modal_runtime_config,
    modal_runtime_config_from_section,
)
from neurogen.config.loader import (
    read_experiment_name,
    read_experiment_name_from_source,
)
from neurogen.config.source import run_provenance_tags
from neurogen.data.preprocess.embed_registry import EMBEDDERS, EmbedderConfig
from neurogen.data.preprocess.model_ref import parse_model_ref
from neurogen.data.sources.base import DataSource
from neurogen.image import (
    find_project_wheel,
    read_project_manifest,
    read_wheel_metadata,
    wheel_sha256,
)
from neurogen.image.identity import resolve_app_name
from neurogen.project import Project, resolve_project
from neurogen.runtime.base import RunResult, Runtime, TextEmbedder
from neurogen.runtime.modal_env import (
    MODAL_APP_NAME_ENV_VAR,
    MODAL_DEPENDENCY_WHEELS_ENV_VAR,
    MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR,
    MODAL_PROJECT_NAME_ENV_VAR,
    MODAL_PROJECT_SHA256_ENV_VAR,
    MODAL_PROJECT_VERSION_ENV_VAR,
    MODAL_PROJECT_WHEEL_ENV_VAR,
    MODAL_WHEEL_ENV_VAR,
    ProjectIdentity,
    assert_container_version,
    assert_no_paths,
    assert_project_identity,
    container_env,
    init_container_cache_root,
    installed_project_version,
    remote_tracking_uri,
    restore_env,
    wire_env,
)
from neurogen.utils.logging import setup_logger

if TYPE_CHECKING:
    from neurogen.data.pipeline.describe import DescribeJob
    from neurogen.data.pipeline.engineer import EngineerJob
    from neurogen.data.preprocess.pipeline import PreprocessJob
    from neurogen.training.pipeline.eval import EvalJob
    from neurogen.training.pipeline.train import TrainJob

logger = getLogger(__name__)
_ = setup_logger(logger)

# Volume labels are read from [runtime.modal] at import time because Modal
# function/class decorators are evaluated then. The staged label has one
# spelling, _STAGED_VOLUME_LABEL, shared by the data-stage functions and the
# training class. The embedders volume is an infra cache with no config key.
EMBEDDERS_VOLUME_LABEL = "embedders"
EMBEDDERS_MOUNT = "/embedders"

# Read [runtime.modal] at module import so the Modal image/function decorators
# below can respond to config.toml. The image no longer bakes config/, so a
# Modal container re-imports this module without a config file:
# load_modal_runtime_section tolerates that and the decorator constants fall
# back to ModalRuntimeConfig defaults. Per-run config travels in the job
# payload (job.env), not in the image.
_MODAL_CONFIG = load_modal_runtime_section(missing_ok=True)
if not _MODAL_CONFIG:
    logger.debug(
        "No [runtime.modal] read (project config.toml absent or section "
        "missing); ModalRuntimeConfig defaults in use. Per-run config travels "
        "in the job payload."
    )
_GPU_CONFIG = modal_runtime_config_from_section(_MODAL_CONFIG).gpu
_PREPROCESS_GPU = _GPU_CONFIG.resolve("preprocess")
_TRAIN_GPU = _GPU_CONFIG.resolve("train")
_EVAL_GPU = _GPU_CONFIG.resolve("eval")
_PYTHON_VERSION = _MODAL_CONFIG.get("python_version", "3.12")
_EMBEDDER_BATCH_SIZE = int(_MODAL_CONFIG.get("embedder_batch_size", 64))


def _project_distribution() -> str | None:
    """Return the local project distribution name, tolerating no project."""
    from_env = os.environ.get(MODAL_PROJECT_NAME_ENV_VAR)
    if from_env:
        return from_env
    try:
        project = resolve_project()
    except (OSError, ValueError):
        return None
    return project.distribution_name if project is not None else None


#: Resolved app name shared by deploy and all five dispatch sites.
_APP_NAME = resolve_app_name(
    _MODAL_CONFIG.get("app_name") or os.environ.get(MODAL_APP_NAME_ENV_VAR),
    _project_distribution(),
)
#: Torch pin and optional index for the image. The container re-import has no
#: config.toml and therefore uses ModalRuntimeConfig's defaults; the deployed
#: image already carries the client-resolved torch layer.
_TORCH_VERSION = str(
    _MODAL_CONFIG.get("torch_version", ModalRuntimeConfig().torch_version)
)
_TORCH_INDEX_URL = _MODAL_CONFIG.get(
    "torch_index_url", ModalRuntimeConfig().torch_index_url
)
_TORCH_INDEX_URL = _TORCH_INDEX_URL or None
_TORCH_PIN = f"torch=={_TORCH_VERSION}"

# Training/eval volume and GPU settings (2.0 step 6).
#
# ``checkpoint_volume`` falls back to a default rather than raising here:
# Modal resolves this class by module reference, so the *container* re-imports
# this module with no config.toml present. A missing key must not crash
# container import. Client-side dispatch still fails fast via
# ``modal_runtime_config(require_checkpoint_volume=True)``.
_CHECKPOINT_VOLUME_LABEL = _MODAL_CONFIG.get("checkpoint_volume", "cf-checkpoints")
_TRAIN_TIMEOUT = int(_MODAL_CONFIG.get("timeout", 86400))
_STAGED_VOLUME_LABEL = _MODAL_CONFIG.get(
    "staged_volume", ModalRuntimeConfig().staged_volume
)

# The training container's ``secrets`` are Modal *dependencies*: at deploy Modal
# records one object id per secret and the container re-imports this module to
# rebuild the same handles before hydrating them. ``config.toml`` and the
# repo-root ``.env`` are deliberately not baked into the image, so a container
# re-import cannot re-derive the list and would build fewer dependencies than
# the deployed function. Modal then aborts with "Function has N dependencies
# but container got M object ids".
#
# To keep the two imports in lockstep, the client resolves a small JSON
# description of the secrets (names and whether a ``.env`` secret is attached)
# and bakes it into the image environment. The container reads that spec back
# and rebuilds handles with the same arity and order. Secret *values* never
# enter the image; only names and a boolean.
_SECRET_SPEC_ENV_VAR = "FORECITE_MODAL_SECRET_SPEC"


def _secret_spec_from_config() -> list[dict[str, Any]]:
    """Describe the training secrets from client-side config and ``.env``.

    ``[runtime.modal].secrets`` becomes one ``{"kind": "name"}`` entry per
    name, in order; a repo-root ``.env`` appends one ``{"kind": "dotenv"}``
    entry. This is the only place the local files are consulted for the spec.
    """
    spec: list[dict[str, Any]] = []
    raw = _MODAL_CONFIG.get("secrets", [])
    if isinstance(raw, list):
        for name in raw:
            if isinstance(name, str):
                spec.append({"kind": "name", "name": name})
    if dotenv_path().is_file():
        spec.append({"kind": "dotenv"})
    return spec


def _secret_spec_from_env() -> list[dict[str, Any]]:
    """Read the secret spec baked into the image at build time.

    Only the container takes this path (it has no ``config.toml``). A malformed
    value is treated as empty rather than crashing container import.
    """
    raw = os.environ.get(_SECRET_SPEC_ENV_VAR)
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed %s", _SECRET_SPEC_ENV_VAR)
        return []
    if not isinstance(parsed, list):
        return []
    return [entry for entry in parsed if isinstance(entry, dict)]


# Client (config present) derives the spec; container (no config) reads the
# baked copy so both imports build the identical secret handles.
_SECRET_SPEC: list[dict[str, Any]] = (
    _secret_spec_from_config() if _MODAL_CONFIG else _secret_spec_from_env()
)


def _image_env() -> dict[str, str]:
    """Environment baked into the shared image.

    The secret spec lets the container rebuild the deployed secret handles
    with the same arity. The project identity and resolved app name are baked
    too, so an in-container re-import (which has no config.toml) resolves the
    same deployment. Secret *values* never enter the image, no ``PYTHONPATH``
    is needed, and no checkout is copied.
    """
    env = {
        _SECRET_SPEC_ENV_VAR: json.dumps(_SECRET_SPEC),
        MODAL_APP_NAME_ENV_VAR: _APP_NAME,
    }
    for name in (
        MODAL_PROJECT_NAME_ENV_VAR,
        MODAL_PROJECT_VERSION_ENV_VAR,
        MODAL_PROJECT_SHA256_ENV_VAR,
    ):
        value = os.environ.get(name)
        if value:
            env[name] = value
    return env


# _WHEEL_DIR is the container directory each local wheel is copied into before
# pip installs it. pip ignores [tool.uv.*], so the image cannot rely on the
# project's uv index config: torch is installed explicitly first.
_WHEEL_DIR = "/root/wheels"


def _wheel_env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def modal_wheel_path() -> Path | None:
    """Return the local neurogen wheel the image must install, or ``None``.

    ``neurogen deploy`` writes the wheel's absolute path into the generated
    shim as :data:`MODAL_WHEEL_ENV_VAR` before importing this module. The
    variable is a *build-time* input: a Modal container re-imports this module
    without it and reuses the already-built image, so ``None`` here is normal
    in-container and only means "no wheel layer" for a direct ``modal deploy``
    of this module.
    """
    return _wheel_env_path(MODAL_WHEEL_ENV_VAR)


def modal_project_wheel_path() -> Path | None:
    """Return the canonical project wheel path baked into the shim, if any."""
    return _wheel_env_path(MODAL_PROJECT_WHEEL_ENV_VAR)


def _json_string_list(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed %s", name)
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(item for item in parsed if isinstance(item, str) and item)


def modal_dependency_wheel_paths() -> tuple[Path, ...]:
    """Return the local dependency wheels baked into the shim."""
    return tuple(
        Path(item).expanduser().resolve()
        for item in _json_string_list(MODAL_DEPENDENCY_WHEELS_ENV_VAR)
    )


def modal_external_dependencies() -> tuple[str, ...]:
    """Return the external project requirements baked into the shim."""
    return _json_string_list(MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR)


def _requirements(path: Path) -> tuple[str, ...]:
    """Read installable requirement lines from a requirements file."""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return tuple(lines)


def build_preprocess_image(
    wheel: Path | None = None,
    *,
    project_wheel: Path | None = None,
    dependency_wheels: tuple[Path, ...] = (),
    external_dependencies: tuple[str, ...] = (),
    requirements: Path | str | None = None,
) -> modal.Image:
    """Build the project-aware Modal image.

    Install order: base, pinned torch, external project dependencies, the
    neurogen wheel, local dependency wheels, the project wheel. Every wheel is
    copied in with ``add_local_file(copy=True)`` before pip runs; no source
    tree, ``add_local_dir`` copy, or project ``config.toml`` enters the image.
    Unspecified inputs fall back to the shim's environment variables.
    """
    if project_wheel is None:
        project_wheel = modal_project_wheel_path()
    if not dependency_wheels:
        dependency_wheels = modal_dependency_wheel_paths()
    if not external_dependencies:
        external_dependencies = modal_external_dependencies()
    if requirements is not None:
        external_dependencies = (
            *external_dependencies,
            *_requirements(Path(requirements).expanduser()),
        )

    image = modal.Image.debian_slim(python_version=_PYTHON_VERSION)
    if _TORCH_INDEX_URL:
        image = image.pip_install(_TORCH_PIN, extra_index_url=_TORCH_INDEX_URL)
    else:
        image = image.pip_install(_TORCH_PIN)
    if external_dependencies:
        image = image.pip_install(*external_dependencies)

    def install_wheel(
        image: modal.Image, local: Path, *, no_deps: bool
    ) -> modal.Image:
        remote = f"{_WHEEL_DIR}/{local.name}"
        image = image.add_local_file(str(local), remote, copy=True)
        if no_deps:
            return image.pip_install(remote, extra_options="--no-deps")
        return image.pip_install(remote)

    if wheel is not None:
        image = install_wheel(image, wheel, no_deps=False)
    for dependency in dependency_wheels:
        image = install_wheel(image, dependency, no_deps=True)
    if project_wheel is not None:
        image = install_wheel(image, project_wheel, no_deps=True)
    return image.env(_image_env())


# Training shares the preprocessing image. The image no longer copies ``src/``
# or ``config/``: the container imports neurogen from the installed wheel and
# per-run config travels in the job payload. Only the client reads
# [runtime.modal] for the decorators below; the container import falls back to
# ModalRuntimeConfig defaults.
logger.info(
    "Modal runtime config: app=%r python_version=%r torch_version=%r "
    "torch_index_url=%r gpu.default=%r gpu.preprocess=%r gpu.train=%r "
    "gpu.eval=%r embedder_batch_size=%r checkpoint_volume=%r timeout=%r",
    _APP_NAME,
    _PYTHON_VERSION,
    _TORCH_VERSION,
    _TORCH_INDEX_URL,
    _GPU_CONFIG.default,
    _PREPROCESS_GPU,
    _TRAIN_GPU,
    _EVAL_GPU,
    _EMBEDDER_BATCH_SIZE,
    _CHECKPOINT_VOLUME_LABEL,
    _TRAIN_TIMEOUT,
)

# Base plus pinned torch plus the locally built neurogen wheel (see
# ``build_preprocess_image``).
preprocess_image = build_preprocess_image(modal_wheel_path())
# Shared by every dispatch site. Deploy writes the same resolved name into the
# shim, so dispatch and the deployed app cannot drift.
MODAL_APP_NAME = _APP_NAME

app = modal.App(_APP_NAME)
# The staged/data volume is not auto-created: a typo in the configured label
# must fail loudly rather than spin up an empty volume that training then reads
# zero rows from. Create it once with `modal volume create <label>`.
staged_volume = modal.Volume.from_name(_STAGED_VOLUME_LABEL, create_if_missing=False)
# Cache and checkpoint volumes are created on demand: output/scratch stores,
# not data sources.
embedders_volume = modal.Volume.from_name(
    EMBEDDERS_VOLUME_LABEL, create_if_missing=True
)
train_checkpoint_volume = modal.Volume.from_name(
    _CHECKPOINT_VOLUME_LABEL, create_if_missing=True
)


@app.cls(
    gpu=_PREPROCESS_GPU,
    max_containers=1,
    timeout=600,
    scaledown_window=300,
    image=preprocess_image,
    volumes={EMBEDDERS_MOUNT: embedders_volume},
    # enable_memory_snapshot=True,
    # experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=1)
class ModalEmbeddingGPU:
    """GPU embedder backed by a HuggingFace sentence encoder.

    Models are cached in the ``embedders`` volume before falling back to a
    HuggingFace download. The container state is snapshotted after model load
    for fast cold starts. ``torch.compile`` is intentionally disabled because
    compilation breaks snapshot restore.
    """

    model_name: str = modal.parameter(default="answerdotai/ModernBERT-base")
    # modal 1.6.x reads class annotations with inspect.get_annotations(eval_str=False).
    # Under ``from __future__ import annotations`` that returns the string "str",
    # which fails modal.parameter()'s type validation at import. Re-resolve the
    # type in the class body so the decorator below sees the real type. Safe on
    # versions that already resolve annotations (it is a no-op there).
    __annotations__["model_name"] = str

    @modal.enter()
    def setup(self) -> None:
        logger.info(
            "ModalEmbeddingGPU.setup: loading embedder model_name=%r on gpu=%r",
            self.model_name,
            _PREPROCESS_GPU,
        )
        from neurogen.data.preprocess.embed_huggingface import HuggingFaceEmbedder

        logger.info("ModalEmbeddingGPU.setup: creating HuggingFaceEmbedder")
        self._embedder = HuggingFaceEmbedder(
            model_name=self.model_name,
            device="cuda",
            dtype="bfloat16",
            compile=True,
            cache_dir=EMBEDDERS_MOUNT,
        )
        logger.debug("ModalEmbeddingGPU.setup: calling embedder.load()")
        self._embedder.load()
        logger.info("ModalEmbeddingGPU.setup: embedder loaded successfully")

    @modal.method()
    def encode(self, texts: list[str]) -> list[list[float]]:
        logger.debug(
            "ModalEmbeddingGPU.encode: encoding batch of %d texts with model_name=%r",
            len(texts),
            self.model_name,
        )
        result = self._embedder.encode(texts)
        logger.debug(
            "ModalEmbeddingGPU.encode: finished batch of %d texts",
            len(texts),
        )
        return result


def _build_secrets(spec: list[dict[str, Any]]) -> list[modal.Secret]:
    """Rebuild the training-secret handles described by ``spec``.

    ``[runtime.modal].secrets`` names deployed Modal secrets (Cloudflare Access
    service token, artifact-store keys). When the repo-root ``.env`` exists its
    values are attached too via ``Secret.from_dotenv``, so a local setup needs
    no Modal secret. Values are never baked into the image.

    The client resolves ``.env`` into a real secret at deploy time. The
    container has no ``.env``, so it substitutes a dehydrated placeholder with
    the same arity; Modal hydration replaces the placeholder's object id with
    the deployed secret's, and the placeholder is never resolved.
    """
    env_path = dotenv_path()
    secrets: list[modal.Secret] = []
    for entry in spec:
        kind = entry.get("kind")
        if kind == "name" and isinstance(entry.get("name"), str):
            secrets.append(modal.Secret.from_name(entry["name"]))
        elif kind == "dotenv":
            if env_path.is_file():
                secrets.append(modal.Secret.from_dotenv(env_path))
            else:
                secrets.append(modal.Secret.from_dict({}))
    return secrets


_SECRETS = _build_secrets(_SECRET_SPEC)

def _workload_cls_kwargs(gpu: str) -> dict[str, Any]:
    """Return the shared train/eval class options with one workload GPU."""
    return dict(
        gpu=gpu,
        image=preprocess_image,
        volumes={
            f"/modal/{_STAGED_VOLUME_LABEL}": staged_volume,
            f"/modal/{_CHECKPOINT_VOLUME_LABEL}": train_checkpoint_volume,
        },
        secrets=_SECRETS,
        timeout=_TRAIN_TIMEOUT,
        scaledown_window=30,
        max_containers=1,
    )


@app.cls(**_workload_cls_kwargs(_TRAIN_GPU))
class ModalTrainGPU:
    """Remote training GPU container (2.0 step 6).

    Runs the venue-independent train pipeline headless (``progress=None``,
    plan §11). The image and GPU come from config; the staged and checkpoint
    volumes are mounted exactly where ``container_env`` maps paths.

    ``compile_mode`` from the job is forwarded unchanged to
    ``run_train_pipeline``.
    """

    @modal.enter()
    def setup(self) -> None:
        logger.info("ModalTrainGPU.setup: container ready gpu=%r", _TRAIN_GPU)

    @modal.method()
    def train(self, job: TrainJob) -> RunResult:
        from neurogen.training.pipeline.train import run_train_pipeline

        assert_container_version(job.neurogen_version)
        identity = _job_project_identity(job)
        assert_project_identity(
            identity.name, identity.version, identity.sha256
        )
        logger.info("ModalTrainGPU.train: starting train job")
        init_container_cache_root(job.env)
        return run_train_pipeline(replace(job, env=restore_env(job.env)))


@app.cls(**_workload_cls_kwargs(_EVAL_GPU))
class ModalEvalGPU:
    """Remote eval GPU container.

    Eval has its own class so ``[runtime.modal.gpu].eval`` can select a
    different GPU from training. It shares the image, volumes, secrets, and
    timeout with :class:`ModalTrainGPU`.
    """

    @modal.enter()
    def setup(self) -> None:
        logger.info("ModalEvalGPU.setup: container ready gpu=%r", _EVAL_GPU)

    @modal.method()
    def eval(self, job: EvalJob) -> RunResult:
        from neurogen.training.pipeline.eval import run_eval_pipeline

        assert_container_version(job.neurogen_version)
        identity = _job_project_identity(job)
        assert_project_identity(
            identity.name, identity.version, identity.sha256, strict=False
        )
        logger.info("ModalEvalGPU.eval: starting eval job")
        init_container_cache_root(job.env)
        return run_eval_pipeline(replace(job, env=restore_env(job.env)))


class _InContainerRuntime:
    """Runtime used inside Modal containers.

    Dataframe work stays in the CPU container while embedding calls are
    delegated to the ``ModalEmbeddingGPU`` class defined in this module.
    """

    supported_source_backends = {"modal"}

    def get_embedder(self, key: str, **kwargs: Any) -> TextEmbedder:
        logger.debug("_InContainerRuntime.get_embedder: key=%r kwargs=%r", key, kwargs)
        return _build_modal_embedder(key, **kwargs)

    def run_preprocess(self, job: PreprocessJob) -> DataSource:
        from neurogen.data.preprocess.pipeline import run_preprocess_pipeline

        logger.info("_InContainerRuntime.run_preprocess: starting job")
        return run_preprocess_pipeline(job, self)


def _in_container_runtime() -> _InContainerRuntime:
    """Return the runtime used inside Modal containers.

    Volume-backed sources resolve against the in-container mount roots and
    embedders route to the GPU class in this module. Shared by every remote
    entry point so container-side behaviour stays identical across jobs.
    """
    return _InContainerRuntime()


@app.function(
    volumes={f"/modal/{_STAGED_VOLUME_LABEL}": staged_volume},
    image=preprocess_image,
    max_containers=1,
    timeout=3600,
)
def run_preprocess_remote(job: PreprocessJob) -> DataSource:
    """Container entry point for the full preprocessing pipeline.

    Volumes are mounted at the same paths ``ModalDataSource.resolve()``
    returns. The pipeline runs in this CPU container, but embedders are routed
    through ``ModalEmbedder`` so batches execute on ``ModalEmbeddingGPU``.
    """
    logger.info(
        "run_preprocess_remote: starting preprocess job origin=%r destination=%r",
        getattr(job.origin, "name", job.origin),
        getattr(job.destination, "name", job.destination),
    )
    assert_container_version(job.neurogen_version)
    logger.debug(
        "run_preprocess_remote: step tags=%r",
        [getattr(s, "tag", type(s).__name__) for s in job.steps],
    )
    from neurogen.data.preprocess.pipeline import run_preprocess_pipeline

    result = run_preprocess_pipeline(job, _in_container_runtime())
    logger.info("run_preprocess_remote: preprocess job completed")
    return result


@app.function(
    volumes={f"/modal/{_STAGED_VOLUME_LABEL}": staged_volume},
    image=preprocess_image,
    max_containers=1,
    timeout=3600,
)
def run_describe_remote(job: DescribeJob) -> None:
    """Container entry point for the describe pipeline.

    The staged volume is mounted at the same path ``ModalDataSource.resolve()``
    returns, so the job's ``DataSource`` resolves inside the container.
    """
    logger.info(
        "run_describe_remote: starting describe job source=%r",
        getattr(job.source, "name", job.source),
    )
    assert_container_version(job.neurogen_version)
    from neurogen.data.pipeline.describe import run_describe_pipeline

    run_describe_pipeline(job)
    logger.info("run_describe_remote: describe job completed")


@app.function(
    volumes={f"/modal/{_STAGED_VOLUME_LABEL}": staged_volume},
    image=preprocess_image,
    max_containers=1,
    timeout=3600,
)
def run_engineer_remote(job: EngineerJob) -> DataSource:
    """Container entry point for the engineer pipeline."""
    logger.info(
        "run_engineer_remote: starting engineer job origin=%r output=%r",
        getattr(job.origin, "name", job.origin),
        getattr(job.output, "name", job.output),
    )
    assert_container_version(job.neurogen_version)
    from neurogen.data.pipeline.engineer import run_engineer_pipeline

    result = run_engineer_pipeline(job)
    logger.info("run_engineer_remote: engineer job completed")
    return result


def _job_project_identity(job: object) -> ProjectIdentity:
    sha = getattr(job, "project_sha256", "") or getattr(
        job, "project_wheel_sha256", ""
    )
    return ProjectIdentity(
        name=getattr(job, "project_name", "") or "",
        version=getattr(job, "project_version", "") or "",
        sha256=sha or "",
    )


def _replace_job_project_identity(
    job: Any, identity: ProjectIdentity
) -> Any:
    """Attach project identity to a job, tolerating one without the fields."""
    field_names = {field.name for field in dataclasses.fields(job)}
    changes: dict[str, str] = {}
    for name in ("project_name", "project_version"):
        if name in field_names:
            changes[name] = getattr(identity, name.removeprefix("project_"))
    sha = identity.sha256
    if "project_sha256" in field_names:
        changes["project_sha256"] = sha
    if "project_wheel_sha256" in field_names:
        changes["project_wheel_sha256"] = sha
    return replace(job, **changes) if changes else job


def _project_identity_from_disk(
    project: Project | None, *, strict: bool
) -> ProjectIdentity | None:
    """Read the canonical ``<project>/dist`` wheel identity.

    Train passes ``strict=True``: a missing wheel or a manifest/version
    mismatch fails before any run is created. Eval passes ``strict=False`` and
    continues with a warning so a stale client can still evaluate.
    """
    if project is None:
        if strict:
            raise RuntimeError(
                "No neurogen project found for this project experiment. Run "
                "`neurogen deploy` from the project root."
            )
        logger.warning(
            "Eval has no local neurogen project; project identity is unchecked"
        )
        return None
    try:
        manifest = read_project_manifest(project)
        wheel = find_project_wheel(project)
    except (OSError, ValueError) as exc:
        if strict:
            raise
        logger.warning("Eval could not read the local project wheel: %s", exc)
        return None
    if wheel is None:
        if strict:
            raise RuntimeError(
                f"No project wheel for {manifest.name!r} in "
                f"{project.root / 'dist'}; run `neurogen deploy` before "
                "dispatching a project job."
            )
        logger.warning(
            "Eval has no project wheel for %r in %s. Run `neurogen deploy` "
            "before dispatching a project job; continuing with the job "
            "identity.",
            manifest.name,
            project.root / "dist",
        )
        return None
    metadata = read_wheel_metadata(wheel)
    if metadata.version != manifest.version:
        message = (
            f"Project wheel {wheel.name} is version {metadata.version!r} but "
            f"pyproject.toml declares {manifest.version!r}. Run `neurogen "
            "deploy` to rebuild it."
        )
        if strict:
            raise ValueError(message)
        logger.warning("Eval %s", message)
    return ProjectIdentity(
        name=manifest.name,
        version=metadata.version,
        sha256=wheel_sha256(wheel),
    )


def _project_tags(identity: ProjectIdentity) -> dict[str, str]:
    tags: dict[str, str] = {}
    if identity.name:
        tags["project.name"] = identity.name
    if identity.version:
        tags["project.version"] = identity.version
    if identity.sha256:
        tags["project.sha256"] = identity.sha256
    return tags


def _training_run_project_identity(
    tracking_uri: str, run_id: str
) -> ProjectIdentity | None:
    """Read the training run's project tags, warning when they are absent."""
    if not run_id:
        return None
    try:
        from mlflow.tracking import MlflowClient

        run = MlflowClient(tracking_uri=tracking_uri).get_run(run_id)
        tags = run.data.tags
    except Exception as exc:  # noqa: BLE001 - lineage read must not fail eval
        logger.warning(
            "Eval could not read project tags from training run %s: %s",
            run_id,
            exc,
        )
        return None
    identity = ProjectIdentity(
        name=tags.get("project.name", ""),
        version=tags.get("project.version", ""),
        sha256=tags.get("project.sha256", ""),
    )
    if not identity.name:
        logger.warning(
            "Training run %s carries no project tags; eval uses the local "
            "project identity",
            run_id,
        )
        return None
    return identity


def _modal_cls_instance(app_name: str, name: str) -> Any:
    """Return a deployed Modal class handle, ready for method access."""
    cls = modal.Cls.from_name(app_name, name)
    # ``Cls.from_name`` returns a callable class handle. A test double may
    # return an already-instantiated handle instead.
    return cls() if callable(cls) else cls


class ModalRuntime:
    """Modal backend: volume sources, GPU embedder, and remote job dispatch."""

    supported_source_backends = {"modal"}

    def __init__(
        self, env: Env, project: str, app_name: str | None = None
    ) -> None:
        self._env = env
        self._project = project

        # [source.modal].volume decides what the data-stage jobs read and
        # write; [runtime.modal].staged_volume decides what training mounts.
        assert_staged_volume_matches_source(self._env)
        cfg = modal_runtime_config(self._env)
        self._app_name = resolve_app_name(
            app_name
            or cfg.app_name
            or os.environ.get(MODAL_APP_NAME_ENV_VAR),
            _project_distribution(),
        )

    def get_embedder(self, key: str, **kwargs: Any) -> TextEmbedder:
        logger.debug("ModalRuntime.get_embedder: key=%r kwargs=%r", key, kwargs)
        return _build_modal_embedder(key, **kwargs)

    def get_source(self, root: str | Path, name: str) -> DataSource:
        # ``root`` is a volume mount root such as "/modal/<volume-label>";
        # its last segment is the volume label.
        return ModalDataSource(volume=Path(root).name, name=name)

    def run_preprocess(self, job: PreprocessJob) -> DataSource:
        logger.info(
            "ModalRuntime.run_preprocess: dispatching job to Modal project %r",
            self._project,
        )
        job = replace(job, neurogen_version=__version__)
        with modal.enable_output():
            fn = modal.Function.from_name(self._app_name, "run_preprocess_remote")
            result = fn.remote(job)
        logger.info("ModalRuntime.run_preprocess: received result from Modal")
        return result

    def run_describe(self, job: DescribeJob) -> None:
        logger.info(
            "ModalRuntime.run_describe: dispatching job to Modal project %r",
            self._project,
        )
        job = replace(job, neurogen_version=__version__)
        with modal.enable_output():
            fn = modal.Function.from_name(self._app_name, "run_describe_remote")
            fn.remote(job)
        logger.info("ModalRuntime.run_describe: received result from Modal")

    def run_engineer(self, job: EngineerJob) -> DataSource:
        logger.info(
            "ModalRuntime.run_engineer: dispatching job to Modal project %r",
            self._project,
        )
        job = replace(job, neurogen_version=__version__)
        with modal.enable_output():
            fn = modal.Function.from_name(self._app_name, "run_engineer_remote")
            result = fn.remote(job)
        logger.info("ModalRuntime.run_engineer: received result from Modal")
        return result

    def run_train(self, job: TrainJob) -> RunResult:
        """Create the run client-side, then spawn a remote training container.

        Fire-and-forget dispatch (plan P7): the CLI returns immediately with
        the MLflow run id and the Modal FunctionCall id so the caller can keep
        following the job via ``modal.FunctionCall.from_id``.
        """
        from neurogen.runtime.run_lifecycle import create_run

        cfg = modal_runtime_config(self._env, require_checkpoint_volume=True)
        tracking_uri = remote_tracking_uri(job.env, cfg)
        project_identity = (
            ProjectIdentity()
            if job.builtin
            else _project_identity_from_disk(resolve_project(), strict=True)
        ) or ProjectIdentity()

        if job.experiment_source:
            experiment_name = read_experiment_name_from_source(
                job.experiment_source,
                job.config_override,
                config_module=job.config_module,
            )
        elif job.builtin:
            experiment_name = read_experiment_name(
                job.experiment_name, config_source=job.config_override
            )
        else:
            experiment_name = job.experiment_name
        provisional_name = job.run_name or job.run_suffix or "train"
        tags = run_provenance_tags(
            "train", job.config_source, job.config_sha256
        )
        tags.update(_project_tags(project_identity))
        run_id = create_run(
            env=replace(job.env, tracking_uri=tracking_uri),
            experiment_name=experiment_name,
            run_name=provisional_name,
            parent_id=job.parent_id,
            tags=tags,
        )

        container_job = replace(
            job,
            env=wire_env(container_env(job.env, cfg, tracking_uri)),
            run_id=run_id,
            compile_mode=job.compile_mode,
            neurogen_version=__version__,
        )
        container_job = _replace_job_project_identity(
            container_job, project_identity
        )
        assert_no_paths(container_job)

        logger.info(
            "ModalRuntime.run_train: spawning train run=%r on %r",
            run_id,
            _TRAIN_GPU,
        )
        with modal.enable_output():
            # Look up the deployed class by name: a local handle created at
            # import time is never hydrated (the app is not running in the CLI
            # process), so .spawn() would raise before reaching Modal.
            modal_cls = _modal_cls_instance(self._app_name, "ModalTrainGPU")
            call = modal_cls.train.spawn(container_job)
        logger.info(
            "ModalRuntime.run_train: spawned run=%r function_call_id=%r",
            run_id,
            call.object_id,
        )
        return RunResult(
            run_id=run_id,
            status="spawned",
            checkpoints=[],
            metrics={},
            modal_function_call_id=str(call.object_id),
        )

    def run_eval(self, job: EvalJob) -> RunResult:
        """Create the eval run client-side, then spawn a remote eval container."""
        from neurogen.runtime.run_lifecycle import create_run

        cfg = modal_runtime_config(self._env, require_checkpoint_volume=True)
        tracking_uri = remote_tracking_uri(job.env, cfg)

        # Eval reads the training run's lineage tags for the expected
        # identity, then tags the eval run with what it actually ran on. A
        # mismatch is recorded, not fatal (0.10.0 decision).
        expected_identity = _training_run_project_identity(
            tracking_uri, job.run_id
        )
        local_identity = (
            ProjectIdentity()
            if job.builtin
            else _project_identity_from_disk(resolve_project(), strict=False)
        ) or _job_project_identity(job)
        if expected_identity is None:
            expected_identity = local_identity

        # ``read_experiment_name`` only reads builtin experiments; a project
        # experiment is named from its carried module metadata instead.
        training_experiment = (
            read_experiment_name(
                job.module_name, config_source=job.config_override
            )
            if job.module_name and job.builtin
            else None
        )
        eval_experiment = job.experiment_name or (
            f"{training_experiment}-EVAL"
            if training_experiment is not None
            else f"eval-{job.run_id}"
        )
        tags = run_provenance_tags(
            "eval", job.config_source, job.config_sha256
        )
        tags.update(_project_tags(local_identity))
        if expected_identity != local_identity:
            if expected_identity.name:
                tags["project.expected_name"] = expected_identity.name
            if expected_identity.version:
                tags["project.expected_version"] = expected_identity.version
            if expected_identity.sha256:
                tags["project.expected_sha256"] = expected_identity.sha256
        eval_run_id = create_run(
            env=replace(job.env, tracking_uri=tracking_uri),
            experiment_name=eval_experiment,
            run_name=f"{job.prefix}eval-{job.run_id}",
            tags=tags,
        )

        container_job = replace(
            job,
            env=wire_env(container_env(job.env, cfg, tracking_uri)),
            eval_run_id=eval_run_id,
            neurogen_version=__version__,
        )
        container_job = _replace_job_project_identity(
            container_job, local_identity
        )
        assert_no_paths(container_job)

        logger.info(
            "ModalRuntime.run_eval: spawning eval run=%r on %r",
            eval_run_id,
            _EVAL_GPU,
        )
        with modal.enable_output():
            modal_cls = _modal_cls_instance(self._app_name, "ModalEvalGPU")
            call = modal_cls.eval.spawn(container_job)
        logger.info(
            "ModalRuntime.run_eval: spawned eval_run=%r function_call_id=%r",
            eval_run_id,
            call.object_id,
        )
        return RunResult(
            run_id=eval_run_id,
            status="spawned",
            metrics={},
            modal_function_call_id=str(call.object_id),
        )


def _embedder_config(key: str) -> EmbedderConfig:
    """Return the metadata for an ``hf``-scheme embedder reference."""
    ref = parse_model_ref(key)
    if ref.scheme != "hf":
        raise ValueError(
            f"Modal runtime does not support embedder scheme {ref.scheme!r} "
            f"({ref.reference!r}); only 'hf' embedders are supported."
        )
    try:
        return EMBEDDERS[ref.name]
    except KeyError:
        raise ValueError(
            f"Modal runtime does not support embedder {ref.reference!r}. "
            f"Supported keys: {sorted(EMBEDDERS)}"
        ) from None


def _key_to_model_name(key: str) -> str:
    return _embedder_config(key).model_name


def _resolve_output_shape(model_name: str) -> tuple[int, ...]:
    """Return the embedding shape for a known HuggingFace model name."""
    for config in EMBEDDERS.values():
        if config.model_name == model_name:
            return config.output_shape

    raise ValueError(
        f"Unknown output shape for {model_name!r}. "
        "Add it to EMBEDDERS in src/neurogen/data/preprocess/embed_registry.py."
    )


def _build_modal_embedder(key: str, **kwargs: Any) -> TextEmbedder:
    from neurogen.data.preprocess.embed_modal import ModalEmbedder

    ref = parse_model_ref(key)
    if ref.scheme != "hf":
        raise NotImplementedError(
            f"Modal embedder scheme {ref.scheme!r} ({ref.reference!r}) is not "
            "implemented yet; only 'hf' embedders run on Modal."
        )

    logger.debug("_build_modal_embedder: key=%r kwargs=%r", key, kwargs)
    model_name = kwargs.get("model_name") or _key_to_model_name(key)
    output_shape = _resolve_output_shape(model_name)
    batch_size = int(kwargs.get("batch_size") or _EMBEDDER_BATCH_SIZE)
    logger.debug(
        "_build_modal_embedder: model_name=%r output_shape=%r batch_size=%d",
        model_name,
        output_shape,
        batch_size,
    )
    return ModalEmbedder(
        model_name=model_name,
        output_shape=output_shape,
        batch_size=batch_size,
        gpu_cls=ModalEmbeddingGPU,
    )
