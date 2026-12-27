"""Shared wheel and project-image helpers for ``neurogen deploy`` and the
provider-neutral ``neurogen image export`` plan.

Import-light: the standard library only at module import. Building a wheel
shells out to ``python -m build`` and building a dependency closure reads
project manifests; neither imports the Modal SDK or the training stack.
"""

from neurogen.image.context import (
    CONTEXT_DIR,
    MANIFEST_NAME,
    render_manifest,
    write_image_context,
)
from neurogen.image.dockerfile import (
    DOCKERIGNORE,
    INSTALL_ORDER,
    render_dockerfile,
    render_dockerignore,
)
from neurogen.image.build import (
    ProjectWheels,
    build_local_dependency_wheels,
    build_project_wheels,
    clean_project_wheels,
    find_project_wheel,
    stage_project_wheel,
)
from neurogen.image.dependencies import (
    LocalDependency,
    discover_dependency_closure,
    discover_local_dependencies,
    normalize_distribution,
    requirement_name,
)
from neurogen.image.identity import BUILTIN_APP_NAME, resolve_app_name
from neurogen.image.manifest import ProjectManifest, read_project_manifest
from neurogen.image.plan import (
    DEFAULT_CUDA_HOME,
    DEFAULT_PLATFORM,
    FRAMEWORK_VERSION_ENV,
    IMAGE_FORMAT,
    IMAGE_FORMAT_ENV,
    CudaSpec,
    FrameworkSource,
    ImageConfig,
    ImagePlan,
    MambaSpec,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    accelerator,
    check_image_secrets,
    cuda_build_env,
    default_repository,
    image_config_from_section,
    image_env,
    image_labels,
    image_reference,
    image_tag,
    torch_pin,
    validate_image_config,
)
from neurogen.image.resolve import MISSING_PROJECT, resolve_image_plan
from neurogen.image.source import (
    DEFAULT_EXCLUDES,
    ProjectSnapshot,
    snapshot_project,
)
from neurogen.image.wheels import (
    WheelMetadata,
    build_wheel,
    distribution_source_root,
    read_wheel_metadata,
    wheel_contains_package,
    wheel_sha256,
    wheel_version,
)

__all__ = [
    "BUILTIN_APP_NAME",
    "CONTEXT_DIR",
    "DEFAULT_CUDA_HOME",
    "DEFAULT_EXCLUDES",
    "DEFAULT_PLATFORM",
    "DOCKERIGNORE",
    "FRAMEWORK_VERSION_ENV",
    "CudaSpec",
    "FrameworkSource",
    "IMAGE_FORMAT",
    "IMAGE_FORMAT_ENV",
    "INSTALL_ORDER",
    "ImageConfig",
    "ImagePlan",
    "LocalDependency",
    "MANIFEST_NAME",
    "MISSING_PROJECT",
    "MambaSpec",
    "ProjectManifest",
    "ProjectSnapshot",
    "ProjectSource",
    "ProjectWheels",
    "RequirementSource",
    "TorchSpec",
    "WheelMetadata",
    "accelerator",
    "build_local_dependency_wheels",
    "build_project_wheels",
    "build_wheel",
    "check_image_secrets",
    "clean_project_wheels",
    "cuda_build_env",
    "default_repository",
    "discover_dependency_closure",
    "discover_local_dependencies",
    "distribution_source_root",
    "find_project_wheel",
    "image_config_from_section",
    "image_env",
    "image_labels",
    "image_reference",
    "image_tag",
    "normalize_distribution",
    "read_project_manifest",
    "read_wheel_metadata",
    "render_dockerfile",
    "render_dockerignore",
    "render_manifest",
    "requirement_name",
    "resolve_app_name",
    "resolve_image_plan",
    "snapshot_project",
    "stage_project_wheel",
    "torch_pin",
    "validate_image_config",
    "wheel_contains_package",
    "wheel_sha256",
    "wheel_version",
    "write_image_context",
]
