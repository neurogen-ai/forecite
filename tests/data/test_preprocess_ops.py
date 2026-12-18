"""Op protocol, registry and AST discovery for project preprocess ops.

The tests here pin the decorator contract (:func:`preprocess_op`), the
import-free reference registry (:class:`OpRegistry`), static discovery of
project ops (:func:`discover_project_ops`) and lazy instantiation
(:func:`load_op`). Temp packages are written under ``tmp_path``; discovery
must never import them, so every test that does import one cleans
``sys.modules`` afterwards.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from neurogen.apps.preprocess_ops import _parse_ops
from neurogen.data.preprocess.discovery import (
    BUILTIN_OPS,
    build_op_registry,
    discover_project_ops,
)
from neurogen.data.preprocess.ops import (
    OpRef,
    OpRegistry,
    load_op,
    preprocess_op,
)
from neurogen.data.preprocess.pipeline import (
    PreprocessJob,
    run_preprocess_pipeline,
)
from neurogen.data.preprocess.steps import OpStep
from neurogen.data.sources.local import LocalDataSource
from neurogen.project import Project

# ------------------------------------------------------------ decorator


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]


def test_decorator_accepts_valid_op() -> None:
    @preprocess_op("demo-op")
    class DemoOp:
        config = _Config

        def __init__(self, config: _Config) -> None:
            self.config = config

        def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
            return lf

    assert DemoOp.__preprocess_op_name__ == "demo-op"
    assert DemoOp.config is _Config


@pytest.mark.parametrize("name", ["", "Demo", "demo op", "1demo", "demo.op"])
def test_decorator_rejects_invalid_name(name: str) -> None:
    with pytest.raises(ValueError, match="invalid preprocess op name"):
        preprocess_op(name)


def test_decorator_rejects_missing_config() -> None:
    with pytest.raises(TypeError, match="must declare 'config'"):

        @preprocess_op("no-config")
        class NoConfigOp:
            def process(self, lf: pl.LazyFrame) -> pl.LazyFrame:
                return lf


def test_decorator_rejects_non_pydantic_config() -> None:
    with pytest.raises(TypeError, match="pydantic BaseModel subclass"):

        @preprocess_op("bad-config")
        class BadConfigOp:
            config = dict

            def process(self, lf: pl.LazyFrame) -> pl.LazyFrame:
                return lf


def test_decorator_rejects_missing_process() -> None:
    with pytest.raises(TypeError, match="callable 'process'"):

        @preprocess_op("no-process")
        class NoProcessOp:
            config = _Config


def test_decorator_rejects_process_without_ctx() -> None:
    with pytest.raises(TypeError, match=r"process\(self, lf, ctx\)"):

        @preprocess_op("bad-process")
        class BadProcessOp:
            config = _Config

            def __init__(self, config: _Config) -> None:
                self.config = config

            def process(self, lf: pl.LazyFrame) -> pl.LazyFrame:
                return lf


def test_decorator_rejects_constructor_without_config() -> None:
    with pytest.raises(TypeError, match=r"__init__\(self, config\)"):

        @preprocess_op("bad-init")
        class BadInitOp:
            config = _Config

            def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
                return lf


def test_decorator_defaults_scope_to_partition() -> None:
    @preprocess_op("default-scope")
    class DefaultScopeOp:
        config = _Config

        def __init__(self, config: _Config) -> None:
            self.config = config

        def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
            return lf

    assert DefaultScopeOp.scope == "partition"


def test_decorator_accepts_dataset_scope() -> None:
    @preprocess_op("dataset-scope")
    class DatasetScopeOp:
        scope = "dataset"
        config = _Config

        def __init__(self, config: _Config) -> None:
            self.config = config

        def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
            return lf

    assert DatasetScopeOp.scope == "dataset"


def test_decorator_accepts_explicit_partition_scope() -> None:
    @preprocess_op("partition-scope")
    class PartitionScopeOp:
        scope = "partition"
        config = _Config

        def __init__(self, config: _Config) -> None:
            self.config = config

        def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
            return lf

    assert PartitionScopeOp.scope == "partition"


@pytest.mark.parametrize("bad_scope", ["row", "partition-level", "", None, 1])
def test_decorator_rejects_invalid_scope(bad_scope: object) -> None:
    with pytest.raises(TypeError, match="'scope' as 'dataset' or 'partition'"):

        @preprocess_op("bad-scope")
        class BadScopeOp:
            scope = bad_scope
            config = _Config

            def __init__(self, config: _Config) -> None:
                self.config = config

            def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
                return lf


# ------------------------------------------------------------- registry


def _ref(
    name: str,
    module: str = "demo.ops",
    cls: str = "DemoOp",
    origin: str = "project",
) -> OpRef:
    return OpRef(name=name, module=module, cls=cls, origin=origin)  # type: ignore[arg-type]


def test_registry_rejects_duplicate_names_naming_both_refs() -> None:
    first = _ref("dup", module="one.ops", cls="OneOp")
    second = _ref("dup", module="two.ops", cls="TwoOp")
    with pytest.raises(ValueError) as excinfo:
        OpRegistry((first, second))
    message = str(excinfo.value)
    assert "one.ops" in message and "OneOp" in message
    assert "two.ops" in message and "TwoOp" in message


def test_registry_resolves_ref_and_suggests_on_unknown() -> None:
    ref = _ref("lowercase")
    registry = OpRegistry((ref,))
    assert registry.resolve("lowercase") is ref

    with pytest.raises(ValueError, match=r"did you mean \['lowercase'\]"):
        registry.resolve("lowercas")


def test_registry_load_class_verifies_decorator_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "mismatched_project_op"
    (tmp_path / f"{module_name}.py").write_text(
        """
from pydantic import BaseModel

from neurogen.data.preprocess.ops import preprocess_op


class Cfg(BaseModel):
    cols: tuple[str, ...]


@preprocess_op("actual-name")
class ActualOp:
    config = Cfg

    def __init__(self, config):
        self.config = config

    def process(self, lf, ctx):
        return lf
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    ref = OpRef(
        name="declared-name",
        module=module_name,
        cls="ActualOp",
        origin="project",
    )
    try:
        with pytest.raises(ValueError, match="is registered as 'actual-name'"):
            OpRegistry((ref,)).load_class(ref)
    finally:
        sys.modules.pop(module_name, None)


# ------------------------------------------------------------ discovery


def _make_project(
    tmp_path: Path,
    package: str,
    files: dict[str, str] | None = None,
) -> Project:
    """Write ``<package>/preprocess/*`` sources and return a fake project."""
    preprocess_dir = tmp_path.joinpath(*package.split("."), "preprocess")
    preprocess_dir.mkdir(parents=True)
    (preprocess_dir / "__init__.py").write_text("", encoding="utf-8")
    for filename, source in (files or {}).items():
        (preprocess_dir / filename).write_text(source, encoding="utf-8")
    marker = tmp_path / "neurogen.toml"
    marker.write_text("", encoding="utf-8")
    return Project(
        root=tmp_path,
        package=package,
        experiments=f"{package}.experiments",
        marker=marker,
    )


_TWO_OPS_SOURCE = '''
from pydantic import BaseModel

from neurogen.data.preprocess.ops import preprocess_op


class FirstConfig(BaseModel):
    cols: tuple[str, ...]


class SecondConfig(BaseModel):
    cols: tuple[str, ...]


@preprocess_op("first-op")
class FirstOp:
    config = FirstConfig

    def process(self, lf):
        return lf


def helper() -> None:
    """Undecorated module-level callable, not an op."""


@preprocess_op("second-op")
class SecondOp:
    config = SecondConfig

    def process(self, lf):
        return lf
'''


def test_discovery_finds_decorated_classes_without_importing(
    tmp_path: Path,
) -> None:
    project = _make_project(
        tmp_path,
        "demopkg",
        {
            "ops.py": _TWO_OPS_SOURCE,
            # Underscore-prefixed modules are private and must be skipped even
            # though they hold a decorated class.
            "_private.py": _TWO_OPS_SOURCE,
        },
    )
    expected_source = (
        tmp_path / "demopkg" / "preprocess" / "ops.py"
    )
    module = "demopkg.preprocess.ops"

    refs = discover_project_ops(project)

    assert [ref.name for ref in refs] == ["first-op", "second-op"]
    for ref in refs:
        assert ref.origin == "project"
        assert ref.module == module
        assert ref.source == expected_source
    assert [ref.cls for ref in refs] == ["FirstOp", "SecondOp"]
    # The helper function is not a class and must be ignored.
    assert "helper" not in {ref.cls for ref in refs}
    # Discovery is static: importing the module would add it to sys.modules.
    assert module not in sys.modules


def test_discovery_rejects_non_literal_decorator_name(tmp_path: Path) -> None:
    project = _make_project(
        tmp_path,
        "badpkg",
        {
            "bad.py": '''
from pydantic import BaseModel

from neurogen.data.preprocess.ops import preprocess_op

NAME = "dynamic-op"


class Cfg(BaseModel):
    cols: tuple[str, ...]


@preprocess_op(NAME)
class BadOp:
    config = Cfg

    def process(self, lf):
        return lf
''',
        },
    )
    with pytest.raises(ValueError) as excinfo:
        discover_project_ops(project)
    message = str(excinfo.value)
    assert "bad.py" in message
    assert "BadOp" in message


def test_discovery_ignores_underscore_modules(tmp_path: Path) -> None:
    project = _make_project(
        tmp_path,
        "privpkg",
        {"_hidden.py": _TWO_OPS_SOURCE},
    )
    assert discover_project_ops(project) == []


# ------------------------------------------------------- registry build


def test_build_op_registry_builtin_only_is_sorted() -> None:
    registry = build_op_registry(None)
    assert registry.names() == [
        "byte-encoding",
        "dropna",
        "embed",
        "filter-content",
        "filter-eq",
        "filter-ge",
        "filter-html-error",
        "filter-in",
        "filter-language",
        "filter-lt",
        "lowercase",
        "mark-language",
        "require-terminal-period",
        "tokenise",
        "trim",
    ]
    assert len(registry.names()) == len(BUILTIN_OPS) == 15
    for name in registry.names():
        assert registry.resolve(name).origin == "builtin"


def test_build_op_registry_merges_project_ops(tmp_path: Path) -> None:
    project = _make_project(
        tmp_path,
        "mergepkg",
        {"ops.py": _TWO_OPS_SOURCE},
    )
    registry = build_op_registry(project)
    assert len(registry.names()) == len(BUILTIN_OPS) + 2
    assert registry.resolve("first-op").origin == "project"
    assert registry.resolve("second-op").origin == "project"
    assert registry.resolve("lowercase").origin == "builtin"


def test_build_op_registry_rejects_builtin_collision(tmp_path: Path) -> None:
    project = _make_project(
        tmp_path,
        "clashpkg",
        {
            "ops.py": '''
from pydantic import BaseModel

from neurogen.data.preprocess.ops import preprocess_op


class Cfg(BaseModel):
    cols: tuple[str, ...]


@preprocess_op("lowercase")
class LowercaseImpostor:
    config = Cfg

    def process(self, lf):
        return lf
''',
        },
    )
    with pytest.raises(
        ValueError, match="duplicate preprocess op name 'lowercase'"
    ):
        build_op_registry(project)


# ----------------------------------------------------------- lazy load

_LOADABLE_SOURCE = '''
import polars as pl
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op


class AddColumnConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    value: int


@preprocess_op("add-column")
class AddColumnOp:
    config = AddColumnConfig

    def __init__(self, config: AddColumnConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
        del ctx
        return lf.with_columns(pl.lit(self.config.value).alias(self.config.name))
'''


def _loadable_ref(module_name: str, tmp_path: Path) -> OpRef:
    (tmp_path / f"{module_name}.py").write_text(
        _LOADABLE_SOURCE, encoding="utf-8"
    )
    return OpRef(
        name="add-column",
        module=module_name,
        cls="AddColumnOp",
        origin="project",
        source=tmp_path / f"{module_name}.py",
    )


def test_load_op_builds_instance_and_processes_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "loadable_project_op"
    ref = _loadable_ref(module_name, tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        registry = OpRegistry((ref,))
        cls = registry.load_class(ref)
        assert cls.__preprocess_op_name__ == "add-column"

        op = load_op(
            OpStep(
                op="add-column",
                module=module_name,
                cls="AddColumnOp",
                config={"name": "score", "value": 7},
            )
        )
        frame = op.process(pl.LazyFrame({"title": ["a"]}), None)
        assert isinstance(frame, pl.LazyFrame)
        assert frame.collect()["score"].to_list() == [7]
    finally:
        sys.modules.pop(module_name, None)


def test_load_op_rejects_invalid_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "invalid_config_op"
    _loadable_ref(module_name, tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(ValidationError, match="name"):
            load_op(
                OpStep(
                    op="add-column",
                    module=module_name,
                    cls="AddColumnOp",
                    config={"value": 7},
                )
            )
    finally:
        sys.modules.pop(module_name, None)


_RAISING_CONSTRUCTOR_SOURCE = """
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op


class Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]


@preprocess_op("raises-on-init")
class RaisesOnInitOp:
    config = Cfg

    def __init__(self, config: Cfg) -> None:
        raise TypeError("constructor refuses")

    def process(self, lf, ctx):
        return lf
"""


def test_load_op_wraps_constructor_type_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "raising_constructor_op"
    (tmp_path / f"{module_name}.py").write_text(
        _RAISING_CONSTRUCTOR_SOURCE, encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(
            ValueError,
            match=r"raises-on-init.*cannot be constructed.*constructor refuses",
        ):
            load_op(
                OpStep(
                    op="raises-on-init",
                    module=module_name,
                    cls="RaisesOnInitOp",
                    config={"cols": ["text"]},
                )
            )
    finally:
        sys.modules.pop(module_name, None)


def test_load_op_rejects_decorator_name_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "mismatched_load_op"
    _loadable_ref(module_name, tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(ValueError, match="registered as 'add-column'"):
            load_op(
                OpStep(
                    op="other-name",
                    module=module_name,
                    cls="AddColumnOp",
                    config={"name": "score", "value": 7},
                )
            )
    finally:
        sys.modules.pop(module_name, None)


# --------------------------------------------------- project op end to end

_PROJECT_E2E_SOURCE = '''
import polars as pl
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op


class ShoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]


@preprocess_op("shout")
class ShoutOp:
    config = ShoutConfig

    def __init__(self, config: ShoutConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx) -> pl.LazyFrame:
        del ctx
        return lf.with_columns(
            [pl.col(col).str.to_uppercase() for col in self.config.cols]
        )
'''


class _NoopRuntime:
    supported_source_backends: set[str] = {"local"}


def test_project_op_runs_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Discover a project op, parse it, and execute it through a job."""
    project = _make_project(tmp_path, "e2epkg", {"shout.py": _PROJECT_E2E_SOURCE})
    (tmp_path / "e2epkg" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        registry = build_op_registry(project)
        steps = _parse_ops(["shout:cols=text"], registry=registry)
        assert [step.op for step in steps] == ["shout"]

        base_dir = tmp_path / "data"
        origin_dir = base_dir / "src"
        origin_dir.mkdir(parents=True)
        pl.DataFrame({"text": ["hello", "world"]}).write_parquet(
            origin_dir / "part_0.parquet"
        )
        job = PreprocessJob(
            origin=LocalDataSource(base_dir=base_dir, name="src"),
            destination=LocalDataSource(base_dir=base_dir, name="dst"),
            steps=steps,
        )
        result = run_preprocess_pipeline(job, _NoopRuntime())  # type: ignore[arg-type]

        files = sorted(result.resolve_output().glob("*.parquet"))
        assert files, f"no parquet output in {result.resolve_output()}"
        assert pl.read_parquet(files)["text"].to_list() == ["HELLO", "WORLD"]
    finally:
        sys.modules.pop("e2epkg.preprocess.shout", None)
