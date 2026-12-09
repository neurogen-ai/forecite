"""Contract tests for embedder references, the local model store and dispatch.

Covers ``data.preprocess.model_ref`` (reference parsing and name validation),
``data.preprocess.models`` (the ``[models]`` registry and :class:`ModelStore`),
``SelectedOutputEmbedder`` and the ``hf``/``local``/``tf`` dispatch in
``data.preprocess.embed``, plus the runtime wiring that registers ``[models]``.

Torch-free: every construction path replaces ``ModelStore._load_weights``, so
these tests exercise configuration, code import and option plumbing without
the ML stacks.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from neurogen.config.env import Env
from neurogen.data.preprocess import models as models_mod
from neurogen.data.preprocess.embed import SelectedOutputEmbedder, TextEmbedder, get_embedder
from neurogen.data.preprocess.model_ref import (
    BANNED_NAME_CHARS,
    DEFAULT_SCHEME,
    SCHEMES,
    ModelRef,
    parse_model_ref,
    validate_model_name,
)
from neurogen.data.preprocess.models import (
    ModelSpec,
    ModelStore,
    register_model,
    register_models,
)
from neurogen.runtime.factory import build_runtime
from neurogen.runtime.local import LocalRuntime


# ---- fixtures and helpers ----


class _NoWeightStore(ModelStore):
    """Records the weight load instead of importing torch."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.weight_calls: list[tuple[Path, object]] = []

    def _load_weights(self, model, weights, device) -> None:
        self.weight_calls.append((weights, device))


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Isolate MODEL_REGISTRY per test; monkeypatch restores it afterwards."""
    fresh: dict = {}
    monkeypatch.setattr(models_mod, "MODEL_REGISTRY", fresh)
    return fresh


BUILD_BODY = """
class _Model:
    def __init__(self):
        self.config = None
        self.embed_options = None
        self.state = None

    def load_state_dict(self, state):
        self.state = state


def build_model(config, *, device=None, dtype=None, **embed_options):
    model = _Model()
    model.config = config
    model.embed_options = embed_options
    return model
"""

CLASSES_BODY = """
class CONFIG_CLASS:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class MODEL_CLASS:
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.state = None

    def load_state_dict(self, state):
        self.state = state
"""

#: A dict-returning model with a dynamic output shape, like ``RH_LM``.
EMBEDDER_BODY = '''
from neurogen.data.preprocess.embed import SelectedOutputEmbedder


class _FakeModel:
    def __init__(self):
        self.output = "last_hidden_state"
        self.hidden_cutoff = 1

    @property
    def output_shape(self):
        if self.output == "selected_hidden":
            return (self.hidden_cutoff, 3)
        return (3,)

    def encode(self, texts):
        return [
            {
                "last_hidden_state": [1.0, 2.0, 3.0],
                "selected_hidden": [[1.0, 2.0, 3.0]] * self.hidden_cutoff,
            }
            for _ in texts
        ]

    def load_state_dict(self, state, strict=True):
        return True


def build_model(config, *, device=None, dtype=None, **embed_options):
    return SelectedOutputEmbedder(
        _FakeModel(),
        output=embed_options.get("output"),
        hidden_cutoff=embed_options.get("hidden_cutoff"),
    )
'''


def _write_fixture(tmp_path: Path, code_body: str) -> dict[str, ModelSpec]:
    (tmp_path / "config.json").write_text(json.dumps({"d_model": 8}))
    (tmp_path / "model.py").write_text(code_body)
    (tmp_path / "weights.pt").write_text("placeholder")
    (tmp_path / "tokenizer.json").write_text("{}")
    return {
        "demo": ModelSpec(
            config=Path("config.json"),
            code=Path("model.py"),
            weights=Path("weights.pt"),
            tokenizer=Path("tokenizer.json"),
        )
    }


def _write_embedder_model(tmp_path: Path) -> None:
    """Write an embedder model whose config sets ``d_model`` to 3."""
    (tmp_path / "config.json").write_text(json.dumps({"d_model": 3}))
    (tmp_path / "model.py").write_text(EMBEDDER_BODY)
    (tmp_path / "weights.pt").write_text("placeholder")
    (tmp_path / "tokenizer.json").write_text("{}")


def _entry(tmp_path: Path, *, absolute: bool = False) -> dict[str, dict[str, str]]:
    def path(name: str) -> str:
        full = tmp_path / name
        return str(full) if absolute else name

    return {
        "demo": {
            "config": path("config.json"),
            "code": path("model.py"),
            "weights": path("weights.pt"),
            "tokenizer": path("tokenizer.json"),
        }
    }


def _patch_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ModelStore, "_load_weights", lambda self, model, weights, device: None
    )


class _DictModel:
    """Minimal dict-returning model with a dynamic shape, like RH_LM."""

    def __init__(self, output: str = "last_hidden_state", hidden_cutoff: int = 1) -> None:
        self.output = output
        self.hidden_cutoff = hidden_cutoff
        self.state = None

    @property
    def output_shape(self) -> tuple[int, ...]:
        if self.output == "selected_hidden":
            return (self.hidden_cutoff, 3)
        return (3,)

    def encode(self, texts: list[str]) -> list[dict]:
        return [
            {
                "last_hidden_state": [1.0, 2.0, 3.0],
                "selected_hidden": [[1.0, 2.0, 3.0]] * self.hidden_cutoff,
            }
            for _ in texts
        ]

    def load_state_dict(self, state, strict: bool = True) -> bool:
        self.state = state
        return True


# ---- model reference parsing ----


class TestModelRefParsing:
    def test_scheme_constants(self) -> None:
        assert SCHEMES == ("hf", "local", "tf")
        assert DEFAULT_SCHEME == "hf"
        assert set(BANNED_NAME_CHARS) == {":", "/", "\\", '"', "'"}

    def test_bare_name_defaults_to_hf(self) -> None:
        ref = parse_model_ref("modernbert-base")
        assert ref == ModelRef(scheme="hf", name="modernbert-base")
        assert ref.reference == "hf:modernbert-base"

    @pytest.mark.parametrize(
        ("reference", "scheme", "name"),
        [
            pytest.param("hf:gpt-oss-120b", "hf", "gpt-oss-120b", id="hf"),
            pytest.param("local:rhlm-small", "local", "rhlm-small", id="local"),
            pytest.param("tf:some-model", "tf", "some-model", id="tf"),
        ],
    )
    def test_explicit_scheme(self, reference: str, scheme: str, name: str) -> None:
        ref = parse_model_ref(reference)
        assert (ref.scheme, ref.name) == (scheme, name)
        assert ref.reference == reference

    def test_whitespace_is_stripped(self) -> None:
        assert parse_model_ref("  local:name  ") == ModelRef("local", "name")
        assert parse_model_ref("  name  ") == ModelRef("hf", "name")

    @pytest.mark.parametrize(
        ("reference", "fragments"),
        [
            pytest.param(
                "",
                ("Empty model reference", "<scheme>:<name>", "hf, local, tf"),
                id="empty",
            ),
            pytest.param(
                "   ",
                ("Empty model reference", "<scheme>:<name>", "hf, local, tf"),
                id="whitespace-only",
            ),
            pytest.param(
                "bogus:x",
                (
                    "Unknown model scheme 'bogus'",
                    "bogus:x",
                    "<scheme>:<name>",
                    "hf, local, tf",
                ),
                id="unknown-scheme",
            ),
            pytest.param(
                "local:",
                ("missing a name", "local:", "<scheme>:<name>", "hf, local, tf"),
                id="missing-name",
            ),
            pytest.param(
                "local:a:b",
                (
                    "Unexpected ':'",
                    "local:a:b",
                    "<scheme>:<name>",
                    "hf, local, tf",
                ),
                id="extra-colon",
            ),
        ],
    )
    def test_malformed_reference_fails(
        self, reference: str, fragments: tuple[str, ...]
    ) -> None:
        with pytest.raises(ValueError) as excinfo:
            parse_model_ref(reference)
        message = str(excinfo.value)
        for fragment in fragments:
            assert fragment in message


class TestModelNameValidation:
    @pytest.mark.parametrize("char", [":", "/", "\\", '"', "'"])
    def test_banned_character_rejected(self, char: str) -> None:
        with pytest.raises(ValueError) as excinfo:
            validate_model_name(f"bad{char}name")
        message = str(excinfo.value)
        assert "Invalid character" in message
        assert repr(char) in message
        assert repr(f"bad{char}name") in message
        assert "banned characters" in message

    def test_empty_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            validate_model_name("")

    def test_clean_name_accepted(self) -> None:
        validate_model_name("rhlm-small")


# ---- ModelStore ----


class TestModelStore:
    def test_available_is_sorted(self, tmp_path: Path) -> None:
        registry = _write_fixture(tmp_path, BUILD_BODY)
        registry["aaa"] = registry["demo"]
        store = _NoWeightStore(root=tmp_path, registry=registry)
        assert store.available() == ["aaa", "demo"]

    def test_unknown_name_lists_available(self, tmp_path: Path) -> None:
        store = _NoWeightStore(
            root=tmp_path,
            registry={
                "demo": ModelSpec(Path("c"), Path("m"), Path("w"), Path("t"))
            },
        )
        with pytest.raises(ValueError, match="Unknown model 'nope'.*demo"):
            store.resolve("nope")

    def test_resolve_prepends_root(self, tmp_path: Path) -> None:
        registry = _write_fixture(tmp_path, BUILD_BODY)
        store = _NoWeightStore(root=tmp_path, registry=registry)
        resolved = store.resolve("demo")
        assert resolved.config == tmp_path / "config.json"
        assert resolved.code == tmp_path / "model.py"
        assert resolved.weights == tmp_path / "weights.pt"
        assert store.tokenizer_path("demo") == tmp_path / "tokenizer.json"

    def test_load_config_reads_json(self, tmp_path: Path) -> None:
        registry = _write_fixture(tmp_path, BUILD_BODY)
        store = ModelStore(root=tmp_path, registry=registry)
        assert store.load_config("demo") == {"d_model": 8}

    def test_load_code_imports_file(self, tmp_path: Path) -> None:
        registry = _write_fixture(tmp_path, BUILD_BODY)
        store = ModelStore(root=tmp_path, registry=registry)
        module = store.load_code("demo")
        assert callable(module.build_model)

    def test_construct_separates_config_overrides_from_embed_options(
        self, tmp_path: Path
    ) -> None:
        registry = _write_fixture(tmp_path, BUILD_BODY)
        store = _NoWeightStore(root=tmp_path, registry=registry)
        model = store.construct(
            "demo",
            device="cpu",
            config_overrides={"d_model": 16},
            embed_options={"output": "selected_hidden", "hidden_cutoff": 3},
        )
        # Architecture override lands in config; inference options do not.
        assert model.config == {"d_model": 16}
        assert model.embed_options == {"output": "selected_hidden", "hidden_cutoff": 3}
        assert store.weight_calls == [(tmp_path / "weights.pt", "cpu")]

    def test_construct_falls_back_to_config_and_model_classes(
        self, tmp_path: Path
    ) -> None:
        registry = _write_fixture(tmp_path, CLASSES_BODY)
        store = _NoWeightStore(root=tmp_path, registry=registry)
        model = store.construct("demo", device="cpu", dtype="float32")
        assert model.cfg.kwargs == {"d_model": 8}
        assert model.device == "cpu"
        assert model.dtype == "float32"

    def test_embed_options_without_factory_rejected(self, tmp_path: Path) -> None:
        registry = _write_fixture(tmp_path, CLASSES_BODY)
        store = _NoWeightStore(root=tmp_path, registry=registry)
        with pytest.raises(TypeError, match="build_model factory"):
            store.construct("demo", embed_options={"output": "x"})


# ---- module-level registry ----


class TestRegisterModel:
    def test_registers_spec(self, registry: dict) -> None:
        spec = register_model(
            "unit-test-model",
            config="c.json",
            code="m.py",
            weights="w.pt",
            tokenizer="t.json",
        )
        expected = ModelSpec(
            Path("c.json"), Path("m.py"), Path("w.pt"), Path("t.json")
        )
        assert spec == expected
        assert registry["unit-test-model"] == expected

    @pytest.mark.parametrize("char", [":", "/", "\\", '"', "'"])
    def test_rejects_banned_characters(self, char: str, registry: dict) -> None:
        with pytest.raises(ValueError) as excinfo:
            register_model(
                f"bad{char}name",
                config="c.json",
                code="m.py",
                weights="w.pt",
                tokenizer="t.json",
            )
        message = str(excinfo.value)
        assert "Invalid character" in message
        assert repr(char) in message
        assert repr(f"bad{char}name") in message
        assert "banned characters" in message
        assert registry == {}

    def test_rejects_empty_name(self, registry: dict) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            register_model(
                "",
                config="c.json",
                code="m.py",
                weights="w.pt",
                tokenizer="t.json",
            )


class TestRegisterModels:
    def test_registers_and_resolves_relative(
        self, tmp_path: Path, registry: dict
    ) -> None:
        _write_embedder_model(tmp_path)
        names = register_models(_entry(tmp_path), base=tmp_path)
        assert names == ["demo"]
        spec = registry["demo"]
        assert spec.config == tmp_path / "config.json"
        assert spec.code == tmp_path / "model.py"
        assert spec.weights == tmp_path / "weights.pt"
        assert spec.tokenizer == tmp_path / "tokenizer.json"

    def test_keeps_absolute_paths(self, tmp_path: Path, registry: dict) -> None:
        _write_embedder_model(tmp_path)
        register_models(_entry(tmp_path, absolute=True), base=tmp_path)
        spec = registry["demo"]
        assert spec.config == tmp_path / "config.json"
        assert spec.weights == tmp_path / "weights.pt"

    def test_defaults_base_to_project_root(
        self, tmp_path: Path, registry: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_embedder_model(tmp_path)
        (tmp_path / "neurogen.toml").write_text(
            '[project]\npackage = "demo"\n', encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        register_models(_entry(tmp_path))
        assert registry["demo"].config == tmp_path / "config.json"

    @pytest.mark.parametrize(
        ("models", "match"),
        [
            pytest.param(
                ["not", "a", "mapping"], "must be a mapping", id="non-mapping"
            ),
            pytest.param(
                {"demo": "nope"}, r"\[models.demo\] must be a table", id="non-table-entry"
            ),
            pytest.param(
                {
                    "demo": {
                        "config": "c.json",
                        "code": "m.py",
                        "weights": "w.pt",
                        "tokenizer": "t.json",
                        "bogus": "x",
                    }
                },
                r"\[models.demo\] has unknown keys \['bogus'\]",
                id="unknown-key",
            ),
            pytest.param(
                {"demo": {"config": "c.json", "code": "m.py", "tokenizer": "t.json"}},
                r"\[models.demo\] is missing required keys \['weights'\]",
                id="missing-key",
            ),
            pytest.param(
                {
                    "demo": {
                        "config": "c.json",
                        "code": "m.py",
                        "weights": 5,
                        "tokenizer": "t.json",
                    }
                },
                r"\[models.demo\].weights must be a string path",
                id="non-string-path",
            ),
        ],
    )
    def test_rejects_malformed_table(
        self, models, match: str, registry: dict
    ) -> None:
        with pytest.raises(ValueError, match=match):
            register_models(models)
        assert registry == {}

    def test_rejects_banned_name(self, registry: dict) -> None:
        entry = {
            "config": "c.json",
            "code": "m.py",
            "weights": "w.pt",
            "tokenizer": "t.json",
        }
        with pytest.raises(ValueError, match=r"Invalid character '/' in model name"):
            register_models({"bad/name": entry})


# ---- SelectedOutputEmbedder ----


class TestSelectedOutputEmbedder:
    def test_output_shape_delegates_to_model(self) -> None:
        model = _DictModel(output="selected_hidden", hidden_cutoff=4)
        embedder = SelectedOutputEmbedder(model)
        assert embedder.output_shape == (4, 3)

    def test_encode_selects_last_hidden_state(self) -> None:
        embedder = SelectedOutputEmbedder(_DictModel())
        assert embedder.output_shape == (3,)
        assert embedder.encode(["a", "b"]) == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]

    def test_selecting_output_updates_model_shape(self) -> None:
        model = _DictModel()
        embedder = SelectedOutputEmbedder(
            model, output="selected_hidden", hidden_cutoff=2
        )
        assert model.output == "selected_hidden"
        assert model.hidden_cutoff == 2
        assert embedder.output == "selected_hidden"
        assert embedder.output_shape == (2, 3)
        assert embedder.encode(["a"]) == [[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]]

    def test_unknown_output_key_raises_with_available_keys(self) -> None:
        embedder = SelectedOutputEmbedder(_DictModel(), output="nope")
        with pytest.raises(KeyError) as excinfo:
            embedder.encode(["a"])
        message = str(excinfo.value)
        assert "nope" in message
        assert "last_hidden_state" in message
        assert "selected_hidden" in message

    def test_load_state_dict_delegates_to_model(self) -> None:
        model = _DictModel()
        embedder = SelectedOutputEmbedder(model)
        embedder.load_state_dict({"w": 1})
        assert model.state == {"w": 1}

    def test_satisfies_protocol(self) -> None:
        assert isinstance(SelectedOutputEmbedder(_DictModel()), TextEmbedder)


# ---- scheme dispatch ----


class TestEmbedderDispatch:
    def test_local_end_to_end(self, tmp_path: Path, registry: dict, monkeypatch) -> None:
        _write_embedder_model(tmp_path)
        # Absolute paths: the dispatch path builds a rootless ModelStore.
        registry["unit_local"] = ModelSpec(
            config=tmp_path / "config.json",
            code=tmp_path / "model.py",
            weights=tmp_path / "weights.pt",
            tokenizer=tmp_path / "tokenizer.json",
        )
        _patch_weights(monkeypatch)

        embedder = get_embedder(
            "local:unit_local", output="last_hidden_state", device="cpu"
        )
        assert isinstance(embedder, TextEmbedder)
        assert embedder.output_shape == (3,)
        assert embedder.encode(["a", "b"]) == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]

    def test_local_unknown_reports_model_store_error(self, registry: dict) -> None:
        with pytest.raises(ValueError, match="Unknown model 'definitely-missing'"):
            get_embedder("local:definitely-missing")

    def test_local_banned_character_fails_loudly(self, registry: dict) -> None:
        with pytest.raises(ValueError, match="Invalid character '/"):
            get_embedder("local:bad/name")

    def test_hf_lookup_and_bare_alias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import neurogen.data.preprocess.embed as embed_mod

        # Skip the lazy torch-backed import and serve the hf registry directly;
        # a bare name must reach the same registry as its explicit hf: form.
        class _Dummy:
            output_shape = (1,)

            def encode(self, texts: list[str]) -> list[list[float]]:
                return [[0.0] for _ in texts]

        monkeypatch.setattr(embed_mod, "_HF_LOADED", True)
        monkeypatch.setattr(embed_mod, "_EMBEDDERS", {"unit-dummy": _Dummy})

        assert isinstance(get_embedder("hf:unit-dummy"), _Dummy)
        assert isinstance(get_embedder("unit-dummy"), _Dummy)

    def test_unknown_hf_reports_registry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import neurogen.data.preprocess.embed as embed_mod

        monkeypatch.setattr(embed_mod, "_HF_LOADED", True)
        with pytest.raises(
            ValueError, match="Unknown hf embedder 'definitely-not-registered'"
        ):
            get_embedder("definitely-not-registered")

    def test_tf_scheme_not_implemented(self) -> None:
        with pytest.raises(NotImplementedError, match="tf"):
            get_embedder("tf:some-model")


# ---- runtime wiring of [models] ----


class TestLocalRuntimeModelWiring:
    def test_registers_models_from_env(
        self, tmp_path: Path, registry: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_embedder_model(tmp_path)
        _patch_weights(monkeypatch)
        env = Env(
            tracking_uri="http://127.0.0.1:5000",
            artifact_uri="mlflow://",
            models=_entry(tmp_path, absolute=True),
        )
        runtime = LocalRuntime(env=env)
        assert "demo" in registry

        embedder = runtime.get_embedder(
            "local:demo", output="selected_hidden", hidden_cutoff=2
        )
        assert embedder.output_shape == (2, 3)
        assert embedder.encode(["a"]) == [[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]]

    def test_without_env_does_not_touch_registry(self, registry: dict) -> None:
        LocalRuntime()
        assert registry == {}

    def test_get_embedder_resolves_after_register_models(
        self, tmp_path: Path, registry: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_embedder_model(tmp_path)
        _patch_weights(monkeypatch)
        register_models(_entry(tmp_path, absolute=True))
        embedder = get_embedder("local:demo")
        assert embedder.output_shape == (3,)
        assert embedder.encode(["a", "b"]) == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]

    def test_build_runtime_local_registers_models(
        self, tmp_path: Path, registry: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_embedder_model(tmp_path)
        _patch_weights(monkeypatch)
        env = Env(
            tracking_uri="http://127.0.0.1:5000",
            artifact_uri="mlflow://",
            models=_entry(tmp_path, absolute=True),
        )
        runtime = build_runtime("local", env)
        assert isinstance(runtime, LocalRuntime)
        assert runtime.get_embedder("local:demo").output_shape == (3,)


def test_config_example_has_models_block() -> None:
    path = Path(__file__).resolve().parents[2] / "config" / "config.example.toml"
    data = tomllib.loads(path.read_text())
    entry = data["models"]["rhlm-example"]
    assert set(entry) == {"config", "code", "weights", "tokenizer"}
