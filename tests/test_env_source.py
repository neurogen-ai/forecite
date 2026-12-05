import pytest

from neurogen.config.env import Env, _deep_update


def test_deep_update_replaces_nested_values() -> None:
    base: dict = {"local": {"base_dir": "/tmp/data"}}
    _deep_update(base, {"local": {"base_dir": "/new/data"}})
    assert base["local"]["base_dir"] == "/new/data"


def test_deep_update_adds_keys() -> None:
    base: dict = {"local": {"base_dir": "/tmp/data"}}
    _deep_update(base, {"modal": {"volume": "v"}})
    assert base["modal"]["volume"] == "v"
    assert base["local"]["base_dir"] == "/tmp/data"


def test_env_source_defaults() -> None:
    env = Env(
        tracking_uri="http://example.com",
        artifact_uri="mlflow://",
        source={"default": "modal", "modal": {"volume": "v"}},
    )
    assert env.source["default"] == "modal"


def test_env_models_defaults_to_empty() -> None:
    env = Env(tracking_uri="http://example.com", artifact_uri="mlflow://")
    assert env.models == {}


def test_env_models_are_exposed() -> None:
    env = Env(
        tracking_uri="http://example.com",
        artifact_uri="mlflow://",
        models={"demo": {"config": "c.json"}},
    )
    assert env.models["demo"]["config"] == "c.json"


def test_load_env_returns_models_mapping() -> None:
    from neurogen.config.env import load_env

    env = load_env()
    # The real config.toml may or may not carry [models]; it must be a dict.
    assert isinstance(env.models, dict)


def test_load_env_rejects_non_table_models(monkeypatch: pytest.MonkeyPatch) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(env_mod, "_load_toml", lambda: {"env": {}, "models": "nope"})
    with pytest.raises(ValueError, match=r"\[models\] must be a table"):
        env_mod.load_env()


def test_tracking_uri_chain_prefers_flag_then_env_then_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(
        env_mod,
        "_load_toml",
        lambda: {"env": {"tracking_uri": "sqlite:///toml.db"}},
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:5000")

    assert (
        env_mod.load_env(overrides={"tracking_uri": "http://flag:5000"}).tracking_uri
        == "http://flag:5000"
    )
    assert env_mod.load_env().tracking_uri == "http://env:5000"

    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    assert env_mod.load_env().tracking_uri == "sqlite:///toml.db"


def test_settings_tracking_uri_beats_project_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(
        env_mod,
        "_load_toml",
        lambda: {"env": {"tracking_uri": "sqlite:///project.db"}},
    )
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    env = env_mod.load_env(
        settings={"env": {"tracking_uri": "sqlite:///settings.db"}}
    )

    assert env.tracking_uri == "sqlite:///settings.db"


def test_env_artifact_uri_defaults_to_mlflow() -> None:
    env = Env(tracking_uri="http://example.com")
    assert env.artifact_uri == "mlflow://"


@pytest.mark.parametrize(
    "uri",
    ["mlflow://", "s3://bucket", "s3://bucket/artifacts/prefix"],
)
def test_env_accepts_supported_artifact_uris(uri: str) -> None:
    env = Env(tracking_uri="http://example.com", artifact_uri=uri)
    assert env.artifact_uri == uri


@pytest.mark.parametrize(
    ("uri", "canonical"),
    [
        ("MLFLOW://", "mlflow://"),
        ("S3://Bucket/Prefix", "s3://Bucket/Prefix"),
        ("s3://Bucket/Mixed-Case/Key", "s3://Bucket/Mixed-Case/Key"),
    ],
)
def test_env_canonicalizes_only_the_artifact_uri_scheme(
    uri: str, canonical: str
) -> None:
    env = Env(tracking_uri="http://example.com", artifact_uri=uri)
    assert env.artifact_uri == canonical


def test_load_env_canonicalizes_the_artifact_uri_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(env_mod, "_load_toml", lambda: {"env": {}})

    env = env_mod.load_env(
        overrides={"artifact_uri": "S3://Toml-Bucket/Prefix"}
    )

    assert env.artifact_uri == "s3://Toml-Bucket/Prefix"


@pytest.mark.parametrize("uri", ["http://mlflow:5000", "https://mlflow:5000"])
def test_env_rejects_http_artifact_uri_with_tracking_uri_guidance(uri: str) -> None:
    with pytest.raises(ValueError, match="--tracking-uri"):
        Env(tracking_uri="http://example.com", artifact_uri=uri)


@pytest.mark.parametrize("uri", ["file:///tmp/artifacts", "ftp://bucket/prefix"])
def test_env_rejects_unsupported_artifact_uri_scheme(uri: str) -> None:
    with pytest.raises(ValueError, match="Unsupported artifact URI scheme"):
        Env(tracking_uri="http://example.com", artifact_uri=uri)


def test_env_rejects_s3_artifact_uri_without_a_bucket() -> None:
    with pytest.raises(ValueError, match="must name a bucket"):
        Env(tracking_uri="http://example.com", artifact_uri="s3://")


def test_env_rejects_mlflow_artifact_uri_with_a_server_address() -> None:
    with pytest.raises(ValueError, match="server address"):
        Env(
            tracking_uri="http://example.com",
            artifact_uri="mlflow://mlflow.example.com",
        )


def test_load_env_artifact_uri_override_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(
        env_mod,
        "_load_toml",
        lambda: {"env": {"artifact_uri": "s3://toml-bucket/prefix"}},
    )

    env = env_mod.load_env(overrides={"artifact_uri": "mlflow://"})

    assert env.artifact_uri == "mlflow://"


def test_load_env_rejects_the_removed_artifact_loc_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(
        env_mod,
        "_load_toml",
        lambda: {"env": {"artifact_loc": "/tmp/artifacts"}},
    )

    with pytest.raises(ValueError, match=r"\[env\]\.artifact_loc was removed"):
        env_mod.load_env()
