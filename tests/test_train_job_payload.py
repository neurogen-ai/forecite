"""Config provenance fields on the train/eval job payloads.

The fields cross the Modal wire, so they must stay plain strings: the wire
guard rejects ``pathlib`` objects before ``spawn`` because a 3.13 client
pickles ``pathlib._local.PosixPath``, which a 3.12 image cannot import.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from neurogen.config.env import Env
from neurogen.runtime.modal_env import assert_no_paths
from neurogen.training.pipeline.eval import EvalJob
from neurogen.training.pipeline.train import TrainJob

_SOURCE = "https://configs.example/run.py"
_DIGEST = "b" * 64


def _env() -> Env:
    return Env(tracking_uri="http://127.0.0.1:5000", artifact_loc="/tmp/artifacts")


def _train_job(**overrides: object) -> TrainJob:
    fields: dict[str, object] = {
        "experiment_name": "probe",
        "experiment_source": b"experiment_name = 'probe'\n",
        "run_name": "probe",
        "env": _env(),
        "config_source": _SOURCE,
        "config_sha256": _DIGEST,
    }
    fields.update(overrides)
    return TrainJob(**fields)  # type: ignore[arg-type]


def _eval_job(**overrides: object) -> EvalJob:
    fields: dict[str, object] = {
        "run_id": "train-run-1",
        "epoch": 1,
        "env": _env(),
        "config_source": _SOURCE,
        "config_sha256": _DIGEST,
    }
    fields.update(overrides)
    return EvalJob(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize("job", [_train_job(), _eval_job()])
def test_provenance_fields_are_strings(job: TrainJob | EvalJob) -> None:
    assert isinstance(job.config_source, str)
    assert isinstance(job.config_sha256, str)
    assert job.config_source == _SOURCE
    assert job.config_sha256 == _DIGEST


@pytest.mark.parametrize("job", [_train_job(), _eval_job()])
def test_provenance_fields_pass_the_modal_wire_guard(
    job: TrainJob | EvalJob,
) -> None:
    assert_no_paths(job)


@pytest.mark.parametrize("job", [_train_job(), _eval_job()])
def test_a_path_in_the_provenance_fields_is_rejected(
    job: TrainJob | EvalJob,
) -> None:
    with pytest.raises(ValueError, match="pathlib objects"):
        assert_no_paths(replace(job, config_source=Path("/tmp/config.py")))
