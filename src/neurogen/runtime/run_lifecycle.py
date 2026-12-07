"""Client-side MLflow run creation shared by every runtime (plan 2.0 P6).

The runtime wrapper owns the run lifecycle: it creates the run on the client
(so naming and parenting stay client-side), stamps the id onto the job via
``dataclasses.replace``, and only then dispatches. The pipeline resumes the
run by id inside whatever venue executes it.
"""

from __future__ import annotations

from logging import getLogger

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID

from neurogen.config.env import Env
from neurogen.runtime.mlflow_auth import check_tracking_access
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


def create_run(
    *,
    env: Env,
    experiment_name: str,
    run_name: str,
    parent_id: str | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Create an MLflow run client-side and return its id.

    Uses the low-level client so the fluent active-run stack stays free for
    the pipeline to resume by ``run_id``. ``tags`` carries the launching app's
    provenance (run type plus ``config.source``/``config.sha256``); the parent
    id is merged into it here so callers never spell the MLflow tag.
    """
    mlflow.set_tracking_uri(env.tracking_uri)
    # Loud early gate: a rejected/missing Cloudflare Access service token
    # raises MlflowAuthError here rather than surfacing later as an opaque 401.
    logger.info(
        "MLflow: checking tracking access for experiment %r", experiment_name
    )
    check_tracking_access(env.tracking_uri)
    logger.info("MLflow: tracking access passed; resolving experiment")
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.info("MLflow: creating experiment %r", experiment_name)
        experiment_id = client.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id
        logger.info("MLflow: using experiment id %s", experiment_id)

    run_tags = dict(tags) if tags else {}
    if parent_id:
        run_tags[MLFLOW_PARENT_RUN_ID] = parent_id
    logger.info("MLflow: creating run %r", run_name)
    run = client.create_run(
        experiment_id=experiment_id,
        run_name=run_name,
        tags=run_tags or None,
    )
    logger.info("MLflow: created run %s", run.info.run_id)
    return run.info.run_id


def set_run_name(run_id: str, name: str) -> None:
    """Update the display name of an existing run.

    The wrapper creates runs before the model class is known; pipelines call
    this once they can compose the final name.
    """
    MlflowClient().set_tag(run_id, "mlflow.runName", name)
