"""Contract-5 tests for the gumbel_tau config field (plan v2.5.0, F7).

Pins pydantic validation (strictly positive, default 1.0) on both retrieval
configs. The retriever-side threading is pinned by the family freeze probe
(model_config capture) and the gumbel_tau parameter defaults to 1.0 so direct
constructions stay behaviour-identical.
"""

import pytest
from pydantic import ValidationError

from models.retrieval_forecast import RetrievalModelConfig
from models.retrieval_forecast_b import RetrievalModelConfigB

BASE_FIELDS = dict(
    n_heads=2, n_layers=1, vocab_size=64, embed_dim=16, hidden_dim=32,
    n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
)


@pytest.mark.parametrize("config_cls", [RetrievalModelConfig, RetrievalModelConfigB])
class TestGumbelTauConfig:
    def test_default_is_one(self, config_cls):
        assert config_cls(**BASE_FIELDS).gumbel_tau == 1.0

    @pytest.mark.parametrize("bad", [0, 0.0, -1.0])
    def test_non_positive_rejected(self, config_cls, bad):
        with pytest.raises(ValidationError):
            config_cls(**BASE_FIELDS, gumbel_tau=bad)

    def test_positive_accepted(self, config_cls):
        assert config_cls(**BASE_FIELDS, gumbel_tau=0.5).gumbel_tau == 0.5
