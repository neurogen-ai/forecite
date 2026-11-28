"""Tests for the parameter-count helper's robustness.

The helper is used by experiment files to print/return model parameter
counts, split by trainability and embedder inclusion. These tests pin the
two behaviours the experiments rely on: a named embedder is excluded from
the without-embedder counts, and a model without that embedder degrades
gracefully instead of raising.
"""

from __future__ import annotations

import pytest
import torch.nn as nn

from neurogen.utils.param_count import find_submodule, param_counts, print_param_counts


class ModelWithEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(10, 4)  # 40 params
        self.head = nn.Linear(4, 2)  # 8 weights + 2 biases = 10


class ModelWithoutEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(4, 2)  # 10 params, no embedder


class ModelWithDuplicateEmbed(nn.Module):
    """Two distinct submodules whose final path component is "embed"."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Module()
        self.a.embed = nn.Embedding(10, 4)
        self.b = nn.Module()
        self.b.embed = nn.Embedding(10, 4)


class ModelWithNonModuleEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = 42  # not an nn.Module
        self.head = nn.Linear(4, 2)


def test_find_submodule_resolves_direct_embed():
    model = ModelWithEmbed()
    assert find_submodule(model, "embed") is model.embed


def test_find_submodule_returns_none_when_absent():
    assert find_submodule(ModelWithoutEmbed(), "token_embed") is None


def test_param_counts_excludes_named_embedder():
    counts = param_counts(ModelWithEmbed(), embedder_attr="embed")
    assert counts["n_params"] == 50
    assert counts["n_params_trainable"] == 50
    assert counts["n_params_no_embedder"] == 10
    assert counts["n_params_trainable_no_embedder"] == 10


def test_param_counts_without_embedder_does_not_raise():
    counts = param_counts(ModelWithoutEmbed())
    # Nothing matched, so the without-embedder counts equal the totals.
    assert counts["n_params"] == 10
    assert counts["n_params_no_embedder"] == counts["n_params"]
    assert counts["n_params_trainable_no_embedder"] == counts["n_params_trainable"]


def test_print_param_counts_returns_counts():
    counts = print_param_counts(
        ModelWithEmbed(), embedder_attr="embed", label="Test"
    )
    assert counts["n_params"] == 50
    assert counts["n_params_no_embedder"] == 10


def test_find_submodule_raises_on_ambiguity():
    with pytest.raises(AttributeError, match="UNIQUE"):
        find_submodule(ModelWithDuplicateEmbed(), "embed")


def test_find_submodule_non_module_attribute_is_absent():
    assert find_submodule(ModelWithNonModuleEmbed(), "embed") is None
    counts = param_counts(ModelWithNonModuleEmbed(), embedder_attr="embed")
    assert counts["n_params_no_embedder"] == counts["n_params"]
