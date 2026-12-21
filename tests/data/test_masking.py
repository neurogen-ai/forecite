"""Unit coverage for the standalone span-masking helpers."""

from __future__ import annotations

import random

import pytest
import torch
from pydantic import ValidationError

from neurogen.data.datasets.masking import (
    FixedInt,
    GaussianInt,
    MaskingConfig,
    UniformInt,
    apply_span_mask,
    build_span_mask,
    mask_rng,
    mask_seed,
    mask_view,
    resolve_int,
    sample_loci,
    sample_view_loci,
    validate_mask_token_id,
)


def _config(**overrides: object) -> MaskingConfig:
    values: dict[str, object] = {"mask_token_id": 99, **overrides}
    return MaskingConfig(**values)  # type: ignore[arg-type]


class TestMaskingConfig:
    def test_defaults_are_fixed_specs(self) -> None:
        config = _config()

        assert config.n_loci == FixedInt(value=2)
        assert config.width == FixedInt(value=16)
        assert config.seed == 0
        assert config.min_unmasked == 1

    def test_bare_int_is_fixed_shorthand(self) -> None:
        config = _config(n_loci=3, width=4)

        assert config.n_loci == FixedInt(value=3)
        assert config.width == FixedInt(value=4)

    def test_distribution_specs_parse(self) -> None:
        config = _config(
            n_loci={"kind": "uniform", "low": 1, "high": 4},
            width={"kind": "gaussian", "mean": 8.0, "sd": 1.5, "min": 2, "max": 12},
        )

        assert config.n_loci == UniformInt(low=1, high=4)
        assert config.width == GaussianInt(mean=8.0, sd=1.5, min=2, max=12)

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"n_loci": {"kind": "fixed", "value": 0}}, id="fixed-zero"),
            pytest.param({"width": {"kind": "uniform", "low": 4, "high": 2}}, id="uniform-reversed"),
            pytest.param({"width": {"kind": "uniform", "low": 0, "high": 0}}, id="uniform-nonpositive-high"),
            pytest.param({"width": {"kind": "uniform", "low": 0, "high": 2}}, id="uniform-nonpositive-low"),
            pytest.param({"width": {"kind": "gaussian", "mean": 1.0, "sd": -1.0}}, id="gaussian-negative-sd"),
            pytest.param({"width": {"kind": "gaussian", "mean": float("inf"), "sd": 1.0}}, id="gaussian-infinite-mean"),
            pytest.param({"width": {"kind": "gaussian", "mean": 1.0, "sd": float("inf")}}, id="gaussian-infinite-sd"),
            pytest.param({"width": {"kind": "gaussian", "mean": 1.0, "sd": 1.0, "min": 5, "max": 2}}, id="gaussian-min-above-max"),
            pytest.param({"width": {"kind": "triangular", "value": 1}}, id="unknown-kind"),
            pytest.param({"unexpected": 1}, id="extra-field"),
        ],
    )
    def test_bad_specs_are_rejected(self, overrides: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            _config(**overrides)

    def test_mask_token_must_be_a_real_distinct_id(self) -> None:
        with pytest.raises(ValidationError):
            _config(mask_token_id=-1)
        with pytest.raises(ValidationError):
            _config(mask_token_id=7, pad_token_id=7)
        with pytest.raises(ValidationError):
            _config(mask_token_id=7, bos_token_id=7)
        with pytest.raises(ValidationError):
            _config(mask_token_id=7, eos_token_id=7)
        with pytest.raises(ValidationError):
            _config(mask_token_id=None)
        with pytest.raises(ValidationError):
            _config(pad_token_id=-1)

    def test_special_ids_may_differ_from_each_other(self) -> None:
        config = _config(pad_token_id=1, bos_token_id=2, eos_token_id=3)

        assert (config.pad_token_id, config.bos_token_id, config.eos_token_id) == (
            1,
            2,
            3,
        )


class TestSeeds:
    def test_mask_seed_is_stable_and_input_sensitive(self) -> None:
        base = mask_seed(1, 2, 3, 4)

        assert base == mask_seed(1, 2, 3, 4)
        assert isinstance(base, int)
        assert base >= 0
        assert len({base, mask_seed(0, 2, 3, 4), mask_seed(1, 0, 3, 4), mask_seed(1, 2, 0, 4), mask_seed(1, 2, 3, 0)}) == 5

    def test_mask_rng_replays_the_same_stream(self) -> None:
        first = mask_rng(5, 1, 10, 2)
        second = mask_rng(5, 1, 10, 2)

        assert [first.randrange(1000) for _ in range(8)] == [
            second.randrange(1000) for _ in range(8)
        ]

    def test_mask_rng_changes_with_view(self) -> None:
        first = mask_rng(5, 1, 10, 0).randrange(10_000)
        second = mask_rng(5, 1, 10, 1).randrange(10_000)

        assert first != second


class TestResolveInt:
    def test_fixed_int(self) -> None:
        assert resolve_int(3, random.Random(0)) == 3
        assert resolve_int(FixedInt(value=7), random.Random(0)) == 7

    def test_uniform_is_inclusive(self) -> None:
        rng = random.Random(0)
        draws = [resolve_int(UniformInt(low=1, high=3), rng) for _ in range(100)]

        assert set(draws) == {1, 2, 3}
        assert resolve_int(UniformInt(low=4, high=4), random.Random(0)) == 4

    def test_gaussian_rounds_and_clamps(self) -> None:
        assert resolve_int(GaussianInt(mean=10.0, sd=0.0), random.Random(0)) == 10
        assert (
            resolve_int(GaussianInt(mean=-100.0, sd=0.0), random.Random(0)) == 1
        )
        assert (
            resolve_int(GaussianInt(mean=-100.0, sd=0.0, min=5), random.Random(0))
            == 5
        )
        assert (
            resolve_int(GaussianInt(mean=100.0, sd=0.0, max=8), random.Random(0))
            == 8
        )

    def test_gaussian_is_deterministic_per_rng(self) -> None:
        spec = GaussianInt(mean=8.0, sd=2.0, min=1, max=20)

        first = [resolve_int(spec, random.Random(3)) for _ in range(6)]
        second = [resolve_int(spec, random.Random(3)) for _ in range(6)]

        assert first == second

    def test_unsupported_spec(self) -> None:
        with pytest.raises(TypeError):
            resolve_int(object(), random.Random(0))  # type: ignore[arg-type]


class TestSampleLoci:
    def test_span_count_width_and_non_overlap(self) -> None:
        loci = sample_loci(20, 3, 4, random.Random(0))

        assert len(loci) == 3
        assert all(end - start == 4 for start, end in loci)
        assert _non_overlapping(loci)
        assert all(0 <= start < end <= 20 for start, end in loci)

    def test_per_locus_widths(self) -> None:
        loci = sample_loci(20, 3, [2, 3, 4], random.Random(0))

        assert [end - start for start, end in loci] == [2, 3, 4]

    def test_width_is_clipped_to_longest_run(self) -> None:
        assert sample_loci(3, 1, 10, random.Random(0)) == [(0, 3)]
        assert sample_loci(4, 1, 10, random.Random(0), disallowed=[2]) in (
            [(0, 2)],
            [(3, 4)],
        )

    def test_allowed_positions_define_the_runs(self) -> None:
        loci = sample_loci(
            10, 1, 2, random.Random(0), allowed=[2, 3, 4]
        )

        assert len(loci) == 1
        start, end = loci[0]
        assert 2 <= start and end <= 5
        assert end - start == 2

    def test_allowed_bool_mask(self) -> None:
        allowed = [False] * 10
        for position in (5, 6, 7):
            allowed[position] = True

        loci = sample_loci(10, 1, 2, random.Random(0), allowed=allowed)
        assert len(loci) == 1
        start, end = loci[0]
        assert 5 <= start and end <= 8
        assert end - start == 2

    def test_disallowed_wins_and_spans_never_bridge_it(self) -> None:
        for seed in range(20):
            loci = sample_loci(
                12, 4, 3, random.Random(seed), disallowed=[5]
            )
            for start, end in loci:
                assert not (start <= 5 < end)

    def test_drops_loci_when_nothing_is_eligible(self) -> None:
        assert sample_loci(5, 3, 2, random.Random(0), allowed=[]) == []
        assert sample_loci(5, 0, 2, random.Random(0)) == []

    def test_many_loci_do_not_overlap_or_exceed_length(self) -> None:
        loci = sample_loci(5, 20, 2, random.Random(0))

        assert _non_overlapping(loci)
        assert all(0 <= start < end <= 5 for start, end in loci)
        assert sum(end - start for start, end in loci) <= 5

    def test_width_sequence_must_match_locus_count(self) -> None:
        with pytest.raises(ValueError):
            sample_loci(10, 2, [2], random.Random(0))

    def test_bool_mask_length_is_checked(self) -> None:
        with pytest.raises(ValueError):
            sample_loci(10, 1, 2, random.Random(0), allowed=[True, False])


class TestSampleViewLoci:
    def test_special_ids_are_excluded_from_universe_and_sampling(self) -> None:
        x = torch.tensor([5, 0, 6, 1, 7, 2, 8])
        config = _config(
            n_loci=20,
            width=1,
            min_unmasked=1,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )

        loci = sample_view_loci(x, config, random.Random(0))

        masked = {position for start, end in loci for position in range(start, end)}
        assert len(masked) == 3  # budget is the four non-special positions minus the floor
        assert masked.isdisjoint({1, 3, 5})

    def test_special_ids_do_not_count_toward_min_unmasked(self) -> None:
        x = torch.tensor([5, 0])
        config = _config(
            n_loci=10, width=10, min_unmasked=1, pad_token_id=0
        )

        # Only one non-special token exists, so the floor is already met.
        assert sample_view_loci(x, config, random.Random(0)) == []

    def test_disallowed_positions_count_toward_min_unmasked(self) -> None:
        x = torch.tensor([5, 6, 7, 8])
        config = _config(n_loci=10, width=1, min_unmasked=3)

        loci = sample_view_loci(
            x, config, random.Random(0), disallowed=[0, 1]
        )

        masked = {position for start, end in loci for position in range(start, end)}
        # Universe is all four positions, budget is one, but sampling stays eligible.
        assert len(masked) == 1
        assert masked <= {2, 3}

    def test_huge_width_keeps_the_min_unmasked_floor(self) -> None:
        x = torch.arange(10)
        config = _config(n_loci=1, width=1000, min_unmasked=3)

        loci = sample_view_loci(x, config, random.Random(0))

        masked = sum(end - start for start, end in loci)
        assert masked == 7
        assert _non_overlapping(loci)

    def test_returns_empty_when_universe_equals_floor(self) -> None:
        x = torch.arange(3)
        config = _config(n_loci=2, width=2, min_unmasked=3)

        assert sample_view_loci(x, config, random.Random(0)) == []

    def test_allowed_mask_and_specials_intersect(self) -> None:
        x = torch.tensor([5, 6, 0, 7, 8, 0])
        config = _config(n_loci=10, width=1, min_unmasked=1, pad_token_id=0)
        allowed = [True, False, True, True, False, True]

        loci = sample_view_loci(
            x, config, random.Random(0), allowed=allowed
        )

        masked = {position for start, end in loci for position in range(start, end)}
        # Universe = allowed minus PAD: positions 0 and 3, budget 1.
        assert masked <= {0, 3}
        assert len(masked) == 1

    def test_deterministic_for_same_seed_inputs(self) -> None:
        x = torch.arange(30)
        config = _config(n_loci=3, width=4, min_unmasked=2)

        first = sample_view_loci(x, config, mask_rng(1, 2, 3, 4))
        second = sample_view_loci(x, config, mask_rng(1, 2, 3, 4))

        assert first == second

    def test_requires_one_dimensional_tokens(self) -> None:
        x = torch.zeros((2, 2), dtype=torch.long)
        with pytest.raises(ValueError):
            sample_view_loci(x, _config(), random.Random(0))


class TestBuildAndApply:
    def test_build_span_mask_marks_and_clips(self) -> None:
        mask = build_span_mask(6, [(1, 3), (4, 20)])

        assert mask.dtype == torch.bool
        assert mask.tolist() == [False, True, True, False, True, True]

    def test_build_span_mask_empty(self) -> None:
        assert build_span_mask(4, []).tolist() == [False, False, False, False]

    def test_apply_does_not_mutate_input_and_keeps_dtype(self) -> None:
        x = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        original = x.clone()

        masked, replaced = apply_span_mask(x, [(1, 3)], 99)

        assert torch.equal(x, original)
        assert masked.tolist() == [10, 99, 99, 13]
        assert masked.dtype == x.dtype
        assert replaced.tolist() == [False, True, True, False]

    def test_apply_accepts_bool_mask_and_indices(self) -> None:
        x = torch.tensor([1, 2, 3, 4])
        bool_mask = torch.tensor([False, True, False, True])

        from_mask, _ = apply_span_mask(x, bool_mask, 0)
        from_indices, replaced = apply_span_mask(x, [0, 3], 0)

        assert from_mask.tolist() == [1, 0, 3, 0]
        assert from_indices.tolist() == [0, 2, 3, 0]
        assert replaced.tolist() == [True, False, False, True]

    def test_apply_ignores_out_of_range_indices(self) -> None:
        x = torch.tensor([1, 2, 3])

        masked, replaced = apply_span_mask(x, [-2, 1, 10], 0)

        assert masked.tolist() == [1, 0, 3]
        assert replaced.tolist() == [False, True, False]

    def test_mask_view_uses_config_and_leaves_specials(self) -> None:
        x = torch.tensor([5, 0, 6, 7, 1, 8])
        config = _config(
            n_loci=10,
            width=2,
            mask_token_id=99,
            min_unmasked=1,
            pad_token_id=0,
            bos_token_id=1,
        )
        original = x.clone()

        masked, replaced = mask_view(x, config, random.Random(0))

        assert torch.equal(x, original)
        assert replaced.dtype == torch.bool
        assert replaced.sum().item() <= 3
        assert not replaced[1] and not replaced[4]
        assert torch.equal(masked[replaced], torch.full_like(masked[replaced], 99))
        assert torch.equal(masked[~replaced], original[~replaced])


class TestValidateMaskTokenId:
    class _FakeTokenizer:
        def __init__(self, mask_token: str | None, mask_token_id: int | None) -> None:
            self.mask_token = mask_token
            self.mask_token_id = mask_token_id

    def test_accepts_valid_id(self) -> None:
        validate_mask_token_id(9, pad_token_id=1, bos_token_id=2, eos_token_id=3)

    def test_rejects_negative_and_special_collisions(self) -> None:
        with pytest.raises(ValueError):
            validate_mask_token_id(-1)
        with pytest.raises(ValueError):
            validate_mask_token_id(3, pad_token_id=3)
        with pytest.raises(ValueError):
            validate_mask_token_id(3, bos_token_id=3)
        with pytest.raises(ValueError):
            validate_mask_token_id(3, eos_token_id=3)

    def test_accepts_matching_tokenizer_without_mutating(self) -> None:
        tokenizer = self._FakeTokenizer("<mask>", 9)

        validate_mask_token_id(9, tokenizer=tokenizer)

        assert (tokenizer.mask_token, tokenizer.mask_token_id) == ("<mask>", 9)

    def test_rejects_tokenizer_without_mask_token(self) -> None:
        with pytest.raises(ValueError, match="no mask token"):
            validate_mask_token_id(9, tokenizer=self._FakeTokenizer(None, None))

    def test_rejects_mismatched_tokenizer_id(self) -> None:
        tokenizer = self._FakeTokenizer("<mask>", 8)

        with pytest.raises(ValueError, match="does not match"):
            validate_mask_token_id(9, tokenizer=tokenizer)


def _non_overlapping(loci: list[tuple[int, int]]) -> bool:
    ordered = sorted(loci)
    return all(
        left_end <= right_start
        for (_, left_end), (right_start, _) in zip(ordered, ordered[1:])
    )
