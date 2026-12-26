# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for Options and Reasoning."""

import pytest

from s3e import Options, Reasoning


def test_an_effort_alone_is_a_reasoning():
    assert Options(reasoning="high").reasoning == Reasoning("high")
    assert Options().reasoning is None


def test_options_are_hashable_and_compare_by_value():
    assert {Options(reasoning="low"): 1}[Options(reasoning=Reasoning("low"))] == 1


@pytest.mark.parametrize("kwargs", [
    {"effort": "loud"},
    {"budget": 0},
    {"budget": True},
    {"budget": 1.5},
    {"truncation_notice": " "},
    {"truncation_notice": 3},
])
def test_invalid_reasoning_is_rejected(kwargs):
    with pytest.raises(ValueError):
        Reasoning(**kwargs)


def test_reasoning_must_be_a_reasoning_or_an_effort():
    with pytest.raises(TypeError, match="Reasoning, an effort or None"):
        Options(reasoning=3)
