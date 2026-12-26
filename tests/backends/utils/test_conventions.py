# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for reading a reasoning convention off a chat template."""

import pytest

from backends import chat_templates as t
from backends.chat_templates import renderer
from s3e.options import LEVELS
from s3e.backends.utils.conventions import Turn, discover_controls, read_preamble, read_turn

THINK = ("<think>\n", "</think>\n\n")


def controls(source):
    return discover_controls(source, renderer(source))


def turn(source, variables=None, block=None):
    return read_turn(renderer(source), variables or {}, block)


@pytest.mark.parametrize("source, expected", [
    pytest.param(t.SWITCH_OFF, {"off": {"enable_reasoning": False}, "on": {"enable_reasoning": True}},
                 id="switch-off-by-default"),
    pytest.param(t.SWITCH_ON, {"off": {"enable_reasoning": False}, "on": {}}, id="switch-on-by-default"),
    pytest.param(t.NONE_OR_HIGH, {"off": {"reasoning_effort": "none"}, "on": {"reasoning_effort": "high"},
                                  "high": {"reasoning_effort": "high"}}, id="none-or-high"),
    pytest.param(t.LEVELS_ONLY, {"on": {}, **{level: {"reasoning_effort": level}
                                              for level in ("low", "medium", "high")}}, id="levels-without-off"),
    pytest.param(t.UNKNOWN_IS_TOP, {"on": {}, "low": {"reasoning_effort": "low"},
                                    "medium": {"reasoning_effort": "medium"}}, id="unknown-words-are-top"),
    pytest.param(t.DEFAULT_IS_TOP, {"on": {}, "low": {"reasoning_effort": "low"}, "max": {"reasoning_effort": "max"}},
                 id="default-is-top"),
    pytest.param(t.PRINTS_ANY_WORD, {"on": {}, **{level: {"reasoning_effort": level} for level in LEVELS}},
                 id="prints-any-word"),
    pytest.param(t.OFF_BY_ANOTHER_WORD, {"on": {"reasoning_effort": "high"}, "low": {"reasoning_effort": "low"},
                                         "high": {"reasoning_effort": "high"}}, id="off-by-another-word"),
    pytest.param(t.INTEGER_BUDGET, {}, id="integer-budget"),
    pytest.param(t.NO_REASONING, {}, id="no-variable"),
])
def test_controls(source, expected):
    assert controls(source) == expected


@pytest.mark.parametrize("source, variables, expected", [
    pytest.param(t.SWITCH_OFF, {}, Turn(THINK[0], t.SHUT, ""), id="block-not-opened"),
    pytest.param(t.SWITCH_OFF, {"enable_reasoning": True}, Turn("", t.SHUT, t.SHUT), id="block-opened-by-template"),
    pytest.param(t.SWITCH_ON, {"enable_reasoning": False}, Turn(None, t.SHUT, ""), id="block-closed-by-template"),
    pytest.param(t.BLOCK_NOT_OPENED, {}, Turn(THINK[0], t.SHUT, ""), id="block-left-to-the-model"),
    pytest.param(t.ANSWER_AFTER_MARKER, {}, Turn("<|analysis|>", "<|end|>\n<|assistant|><|final|>", "<|final|>"),
                 id="answer-behind-marker-with-reasoning"),
    pytest.param(t.ANSWER_AFTER_MARKER_ONLY, {}, Turn(None, "", "<|final|>"), id="answer-behind-marker-alone"),
    pytest.param(t.REASONING_LEFT_OUT, {}, Turn("", t.SHUT, t.SHUT), id="reasoning-left-out-of-past-turns"),
    pytest.param(t.ANSWER_AFTER_SPACE, {}, Turn(None, "", ""), id="answer-after-a-space"),
    pytest.param(t.PRINTS_CONTENT_AS_IS, {}, Turn(None, "", ""), id="content-parts-printed-as-they-are"),
    pytest.param(t.NO_REASONING, {}, Turn(None, "", ""), id="no-reasoning"),
])
def test_turn(source, variables, expected):
    assert turn(source, variables) == expected


@pytest.mark.parametrize("source, variables, expected", [
    pytest.param(t.REASONING_LEFT_OUT, {}, Turn("", THINK[1], THINK[1]), id="opened-by-template"),
    pytest.param(t.NO_REASONING, {}, Turn(THINK[0], THINK[1], ""), id="not-opened"),
    pytest.param(t.SWITCH_ON, {"enable_reasoning": False}, Turn(THINK[0], THINK[1], ""), id="closed-by-template"),
])
def test_a_given_block_replaces_what_the_template_says(source, variables, expected):
    assert turn(source, variables, THINK) == expected


def test_a_template_that_rejects_the_request_has_no_turn():
    def refuses(messages, generate, variables):
        raise ValueError("no")

    assert read_turn(refuses, {}) == Turn()
    assert discover_controls("{{ reasoning }}", refuses) == {}
    assert read_preamble(refuses) is None


def test_only_variables_of_the_template_are_tried():
    source = "{# thinking #}{% set reasoning_hint = 'think' %}{% generation %}{% endgeneration %}" + t.SWITCH_OFF
    render, tried = renderer(t.SWITCH_OFF), set()

    def record(messages, generate, variables):
        tried.update(variables)
        return render(messages, generate, variables)

    assert discover_controls(source, record) == {
        "off": {"enable_reasoning": False}, "on": {"enable_reasoning": True}
    }
    assert tried == {"enable_reasoning"}


def test_without_a_template_there_are_no_controls():
    assert discover_controls(None, renderer(t.SWITCH_OFF)) == {}


@pytest.mark.parametrize("source, expected", [
    (t.ASKED_BY_SYSTEM, "Think step by step, then answer."),
    (t.SYSTEM_NOT_ABOUT_REASONING, None),
    (t.NO_REASONING, None),
])
def test_preamble(source, expected):
    assert read_preamble(renderer(source)) == expected
