# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for QueryEngine."""

import warnings

import numpy as np
import pytest

from s3e.engine import (
    BinaryAnswers,
    CategoricalAnswers,
    PredictionSet,
    QueryEngine,
    ReasoningWarning,
    UnmatchedAnswerWarning,
)

from s3e import Options

from conftest import make_blank_image
from fakes import FakeVLM, ReasoningVLM


@pytest.fixture
def images():
    return [make_blank_image()]


class TestAsk:
    def test_returns_prediction_set_keyed_by_query(self, images):
        engine = QueryEngine(FakeVLM({"yes": 0.8, "no": 0.1}))
        results = engine.ask(images, ["Is a on b?", "Is b clear?"])
        assert isinstance(results, PredictionSet)
        assert list(results) == ["Is a on b?", "Is b clear?"]
        assert results["Is a on b?"].answer is True

    def test_interest_tokens_passed_in_logprobs_mode(self, images):
        fake = FakeVLM()
        QueryEngine(fake).ask(images, ["q"])
        call = fake.calls[0]
        assert call["generate"] is False
        assert "yes" in call["interest_tokens"]
        assert "no" in call["interest_tokens"]

    def test_text_match_mode_generates(self, images):
        fake = FakeVLM(text="Yes.")
        results = QueryEngine(fake, scoring="text_match").ask(images, ["q"])
        assert fake.calls[0]["generate"] is True
        assert fake.calls[0]["interest_tokens"] is None
        assert results["q"].masses["yes"] == 1.0

    def test_prompt_template_applied(self, images):
        fake = FakeVLM()
        QueryEngine(fake, prompt_template="Answer yes or no: {query}").ask(
            images, ["Is it red?"]
        )
        assert fake.calls[0]["prompts"] == ["Answer yes or no: Is it red?"]

    def test_prompt_template_must_contain_query(self):
        with pytest.raises(ValueError, match="{query}"):
            QueryEngine(FakeVLM(), prompt_template="no placeholder")

    def test_system_prompt_forwarded(self, images):
        fake = FakeVLM()
        QueryEngine(fake, system_prompt="Be terse.").ask(images, ["q"])
        assert fake.calls[0]["system_prompt"] == "Be terse."

    def test_per_call_answer_space_override(self, images):
        fake = FakeVLM({"red": 0.6, "green": 0.2})
        engine = QueryEngine(fake)
        results = engine.ask(
            images, ["color?"], answers=CategoricalAnswers(["red", "green"])
        )
        assert results["color?"].answer == "red"

    def test_keep_raw(self, images):
        engine = QueryEngine(FakeVLM())
        assert engine.ask(images, ["q"])["q"].raw is None
        assert engine.ask(images, ["q"], keep_raw=True)["q"].raw is not None

    def test_option_with_no_single_token_form_rejected(self, images):
        class PickyFake(FakeVLM):
            def unsupported_interest_tokens(self, tokens):
                return [t for t in tokens if " " in t.strip()]

        space = CategoricalAnswers(["red", "dark blue"])
        with pytest.raises(ValueError, match="dark blue"):
            QueryEngine(PickyFake()).ask(images, ["color?"], answers=space)


class TestInferenceKwargs:
    def test_defaults_merged_with_per_call(self, images):
        fake = FakeVLM()
        engine = QueryEngine(fake, inference_kwargs={"temperature": 0.2, "seed": 1})
        engine.ask(images, ["q"], inference_kwargs={"seed": 7})
        assert fake.calls[0]["inference_kwargs"] == {"temperature": 0.2, "seed": 7}


class TestGenerationPolicy:
    def test_merges_per_call_kwargs_and_leaves_out_unset_settings(self):
        engine = QueryEngine(FakeVLM(), inference_kwargs={"temperature": 0.6, "top_p": 0.9})
        policy = engine.generation_policy({"top_p": 0.95, "top_k": None, "seed": 3})
        assert policy == {"temperature": 0.6, "top_p": 0.95}
        assert engine.inference_kwargs == {"temperature": 0.6, "top_p": 0.9}
        temperature = engine.generation_policy({"temperature": np.float32(0.5)})["temperature"]
        assert type(temperature) is float
        assert engine.generation_policy({"temperature": None})["temperature"] == 0.0

    def test_model_id_only_when_the_backend_has_one(self):
        fake = FakeVLM()
        assert QueryEngine(fake).generation_policy() == {"temperature": 0.0}
        fake.model_id = "org/model"
        assert QueryEngine(fake).generation_policy()["model_id"] == "org/model"

    def test_holds_what_the_backend_resolved_the_options_to(self):
        engine = QueryEngine(ReasoningVLM(), options=Options("low"))
        assert engine.generation_policy()["effort"] == "low"
        assert engine.generation_policy(options=Options("high"))["effort"] == "high"
        assert engine.options == Options("low")


class TestOptions:
    def test_reach_the_backend_and_can_be_replaced_per_call(self, images):
        fake = ReasoningVLM()
        engine = QueryEngine(fake, options=Options("low"))
        engine.ask(images, ["q"])
        engine.ask(images, ["q"], options=Options("high"))
        assert fake.prepared[-2:] == [Options("low"), Options("high")]
        assert [c["inference_kwargs"]["plan"].policy["effort"] for c in fake.calls] == ["low", "high"]
        assert engine.options == Options("low")

    def test_a_backend_without_prepare_is_given_no_plan(self, images):
        fake = FakeVLM()
        QueryEngine(fake).ask(images, ["q"])
        assert "plan" not in fake.calls[0]["inference_kwargs"]

    def test_a_backend_that_cannot_resolve_them_is_refused(self, images):
        with pytest.raises(ValueError, match="supports no options"):
            QueryEngine(FakeVLM(), options=Options("on"))
        with pytest.raises(ValueError, match="supports no options"):
            QueryEngine(FakeVLM()).ask(images, ["q"], options=Options("on"))
        with pytest.raises(ValueError, match="supports no options"):
            QueryEngine(FakeVLM()).generation_policy(options=Options("on"))


class TestBatching:
    def test_queries_chunked_by_batch_size(self, images):
        fake = FakeVLM()
        QueryEngine(fake, batch_size=2).ask(images, ["a", "b", "c", "d", "e"])
        assert [call["prompts"] for call in fake.calls] == [
            ["a", "b"], ["c", "d"], ["e"]
        ]


class TestConstructorValidation:
    def test_unknown_scoring_rejected_before_any_backend_call(self, images):
        fake = FakeVLM()
        with pytest.raises(ValueError, match="scoring"):
            QueryEngine(fake, scoring="typo")
        assert fake.calls == []

    def test_invalid_config_rejected_before_string_backend_resolution(self, monkeypatch):
        def fail_if_resolved(*args, **kwargs):
            raise AssertionError("backend should not be resolved")

        monkeypatch.setattr("s3e.engine.engine.resolve_backend", fail_if_resolved)

        with pytest.raises(ValueError, match="scoring"):
            QueryEngine("some/model", scoring="typo")
        with pytest.raises(ValueError, match="prompt_template"):
            QueryEngine("some/model", prompt_template="missing placeholder")
        with pytest.raises(ValueError, match="batch_size"):
            QueryEngine("some/model", batch_size=0)

    def test_unknown_scoring_override_rejected_before_any_backend_call(self, images):
        fake = FakeVLM()
        with pytest.raises(ValueError, match="scoring"):
            QueryEngine(fake).ask(images, ["q"], scoring="typo")
        assert fake.calls == []

    @pytest.mark.parametrize("batch_size", [0, -1])
    def test_non_positive_batch_size_rejected(self, batch_size):
        with pytest.raises(ValueError, match="batch_size"):
            QueryEngine(FakeVLM(), batch_size=batch_size)


class TestBackendResolution:
    def test_string_resolves_via_resolve_backend(self, monkeypatch, images):
        import s3e.engine.engine as engine_module

        fake = FakeVLM()
        monkeypatch.setattr(
            engine_module, "resolve_backend", lambda vlm, **kw: fake
        )
        engine = QueryEngine("some/model", vlm_kwargs={"device_map": "auto"})
        assert engine.backend is fake

    def test_instance_used_directly(self):
        fake = FakeVLM()
        assert QueryEngine(fake).backend is fake


class TestAskEach:
    def test_one_prediction_set_per_scene(self):
        fake = FakeVLM()
        scenes = [[make_blank_image()], [make_blank_image()]]
        sets = QueryEngine(fake).ask_each(scenes, ["q"])
        assert len(sets) == 2
        assert all(isinstance(s, PredictionSet) for s in sets)


class TestBackendMiscount:
    def test_backend_returning_wrong_output_count_is_an_error(self):
        class MiscountingVLM(FakeVLM):
            def query_batch(self, images, prompts, **kwargs):
                return super().query_batch(images, prompts, **kwargs)[:-1]

        with pytest.raises(ValueError):
            QueryEngine(MiscountingVLM()).ask([make_blank_image()], ["a", "b"])


def test_an_answer_the_model_would_not_give_is_reported():
    """The masses are normalized, so little of them would otherwise pass for certainty."""
    vlm = FakeVLM(token_probs={"yes": 0.02}, argmax_in_interest=False)
    with pytest.warns(UnmatchedAnswerWarning, match="1 of 1 queries.*not an answer.*0.980 unassigned"):
        QueryEngine(vlm).ask([make_blank_image()], ["q"])


class TestUnmatchedAnswerWarning:
    def test_one_warning_per_call_with_count_and_example(self, images):
        fake = FakeVLM(text="I cannot tell from this image. " * 10)
        engine = QueryEngine(fake, scoring="text_match")
        with pytest.warns(UnmatchedAnswerWarning) as record:
            results = engine.ask(images, ["Is a on b?", "Is b clear?"])
        assert len(record) == 1
        message = str(record[0].message)
        assert "2 of 2 queries" in message
        assert "'Is a on b?'" in message
        assert len(message) < 300  # the reply is truncated
        assert all(not p.matched for p in results.values())

    def test_warning_points_at_the_caller(self, images):
        engine = QueryEngine(FakeVLM(text="Maybe."), scoring="text_match")
        with pytest.warns(UnmatchedAnswerWarning) as record:
            engine.ask(images, ["q"])
        assert record[0].filename == __file__

    def test_logprobs_mode_warns_when_no_answer_token_has_mass(self, images):
        engine = QueryEngine(FakeVLM({"maybe": 0.9}))
        with pytest.warns(UnmatchedAnswerWarning, match="zero probability"):
            engine.ask(images, ["q"])

    def test_no_warning_when_matched_or_null(self, images):
        answers = BinaryAnswers(null_tokens=["unknown"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UnmatchedAnswerWarning)
            QueryEngine(FakeVLM(text="Yes."), scoring="text_match").ask(images, ["q"])
            QueryEngine(FakeVLM(text="unknown"), scoring="text_match", answers=answers).ask(
                images, ["q"]
            )
            QueryEngine(FakeVLM({"yes": 1e-9, "no": 0.0})).ask(images, ["q"])


class TestReasoningWarning:
    @pytest.fixture
    def fake(self):
        fake = ReasoningVLM({"yes": 0.8, "no": 0.1})
        fake.thought = lambda prompt: (
            (None, None) if "none" in prompt else ("cut off", True) if "cut" in prompt else ("done", False)
        )
        return fake

    def test_one_warning_per_problem_with_count_and_example(self, images, fake):
        engine = QueryEngine(fake, options=Options("on"))
        with pytest.warns(ReasoningWarning) as record:
            engine.ask(images, ["cut a", "whole b", "cut c", "none d"])
        assert len(record) == 2
        cut, absent = (str(w.message) for w in record)
        assert "2 of 4 queries ran out of the reasoning budget" in cut and "'cut a'" in cut
        assert "1 of 4 queries reported no reasoning" in absent and "'none d'" in absent
        assert {w.filename for w in record} == {__file__}

    def test_reasoning_tokens_count_as_reasoning(self, images):
        class Counted(ReasoningVLM):
            def _output_for(self, prompt, generate, interest_tokens):
                output = super()._output_for(prompt, generate, interest_tokens)
                output.reasoning, output.reasoning_tokens = None, 9
                return output

        with warnings.catch_warnings():
            warnings.simplefilter("error", ReasoningWarning)
            QueryEngine(Counted(), options=Options("on")).ask(images, ["a"])

    def test_no_warning_unless_reasoning_was_asked_for(self, images, fake):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ReasoningWarning)
            QueryEngine(fake).ask(images, ["cut a", "none b"])
            QueryEngine(FakeVLM()).ask(images, ["cut a"])
            QueryEngine(fake, options=Options("on")).ask(images, ["whole a"])
