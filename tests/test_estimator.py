# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for the SemanticStateEstimator facade."""

import gc
import re
import warnings
import weakref

import pytest

from s3e import (
    BinaryAnswers,
    IdentityTranslator,
    Options,
    PredictionSet,
    PrewrittenTranslator,
    SemanticStateEstimator,
    TemplateTranslator,
    UnmatchedAnswerWarning,
)

from conftest import BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM, make_blank_image
from fakes import FakeVLM, ReasoningVLM


TEMPLATES = {"on": "Is {0} on {1}?", "clear": "Is {0} clear?"}

BLOCKSWORLD_PROBLEM_3 = """
(define (problem bw-3)
  (:domain blocksworld)
  (:objects a b c - block)
  (:init (on a b) (clear a) (clear c))
  (:goal (on b a))
)
"""


@pytest.fixture
def images():
    return [make_blank_image()]


def make_estimator(fake=None, **kwargs):
    return SemanticStateEstimator.from_pddl(
        BLOCKSWORLD_DOMAIN,
        BLOCKSWORLD_PROBLEM,
        vlm=fake or FakeVLM(),
        translator=TemplateTranslator(TEMPLATES),
        **kwargs,
    )


class TestClose:
    def test_close_reaches_backend_and_translator(self, monkeypatch):
        estimator = make_estimator()
        closed = []
        monkeypatch.setattr(estimator.engine.backend, "close", lambda: closed.append("vlm"))
        monkeypatch.setattr(estimator.translator, "close", lambda: closed.append("translator"))
        estimator.close()
        assert closed == ["vlm", "translator"]


class TestConstructionFromPredicates:
    def test_predicates_without_pddl(self, images):
        estimator = SemanticStateEstimator(
            predicates=["on(a,b)", "clear(a)"],
            vlm=FakeVLM(),
            translator=TemplateTranslator(TEMPLATES),
        )
        results = estimator.estimate(images)
        assert set(results) == {"on(a,b)", "clear(a)"}

    def test_pddl_extras_raise_without_pddl(self, images):
        estimator = SemanticStateEstimator(
            predicates=["on(a,b)"], vlm=FakeVLM(),
            translator=TemplateTranslator(TEMPLATES),
        )
        with pytest.raises(ValueError, match="from_pddl"):
            estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM)
        with pytest.raises(ValueError, match="from_pddl"):
            estimator.to_up_state({"on(a,b)": True})


class TestConstructionFromPddl:
    def test_grounds_all_predicates(self):
        estimator = make_estimator()
        assert any(p.startswith("on(") for p in estimator.predicates)
        assert any(p.startswith("clear(") for p in estimator.predicates)

    def test_queries_are_translated(self):
        estimator = make_estimator()
        grounded_on = next(p for p in estimator.predicates if p.startswith("on("))
        assert estimator.queries[grounded_on].startswith("Is ")

    def test_fingerprint_available(self):
        assert len(make_estimator().domain_fingerprint) == 64

    def test_a_discarded_estimator_frees_its_backend(self):
        backend = FakeVLM()
        estimator = make_estimator(backend)
        estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM_3)
        backend_ref = weakref.ref(backend)
        del backend, estimator
        gc.collect()
        assert backend_ref() is None

    def test_from_pddl_without_vlm_raises_type_error(self):
        with pytest.raises(TypeError, match="vlm"):
            SemanticStateEstimator.from_pddl(
                BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM
            )

    def test_to_up_state_holds_the_estimated_values(self, images):
        fake = FakeVLM()
        fake.script_responses({"Is a on b?": {"yes": 0.9, "no": 0.1}})
        estimator = make_estimator(fake)
        state = estimator(images, confidence=0.8)

        up_state = estimator.to_up_state(state)

        on_ab = estimator.up_problem.fluent("on")(*map(estimator.up_problem.object, "ab"))
        on_ba = estimator.up_problem.fluent("on")(*map(estimator.up_problem.object, "ba"))
        assert state["on(a,b)"] is True and state["on(b,a)"] is False
        assert up_state.get_value(on_ab).bool_constant_value() is True
        assert up_state.get_value(on_ba).bool_constant_value() is False


class TestEstimate:
    def test_returns_prediction_set_keyed_by_predicate(self, images):
        results = make_estimator().estimate(images)
        assert isinstance(results, PredictionSet)
        assert set(results) == set(make_estimator().predicates)

    def test_predicate_subset_queries_only_subset(self, images):
        fake = FakeVLM()
        estimator = make_estimator(fake)
        subset = estimator.predicates[:2]
        results = estimator.estimate(images, predicates=subset)
        assert set(results) == set(subset)
        prompts = [p for call in fake.calls for p in call["prompts"]]
        assert len(prompts) == 2

    def test_unknown_predicate_rejected(self, images):
        with pytest.raises(ValueError, match="nope"):
            make_estimator().estimate(images, predicates=["nope(x)"])

    def test_call_thresholds(self, images):
        fake = FakeVLM({"yes": 0.9, "no": 0.05})
        state = make_estimator(fake)(images)
        assert all(value is True for value in state.values())

    def test_probability_stays_in_range_when_masses_exceed_one(self, images):
        """Replaces the monolith's TestProbabilityClipping: the normalized
        true/false ratio is in range by construction, without clipping."""
        results = make_estimator(FakeVLM({"yes": 0.8, "no": 0.7})).estimate(images)
        assert all(0.0 <= p.probability <= 1.0 for p in results.values())

    def test_confidence_argument_overrides_default(self, images):
        estimator = make_estimator(FakeVLM({"yes": 0.6, "no": 0.4}))
        assert all(v is True for v in estimator(images).values())
        assert all(v is False for v in estimator(images, confidence=0.9).values())

    def test_calibrator_applied_when_passed(self, images):
        class HalfCalibrator:
            def apply(self, results):
                return PredictionSet(
                    {k: p.with_probability(0.5) for k, p in results.items()}
                )

        results = make_estimator().estimate(images, calibrator=HalfCalibrator())
        assert all(p.probability == 0.5 for p in results.values())

    def test_calibrator_applied_in_text_match_mode(self, images):
        class HalfCalibrator:
            def apply(self, results):
                return PredictionSet(
                    {k: p.with_probability(0.5) for k, p in results.items()}
                )

        estimator = make_estimator(FakeVLM(text="Yes."), scoring="text_match")
        results = estimator.estimate(images, calibrator=HalfCalibrator())
        assert all(p.probability == 0.5 for p in results.values())


class TestSetProblem:
    def test_regrounds_without_touching_backend(self, images):
        fake = FakeVLM()
        estimator = make_estimator(fake)
        backend_before = estimator.engine.backend
        estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM)
        assert estimator.engine.backend is backend_before
        assert estimator.predicates  # re-grounded

    def test_new_problem_changes_predicate_set(self, images):
        """Ported from the monolith's TestSwapProblem."""
        estimator = make_estimator()
        assert len(estimator(images)) == 6  # 2 blocks: 4 on + 2 clear

        estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM_3)
        assert estimator.problem_pddl == BLOCKSWORLD_PROBLEM_3
        assert len(estimator(images)) == 12  # 3 blocks: 9 on + 3 clear
        assert estimator.queries["on(a,c)"] == "Is a on c?"

    def test_identity_prompt_refreshed_for_new_objects(self):
        """The domain-aware identity prompt lists the problem's objects; a
        new problem must regenerate it, not keep the old object list."""
        estimator = SemanticStateEstimator.from_pddl(
            BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM, vlm=FakeVLM()
        )
        assert "'c'" not in estimator.engine.system_prompt

        estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM_3)
        assert "clear(c)" in estimator.predicates
        assert "'c'" in estimator.engine.system_prompt

    def test_explicit_system_prompt_survives_set_problem(self):
        estimator = SemanticStateEstimator.from_pddl(
            BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM, vlm=FakeVLM(),
            system_prompt="Custom.",
        )
        estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM_3)
        assert estimator.engine.system_prompt == "Custom."

    def test_additional_instructions_survive_set_problem(self):
        estimator = SemanticStateEstimator.from_pddl(
            BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM, vlm=FakeVLM(),
            additional_instructions="Be terse.",
        )
        estimator.set_problem(BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM_3)
        prompt = estimator.engine.system_prompt
        assert prompt.endswith("Be terse.")
        assert "'c'" in prompt


class TestSharedBackend:
    def test_two_estimators_share_one_backend(self):
        fake = FakeVLM()
        a = make_estimator(fake)
        b = make_estimator(fake)
        assert a.engine.backend is b.engine.backend


class TestNullTokens:
    def test_null_dominated_predicate_is_uninformative(self, images):
        fake = FakeVLM({"yes": 0.1, "no": 0.05, "unknown": 0.7})
        estimator = make_estimator(fake, null_tokens=["unknown"])
        results = estimator.estimate(images)
        assert all(p.null_dominated for p in results.values())
        assert all(p.probability == 0.5 for p in results.values())
        # Always a state: confidence decides what "no answer" becomes.
        assert all(v is True for v in estimator(images).values())
        assert all(v is False for v in estimator(images, confidence=0.6).values())

    def test_calibration_does_not_override_unknown(self, images):
        class ConfidentCalibrator:
            def apply(self, results):
                return PredictionSet(
                    {k: p.with_probability(0.9) for k, p in results.items()}
                )

        fake = FakeVLM({"yes": 0.1, "no": 0.05, "unknown": 0.7})
        estimator = make_estimator(fake, null_tokens=["unknown"])
        results = estimator.estimate(images, calibrator=ConfidentCalibrator())
        assert all(p.probability == 0.5 for p in results.values())
        # The calibrated value is kept for anyone who wants another rule.
        assert all(p.probability_override == 0.9 for p in results.values())


class TestCalibrationMeta:
    def test_meta_includes_labels_and_fingerprint(self):
        meta = make_estimator().calibration_meta()
        assert meta["true_label"] == "yes"
        assert meta["scoring"] == "logprobs"
        assert len(meta["domain_fingerprint"]) == 64


class TestAnswerDefaults:
    """Ported from the monolith's TestConstruction token defaults."""

    def test_identity_translation_answers_true_false(self):
        estimator = SemanticStateEstimator.from_pddl(
            BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM, vlm=FakeVLM()
        )
        answers = estimator.engine.answers
        assert isinstance(answers, BinaryAnswers)
        assert (answers.true_label, answers.false_label) == ("true", "false")
        assert isinstance(estimator.translator, IdentityTranslator)
        assert estimator.queries["on(a,b)"] == "on(a,b)"

    def test_translated_queries_answer_yes_no(self):
        answers = make_estimator().engine.answers
        assert (answers.true_label, answers.false_label) == ("yes", "no")

    def test_custom_tokens_override_defaults(self):
        estimator = make_estimator(
            true_tokens=["correct"], false_tokens=["incorrect"]
        )
        assert estimator.engine.answers.interest_tokens == ["correct", "incorrect"]

    def test_explicit_answers_win_over_token_overrides(self):
        space = BinaryAnswers("affirmative", "negative")
        estimator = make_estimator(answers=space, true_tokens=["correct"])
        assert estimator.engine.answers is space


class TestSystemPrompt:
    """Ported from the monolith's prompt-selection behavior."""

    def test_identity_translation_gets_domain_aware_prompt(self):
        estimator = SemanticStateEstimator.from_pddl(
            BLOCKSWORLD_DOMAIN, BLOCKSWORLD_PROBLEM, vlm=FakeVLM()
        )
        prompt = estimator.engine.system_prompt
        assert "PDDL domain" in prompt
        assert "block" in prompt

    def test_translated_queries_get_yes_no_prompt(self):
        assert "YES or NO" in make_estimator().engine.system_prompt

    def test_direct_identity_construction_prompt_matches_answer_space(self):
        """Direct construction defaults to identity translation and a
        true/false answer space; the default prompt must instruct the model
        to answer with those same labels, not YES/NO."""
        estimator = SemanticStateEstimator(["on(a,b)"], vlm=FakeVLM())
        prompt = estimator.engine.system_prompt
        assert "true" in prompt.lower()
        assert "false" in prompt.lower()
        assert "YES or NO" not in prompt

    def test_direct_identity_construction_additional_instructions_appended(self):
        estimator = SemanticStateEstimator(
            ["on(a,b)"], vlm=FakeVLM(), additional_instructions="Be terse."
        )
        assert estimator.engine.system_prompt.endswith("Be terse.")
        assert "true" in estimator.engine.system_prompt.lower()

    def test_explicit_system_prompt_wins(self):
        estimator = make_estimator(system_prompt="Custom.")
        assert estimator.engine.system_prompt == "Custom."

    def test_additional_instructions_appended(self):
        estimator = make_estimator(additional_instructions="Be terse.")
        assert estimator.engine.system_prompt.endswith("Be terse.")
        assert "YES or NO" in estimator.engine.system_prompt


class TestPromptTemplate:
    """Ported from the monolith's TestUserPromptTemplate."""

    def test_template_wraps_every_query(self, images):
        fake = FakeVLM()
        estimator = make_estimator(
            fake, prompt_template="Look carefully. {query} Answer yes or no."
        )
        estimator.estimate(images)
        prompts = [p for call in fake.calls for p in call["prompts"]]
        assert prompts
        for prompt in prompts:
            assert prompt.startswith("Look carefully.")
            assert prompt.endswith("Answer yes or no.")


class TestInferenceKwargs:
    """Ported from the monolith's inference-kwargs forwarding test."""

    def test_constructor_kwargs_forwarded(self, images):
        fake = FakeVLM()
        make_estimator(fake, inference_kwargs={"temperature": 0.2}).estimate(images)
        assert all(
            call["inference_kwargs"]["temperature"] == 0.2 for call in fake.calls
        )

    def test_per_call_kwargs_merged(self, images):
        fake = FakeVLM()
        estimator = make_estimator(fake, inference_kwargs={"temperature": 0.2})
        estimator.estimate(images, inference_kwargs={"max_new_tokens": 5})
        for call in fake.calls:
            assert call["inference_kwargs"] == {"temperature": 0.2, "max_new_tokens": 5}


class TestTextMatchScoring:
    """Ported from the monolith's TestTextMatchMode (end to end)."""

    def test_generated_text_decides_the_state(self, images):
        fake = FakeVLM(text="Yes.")
        estimator = make_estimator(fake, scoring="text_match")
        results = estimator.estimate(images)
        assert all(p.probability == pytest.approx(1.0) for p in results.values())
        assert all(v is True for v in estimator(images).values())

    def test_text_match_asks_the_backend_to_generate(self, images):
        fake = FakeVLM(text="No.")
        estimator = make_estimator(fake, scoring="text_match")
        results = estimator.estimate(images)
        assert all(p.probability == pytest.approx(0.0) for p in results.values())
        assert all(call["generate"] is True for call in fake.calls)
        assert all(call["interest_tokens"] is None for call in fake.calls)

    def test_matched_reply_gives_exact_probability(self, images):
        estimator = make_estimator(FakeVLM(text="Yes."), scoring="text_match")
        results = estimator.estimate(images)
        assert all(p.probability == 1.0 for p in results.values())
        assert all(v is True for v in estimator(images, confidence=1.0).values())

    def test_reply_is_matched_at_its_start_only(self, images):
        fake = FakeVLM(text="No, I would not say yes.")
        estimator = make_estimator(fake, scoring="text_match")
        assert all(v is False for v in estimator(images).values())

    def test_unmatched_reply_warns_and_is_uninformative(self, images):
        fake = FakeVLM(text="I cannot tell from the image.")
        estimator = make_estimator(fake, scoring="text_match")
        with pytest.warns(UnmatchedAnswerWarning, match="I cannot tell"):
            results = estimator.estimate(images)
        assert all(not p.matched for p in results.values())
        assert all(p.probability == 0.5 for p in results.values())
        with pytest.warns(UnmatchedAnswerWarning):
            assert all(v is True for v in estimator(images).values())
        with pytest.warns(UnmatchedAnswerWarning):
            assert all(
                v is False for v in estimator(images, confidence=0.9).values()
            )

    def test_warning_points_at_the_callers_line(self, images):
        estimator = make_estimator(FakeVLM(text="Maybe."), scoring="text_match")
        with pytest.warns(UnmatchedAnswerWarning) as record:
            estimator(images)
        with pytest.warns(UnmatchedAnswerWarning) as averaged:
            estimator.estimate_averaged([images, images])
        assert {w.filename for w in [*record, *averaged]} == {__file__}

    def test_null_token_reply_does_not_warn(self, images, recwarn):
        fake = FakeVLM(text="unknown")
        estimator = make_estimator(
            fake, scoring="text_match", null_tokens=["unknown"]
        )
        results = estimator.estimate(images)
        assert not [w for w in recwarn if w.category is UnmatchedAnswerWarning]
        assert all(p.matched and p.null_dominated for p in results.values())
        assert all(p.probability == 0.5 for p in results.values())

    def test_logprobs_scoring_does_not_generate(self, images):
        fake = FakeVLM()
        make_estimator(fake).estimate(images)
        assert all(call["generate"] is False for call in fake.calls)
        assert all(call["interest_tokens"] for call in fake.calls)


class ImageAwareVLM(FakeVLM):
    """Fake whose token masses depend on which image it is shown."""

    def __init__(self, probs_by_image_id):
        super().__init__()
        self.probs_by_image_id = probs_by_image_id

    def query(self, images, prompt, system_prompt=None, generate=False,
              interest_tokens=None, **inference_kwargs):
        self.token_probs = dict(self.probs_by_image_id[id(images[0])])
        return super().query(
            images, prompt, system_prompt, generate,
            interest_tokens=interest_tokens, **inference_kwargs,
        )


class TestEstimateAveraged:
    """Ported from the monolith's average multi-image strategy tests."""

    def test_masses_are_averaged_across_scenes(self):
        one, two = make_blank_image(), make_blank_image()
        fake = ImageAwareVLM(
            {
                id(one): {"yes": 0.8, "no": 0.2},
                id(two): {"yes": 0.4, "no": 0.6},
            }
        )
        estimator = make_estimator(fake)
        results = estimator.estimate_averaged([[one], [two]])
        assert all(p.probability == pytest.approx(0.6) for p in results.values())

    def test_null_mass_averaged_and_can_dominate(self):
        one, two = make_blank_image(), make_blank_image()
        fake = ImageAwareVLM(
            {
                id(one): {"yes": 0.2, "no": 0.1, "null": 0.7},
                id(two): {"yes": 0.3, "no": 0.2, "null": 0.1},
            }
        )
        estimator = make_estimator(fake, null_tokens=["null"])
        results = estimator.estimate_averaged([[one], [two]], predicates=["on(a,b)"])
        prediction = results["on(a,b)"]
        assert prediction.masses["yes"] == pytest.approx(0.25)
        assert prediction.masses["no"] == pytest.approx(0.15)
        assert prediction.null_mass == pytest.approx(0.4)
        assert prediction.null_dominated is True
        assert prediction.probability == 0.5
        assert results.to_state() == {"on(a,b)": True}
        assert results.to_state(confidence=0.6) == {"on(a,b)": False}


    def test_calibration_is_applied_per_scene_then_averaged(self):
        """Ported from the monolith's average-strategy calibration tests:
        each scene is calibrated before averaging, not after."""

        class SquaringCalibrator:
            """Stands in for a fitted calibrator; nonlinear on purpose."""

            def apply(self, results):
                return PredictionSet(
                    {
                        k: p.with_probability(p.probability ** 2)
                        for k, p in results.items()
                    }
                )

        one, two = make_blank_image(), make_blank_image()
        fake = ImageAwareVLM(
            {
                id(one): {"yes": 0.8, "no": 0.2},
                id(two): {"yes": 0.4, "no": 0.6},
            }
        )
        estimator = make_estimator(fake)
        results = estimator.estimate_averaged(
            [[one], [two]], calibrator=SquaringCalibrator()
        )
        # Mean of the per-scene calibrated probabilities (0.8^2 and 0.4^2).
        # Averaging first and calibrating after would give 0.6^2 = 0.36;
        # dropping the calibration entirely would give 0.6.
        assert all(p.probability == pytest.approx(0.4) for p in results.values())

    def test_constant_calibrator_survives_averaging(self):
        class HalfCalibrator:
            def apply(self, results):
                return PredictionSet(
                    {k: p.with_probability(0.5) for k, p in results.items()}
                )

        one, two = make_blank_image(), make_blank_image()
        fake = ImageAwareVLM(
            {
                id(one): {"yes": 0.9, "no": 0.05},
                id(two): {"yes": 0.7, "no": 0.2},
            }
        )
        results = make_estimator(fake).estimate_averaged(
            [[one], [two]], calibrator=HalfCalibrator()
        )
        assert all(p.probability == pytest.approx(0.5) for p in results.values())


class TestDuplicateQueries:
    def test_predicates_sharing_a_query_are_asked_once(self, images):
        fake = FakeVLM()
        estimator = SemanticStateEstimator(
            predicates=["on(a,b)", "clear(a)"],
            vlm=fake,
            translator=PrewrittenTranslator({"on(a,b)": "q", "clear(a)": "q"}),
        )
        results = estimator.estimate(images)
        prompts = [p for call in fake.calls for p in call["prompts"]]
        assert prompts == ["q"]
        assert set(results) == {"on(a,b)", "clear(a)"}
        assert results["on(a,b)"] is results["clear(a)"]


class TestCollectIntegration:
    def test_collect_scores_with_eps_and_records_it(self, images):
        import math

        from s3e.calibration import CalibrationExample, CalibrationSet

        estimator = make_estimator(FakeVLM({"yes": 0.8, "no": 0.0}))
        example = CalibrationExample(images=images, state_dict={"on(a,b)": True})
        data = CalibrationSet.collect(estimator, [example], eps=1e-6)
        assert data.meta["eps"] == 1e-6
        assert data.samples[0].score == pytest.approx(math.log((0.8 + 1e-6) / 1e-6))
        with pytest.raises(ValueError, match="eps"):
            CalibrationSet.collect(estimator, [example], eps=0.0)

    def test_collect_produces_scored_samples(self, images):
        pytest.importorskip("sklearn")
        from s3e.calibration import CalibrationExample, CalibrationSet

        estimator = make_estimator(FakeVLM({"yes": 0.8, "no": 0.1}))
        target = {p: (i % 2 == 0) for i, p in enumerate(estimator.predicates)}
        data = CalibrationSet.collect(
            estimator, [CalibrationExample(images=images, state_dict=target)]
        )
        assert len(data.samples) == len(target)
        assert data.meta["true_label"] == "yes"

    def test_collect_skips_predictions_with_no_answer(self, images):
        """Their probability is fixed at 0.5 whatever a calibrator says, so
        they are not training points."""
        from s3e.calibration import CalibrationExample, CalibrationSet

        fake = FakeVLM({"yes": 0.8, "no": 0.1})
        fake.script_responses(
            {
                "Is a on b?": {"yes": 0.1, "no": 0.05, "unknown": 0.7},
                "Is b on a?": {},  # top-k backend: no answer token at all
            }
        )
        estimator = make_estimator(fake, null_tokens=["unknown"])
        target = {"on(a,b)": True, "on(b,a)": False, "clear(a)": True}
        with pytest.warns(UnmatchedAnswerWarning):
            data = CalibrationSet.collect(
                estimator, [CalibrationExample(images=images, state_dict=target)]
            )
        assert [s.predicate for s in data.samples] == ["clear(a)"]

    def test_collect_restores_estimator_problem(self, images):
        """Per-example set_problem calls are collection plumbing; collect must
        leave the estimator on the problem it started with."""
        from s3e.calibration import CalibrationExample, CalibrationSet

        estimator = make_estimator(FakeVLM({"yes": 0.8, "no": 0.1}))
        original_problem = estimator.problem_pddl
        original_predicates = list(estimator.predicates)

        example = CalibrationExample(
            images=images,
            state_dict={"on(a,b)": True},
            problem=BLOCKSWORLD_PROBLEM_3,
        )
        CalibrationSet.collect(estimator, [example])

        assert estimator.problem_pddl == original_problem
        assert estimator.predicates == original_predicates

    def test_text_match_collect_fit_apply(self, images):
        """Platt on text answers gives P(true | said yes) and P(true | said no)."""
        pytest.importorskip("sklearn")
        from s3e.calibration import (
            CalibrationExample,
            CalibrationSet,
            PlattCalibrator,
        )

        def text_estimator(reply):
            return make_estimator(FakeVLM(text=reply), scoring="text_match")

        def collect(reply, labels):
            examples = [
                CalibrationExample(images=images, state_dict={"on(a,b)": label})
                for label in labels
            ]
            return CalibrationSet.collect(text_estimator(reply), examples)

        said_yes = collect("Yes.", [True, True, True, False])
        said_no = collect("No.", [False, False, False, True])
        data = CalibrationSet(
            samples=said_yes.samples + said_no.samples, meta=said_yes.meta
        )
        calibrator = PlattCalibrator.fit(data, scope="lifted")

        def calibrated(reply):
            results = text_estimator(reply).estimate(
                images, predicates=["on(a,b)"], calibrator=calibrator
            )
            return results["on(a,b)"].probability

        assert calibrated("Yes.") == pytest.approx(0.75, abs=0.01)
        assert calibrated("No.") == pytest.approx(0.25, abs=0.01)


class TestCalibratorCompat:
    """estimate(calibrator=...) refuses calibrators whose recorded provenance
    contradicts this estimator (ported from the monolith's profile validation)."""

    def make_calibrator(self, meta):
        from s3e.calibration import PlattCalibrator
        from s3e.calibration.platt import GLOBAL_CALIBRATION_KEY, PlattParameters

        params = PlattParameters(
            a=-1.0, b=0.0, sample_count=2, positive_count=1, negative_count=1
        )
        return PlattCalibrator(
            scope="global", groups={GLOBAL_CALIBRATION_KEY: params}, meta=meta
        )

    def test_matching_meta_accepted(self, images):
        estimator = make_estimator()
        calibrator = self.make_calibrator(estimator.calibration_meta())
        results = estimator.estimate(images, calibrator=calibrator)
        assert all(0.0 <= p.probability <= 1.0 for p in results.values())

    def test_empty_meta_accepted(self, images):
        make_estimator().estimate(images, calibrator=self.make_calibrator({}))

    def test_domain_fingerprint_mismatch_rejected(self, images):
        estimator = make_estimator()
        meta = estimator.calibration_meta()
        meta["domain_fingerprint"] = "0" * 64
        with pytest.raises(ValueError, match="domain"):
            estimator.estimate(images, calibrator=self.make_calibrator(meta))

    def test_fingerprint_check_skipped_without_pddl(self, images):
        estimator = SemanticStateEstimator(
            predicates=["on(a,b)"],
            vlm=FakeVLM(),
            translator=TemplateTranslator(TEMPLATES),
        )
        meta = {"domain_fingerprint": "0" * 64}
        estimator.estimate(images, calibrator=self.make_calibrator(meta))

    def test_answer_space_mismatch_rejected(self, images):
        estimator = make_estimator()
        meta = estimator.calibration_meta()
        meta["answers"] = BinaryAnswers("true", "false").to_dict()
        with pytest.raises(ValueError, match="answer"):
            estimator.estimate(images, calibrator=self.make_calibrator(meta))

    def test_scoring_mismatch_rejected(self, images):
        estimator = make_estimator(FakeVLM(text="Yes."), scoring="text_match")
        with pytest.raises(ValueError, match="scoring"):
            estimator.estimate(
                images, calibrator=self.make_calibrator({"scoring": "logprobs"})
            )

    def test_collect_records_the_policy_and_platt_keeps_it(self, images, tmp_path):
        from s3e.calibration import CalibrationExample, CalibrationSet, PlattCalibrator

        kwargs = {"temperature": 0.6, "extra_body": {"allowed_token_ids": (1, 2)}}
        estimator = make_estimator(inference_kwargs=kwargs)
        example = CalibrationExample(images=images, state_dict={"on(a,b)": True})
        meta = CalibrationSet.collect(estimator, [example]).meta
        policy = {"temperature": 0.6, "extra_body": {"allowed_token_ids": [1, 2]}}
        assert meta["generation_policy"] == policy
        self.make_calibrator(meta).save(tmp_path / "platt.json")
        loaded = PlattCalibrator.load(tmp_path / "platt.json")
        assert loaded.meta["generation_policy"] == policy
        estimator.estimate(images, calibrator=loaded)

    @pytest.mark.parametrize(
        "fitted, now, call_kwargs, detail",
        [
            ({}, {}, {"temperature": 0.7}, "temperature: fitted 0.0, now 0.7"),
            ({}, {}, {"do_sample": True}, "do_sample: fitted None, now True"),
            ({"model_id": "org/a"}, {"model_id": "org/b"}, None,
             "model_id: fitted 'org/a', now 'org/b'"),
            # Every field of the policy is compared, including one the fitted policy lacks.
            ({}, {"model_id": "org/b"}, None, "model_id: fitted None, now 'org/b'"),
        ],
    )
    def test_policy_mismatch_refused(self, images, fitted, now, call_kwargs, detail):
        fake = FakeVLM()
        vars(fake).update(fitted)
        estimator = make_estimator(fake)
        calibrator = self.make_calibrator(estimator.calibration_meta())
        vars(fake).update(now)
        with pytest.raises(ValueError, match=re.escape(detail)) as error:
            estimator.estimate(images, calibrator=calibrator, inference_kwargs=call_kwargs)
        assert "allow_calibrator_policy_mismatch=True" in str(error.value)
        assert fake.calls == []

    def test_override_warns_at_the_callers_line_and_applies(self, images):
        estimator = make_estimator()
        calibrator = self.make_calibrator(estimator.calibration_meta())
        with pytest.warns(UserWarning, match="temperature: fitted 0.0, now 0.7") as record:
            results = estimator.estimate(
                images,
                calibrator=calibrator,
                inference_kwargs={"temperature": 0.7},
                allow_calibrator_policy_mismatch=True,
            )
        assert [w.filename for w in record] == [__file__]
        assert all(p.probability_override is not None for p in results.values())

    @pytest.mark.parametrize(
        "field, value",
        [
            ("scoring", "text_match"),
            ("domain_fingerprint", "0" * 64),
            ("answers", BinaryAnswers("true", "false").to_dict()),
        ],
    )
    def test_override_keeps_the_other_checks(self, images, field, value):
        estimator = make_estimator()
        meta = {**estimator.calibration_meta(), field: value}
        with pytest.raises(ValueError, match="calibrator"):
            estimator.estimate(
                images,
                calibrator=self.make_calibrator(meta),
                inference_kwargs={"temperature": 0.7},
                allow_calibrator_policy_mismatch=True,
            )

    def test_calibrator_without_a_policy_applies(self, images):
        estimator = make_estimator(inference_kwargs={"temperature": 0.7})
        meta = {**estimator.calibration_meta(), "generation_policy": None}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            estimator.estimate(images, calibrator=self.make_calibrator(meta))

    @pytest.mark.parametrize("fitted, now, call_options, detail", [
        (None, Options("high"), None, "effort: fitted 'off', now 'high'"),
        (Options("low"), Options("low"), Options("high"), "effort: fitted 'low', now 'high'"),
        (Options("low"), None, None, "effort: fitted 'low', now 'off'"),
    ])
    def test_calibrator_fitted_under_other_options_is_refused(
        self, images, fitted, now, call_options, detail
    ):
        fake = ReasoningVLM()
        fitted_for = make_estimator(fake, options=fitted)
        calibrator = self.make_calibrator(fitted_for.calibration_meta())
        estimator = make_estimator(fake, options=now)
        with pytest.raises(ValueError, match=re.escape(detail)):
            estimator.estimate(images, calibrator=calibrator, options=call_options)
        with pytest.warns(UserWarning, match=re.escape(detail)):
            estimator.estimate(
                images, calibrator=calibrator, options=call_options,
                allow_calibrator_policy_mismatch=True,
            )

    def test_options_reach_the_engine_and_a_matching_calibrator_applies(self, images):
        fake = ReasoningVLM()
        estimator = make_estimator(fake, options=Options("low"))
        calibrator = self.make_calibrator(estimator.calibration_meta())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            estimator.estimate(images, calibrator=calibrator)
            estimator.estimate(images, calibrator=calibrator, options=Options("low"))
        assert estimator.engine.options == Options("low")
        assert {c["inference_kwargs"]["plan"].policy["effort"] for c in fake.calls} == {"low"}


@pytest.mark.slow
class TestRealModelIntegration:
    """Ported from the monolith's slow end-to-end integration class."""

    TINY_VLM_ID = "katuni4ka/tiny-random-llava"

    def test_end_to_end_with_hf_vlm(self, images):
        estimator = SemanticStateEstimator.from_pddl(
            BLOCKSWORLD_DOMAIN,
            BLOCKSWORLD_PROBLEM,
            vlm=self.TINY_VLM_ID,
            vlm_kwargs={"device_map": "cpu"},
        )
        results = estimator.estimate(images, keep_raw=True)
        assert len(results) == 6  # 2 blocks: 4 on + 2 clear
        assert all(0.0 <= p.probability <= 1.0 for p in results.values())
        assert all(p.raw.token_probs for p in results.values())

        state = estimator(images)
        assert all(isinstance(value, bool) for value in state.values())
