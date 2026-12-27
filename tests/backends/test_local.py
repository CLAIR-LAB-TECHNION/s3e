# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for the protocol both local backends share, over a model written as a function of its prompt."""

import re

import pytest

from backends import chat_templates as t
from backends.chat_templates import renderer
from s3e import Options, QueryEngine, Reasoning
from s3e.backends import VLMOutput
from s3e.backends.local import Completion, LocalBackend, Row
from s3e.backends.utils.conventions import Convention, Turn

USER = "<|user|>Q<|end|>\n<|assistant|>"
THOUGHT = "one two three"


def thinker(thought=THOUGHT, answer="Yes", unasked=False, closes=True):
    """A model that reasons inside a think block, then answers.

    It starts a block by itself when ``unasked`` is true, or a function of the prompt.
    """
    def model(text):
        turn = text.rsplit("<|assistant|>", 1)[1]
        if "</think>" in turn:
            return answer
        if "<think>" in turn:
            return thought + (t.SHUT + answer if closes else "")
        wanted = unasked(text) if callable(unasked) else unasked
        return t.OPEN + thought + t.SHUT + answer if wanted else answer

    return model


class Templater:
    def __init__(self, source, strings_only=False):
        self.chat_template, self.strings_only = source, strings_only
        self._render = renderer(source)

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **variables):
        if self.strings_only and any(isinstance(m["content"], list) for m in messages):
            raise TypeError("content must be a string")
        return self._render(messages, add_generation_prompt, variables)


class FakeTokenizer:
    """``<|end|>`` is one added token, and the rest of the text is another."""

    added_tokens_decoder = {5: "<|end|>"}

    def encode(self, text, add_special_tokens=False):
        return [5, 1] if text.startswith("<|end|>") else [9]

    def decode(self, ids):
        return "".join(self.added_tokens_decoder.get(i, "?") for i in ids)


class FakeLocal(LocalBackend):
    """Primitives over a model that maps a prompt text to what it writes next.

    A token is a word, and the stop text ends generation when it is reached.
    """

    model_id = "fake/model"
    model_type = "fake"

    def __init__(self, source, model, convention=None, tokenizer=None, strings_only=False):
        self.templater, self.model, self.tokenizer = Templater(source, strings_only), model, tokenizer
        self.reads, self.kwargs = [], []
        self._set_convention(convention)

    def _templater(self):
        return self.templater

    def _tokenizer(self):
        return self.tokenizer

    def _model_type(self):
        return self.model_type

    def _start(self, images, prompts, system_prompt, variables, mode, opener, interest_tokens,
               inference_kwargs):
        self.system_prompts = getattr(self, "system_prompts", []) + [system_prompt]
        rows = []
        for prompt in prompts:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            text = self.templater.apply_chat_template(
                messages + [{"role": "user", "content": prompt}], True, False, **variables
            )
            row = Row(text)
            if mode != "render":
                full = self.model(text)
                row.opened = bool(opener) and full.startswith(opener)
                row.output = self._output(text, interest_tokens, generate=mode == "generate")
            rows.append(row)
        return rows

    def _output(self, text, interest_tokens, generate):
        self.reads.append(text)
        full = self.model(text)
        if generate:
            return VLMOutput(token_probs=None, text=full)
        token = re.match(r" ?\w+|\s|.", full).group()
        in_interest = None if interest_tokens is None else token.strip() in interest_tokens
        return VLMOutput({token: 1.0}, argmax_in_interest=in_interest)

    def _score(self, images, rows, interest_tokens, inference_kwargs):
        self.kwargs.append(inference_kwargs)
        return [self._output(row.text, interest_tokens, generate=False) for row in rows]

    def _generate(self, images, rows, inference_kwargs, *, max_tokens=None, stop=None):
        self.kwargs.append(inference_kwargs)
        completions = []
        for row in rows:
            full = self.model(row.text)
            if max_tokens is None:
                self.reads.append(row.text)
                completions.append(Completion(full, full))
                continue
            end = full.find(stop) if stop else -1
            written = full if end < 0 else full[:end]
            words = re.findall(r"\S+\s*", written)
            cut = len(words) > max_tokens
            raw = "".join(words[:max_tokens]).rstrip() if cut else written
            completions.append(Completion(None, raw, stopped=end >= 0 and not cut, cut=cut))
        return completions


def ask(backend, options=None, prompts=("Q",), generate=False, **kwargs):
    plan = backend.prepare(options or Options())
    interest_tokens = None if generate else ["Yes", "No"]
    return backend.query_batch(
        [], list(prompts), generate=generate, interest_tokens=interest_tokens, plan=plan, **kwargs
    )


def answer(output, generate):
    return output.text if generate else output.token_probs


YES = {False: {"Yes": 1.0}, True: "Yes"}


@pytest.mark.parametrize("generate", [False, True], ids=["scored", "generated"])
class TestReasoningRequests:
    def test_off_reads_the_answer_where_the_template_leaves_the_model(self, generate):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        [output] = ask(backend, generate=generate)
        assert backend.reads == [USER + t.EMPTY_BLOCK]
        assert answer(output, generate) == YES[generate]
        assert (output.reasoning, output.reasoning_truncated) == (None, None)

    def test_the_answer_is_read_after_the_text_that_leads_to_it(self, generate):
        backend = FakeLocal(t.ANSWER_AFTER_MARKER_ONLY, thinker())
        [output] = ask(backend, generate=generate)
        assert backend.reads == [USER + "<|final|>"]
        assert answer(output, generate) == YES[generate]

    def test_on_has_the_model_reason_then_reads_its_answer(self, generate):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        [output] = ask(backend, Options("on"), generate=generate)
        assert backend.reads == [USER + t.OPEN + THOUGHT + "\n</think>\n\n"]
        assert answer(output, generate) == YES[generate]
        assert (output.reasoning, output.reasoning_truncated) == (THOUGHT, False)

    @pytest.mark.parametrize("notice, line", [(None, ""), ("Out of time.", "Out of time.\n")])
    def test_reasoning_over_the_budget_is_cut_and_ended(self, generate, notice, line):
        backend = FakeLocal(t.SWITCH_ON, thinker(thought=THOUGHT + " four five"))
        [output] = ask(backend, Options(Reasoning("on", budget=3, truncation_notice=notice)), generate=generate)
        assert backend.reads == [USER + t.OPEN + THOUGHT + "\n" + line + "</think>\n\n"]
        assert (output.reasoning, output.reasoning_truncated) == (THOUGHT, True)
        assert answer(output, generate) == YES[generate]

    def test_reasoning_the_model_never_closes_is_ended_for_it(self, generate):
        backend = FakeLocal(t.SWITCH_ON, thinker(closes=False))
        [output] = ask(backend, Options("on"), generate=generate)
        assert backend.reads == [USER + t.OPEN + THOUGHT + "\n</think>\n\n"]
        assert (output.reasoning, output.reasoning_truncated) == (THOUGHT, False)

    def test_reasoning_started_unasked_is_ended_at_once(self, generate):
        backend = FakeLocal(t.SWITCH_OFF, thinker(unasked=True))
        [output] = ask(backend, generate=generate)
        assert backend.reads[-1] == USER + t.EMPTY_BLOCK
        assert answer(output, generate) == YES[generate]
        assert (output.reasoning, output.reasoning_truncated) == ("", None)

    def test_without_a_signal_the_model_decides_whether_to_reason(self, generate):
        backend = FakeLocal(t.BLOCK_NOT_OPENED, thinker(unasked=lambda text: "hard" in text))
        easy, hard = ask(backend, Options("on"), prompts=("easy", "hard"), generate=generate)
        assert (easy.reasoning, easy.reasoning_truncated) == (None, None)
        assert (hard.reasoning, hard.reasoning_truncated) == (THOUGHT, False)
        assert backend.reads[-1].endswith(t.OPEN + THOUGHT + "\n</think>\n\n")
        assert [r for r in backend.reads if "easy" in r] == ["<|user|>easy<|end|>\n<|assistant|>"]

    @pytest.mark.parametrize("reasons", [True, False])
    def test_a_model_left_to_decide_is_led_to_its_answer_only_if_it_does_not_reason(self, generate, reasons):
        def model(text):
            turn = text.split("<|assistant|>", 1)[1]
            if not turn and reasons or turn.endswith("<|analysis|>"):
                return "<|analysis|>" * (not turn) + THOUGHT + "<|end|>\n<|assistant|><|final|>Yes"
            return "Yes"

        backend = FakeLocal(t.ANSWER_AFTER_MARKER, model)
        [output] = ask(backend, Options("on"), generate=generate)
        assert output.reasoning == (THOUGHT if reasons else None)
        assert backend.reads[-1].endswith("<|final|>")
        assert answer(output, generate) == YES[generate]

    @pytest.mark.parametrize("gap", ["\n\n", "\n "])
    def test_whitespace_a_given_block_leaves_out_is_followed_to_the_answer(self, generate, gap):
        convention = Convention(controls={"on": {}}, block=("<think>", "</think>"))

        def model(text):
            turn = text.rsplit("<|assistant|>", 1)[1]
            if "</think>" in turn:
                return gap.removeprefix(turn.rsplit("</think>", 1)[1]) + "Yes"
            return THOUGHT + "</think>" + gap + "Yes"

        backend = FakeLocal(t.NO_REASONING, model, convention)
        [output] = ask(backend, Options("on"), generate=generate)
        assert answer(output, generate) == ({" Yes": 1.0} if gap == "\n " and not generate else YES[generate])
        assert output.reasoning == THOUGHT

    def test_a_system_prompt_that_asks_for_reasoning_forces_the_block_open(self, generate):
        backend = FakeLocal(t.ASKED_BY_SYSTEM, thinker())
        [output] = ask(backend, Options("on"), generate=generate)
        assert output.reasoning == THOUGHT
        assert backend.reads[-1].startswith("<|system|>Think step by step, then answer.<|end|>\n")

    def test_prompts_in_a_batch_are_read_in_order(self, generate):
        backend = FakeLocal(t.SWITCH_OFF, thinker(unasked=lambda text: "hard" in text))
        outputs = ask(backend, prompts=("a", "hard", "b"), generate=generate)
        assert [o.reasoning for o in outputs] == [None, "", None]


class TestPlans:
    def test_policy_holds_what_changes_an_answer(self):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        options = Options(Reasoning("on", budget=9, truncation_notice="Cut."))
        assert backend.prepare(options).policy == {"reasoning": {
            "effort": "on", "variables": {},
            "turn": {"reason": "", "close": t.SHUT, "direct": t.SHUT},
            "forced": True, "preamble": None, "budget": 9, "truncation_notice": "Cut.",
        }}
        assert backend.prepare(Options()).policy == {"reasoning": {
            "effort": "off", "variables": {"enable_reasoning": False},
            "turn": {"reason": None, "close": t.SHUT, "direct": ""},
        }}

    def test_changing_a_returned_policy_does_not_change_the_plan(self):
        engine = QueryEngine(FakeLocal(t.SWITCH_ON, thinker()))
        engine.generation_policy()["reasoning"]["variables"]["enable_reasoning"] = True
        assert engine.generation_policy()["reasoning"]["variables"] == {"enable_reasoning": False}

    def test_a_plan_is_resolved_once_per_options(self):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        assert backend.prepare(Options("on")) is backend.prepare(Options(Reasoning("on")))
        assert backend.prepare(Options("on")) is not backend.prepare(Options("off"))
        assert backend.prepare(Options("on")).reasons and not backend.prepare(Options()).reasons

    def test_reasoning_is_off_without_a_plan(self):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        backend.query_batch([], ["Q"])
        assert backend.reads == [USER + t.EMPTY_BLOCK]

    def test_a_preamble_goes_ahead_of_the_system_prompt(self):
        backend = FakeLocal(t.ASKED_BY_SYSTEM, thinker())
        plan = backend.prepare(Options("on"))
        assert plan.preamble == "Think step by step, then answer."
        assert plan.system(None) == plan.preamble
        assert plan.system("Be brief.") == f"{plan.preamble}\n\nBe brief."
        assert backend.prepare(Options()).system("Be brief.") == "Be brief."

    @pytest.mark.parametrize("source, effort, offered", [
        (t.SWITCH_ON, "high", ["on"]),
        (t.LEVELS_ONLY, "xhigh", ["on", "low", "medium", "high"]),
        (t.NONE_OR_HIGH, "low", ["on", "high"]),
    ])
    def test_an_effort_the_template_lacks_lists_what_it_offers(self, source, effort, offered):
        with pytest.raises(ValueError, match=re.escape(f"no reasoning effort {effort!r}; it offers {offered}")):
            FakeLocal(source, thinker()).prepare(Options(effort))

    @pytest.mark.parametrize("effort", ["on", "low"])
    def test_a_model_whose_template_shows_no_reasoning_cannot_be_asked_to_reason(self, effort):
        with pytest.raises(ValueError, match="cannot be asked to reason"):
            FakeLocal(t.NO_REASONING, thinker()).prepare(Options(effort))

    def test_a_convention_with_only_levels_is_a_signal_too(self):
        convention = Convention(controls={"low": {"depth": 1}})
        plan = FakeLocal(t.BLOCK_NOT_OPENED, thinker(), convention).prepare(Options("low"))
        assert (plan.variables, plan.forced) == ({"depth": 1}, True)

    def test_a_notice_that_ends_the_reasoning_is_refused(self):
        with pytest.raises(ValueError, match="which ends fake/model's reasoning"):
            FakeLocal(t.SWITCH_ON, thinker()).prepare(Options(Reasoning("on", truncation_notice="no </think>")))

    def test_a_convention_says_what_the_template_does_not(self):
        known = Convention(controls={"off": {"cogitation": "skip"}, "on": {"cogitation": "deep"}},
                           preamble="Think hard.", block=(t.OPEN, "</think>\n\n"))
        backend = FakeLocal(t.NO_REASONING, thinker(), known)
        assert backend.prepare(Options()).variables == {"cogitation": "skip"}
        plan = backend.prepare(Options("on"))
        assert (plan.variables, plan.preamble) == ({"cogitation": "deep"}, "Think hard.")
        assert plan.forced and plan.turn.reason == t.OPEN

    def test_the_template_is_found_on_the_tokenizer_too(self):
        class WithTemplate(FakeTokenizer):
            chat_template = t.SWITCH_ON

        backend = FakeLocal(t.SWITCH_ON, thinker(), tokenizer=WithTemplate())
        backend.templater.chat_template = None
        assert backend.prepare(Options()).variables == {"enable_reasoning": False}

    def test_the_vocabulary_shows_the_tags_a_template_never_writes(self):
        class WithTags(FakeTokenizer):
            added_tokens_decoder = {1: "<think>", 2: "</think>", 3: "<|end|>"}

        backend = FakeLocal(t.NO_REASONING, thinker(unasked=True), tokenizer=WithTags())
        [output] = ask(backend)
        assert (output.token_probs, output.reasoning) == ({"Yes": 1.0}, "")
        assert backend.reads[-1] == USER + t.EMPTY_BLOCK
        [output] = ask(backend, Options("on"))
        assert (output.token_probs, output.reasoning) == ({"Yes": 1.0}, THOUGHT)

    @pytest.mark.parametrize("model_type, has_template, given, off", [
        ("qwen4_moe", False, None, {"enable_thinking": False}),
        ("qwen4_moe", True, None, {"enable_reasoning": False}),  # a template is read before the list
        ("qwen4_moe", False, Convention(controls={"off": {"mine": 1}}), {"mine": 1}),
        ("fake", False, None, {}),
    ])
    def test_a_model_without_a_template_is_looked_up(self, model_type, has_template, given, off):
        backend = FakeLocal(t.SWITCH_ON, thinker(), given)
        backend.model_type = model_type
        if not has_template:
            backend.templater.chat_template = None
        assert backend.prepare(Options()).variables == off

    def test_a_listed_model_can_be_asked_to_reason(self):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        backend.model_type, backend.templater.chat_template = "qwen4_moe", None
        [output] = ask(backend, Options("low"))
        assert backend.prepare(Options("low")).variables == {"reasoning_effort": "low"}
        assert (output.token_probs, output.reasoning) == ({"Yes": 1.0}, THOUGHT)

    def test_a_template_error_is_shown_as_it_is(self):
        backend = FakeLocal("{{ raise_exception('no pictures') }}", thinker())
        content = [{"type": "image"}, {"type": "text", "text": "Q"}]
        with pytest.raises(ValueError, match="no pictures"):
            backend._apply_template([{"role": "user", "content": content}], True, {})

    def test_a_template_that_wants_text_is_given_text(self):
        backend = FakeLocal(t.SWITCH_ON, thinker(), strings_only=True)
        assert backend.prepare(Options("on")).turn == Turn("", t.SHUT, t.SHUT)

    @pytest.mark.parametrize("tokenizer, stop", [
        (None, "<|end|>\n<|assistant|><|final|>"),
        (FakeTokenizer(), "<|end|>"),
    ], ids=["whole-text", "added-token"])
    def test_reasoning_ends_at_the_first_token_a_model_writes_for_it(self, tokenizer, stop):
        plan = FakeLocal(t.ANSWER_AFTER_MARKER, thinker(), tokenizer=tokenizer).prepare(Options("on"))
        assert (plan.stop, plan.resume) == (stop, "<|end|>\n<|assistant|><|final|>")


class TestQueries:
    def test_inference_kwargs_reach_every_read(self):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        ask(backend, Options("on"), temperature=0.5)
        assert backend.kwargs == [{"temperature": 0.5}] * 2

    def test_an_empty_batch_is_empty(self):
        assert FakeLocal(t.SWITCH_ON, thinker()).query_batch([], []) == []

    def test_query_sends_one_prompt(self):
        backend = FakeLocal(t.SWITCH_ON, thinker())
        output = backend.query([], "Q", plan=backend.prepare(Options("on")))
        assert output.reasoning == THOUGHT
