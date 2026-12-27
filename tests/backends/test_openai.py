# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for the OpenAI VLM backend (client mocked; no API calls)."""

import warnings
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

pytest.importorskip("openai", reason="openai not installed (s3e[openai])")

from s3e import Options, Reasoning
from s3e.backends.backend import VLMOutput
from s3e.backends.openai import OpenAIVLM


class TestOpenAIVLM:
    @staticmethod
    def _make_mock_response(token_logprobs, reasoning=None, reasoning_tokens=None):
        """Create a mock OpenAI response with given token->logprob pairs."""

        mock_top_logprobs = []
        for token, logprob in token_logprobs:
            item = MagicMock()
            item.token = token
            item.logprob = logprob
            mock_top_logprobs.append(item)

        mock_content = MagicMock()
        mock_content.top_logprobs = mock_top_logprobs

        mock_choice = MagicMock()
        mock_choice.logprobs.content = [mock_content]
        mock_choice.message.content = "yes"
        mock_choice.message.reasoning = None
        mock_choice.message.reasoning_content = reasoning

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage.completion_tokens_details.reasoning_tokens = reasoning_tokens
        return mock_response

    @patch("s3e.backends.openai.openai")
    def test_query_returns_vlm_output(self, mock_openai_module):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client

        # ln(0.8) ≈ -0.223
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [("yes", math.log(0.8)), ("no", math.log(0.2))]
        )

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?")

        assert isinstance(result, VLMOutput)
        assert "yes" in result.token_probs
        assert "no" in result.token_probs
        assert result.text == "yes"

    @patch("s3e.backends.openai.openai")
    def test_strips_openai_prefix(self, mock_openai_module):
        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client

        vlm = OpenAIVLM("OpenAI/gpt-4o")
        assert vlm.model_id == "gpt-4o"

    @patch("s3e.backends.openai.openai")
    def test_query_batch_calls_query_per_prompt(self, mock_openai_module):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [("yes", math.log(0.7)), ("no", math.log(0.3))]
        )

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        results = vlm.query_batch([img], ["q1", "q2"])
        assert len(results) == 2

    @patch("s3e.backends.openai.openai")
    def test_system_prompt_sent_as_developer_message(self, mock_openai_module):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [("yes", math.log(0.7))]
        )

        OpenAIVLM("gpt-4o").query([Image.new("RGB", (8, 8))], "q", system_prompt="Be brief.")

        messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        assert messages[0] == {"role": "developer", "content": "Be brief."}
        assert messages[1]["role"] == "user"

    @patch("s3e.backends.openai.openai")
    def test_interest_tokens_filter_and_backfill(self, mock_openai_module):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [
                ("yes", math.log(0.6)),
                ("no", math.log(0.3)),
                ("maybe", math.log(0.1)),
            ]
        )

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        result = vlm.query(
            [img], "Is A on B?", interest_tokens=["yes", "no", "null"]
        )

        assert set(result.token_probs) == {"yes", "no", "null"}
        assert result.token_probs["yes"] == pytest.approx(0.6)
        assert result.token_probs["no"] == pytest.approx(0.3)
        assert result.token_probs["null"] == 0.0
        assert result.argmax_in_interest is True

    @patch("s3e.backends.openai.openai")
    def test_interest_argmax_false_when_top_entry_outside_interest(
        self, mock_openai_module
    ):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client
        # Deliberately unsorted: the highest-probability entry is listed
        # second, so an implementation that trusts list order is caught.
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [("yes", math.log(0.4)), ("maybe", math.log(0.5))]
        )

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?", interest_tokens=["yes", "no"])

        assert result.argmax_in_interest is False
        assert result.token_probs["yes"] == pytest.approx(0.4)

    @patch("s3e.backends.openai.openai")
    def test_interest_tokens_sum_duplicate_entries(self, mock_openai_module):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [("yes", math.log(0.3)), ("yes", math.log(0.2))]
        )

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?", interest_tokens=["yes"])

        assert result.token_probs["yes"] == pytest.approx(0.5)

    @patch("s3e.backends.openai.openai")
    def test_no_interest_tokens_keeps_full_dict_and_none_flag(
        self, mock_openai_module
    ):
        import math

        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            [("yes", math.log(0.6)), ("maybe", math.log(0.4))]
        )

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?")

        assert set(result.token_probs) == {"yes", "maybe"}
        assert result.argmax_in_interest is None

    @patch("s3e.backends.openai.openai")
    def test_generate_mode_skips_logprobs(self, mock_openai_module):
        """Generate mode must not request logprobs (reasoning models reject
        them) and returns text only, like the other backends."""
        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "yes, it is"
        mock_choice.logprobs = None
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?", generate=True)

        request_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "logprobs" not in request_kwargs
        assert "top_logprobs" not in request_kwargs
        assert result.token_probs is None
        assert result.text == "yes, it is"
        assert result.argmax_in_interest is None

    @patch("s3e.backends.openai.openai")
    def test_missing_logprobs_raises_informative_error(self, mock_openai_module):
        """Models that return no logprobs must fail with guidance, not an
        opaque AttributeError."""
        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "yes"
        mock_choice.logprobs = None
        mock_choice.message.reasoning = mock_choice.message.reasoning_content = None
        mock_response = MagicMock(usage=None)
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))

        with pytest.raises(ValueError, match="logprobs.*text_match"):
            vlm.query([img], "Is A on B?")

    @patch("s3e.backends.openai.openai")
    def test_empty_logprobs_content_raises_informative_error(
        self, mock_openai_module
    ):
        mock_client = MagicMock()
        mock_openai_module.OpenAI.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "yes"
        mock_choice.logprobs.content = []
        mock_choice.message.reasoning = mock_choice.message.reasoning_content = None
        mock_response = MagicMock(usage=None)
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        vlm = OpenAIVLM("gpt-4o")
        img = Image.new("RGB", (64, 64))

        with pytest.raises(ValueError, match="logprobs.*text_match"):
            vlm.query([img], "Is A on B?")

    @staticmethod
    def _rejecting_temperature(mock_openai_module):
        from openai import BadRequestError

        response = MagicMock(status_code=400, headers={})
        rejection = BadRequestError("Unsupported", response=response, body={"param": "temperature"})
        create = mock_openai_module.OpenAI.return_value.chat.completions.create
        create.side_effect = [rejection, MagicMock(), MagicMock()]
        return create

    @patch("s3e.backends.openai.openai")
    def test_rejected_default_temperature_is_dropped_once(self, mock_openai_module):
        create = self._rejecting_temperature(mock_openai_module)
        vlm = OpenAIVLM("gpt-6")

        with pytest.warns(UserWarning, match="rejects temperature") as record:
            vlm.query_batch([], ["q"], generate=True)
        assert record[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            vlm.query([], "q", generate=True)

        assert [c.kwargs.get("temperature") for c in create.call_args_list] == [0.0, None, None]

    @patch("s3e.backends.openai.openai")
    def test_rejected_caller_temperature_is_not_dropped(self, mock_openai_module):
        from openai import BadRequestError

        create = self._rejecting_temperature(mock_openai_module)
        with pytest.raises(BadRequestError):
            OpenAIVLM("gpt-6").query([], "q", generate=True, temperature=0.7)
        assert create.call_count == 1

    @patch("s3e.backends.openai.openai")
    def test_other_rejections_are_not_retried(self, mock_openai_module):
        from openai import BadRequestError

        create = mock_openai_module.OpenAI.return_value.chat.completions.create
        create.side_effect = BadRequestError(
            "Unsupported", response=MagicMock(status_code=400, headers={}), body={"param": "logprobs"}
        )
        with pytest.raises(BadRequestError):
            OpenAIVLM("gpt-6").query([], "q", generate=True)
        assert create.call_count == 1


class TestOpenAIReasoning:
    @pytest.mark.parametrize("options, effort", [
        (Options(), None),
        (Options("off"), "none"),
        (Options("on"), "medium"),
        (Options("xhigh"), "xhigh"),
    ])
    @patch("s3e.backends.openai.openai")
    def test_the_effort_is_what_the_api_is_sent(self, mock_openai_module, options, effort):
        mock_client = mock_openai_module.OpenAI.return_value
        mock_client.chat.completions.create.return_value = TestOpenAIVLM._make_mock_response([("yes", -1.0)])
        vlm = OpenAIVLM("gpt-5")

        plan = vlm.prepare(options)
        vlm.query([], "q", plan=plan)

        request = mock_client.chat.completions.create.call_args.kwargs
        assert request.get("reasoning_effort") == effort
        assert plan.policy == ({} if effort is None else {"reasoning_effort": effort})
        assert plan.reasons is (effort not in (None, "none"))

    @pytest.mark.parametrize("reasoning", [Reasoning(budget=5), Reasoning(truncation_notice="Cut.")])
    @patch("s3e.backends.openai.openai")
    def test_an_api_takes_no_budget_or_notice(self, mock_openai_module, reasoning):
        with pytest.raises(ValueError, match="bounds its own reasoning"):
            OpenAIVLM("gpt-5").prepare(Options(reasoning))

    @patch("s3e.backends.openai.openai")
    def test_the_effort_is_asked_for_through_options_only(self, mock_openai_module):
        with pytest.raises(ValueError, match="options=Options"):
            OpenAIVLM("gpt-5").query([], "q", reasoning_effort="low")

    @pytest.mark.parametrize("generate, reasoning, tokens", [
        (True, "because", 7), (True, None, None), (True, "", None), (False, None, None)
    ])
    @patch("s3e.backends.openai.openai")
    def test_what_the_api_says_about_reasoning_is_kept(
        self, mock_openai_module, generate, reasoning, tokens
    ):
        mock_client = mock_openai_module.OpenAI.return_value
        mock_client.chat.completions.create.return_value = TestOpenAIVLM._make_mock_response(
            [("yes", -1.0)], reasoning, tokens
        )

        output = OpenAIVLM("gpt-5").query([], "q", generate=generate)

        assert (output.reasoning, output.reasoning_tokens) == (reasoning or None, tokens)

    @pytest.mark.parametrize("reasoning, tokens", [("because", None), (None, 7)])
    @patch("s3e.backends.openai.openai")
    def test_probabilities_are_refused_when_the_model_reasoned_first(self, mock_openai_module, reasoning, tokens):
        """They would be those of the reasoning's first token."""
        mock_client = mock_openai_module.OpenAI.return_value
        mock_client.chat.completions.create.return_value = TestOpenAIVLM._make_mock_response(
            [("No", -0.1)], reasoning, tokens
        )

        with pytest.raises(ValueError, match="text_match"):
            OpenAIVLM("gpt-5").query([], "q")
