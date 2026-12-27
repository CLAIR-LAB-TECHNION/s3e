# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Tests for the HuggingFace VLM backend: mocked units, slow
integration against tiny real models, and the shared backend contract.
"""

import copy
import math
import string
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

torch = pytest.importorskip("torch", reason="torch not installed (s3e[hf])")
pytest.importorskip("transformers", reason="transformers not installed (s3e[hf])")

from tokenizers import Tokenizer
from tokenizers.decoders import Fuse
from tokenizers.models import BPE
from transformers import (
    GenerationConfig,
    GenerationMixin,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from s3e import Options, Reasoning
from s3e.backends.backend import DEFAULT_MAX_REPLY_TOKENS, VLMOutput
from s3e.backends.local import Row

from backends.chat_templates import SWITCH_ON, renderer
from backends.decoding_cases import DECODING_CASES
from backends.test_contract import BackendContract


def _processor():
    """A mocked processor whose chat template renders text."""
    processor = MagicMock()
    processor.apply_chat_template.return_value = "prompt"
    return processor


class TestHuggingFaceVLMMocked:
    """Unit tests for HuggingFaceVLM using mocked transformers."""

    def _make_mock_hf_components(
        self,
        mock_model_cls,
        mock_proc_cls,
        logits=None,
        input_ids=None,
        vlm_kwargs=None,
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")
        mock_model.config.is_encoder_decoder = False

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor

        if input_ids is None:
            batch_size = int(logits.shape[0]) if logits is not None else 1
            input_ids = torch.ones(batch_size, 5, dtype=torch.long)
        mock_processor.return_value = {"input_ids": input_ids}

        def render_chat(messages, add_generation_prompt=True, tokenize=False):
            del add_generation_prompt
            del tokenize
            user_text = messages[-1]["content"][-1]["text"]
            return f"chat:{user_text}"

        def decode_token(token_id, **kwargs):
            del kwargs
            if isinstance(token_id, torch.Tensor):
                token_id = token_id.item()
            return f"tok{int(token_id)}"

        def batch_decode_tokens(sequences, **kwargs):
            del kwargs
            decoded = []
            for sequence in sequences:
                if isinstance(sequence, torch.Tensor):
                    flat = sequence.flatten()
                    decoded.append(f"tok{int(flat[0])}" if len(flat) else "")
                else:
                    decoded.append(f"tok{int(sequence[0])}" if sequence else "")
            return decoded

        mock_processor.apply_chat_template.side_effect = render_chat
        mock_processor.decode.side_effect = decode_token
        mock_processor.batch_decode.side_effect = batch_decode_tokens

        if logits is not None:
            # Mirror the real transformers contract: logits_to_keep=n returns
            # only the final n sequence positions. A mock that ignores it would
            # hand back full-sequence logits the model never actually produces.
            def forward(*args, logits_to_keep=0, **kwargs):
                del args, kwargs
                sliced = (
                    logits
                    if not isinstance(logits_to_keep, int) or logits_to_keep == 0
                    else logits[:, -logits_to_keep:, :]
                )
                mock_output = MagicMock()
                mock_output.logits = sliced
                return mock_output

            mock_model.side_effect = forward

        vlm = HuggingFaceVLM("test/model", **(vlm_kwargs or {}))
        return vlm, mock_model, mock_processor

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_construction(self, mock_model_cls, mock_proc_cls):
        from s3e.backends.huggingface import HuggingFaceVLM

        vlm = HuggingFaceVLM("test/model")
        mock_model_cls.from_pretrained.assert_called_once()
        mock_proc_cls.from_pretrained.assert_called_once()
        assert vlm.num_logprobs is None

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_close_drops_model(self, mock_model_cls, mock_proc_cls):
        from s3e.backends.huggingface import HuggingFaceVLM

        vlm = HuggingFaceVLM("test/model")
        vlm.close()
        assert vlm.model is None and vlm.processor is None

    @pytest.mark.parametrize("num_logprobs", [0, -1, 1.5, True])
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_invalid_num_logprobs_rejected_before_model_load(
        self, mock_model_cls, mock_proc_cls, num_logprobs
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        with pytest.raises(ValueError, match="num_logprobs"):
            HuggingFaceVLM("test/model", num_logprobs=num_logprobs)

        mock_model_cls.from_pretrained.assert_not_called()
        mock_proc_cls.from_pretrained.assert_not_called()

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_no_max_new_tokens_constructor_state(self, mock_model_cls, mock_proc_cls):
        """Generation length is a per-call inference kwarg, never constructor
        state (mirroring VLLMBackend); the old ``max_new_tokens`` attribute
        was stored but never forwarded to generate()."""
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model_cls.from_pretrained.return_value = MagicMock()
        mock_proc_cls.from_pretrained.return_value = MagicMock()

        vlm = HuggingFaceVLM("test/model")

        assert not hasattr(vlm, "max_new_tokens")

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_processor_loads_from_the_same_hub_snapshot(
        self, mock_model_cls, mock_proc_cls
    ):
        """A pinned revision must pin the processor too, without handing it
        model-only kwargs."""
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model_cls.from_pretrained.return_value = MagicMock()
        mock_proc_cls.from_pretrained.return_value = MagicMock()
        quantization = object()

        HuggingFaceVLM(
            "test/model",
            revision="abc123",
            cache_dir="/models",
            trust_remote_code=True,
            quantization_config=quantization,
        )

        mock_proc_cls.from_pretrained.assert_called_once_with(
            "test/model", revision="abc123", cache_dir="/models", trust_remote_code=True
        )
        model_kwargs = mock_model_cls.from_pretrained.call_args.kwargs
        assert model_kwargs["revision"] == "abc123"
        assert model_kwargs["quantization_config"] is quantization

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_returns_vlm_output(self, mock_model_cls, mock_proc_cls):
        from s3e.backends.huggingface import HuggingFaceVLM

        # Set up mock model to return logits
        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        # Mock processor
        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_processor.decode.return_value = "yes"

        # Mock model output: logits shape (batch=1, seq_len=1, vocab_size=100)
        mock_output = MagicMock()
        mock_output.logits = torch.randn(1, 1, 100)
        mock_model.return_value = mock_output

        # Mock tokenizer within processor
        mock_processor.tokenizer.convert_tokens_to_ids.return_value = 0
        mock_processor.tokenizer.vocab_size = 100

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?")

        assert isinstance(result, VLMOutput)
        assert isinstance(result.token_probs, dict)
        assert result.text is None
        mock_model.assert_called_once()
        mock_model.generate.assert_not_called()

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_returns_all_token_probs_by_default(
        self, mock_model_cls, mock_proc_cls
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_processor.decode.side_effect = lambda idx: f"tok{idx}"

        logits = torch.arange(25, dtype=torch.float32).reshape(1, 1, 25)
        mock_output = MagicMock()
        mock_output.logits = logits
        mock_model.return_value = mock_output

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?")

        expected_probs = torch.softmax(logits[0, -1].float(), dim=-1)
        assert set(result.token_probs) == {f"tok{i}" for i in range(25)}
        for token_id, expected_prob in enumerate(expected_probs):
            assert result.token_probs[f"tok{token_id}"] == pytest.approx(
                expected_prob.item()
            )

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_limits_token_probs_when_num_logprobs_is_set(
        self, mock_model_cls, mock_proc_cls
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_processor.decode.side_effect = lambda idx: f"tok{idx}"

        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]])
        mock_output = MagicMock()
        mock_output.logits = logits
        mock_model.return_value = mock_output

        vlm = HuggingFaceVLM("test/model", num_logprobs=2)
        img = Image.new("RGB", (64, 64))
        result = vlm.query([img], "Is A on B?")

        expected_probs = torch.softmax(logits[0, -1].float(), dim=-1)
        assert set(result.token_probs) == {"tok2", "tok3"}
        assert result.token_probs["tok3"] == pytest.approx(expected_probs[3].item())
        assert result.token_probs["tok2"] == pytest.approx(expected_probs[2].item())

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_runs_single_forward_for_multiple_prompts(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor(
            [
                [[0.0, 1.0, 2.0]],
                [[2.0, 1.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )
        img = Image.new("RGB", (64, 64))

        results = vlm.query_batch([img], ["q1", "q2"], system_prompt="sys")

        assert len(results) == 2
        assert mock_processor.call_count == 1
        assert mock_model.call_count == 1
        assert mock_processor.call_args.kwargs["text"] == ["chat:q1", "chat:q2"]
        processor_images = mock_processor.call_args.kwargs["images"]
        assert len(processor_images) == 2
        assert processor_images[0][0] is img
        assert processor_images[1][0] is img

        expected_probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
        assert results[0].token_probs["tok2"] == pytest.approx(
            expected_probs[0, 2].item()
        )
        assert results[1].token_probs["tok0"] == pytest.approx(
            expected_probs[1, 0].item()
        )

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_topk_is_computed_per_row(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor(
            [
                [[0.0, 1.0, 2.0, 3.0]],
                [[3.0, 2.0, 1.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        vlm, _, _ = self._make_mock_hf_components(
            mock_model_cls,
            mock_proc_cls,
            logits=logits,
            vlm_kwargs={"num_logprobs": 2},
        )

        results = vlm.query_batch([], ["q1", "q2"])

        assert set(results[0].token_probs) == {"tok2", "tok3"}
        assert set(results[1].token_probs) == {"tok0", "tok1"}

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_tokens_return_exact_masses_and_bypass_topk(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]], dtype=torch.float32)
        # num_logprobs=2 would drop tok0 on the legacy top-k path; the
        # interest gather must be exact regardless.
        vlm, _, _ = self._make_mock_hf_components(
            mock_model_cls,
            mock_proc_cls,
            logits=logits,
            vlm_kwargs={"num_logprobs": 2},
        )

        result = vlm.query([], "q1", interest_tokens=["tok0", "tok3"])

        expected_probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
        assert set(result.token_probs) == {"tok0", "tok3"}
        assert result.token_probs["tok0"] == pytest.approx(expected_probs[0].item())
        assert result.token_probs["tok3"] == pytest.approx(expected_probs[3].item())
        assert result.argmax_in_interest is True

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_argmax_false_when_top_token_outside_interest(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]], dtype=torch.float32)
        vlm, _, _ = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )

        result = vlm.query([], "q1", interest_tokens=["tok0"])

        assert result.argmax_in_interest is False

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_unknown_token_gets_zero_mass(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]], dtype=torch.float32)
        vlm, _, _ = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )

        result = vlm.query([], "q1", interest_tokens=["tok1", "unknown"])

        assert result.token_probs["unknown"] == 0.0
        expected_probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
        assert result.token_probs["tok1"] == pytest.approx(expected_probs[1].item())

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_reverse_index_is_built_once(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]], dtype=torch.float32)
        vlm, _, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )

        vlm.query([], "q1", interest_tokens=["tok0"])
        decode_calls_after_first = (
            mock_processor.batch_decode.call_count
            + mock_processor.decode.call_count
        )
        vlm.query([], "q2", interest_tokens=["tok0"])
        decode_calls_after_second = (
            mock_processor.batch_decode.call_count
            + mock_processor.decode.call_count
        )

        assert decode_calls_after_second == decode_calls_after_first

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_sums_duplicate_ids_decoding_to_same_string(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]], dtype=torch.float32)
        vlm, _, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )
        mock_processor.decode.side_effect = None
        mock_processor.decode.return_value = "same"
        mock_processor.batch_decode.side_effect = None
        mock_processor.batch_decode.return_value = ["same", "same", "same", "same"]

        result = vlm.query([], "q1", interest_tokens=["same"])

        assert result.token_probs["same"] == pytest.approx(1.0)
        assert result.argmax_in_interest is True

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_batch_rows_get_row_wise_masses_and_flags(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor(
            [
                [[0.0, 1.0, 2.0]],
                [[2.0, 1.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        vlm, _, _ = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )

        results = vlm.query_batch([], ["q1", "q2"], interest_tokens=["tok2"])

        expected_probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
        assert results[0].token_probs["tok2"] == pytest.approx(
            expected_probs[0, 2].item()
        )
        assert results[1].token_probs["tok2"] == pytest.approx(
            expected_probs[1, 2].item()
        )
        assert results[0].argmax_in_interest is True
        assert results[1].argmax_in_interest is False

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_interest_respected_by_sequential_fallback(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0]]], dtype=torch.float32)
        vlm, _, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )
        img = Image.new("RGB", (64, 64))

        def processor_call(*, text, images, return_tensors, padding):
            del images, return_tensors, padding
            if isinstance(text, list):
                raise ValueError("nested image batches unsupported")
            return {"input_ids": torch.ones(1, 5, dtype=torch.long)}

        mock_processor.side_effect = processor_call

        results = vlm.query_batch([img], ["q1", "q2"], interest_tokens=["tok1"])

        assert all(set(r.token_probs) == {"tok1"} for r in results)
        assert all(r.argmax_in_interest is True for r in results)

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_generate_mode_ignores_interest_tokens(
        self, mock_model_cls, mock_proc_cls
    ):
        input_ids = torch.ones(1, 3, dtype=torch.long)
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, input_ids=input_ids
        )
        mock_model.generate.return_value = torch.tensor(
            [[1, 2, 3, 10]], dtype=torch.long
        )
        mock_processor.batch_decode.side_effect = None
        mock_processor.batch_decode.return_value = ["yes"]

        result = vlm.query(
            [], "q1", generate=True, interest_tokens=["tok0"]
        )

        assert result.text == "yes"
        assert result.token_probs is None
        assert result.argmax_in_interest is None

    def _make_ragged_length_hf_components(
        self, mock_model_cls, mock_proc_cls, **vlm_kwargs
    ):
        """Mock a model whose prediction depends on the last real prompt token.

        Prompt ``qN`` tokenizes to ``2 + N`` copies of token ``100 + N``, so
        rows have genuinely different lengths and each row has a distinct
        correct answer, making a misread pad position observably wrong.
        """
        from s3e.backends.huggingface import HuggingFaceVLM

        vocab_size = 8
        pad_id = 0

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")
        mock_model.config.is_encoder_decoder = False

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.tokenizer.padding_side = "right"

        def tokenize(text):
            index = int(text[-1])
            return [100 + index] * (2 + index)

        def run_processor(text=None, images=None, **kwargs):
            del images, kwargs
            texts = [text] if isinstance(text, str) else list(text)
            rows = [tokenize(item) for item in texts]
            width = max(len(row) for row in rows)
            left = mock_processor.tokenizer.padding_side == "left"

            input_ids, attention_mask = [], []
            for row in rows:
                pad = [pad_id] * (width - len(row))
                input_ids.append(pad + row if left else row + pad)
                mask = [0] * len(pad)
                attention_mask.append(
                    mask + [1] * len(row) if left else [1] * len(row) + mask
                )

            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }

        def forward(input_ids=None, logits_to_keep=0, **kwargs):
            del kwargs
            batch, length = input_ids.shape
            logits = torch.zeros((batch, length, vocab_size), dtype=torch.float32)
            for b in range(batch):
                for t in range(length):
                    logits[b, t, int(input_ids[b, t]) % vocab_size] = 50.0
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            output = MagicMock()
            output.logits = logits
            return output

        mock_processor.side_effect = run_processor
        mock_processor.apply_chat_template.side_effect = (
            lambda messages, **kwargs: f"chat:{messages[-1]['content'][-1]['text']}"
        )
        mock_processor.batch_decode.side_effect = lambda seqs, **kwargs: [
            f"tok{int(torch.as_tensor(seq).flatten()[0])}" for seq in seqs
        ]
        mock_model.side_effect = forward

        return HuggingFaceVLM("test/model", **vlm_kwargs), mock_model

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_batched_queries_agree_with_unbatched(
        self, mock_model_cls, mock_proc_cls
    ):
        """The invariant the padding bug violated: batching must not change answers."""
        vlm, mock_model = self._make_ragged_length_hf_components(
            mock_model_cls, mock_proc_cls
        )
        prompts = ["q0", "q1", "q2"]

        unbatched = [vlm.query([], prompt).token_probs for prompt in prompts]
        batched = [out.token_probs for out in vlm.query_batch([], prompts)]

        assert batched == unbatched
        # each row answers with its own last real token, not a neighbour's
        assert [max(probs, key=probs.get) for probs in batched] == [
            "tok4",
            "tok5",
            "tok6",
        ]

        assert mock_model.call_count == 4  # 3 unbatched + 1 batched

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_right_padded_batch_is_rejected(self, mock_model_cls, mock_proc_cls):
        """A processor that right-pads despite the configured side is caught.

        Right padding puts a pad token at the final position of every short
        row, so the batched answer would be read from padding.
        """
        vlm, _ = self._make_ragged_length_hf_components(mock_model_cls, mock_proc_cls)
        vlm.processor.tokenizer.padding_side = "right"

        with pytest.raises(ValueError, match="on the right"):
            vlm.query_batch([], ["q0", "q1", "q2"])

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_sums_duplicate_decoded_tokens(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]], dtype=torch.float32)
        vlm, _, mock_processor = self._make_mock_hf_components(
            mock_model_cls,
            mock_proc_cls,
            logits=logits,
            vlm_kwargs={"num_logprobs": 2},
        )
        mock_processor.decode.side_effect = None
        mock_processor.decode.return_value = "same"
        mock_processor.batch_decode.side_effect = None
        mock_processor.batch_decode.return_value = ["same", "same"]

        result = vlm.query([], "q1")

        expected_probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
        assert set(result.token_probs) == {"same"}
        assert result.token_probs["same"] == pytest.approx(
            expected_probs[2].item() + expected_probs[3].item()
        )

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_falls_back_to_sequential_when_batched_processor_rejects_images(
        self, mock_model_cls, mock_proc_cls
    ):
        logits = torch.tensor([[[0.0, 1.0]]], dtype=torch.float32)
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, logits=logits
        )
        img = Image.new("RGB", (64, 64))

        def processor_call(*, text, images, return_tensors, padding):
            del images
            del return_tensors
            del padding
            if isinstance(text, list):
                raise ValueError("nested image batches unsupported")
            return {"input_ids": torch.ones(1, 5, dtype=torch.long)}

        mock_processor.side_effect = processor_call

        results = vlm.query_batch([img], ["q1", "q2"])

        assert len(results) == 2
        assert mock_processor.call_count == 3
        assert mock_model.call_count == 2
        assert all(isinstance(result.token_probs, dict) for result in results)

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_unsupported_interest_tokens_reports_multi_token_strings(
        self, mock_model_cls, mock_proc_cls
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor

        vocab = ["yes", "no", "dark", "blue"]
        mock_processor.tokenizer.__len__.return_value = len(vocab)
        mock_processor.batch_decode.side_effect = lambda seqs, **kwargs: [
            vocab[seq[0]] for seq in seqs
        ]

        vlm = HuggingFaceVLM("test/model")

        unsupported = vlm.unsupported_interest_tokens(["yes", "dark blue"])

        assert unsupported == ["dark blue"]

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_empty_prompts_returns_empty_list(
        self, mock_model_cls, mock_proc_cls
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))

        assert vlm.query_batch([img], []) == []
        mock_processor.assert_not_called()
        mock_model.assert_not_called()

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_generate_mode_forwards_inference_kwargs(
        self, mock_model_cls, mock_proc_cls
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_processor.decode.return_value = "yes"

        # Generate one new token after the 5-token prompt.
        mock_model.generate.return_value = torch.ones((1, 6), dtype=torch.long)

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))
        result = vlm.query(
            [img],
            "Is A on B?",
            generate=True,
            max_new_tokens=7,
            do_sample=False,
        )

        assert isinstance(result, VLMOutput)
        assert result.text == "yes"
        mock_model.assert_not_called()
        mock_model.generate.assert_called_once()
        assert mock_model.generate.call_args.kwargs["max_new_tokens"] == 7
        assert mock_model.generate.call_args.kwargs["do_sample"] is False

    @pytest.mark.parametrize(
        "length, expected",
        [
            # The library's reply length, not transformers' default of 20.
            ({}, {"max_new_tokens": DEFAULT_MAX_REPLY_TOKENS}),
            ({"max_new_tokens": 7}, {"max_new_tokens": 7}),
            ({"max_length": 30}, {"max_length": 30}),
            ({"generation_config": "config"}, {"generation_config": "config"}),
        ],
    )
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_generate_mode_sets_safe_defaults(
        self, mock_model_cls, mock_proc_cls, length, expected
    ):
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_processor.decode.return_value = "yes"
        mock_model.generate.return_value = torch.ones((1, 6), dtype=torch.long)

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))
        _ = vlm.query([img], "Is A on B?", generate=True, **length)

        mock_model.generate.assert_called_once()
        generate_kwargs = mock_model.generate.call_args.kwargs
        lengths = {"max_new_tokens", "max_length", "generation_config"}
        assert {k: v for k, v in generate_kwargs.items() if k in lengths} == expected

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_generate_mode_does_not_forward_logits_to_keep(
        self, mock_model_cls, mock_proc_cls
    ):
        """The logits_to_keep=1 memory default belongs to the logprobs
        forward pass only; generate() manages its own logits and must not
        receive it."""
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_processor.decode.return_value = "yes"
        mock_model.generate.return_value = torch.ones((1, 6), dtype=torch.long)

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))
        _ = vlm.query([img], "Is A on B?", generate=True)

        mock_model.generate.assert_called_once()
        assert "logits_to_keep" not in mock_model.generate.call_args.kwargs

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_generate_error_propagates(self, mock_model_cls, mock_proc_cls):
        """A failing generate() must raise, not silently produce None text."""
        from s3e.backends.huggingface import HuggingFaceVLM

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.device = torch.device("cpu")

        mock_processor = _processor()
        mock_proc_cls.from_pretrained.return_value = mock_processor
        mock_processor.return_value = {"input_ids": torch.ones(1, 5, dtype=torch.long)}
        mock_model.generate.side_effect = RuntimeError("CUDA out of memory")

        vlm = HuggingFaceVLM("test/model")
        img = Image.new("RGB", (64, 64))

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            vlm.query([img], "Is A on B?", generate=True)

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_generate_calls_generate_once_and_batch_decodes(
        self, mock_model_cls, mock_proc_cls
    ):
        input_ids = torch.ones(2, 3, dtype=torch.long)
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, input_ids=input_ids
        )
        mock_model.generate.return_value = torch.tensor(
            [
                [1, 2, 3, 10, 11],
                [4, 5, 6, 20, 21],
            ],
            dtype=torch.long,
        )
        mock_processor.batch_decode.side_effect = None
        mock_processor.batch_decode.return_value = ["yes", "no"]

        results = vlm.query_batch(
            [], ["q1", "q2"], generate=True, max_new_tokens=2
        )

        assert mock_model.generate.call_count == 1
        assert mock_model.generate.call_args.kwargs["max_new_tokens"] == 2
        decoded_sequences = mock_processor.batch_decode.call_args.args[0]
        assert [seq.tolist() for seq in decoded_sequences] == [[10, 11], [20, 21]]
        assert [result.text for result in results] == ["yes", "no"]
        assert all(result.token_probs is None for result in results)

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_generate_returns_one_output_per_prompt_when_multiple_sequences_returned(
        self, mock_model_cls, mock_proc_cls
    ):
        input_ids = torch.ones(2, 3, dtype=torch.long)
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, input_ids=input_ids
        )
        mock_model.generate.return_value = torch.tensor(
            [
                [1, 2, 3, 10, 11],
                [1, 2, 3, 12, 13],
                [4, 5, 6, 20, 21],
                [4, 5, 6, 22, 23],
            ],
            dtype=torch.long,
        )
        mock_processor.batch_decode.side_effect = None
        mock_processor.batch_decode.return_value = ["first q1", "first q2"]

        results = vlm.query_batch(
            [], ["q1", "q2"], generate=True, num_return_sequences=2
        )

        decoded_sequences = mock_processor.batch_decode.call_args.args[0]
        assert [seq.tolist() for seq in decoded_sequences] == [[10, 11], [20, 21]]
        assert len(results) == 2
        assert [result.text for result in results] == ["first q1", "first q2"]

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_generate_has_no_text_when_sequences_do_not_match_the_prompts(
        self, mock_model_cls, mock_proc_cls
    ):
        vlm, mock_model, _ = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, input_ids=torch.ones(2, 3, dtype=torch.long)
        )
        mock_model.generate.return_value = torch.ones(3, 5, dtype=torch.long)

        results = vlm.query_batch([], ["q1", "q2"], generate=True)

        assert [result.text for result in results] == [None, None]

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_generate_does_not_trim_encoder_decoder_outputs(
        self, mock_model_cls, mock_proc_cls
    ):
        input_ids = torch.ones(2, 3, dtype=torch.long)
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, input_ids=input_ids
        )
        mock_model.config.is_encoder_decoder = True
        mock_model.generate.return_value = torch.tensor(
            [
                [10, 11],
                [20, 21],
            ],
            dtype=torch.long,
        )
        mock_processor.batch_decode.side_effect = None
        mock_processor.batch_decode.return_value = ["yes", "no"]

        results = vlm.query_batch([], ["q1", "q2"], generate=True)

        decoded_sequences = mock_processor.batch_decode.call_args.args[0]
        assert [seq.tolist() for seq in decoded_sequences] == [[10, 11], [20, 21]]
        assert [result.text for result in results] == ["yes", "no"]

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_query_batch_generate_falls_back_to_decode_when_batch_decode_fails(
        self, mock_model_cls, mock_proc_cls
    ):
        input_ids = torch.ones(2, 3, dtype=torch.long)
        vlm, mock_model, mock_processor = self._make_mock_hf_components(
            mock_model_cls, mock_proc_cls, input_ids=input_ids
        )
        mock_model.generate.return_value = torch.tensor(
            [
                [1, 2, 3, 10, 11],
                [4, 5, 6, 20, 21],
            ],
            dtype=torch.long,
        )
        mock_processor.batch_decode.side_effect = TypeError("no batch decode")
        mock_processor.decode.side_effect = (
            lambda sequence, **kwargs: f"decoded:{sequence.tolist()}"
        )

        results = vlm.query_batch([], ["q1", "q2"], generate=True)

        assert [result.text for result in results] == [
            "decoded:[10, 11]",
            "decoded:[20, 21]",
        ]



class TestHuggingFaceVLMDefaultDtype:
    @pytest.mark.parametrize("cuda, expected", [(False, torch.float32), (True, "auto")])
    def test_default_dtype_follows_cuda(self, cuda, expected):
        from s3e.backends.huggingface import HuggingFaceVLM

        with (
            patch("s3e.backends.huggingface.AutoProcessor"),
            patch("s3e.backends.huggingface._AutoModelClass") as model_cls,
            patch("s3e.backends.huggingface.torch.cuda.is_available", return_value=cuda),
        ):
            HuggingFaceVLM("test/model")
        assert model_cls.from_pretrained.call_args.kwargs["dtype"] == expected

# Vocabulary for the reasoning tests: id -> decoded string.
VOCAB = ["<pad>", "q", "r", "Yes", "No", "<think>", "</think>"]
OPEN, SHUT = 5, 6


def _logits_for(probs_by_id):
    """A logits row whose softmax puts ``probs_by_id`` on those ids."""
    row = torch.full((len(VOCAB),), -30.0)
    for token_id, prob in probs_by_id.items():
        row[token_id] = math.log(prob)
    return row


class _Reciter(PreTrainedModel, GenerationMixin):
    """A model that writes the same tokens after any prompt, and counts them."""

    def __init__(self, ids, vocab_size):
        super().__init__(PretrainedConfig(num_hidden_layers=1, hidden_size=1, num_attention_heads=1))
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.ids, self.vocab_size, self.steps = ids, vocab_size, 0

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        return {"input_ids": input_ids}

    def forward(self, input_ids, attention_mask=None, **kwargs):
        written = torch.tensor([[self.ids[self.steps]]])
        logits = torch.nn.functional.one_hot(written, self.vocab_size) * 9.0
        self.steps += 1
        return CausalLMOutputWithPast(logits=logits)


def _reciting_vlm(written):
    from s3e.backends.huggingface import HuggingFaceVLM

    letters = Tokenizer(BPE({letter: i for i, letter in enumerate(string.printable)}, []))
    letters.decoder = Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=letters, eos_token="<eos>", pad_token="<eos>")
    tokenizer.add_tokens(["<think>", "</think>"])
    processor = MagicMock(tokenizer=tokenizer, chat_template=None, **{
        "apply_chat_template.return_value": "q",
        "side_effect": lambda text, **kwargs: {"input_ids": tokenizer(text, return_tensors="pt")["input_ids"]},
        "decode.side_effect": tokenizer.decode,
        "batch_decode.side_effect": tokenizer.batch_decode,
    })
    reciter = _Reciter(tokenizer(written)["input_ids"], len(tokenizer))
    with patch("s3e.backends.huggingface._AutoModelClass") as models, patch(
        "s3e.backends.huggingface.AutoProcessor"
    ) as processors:
        models.from_pretrained.return_value = reciter
        processors.from_pretrained.return_value = processor
        return HuggingFaceVLM("test/model"), reciter


class TestHuggingFaceVLMReasoning:
    """The primitives the shared protocol (``s3e.backends.local``) runs on."""

    def _make_vlm(self, mock_model_cls, mock_proc_cls, steps=({3: 1.0},), generate=None,
                  template=None):
        """A mocked HuggingFaceVLM over ``VOCAB``.

        ``steps`` are the next-token distributions of successive forward passes (the
        last repeats), and ``generate`` is the side effect of ``model.generate``. With a
        ``template``, prompts are rendered by it.
        """
        from s3e.backends.huggingface import HuggingFaceVLM

        model = MagicMock()
        mock_model_cls.from_pretrained.return_value = model
        model.device = torch.device("cpu")
        model.config.is_encoder_decoder = False
        model.generation_config.eos_token_id = 0
        model.generation_config.pad_token_id = 0
        remaining = [_logits_for(probs) for probs in steps]
        model.side_effect = lambda *a, **k: MagicMock(
            logits=(remaining.pop(0) if len(remaining) > 1 else remaining[0]).expand(*k["input_ids"].shape, -1)
        )
        model.generate.side_effect = generate

        processor = MagicMock()
        mock_proc_cls.from_pretrained.return_value = processor
        processor.return_value = {"input_ids": torch.tensor([[1, 2]])}
        processor.chat_template = template
        render = renderer(template) if template else None
        processor.apply_chat_template.side_effect = lambda messages, add_generation_prompt, tokenize, **variables: (
            render(messages, add_generation_prompt, variables) if render
            else f"chat:{messages[-1]['content'][-1]['text']}"
        )
        processor.decode.side_effect = lambda ids, skip_special_tokens=False: "".join(
            VOCAB[int(i)] for i in ids if not (skip_special_tokens and int(i) in (0, OPEN, SHUT))
        )
        processor.batch_decode.side_effect = lambda seqs, **kwargs: [
            processor.decode(seq, **kwargs) for seq in seqs
        ]
        processor.tokenizer.encode.side_effect = lambda text, add_special_tokens=False: [VOCAB.index(text)]
        return HuggingFaceVLM("test/model"), model, processor

    @staticmethod
    def _texts(processor):
        return [c.kwargs["text"] for c in processor.call_args_list]

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_rendering_reads_nothing(self, mock_model_cls, mock_proc_cls):
        vlm, model, processor = self._make_vlm(mock_model_cls, mock_proc_cls)
        [row] = vlm._start([], ["q"], "sys", {"enable_reasoning": True}, "render", None, None, {})
        assert row.text == "chat:q"
        assert processor.apply_chat_template.call_args.kwargs["enable_reasoning"] is True
        processor.assert_not_called()
        model.assert_not_called()

    @pytest.mark.parametrize("top, opened", [(OPEN, True), (3, False)])
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_scoring_marks_a_row_whose_likeliest_token_opens_reasoning(
        self, mock_model_cls, mock_proc_cls, top, opened
    ):
        vlm, _, _ = self._make_vlm(mock_model_cls, mock_proc_cls, steps=[{top: 0.6, 4: 0.4}])
        [row] = vlm._start([], ["q"], None, {}, "score", "<think>", ["Yes", "No"], {})
        assert row.opened is opened
        assert row.output.token_probs == pytest.approx({"Yes": 0.6 if top == 3 else 0.0, "No": 0.4}, abs=1e-6)

    @pytest.mark.parametrize("written, kwargs, opened, reply, steps", [
        ("<think>r</think>Yes", {}, True, "<think>", 1),  # no more than the tag is needed
        ("Yes<eos>rr", {}, False, "Yes", 4),
        ("Yes. No", {"stop_strings": "."}, False, "Yes.", 4),
        ("Yes. No", {"generation_config": GenerationConfig(stop_strings=["."], max_new_tokens=9)}, False, "Yes.", 4),
    ], ids=["reasoning", "answer", "callers-stop", "configured-stop"])
    def test_generate_ends_a_reply_where_it_should(self, written, kwargs, opened, reply, steps):
        """Over the library's own ``generate()`` and tokenizer, with a model that recites ``written``."""
        vlm, model = _reciting_vlm(written)
        if kwargs:
            kwargs = {**kwargs, "tokenizer": vlm._tokenizer()}
        [row] = vlm._start([], ["q"], None, {}, "generate", "<think>", None, kwargs)
        assert (row.opened, row.output.text, model.steps) == (opened, reply, steps)

    @pytest.mark.parametrize("generated, raw, stopped, cut", [
        ([2, 2, SHUT], "rr", True, False),
        ([2, 2, 2], "rrr", False, True),  # the budget ran out
        ([2, 2, 0], "rr", False, False),  # ended on its own
    ])
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_reasoning_is_generated_up_to_the_stop_text_or_the_budget(
        self, mock_model_cls, mock_proc_cls, generated, raw, stopped, cut
    ):
        vlm, model, _ = self._make_vlm(
            mock_model_cls, mock_proc_cls, generate=lambda **kw: torch.tensor([[1, 2, *generated]])
        )
        [completion] = vlm._generate([], [Row("q")], {}, max_tokens=3, stop="</think>")
        assert (completion.raw, completion.stopped, completion.cut) == (raw, stopped, cut)
        call = model.generate.call_args.kwargs
        assert (call["max_new_tokens"], call["pad_token_id"], call["stop_strings"]) == (3, 0, ["</think>"])

    @pytest.mark.parametrize("kwargs", [{}, {"max_tokens": 3, "stop": "</think>"}], ids=["reply", "reasoning"])
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_generated_tokens_follow_the_query_decoding(self, mock_model_cls, mock_proc_cls, kwargs):
        """The caller's decoding goes to every generation, and the read gets none."""
        from s3e.backends.huggingface import _DECODING_KEYS

        vlm, model, _ = self._make_vlm(
            mock_model_cls, mock_proc_cls, generate=lambda **kw: torch.tensor([[1, 2, 3]])
        )
        decoding = {"temperature": 0.7, "top_p": 0.9, "min_p": 0.05, "num_beams": 1}
        vlm._generate([], [Row("q")], decoding, **kwargs)
        vlm._score([], [Row("q")], None, decoding)
        call = model.generate.call_args.kwargs
        assert {k: call[k] for k in _DECODING_KEYS & call.keys()} == {**decoding, "do_sample": True, "top_k": 0}
        assert not decoding.keys() & model.call_args.kwargs.keys()

    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_a_model_without_a_template_is_known_by_its_type(self, mock_model_cls, mock_proc_cls):
        vlm, model, _ = self._make_vlm(mock_model_cls, mock_proc_cls)
        model.config.model_type = "qwen4_moe"
        assert vlm.prepare(Options()).variables == {"enable_thinking": False}

    @pytest.mark.parametrize("variables, error", [({}, None), ({"enable_reasoning": True}, ValueError)])
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_a_template_that_rejects_a_request_for_reasoning_is_not_ignored(
        self, mock_model_cls, mock_proc_cls, variables, error
    ):
        vlm, _, processor = self._make_vlm(mock_model_cls, mock_proc_cls)
        processor.apply_chat_template.side_effect = ValueError("no template")
        if error:
            with pytest.raises(error):
                vlm._render_prompt([], "q", "sys", variables)
        else:
            assert vlm._render_prompt([], "q", "sys", variables) == "sys\n\nq"

    @pytest.mark.parametrize("generate", [False, True], ids=["scored", "generated"])
    @patch("s3e.backends.huggingface.AutoProcessor")
    @patch("s3e.backends.huggingface._AutoModelClass")
    def test_reasoning_runs_on_a_chat_template(self, mock_model_cls, mock_proc_cls, generate):
        """Options reach the template, the reasoning is generated, and the answer is read after it."""
        vlm, model, processor = self._make_vlm(
            mock_model_cls, mock_proc_cls, steps=[{3: 0.9, 4: 0.1}],
            generate=lambda **kw: torch.tensor([[1, 2, 2, 2, SHUT]]) if "stop_strings" in kw
            else torch.tensor([[1, 2, 3]]),
            template=SWITCH_ON,
        )
        output = vlm.query([], "q", generate=generate, interest_tokens=["Yes", "No"],
                           plan=vlm.prepare(Options("on")))
        assert self._texts(processor)[-1] == "<|user|>q<|end|>\n<|assistant|><think>\nrr</think>\n\n"
        assert (output.reasoning, output.reasoning_truncated) == ("rr", False)
        assert output.text == "Yes" if generate else output.token_probs == pytest.approx({"Yes": 0.9, "No": 0.1})


# A checkpoint generation config that would change every generated token.
HOSTILE_DECODING = dict(
    do_sample=True, temperature=0.5, top_k=20, top_p=0.8, min_p=0.05,
    repetition_penalty=1.3, no_repeat_ngram_size=2, num_beams=2,
)
TOKEN_IDS = dict(bos_token_id=1, eos_token_id=2, pad_token_id=0, suppress_tokens=[7, 8],
                 bad_words_ids=[[9]])


class TestHuggingFaceVLMDecoding:
    """Generated tokens depend only on the model and the caller's settings."""

    @staticmethod
    def _load(model, tokenizer_eos):
        from s3e.backends.huggingface import HuggingFaceVLM

        processor = MagicMock(**{"tokenizer.eos_token_id": tokenizer_eos,
                                 "tokenizer.pad_token_id": None})
        with patch("s3e.backends.huggingface._AutoModelClass") as model_cls, patch(
            "s3e.backends.huggingface.AutoProcessor"
        ) as proc_cls:
            model_cls.from_pretrained.return_value = model
            proc_cls.from_pretrained.return_value = processor
            return HuggingFaceVLM("test/model")

    @pytest.mark.parametrize("kwargs, expected", DECODING_CASES)
    def test_decoding_kwargs(self, kwargs, expected):
        from s3e.backends.huggingface import _decoding_kwargs

        temperature, top_p, top_k, penalty = expected
        sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k or 0}
        assert _decoding_kwargs(kwargs) == {
            "do_sample": temperature > 0,
            **(sampling if temperature > 0 else {}),
            **({"repetition_penalty": penalty} if penalty != 1.0 else {}),
        }

    @pytest.mark.parametrize("kwargs, expected", [
        ({"do_sample": True}, {"do_sample": True, "top_k": 0, "top_p": 1.0}),
        ({"do_sample": False, "temperature": 0.7}, {"do_sample": False}),
    ])
    def test_do_sample_wins_over_temperature(self, kwargs, expected):
        from s3e.backends.huggingface import _decoding_kwargs

        assert _decoding_kwargs(kwargs) == expected

    @pytest.mark.parametrize("ids, tokenizer_eos, eos, pad", [
        ({"eos_token_id": 2}, 3, [2, 3], 2),  # no pad id: the first EOS
        ({}, None, None, None),  # no EOS anywhere: none set
    ])
    def test_load_fills_in_eos_and_pad(self, ids, tokenizer_eos, eos, pad):
        from transformers import GenerationConfig

        vlm = self._load(MagicMock(generation_config=GenerationConfig(**ids)), tokenizer_eos)
        config = vlm.model.generation_config
        assert (config.eos_token_id, config.pad_token_id) == (eos, pad)

    def test_load_keeps_only_ids_length_and_constraints(self):
        """Decoding settings go; ids, length and constraints stay, plus the tokenizer's EOS."""
        from transformers import GenerationConfig

        checkpoint = GenerationConfig(**HOSTILE_DECODING, **TOKEN_IDS, max_new_tokens=5)
        vlm = self._load(MagicMock(generation_config=checkpoint), tokenizer_eos=3)
        assert vlm.model.generation_config == GenerationConfig(
            **{**TOKEN_IDS, "eos_token_id": [2, 3]}, max_new_tokens=5
        )

    @pytest.mark.parametrize(
        "kwargs, reference",
        [
            ({}, {"do_sample": False}),
            ({"temperature": 0.7}, {"do_sample": True, "temperature": 0.7, "top_k": 0}),
        ],
    )
    def test_real_generate_ignores_a_hostile_checkpoint_config(self, kwargs, reference):
        """Every step's scores equal those of the same model with a clean config."""
        from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel

        from s3e.backends.huggingface import _decoding_kwargs

        torch.manual_seed(0)
        clean = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=100)).eval()
        clean.generation_config = GenerationConfig(**TOKEN_IDS)
        hostile = copy.deepcopy(clean)
        hostile.generation_config = GenerationConfig(**HOSTILE_DECODING, **TOKEN_IDS)
        vlm = self._load(hostile, tokenizer_eos=None)
        inputs = dict(input_ids=torch.tensor([[1, 10, 11, 12, 13]]), max_new_tokens=6,
                      output_scores=True, return_dict_in_generate=True)

        torch.manual_seed(0)
        output = vlm.model.generate(**inputs, **_decoding_kwargs(kwargs))
        torch.manual_seed(0)
        expected = clean.generate(**inputs, **reference)

        assert torch.equal(output.sequences, expected.sequences)
        assert torch.equal(torch.stack(output.scores), torch.stack(expected.scores))


@pytest.mark.slow
class TestHuggingFaceVLMIntegration:
    """Integration tests with a tiny real HF model.

    These tests download a small model and run actual inference.
    Skip with: pytest -m "not slow"
    """

    TINY_VLM_ID = "katuni4ka/tiny-random-llava"

    def test_loads_and_queries(self):
        from s3e.backends.huggingface import HuggingFaceVLM

        vlm = HuggingFaceVLM(self.TINY_VLM_ID, device_map="cpu", torch_dtype=torch.float32)
        img = Image.new("RGB", (64, 64), color=(128, 128, 128))
        result = vlm.query([img], "Is this a test?")

        assert isinstance(result, VLMOutput)
        assert isinstance(result.token_probs, dict)
        assert len(result.token_probs) > 0
        assert all(p >= 0 for p in result.token_probs.values())

    def test_interest_tokens_parity_with_full_vocab(self):
        """Interest-mode masses must equal the full-vocabulary path's."""
        from s3e.backends.huggingface import HuggingFaceVLM

        vlm = HuggingFaceVLM(self.TINY_VLM_ID, device_map="cpu", torch_dtype=torch.float32)
        img = Image.new("RGB", (64, 64), color=(128, 128, 128))
        prompt = "Is this a test?"
        interest = ["Yes", "No", "yes", "no"]

        full = vlm.query([img], prompt)
        gathered = vlm.query([img], prompt, interest_tokens=interest)

        assert set(gathered.token_probs) == set(interest)
        for token in interest:
            assert gathered.token_probs[token] == pytest.approx(
                full.token_probs.get(token, 0.0), abs=1e-9
            )
        assert gathered.argmax_in_interest == (
            max(full.token_probs, key=full.token_probs.get) in set(interest)
        )

    def test_query_batch(self):
        from s3e.backends.huggingface import HuggingFaceVLM

        vlm = HuggingFaceVLM(
            self.TINY_VLM_ID, device_map="cpu", torch_dtype=torch.float32, num_logprobs=2
        )
        img = Image.new("RGB", (64, 64), color=(128, 128, 128))
        results = vlm.query_batch([img], ["q1?", "q2?"])

        assert len(results) == 2
        assert all(isinstance(r, VLMOutput) for r in results)
        assert all(isinstance(r.token_probs, dict) for r in results)
        assert all(0 < len(r.token_probs) <= 2 for r in results)
        assert all(
            all(prob >= 0 for prob in r.token_probs.values())
            for r in results
        )



@pytest.mark.slow
class TestHuggingFaceVLMReasoningIntegration:
    """Reasoning options against a tiny random Qwen3.5.

    Its chat template opens a ``<think>`` block by default and has the switch
    ``enable_thinking``, like the real Qwen3.5-4B and larger. The weights are
    random, so the tests check the mechanics (what is requested, where the
    answer is read, what lands in ``reasoning``), not the answers.
    """

    TINY_REASONING_VLM_ID = (
        "onnx-internal-testing/tiny-random-Qwen3_5ForConditionalGeneration"
    )
    ON = Options(Reasoning("on", budget=4))

    @pytest.fixture(scope="class")
    def backend(self):
        from s3e.backends.huggingface import HuggingFaceVLM

        return HuggingFaceVLM(
            self.TINY_REASONING_VLM_ID, device_map="cpu", torch_dtype=torch.float32
        )

    @pytest.fixture(scope="class")
    def image(self):
        return Image.new("RGB", (64, 64), color=(200, 30, 30))

    def test_off_asks_the_template_for_no_reasoning(self, backend, image):
        plan = backend.prepare(Options())
        result = backend.query(
            [image], "Is it red?", interest_tokens=["Yes", "No"], plan=plan
        )

        assert plan.variables == {"enable_thinking": False}
        assert result.reasoning is None

    def test_on_generates_reasoning(self, backend, image):
        result = backend.query(
            [image], "Is it red?", interest_tokens=["Yes", "No"], plan=backend.prepare(self.ON)
        )

        assert isinstance(result.reasoning, str)
        assert result.reasoning_truncated in (True, False)
        assert set(result.token_probs) == {"Yes", "No"}

    @pytest.mark.parametrize("options", [Options(), ON], ids=["off", "on"])
    def test_batched_rows_match_single_queries(self, backend, image, options):
        """Rows re-scored together, left-padded, match one by one."""
        plan = backend.prepare(options)
        prompts = ["Is it red?", "Is the block on the small table? Answer Yes or No."]

        batched = backend.query_batch(
            [image], prompts, interest_tokens=["Yes", "No"], plan=plan
        )
        single = [
            backend.query([image], prompt, interest_tokens=["Yes", "No"], plan=plan)
            for prompt in prompts
        ]

        for batched_row, single_row in zip(batched, single):
            assert batched_row.reasoning == single_row.reasoning
            assert batched_row.token_probs == pytest.approx(
                single_row.token_probs, abs=1e-5
            )

    @pytest.mark.parametrize("options", [Options(), ON], ids=["off", "on"])
    def test_text_mode_replies_after_its_reasoning(self, backend, image, options):
        result = backend.query(
            [image], "Is it red?", generate=True, max_new_tokens=6, do_sample=False,
            plan=backend.prepare(options),
        )

        assert isinstance(result.text, str)
        assert (result.reasoning is None) == (options is not self.ON)


@pytest.mark.slow
class TestHuggingFaceVLMContract(BackendContract):
    """Applies the shared backend contract to a real, tiny HF model."""

    @pytest.fixture(scope="class")
    def make_backend(self):
        from s3e.backends.huggingface import HuggingFaceVLM

        backend = HuggingFaceVLM(
            TestHuggingFaceVLMIntegration.TINY_VLM_ID, device_map="cpu", torch_dtype=torch.float32
        )
        return lambda: backend

