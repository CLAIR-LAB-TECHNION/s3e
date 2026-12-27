# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""HuggingFace Transformers VLM backend.

This module provides a :class:`VLMBackend` implementation that uses
HuggingFace's Auto classes and ``AutoProcessor`` to support vision-language
models loadable through them (exercised with SmolVLM and LLaVA-architecture
checkpoints in the tests and walkthrough notebook).
"""

import gc

from .._deps import require

require("torch", "hf", "HuggingFaceVLM")
require("transformers", "hf", "HuggingFaceVLM")

import torch
from transformers import AutoProcessor, EosTokenCriteria, GenerationConfig

from .backend import (
    DEFAULT_MAX_REPLY_TOKENS,
    VLMOutput,
    _validate_num_logprobs,
)
from .local import Completion, LocalBackend, Row
from .utils.conventions import Convention
from .utils.token_index import build_token_reverse_index

# transformers 5.x renamed AutoModelForVision2Seq to AutoModelForImageTextToText
try:
    from transformers import AutoModelForImageTextToText as _AutoModelClass
except ImportError:
    from transformers import AutoModelForVision2Seq as _AutoModelClass

# from_pretrained kwargs that select *which* files to load; the processor
# shares them with the model.
_HUB_KWARGS = (
    "revision",
    "cache_dir",
    "token",
    "local_files_only",
    "force_download",
    "proxies",
    "trust_remote_code",
)

# Checkpoint generation-config fields kept at load: token ids, length and token constraints.
_KEPT_GENERATION_FIELDS = (
    "bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id", "max_length",
    "max_new_tokens", "suppress_tokens", "begin_suppress_tokens", "bad_words_ids",
    "forced_bos_token_id", "forced_eos_token_id", "sequence_bias", "cache_implementation",
)
_SAMPLING_ONLY = frozenset({"temperature", "top_k", "top_p", "min_p", "typical_p",
                            "epsilon_cutoff", "eta_cutoff"})
# Caller settings that choose generated tokens; the exact read never receives them.
_DECODING_KEYS = _SAMPLING_ONLY | {"do_sample", "repetition_penalty",
                                   "no_repeat_ngram_size", "num_beams"}


class _StopAtTag(EosTokenCriteria):
    """A type of its own, because ``generate()`` drops its end-of-sequence criterion for a given one."""


def _decoding_kwargs(inference_kwargs) -> dict:
    """Greedy unless temperature > 0; sampling untruncated unless the caller truncates it."""
    kwargs = {k: v for k, v in inference_kwargs.items() if k in _DECODING_KEYS}
    if kwargs.get("do_sample", bool(kwargs.get("temperature"))):
        return {"top_k": 0, "top_p": 1.0, **kwargs, "do_sample": True}
    return {k: v for k, v in kwargs.items() if k not in _SAMPLING_ONLY} | {"do_sample": False}


def _without_decoding(inference_kwargs) -> dict:
    return {k: v for k, v in inference_kwargs.items() if k not in _DECODING_KEYS}


class HuggingFaceVLM(LocalBackend):
    """VLM backend using HuggingFace Transformers Auto classes.

    Args:
        model_id: HuggingFace model identifier.
        torch_dtype: PyTorch dtype for model weights. Defaults to
            ``"auto"`` (the dtype the checkpoint was saved in) when CUDA is
            available, else ``torch.float32``.
        device_map: Device placement strategy. Defaults to ``"auto"``.
        attn_implementation: Attention implementation to use. ``None`` uses default.
        num_logprobs: Number of top tokens to include in token_probs. ``None``
            returns probabilities for all tokens. Defaults to ``None``.
            Irrelevant when a query passes ``interest_tokens``: that path
            gathers exact masses at known token ids and never truncates.
        convention: How the model is asked to reason and where its answer
            starts, for a model whose chat template does not reveal it. See
            :class:`~s3e.backends.utils.conventions.Convention`.
        **model_kwargs: Additional kwargs for the model's from_pretrained().
            Hub kwargs that select the files to load (``revision``,
            ``cache_dir``, ``token``, ``local_files_only``, ``force_download``,
            ``proxies``, ``trust_remote_code``) are also passed to the
            processor, so a pinned revision pins both.

    Notes:
        There is intentionally no ``max_new_tokens`` constructor parameter
        (mirroring :class:`VLLMBackend`): generation length is controlled
        per call through ``inference_kwargs`` (transformers ``generate()``
        kwargs, e.g. ``max_new_tokens=10``). A text-mode query that passes
        neither ``max_new_tokens`` nor ``max_length`` (nor a
        ``generation_config``) gets
        :data:`~s3e.backends.backend.DEFAULT_MAX_REPLY_TOKENS` new tokens.
        Reasoning has its own budget (:attr:`Reasoning.budget <s3e.options.Reasoning.budget>`).

        Generated tokens, reasoning included, ignore the checkpoint's decoding
        settings and are greedy unless ``temperature`` is above 0.
    """

    def __init__(
        self,
        model_id: str,
        torch_dtype=None,
        device_map: str = "auto",
        attn_implementation: str | None = None,
        num_logprobs: int | None = None,
        convention: Convention | None = None,
        **model_kwargs,
    ):
        self.model_id = model_id
        self.num_logprobs = _validate_num_logprobs(num_logprobs)
        self._set_convention(convention)
        self._token_reverse_index: dict[str, list[int]] | None = None

        if torch_dtype is None:
            torch_dtype = "auto" if torch.cuda.is_available() else torch.float32

        load_kwargs = dict(
            dtype=torch_dtype,
            device_map=device_map,
            **model_kwargs,
        )
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        self.model = _AutoModelClass.from_pretrained(model_id, **load_kwargs)
        # The processor must come from the same snapshot as the weights (e.g.
        # a pinned ``revision``), but not get model-only kwargs.
        processor_kwargs = {
            key: model_kwargs[key] for key in _HUB_KWARGS if key in model_kwargs
        }
        self.processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
        self.model.eval()

        # Batched inference reads logits[:, -1, :]; left padding makes that
        # position the last real token of every row.
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"

        config = self.model.generation_config
        if isinstance(config, GenerationConfig):
            eos_ids = self._eos_token_ids()  # adds the tokenizer's, e.g. Qwen3.5's <|im_end|>
            kept = {k: getattr(config, k) for k in _KEPT_GENERATION_FIELDS
                    if getattr(config, k, None) is not None}
            kept["eos_token_id"] = eos_ids or None
            kept["pad_token_id"] = self._pad_token_id(eos_ids)
            self.model.generation_config = GenerationConfig(**kept)

    def _tokenizer(self):
        return getattr(self.processor, "tokenizer", None)

    def _templater(self):
        return self.processor

    def _model_type(self):
        return self.model.config.model_type

    def _start(self, images, prompts, system_prompt, variables, mode, opener, interest_tokens,
               inference_kwargs):
        rows = [Row(self._render_prompt(images, p, system_prompt, variables)) for p in prompts]
        if mode == "generate":
            completions = self._generate(images, rows, inference_kwargs, opener=opener)
            for row, completion in zip(rows, completions):
                row.opened = self._opens(completion.raw, opener)
                row.output = VLMOutput(token_probs=None, text=completion.reply)
        elif mode == "score":
            first = self._first_id(opener)
            reads = self._read(images, rows, interest_tokens, inference_kwargs)
            for row, (output, top) in zip(rows, reads):
                row.output, row.opened = output, top == first
        return rows

    def _score(self, images, rows, interest_tokens, inference_kwargs):
        return [output for output, _ in self._read(images, rows, interest_tokens, inference_kwargs)]

    def _read(self, images, rows, interest_tokens, inference_kwargs):
        """The next-token distribution after each row's text, and its most likely token.

        By default only the last position's logits are kept, to avoid OOM.
        """
        kwargs = {"logits_to_keep": 1, **inference_kwargs}

        def read(inputs):
            probs = self._forward_next_token_probs(inputs, **kwargs)
            self._check_left_padded(inputs)
            outputs = self._outputs_from_probs(probs, interest_tokens)
            return list(zip(outputs, probs.argmax(dim=-1).tolist()))

        return self._by_rows([row.text for row in rows], images, read)

    def _by_rows(self, texts, images, run):
        """``run`` on the batch, or on one text at a time for a processor that cannot batch."""
        try:
            inputs = self._prepare_rows(texts, images)
        except Exception:
            return [row for text in texts for row in run(self._prepare_rows([text], images))]
        return run(inputs)

    def _generate(self, images, rows, inference_kwargs, *, max_tokens=None, stop=None, opener=None):
        eos_ids = self._eos_token_ids()
        pad_id = self._pad_token_id(eos_ids)
        if max_tokens is None:
            kwargs = dict(inference_kwargs)
            if not any(k in kwargs for k in ("max_new_tokens", "max_length", "generation_config")):
                kwargs["max_new_tokens"] = DEFAULT_MAX_REPLY_TOKENS
            params = {**_without_decoding(kwargs), **_decoding_kwargs(kwargs)}
        else:
            params = {**_decoding_kwargs(inference_kwargs), "max_new_tokens": max_tokens,
                      "pad_token_id": pad_id}
        if stop is not None:
            params.update(stop_strings=[stop], tokenizer=self._tokenizer())
        if (tag := self._added_id(opener)) is not None:  # what follows it is not needed
            params["stopping_criteria"] = [*(params.get("stopping_criteria") or []), _StopAtTag(tag)]
        stop_ids = {*eos_ids, *([pad_id] if pad_id is not None else [])}

        def run(inputs):
            sequences = self._select_generated_sequences_for_prompts(
                self._trim_generated_sequences(self.model.generate(**inputs, **params), inputs),
                self._infer_batch_size(inputs),
            )
            if sequences is None:
                return [Completion(None) for _ in range(self._infer_batch_size(inputs))]
            replies = self._decode_generated_sequences(sequences)
            if max_tokens is None and opener is None:
                return [Completion(reply, reply) for reply in replies]
            return [
                self._completion(sequence, reply, stop, stop_ids)
                for sequence, reply in zip(sequences, replies)
            ]

        return self._by_rows([row.text for row in rows], images, run)

    def _completion(self, sequence, reply, stop, stop_ids) -> Completion:
        """A generated sequence with its text up to the first stop id and stop string."""
        ids = [int(token_id) for token_id in sequence]
        end = next((i for i, token_id in enumerate(ids) if token_id in stop_ids), len(ids))
        raw = self._decode_sequence(ids[:end], skip_special_tokens=False)
        stopped = stop is not None and stop in raw
        if stopped:
            raw = raw[: raw.index(stop)]
        return Completion(reply, raw, stopped, cut=end == len(ids) and not stopped)

    def _outputs_from_probs(self, probs, interest_tokens):
        """One VLMOutput per probability row.

        With ``interest_tokens``, mass is gathered at precomputed ids and
        nothing is detokenized; otherwise the full/top-k distribution is
        decoded into strings.
        """
        if interest_tokens is not None:
            return [
                VLMOutput(token_probs=token_probs, text=None, argmax_in_interest=argmax_in_interest)
                for token_probs, argmax_in_interest in self._gather_interest_probs(
                    probs, interest_tokens
                )
            ]
        return [
            VLMOutput(token_probs=token_probs, text=None)
            for token_probs in self._format_token_probs(probs)
        ]

    def _prepare_rows(self, texts, images):
        """Processor inputs for prompts that all show the same images."""
        if len(texts) == 1:
            return self._prepare_inputs(texts[0], images if images else None)
        return self._prepare_inputs(
            texts, self._build_batched_images(images, len(texts))
        )

    def _eos_token_ids(self) -> list[int]:
        """End-of-sequence ids: the generation config's and the tokenizer's.

        Checkpoints without a generation config can stop on an id other than
        the tokenizer's (Qwen3.5: ``<|endoftext|>`` vs ``<|im_end|>``).
        """
        config = getattr(self.model, "generation_config", None)
        eos = getattr(config, "eos_token_id", None)
        eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        tokenizer = getattr(self.processor, "tokenizer", None)
        eos.append(getattr(tokenizer, "eos_token_id", None))
        return list(dict.fromkeys(int(i) for i in eos if isinstance(i, int)))

    def _pad_token_id(self, eos_ids: list[int]) -> int | None:
        """The pad id for generate().

        The generation config's, else the tokenizer's, else the first
        end-of-sequence id.
        """
        config = getattr(self.model, "generation_config", None)
        tokenizer = getattr(self.processor, "tokenizer", None)
        for pad_id in (
            getattr(config, "pad_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        ):
            if isinstance(pad_id, int):
                return pad_id
        return eos_ids[0] if eos_ids else None

    def unsupported_interest_tokens(self, tokens):
        """Subset of ``tokens`` with no single-token surface form here.

        Reuses the same reverse index (:meth:`_get_token_reverse_index`,
        built once and cached) the interest-token gather path uses, sized
        from the tokenizer's vocabulary -- the same cap that path applies
        when the tokenizer length is known.
        """
        tokenizer = getattr(self.processor, "tokenizer", None)
        vocab_size = len(tokenizer) if tokenizer is not None else 0
        index = self._get_token_reverse_index(vocab_size)
        return [t for t in dict.fromkeys(tokens) if t not in index]

    def close(self) -> None:
        """Drop the model and processor and return their GPU memory to the device."""
        self.model = None
        self.processor = None
        gc.collect()
        torch.cuda.empty_cache()

    def _get_token_reverse_index(self, vocab_size: int) -> dict[str, list[int]]:
        """Build (once) and return the decoded-string -> ids index.

        The logits row can be longer than the tokenizer's vocabulary (padded
        embedding matrices); ids beyond the tokenizer cannot decode to an
        interest token, so the index is capped at the tokenizer length when
        it is known.
        """
        if self._token_reverse_index is None:
            vocab_limit = vocab_size
            tokenizer = getattr(self.processor, "tokenizer", None)
            if tokenizer is not None:
                try:
                    tokenizer_len = len(tokenizer)
                except TypeError:
                    tokenizer_len = 0
                if tokenizer_len > 0:
                    vocab_limit = min(vocab_limit, tokenizer_len)
            self._token_reverse_index = build_token_reverse_index(
                self._decode_token_ids, vocab_limit
            )
        return self._token_reverse_index

    def _gather_interest_probs(self, probs, interest_tokens):
        """Sum each row's mass over the ids decoding to each interest token.

        Returns one ``(token_probs, argmax_in_interest)`` pair per row.
        Exact: no top-k truncation, and duplicate ids decoding to the same
        string are summed just like the full-vocabulary string path.
        """
        index = self._get_token_reverse_index(int(probs.shape[-1]))
        interest = list(dict.fromkeys(interest_tokens))

        all_ids: list[int] = []
        spans: list[tuple[str, int, int]] = []
        for token in interest:
            ids = [i for i in index.get(token, []) if i < probs.shape[-1]]
            spans.append((token, len(all_ids), len(all_ids) + len(ids)))
            all_ids.extend(ids)

        # float64 so summing duplicate ids matches the full-vocab path, which
        # accumulates Python floats.
        selected = probs[:, all_ids].double().cpu() if all_ids else None
        argmax_ids = probs.argmax(dim=-1).cpu().tolist()
        interest_id_set = set(all_ids)

        results = []
        for row in range(probs.shape[0]):
            token_probs = {
                token: (
                    float(selected[row, start:end].sum()) if end > start else 0.0
                )
                for token, start, end in spans
            }
            # An all-zero row (no answer) has no argmax to speak of.
            in_interest = argmax_ids[row] in interest_id_set and any(token_probs.values())
            results.append((token_probs, in_interest))
        return results

    def _render_prompt(self, images, prompt, system_prompt=None, variables=None):
        """Render a prompt with the processor chat template when available."""
        messages = self._build_messages(images, prompt, system_prompt)
        try:
            return self._apply_template(messages, True, variables or {})
        except Exception:
            # A signal was asked for, so a prompt without the template would
            # silently ignore it.
            if variables:
                raise
            return prompt if system_prompt is None else f"{system_prompt}\n\n{prompt}"

    @staticmethod
    def _build_batched_images(images, batch_size: int):
        """Repeat the same image set for every prompt row."""
        if not images:
            return None
        return [list(images) for _ in range(batch_size)]

    def _prepare_inputs(self, text, images):
        """Run the processor and move tensor-like inputs to the model device."""
        inputs = self.processor(
            text=text,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        return self._move_inputs_to_device(inputs)

    def _move_inputs_to_device(self, inputs):
        """Move tensor-like processor outputs while preserving metadata."""
        return {
            key: value.to(self.model.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    def _build_messages(self, images, prompt, system_prompt=None):
        """Build a chat-format message list."""
        messages = []
        if system_prompt is not None:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
            )

        user_content = []
        for _ in images:
            user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": prompt})

        messages.append({"role": "user", "content": user_content})
        return messages

    def _forward_next_token_probs(self, inputs, **inference_kwargs):
        """Run the model and return next-token probabilities for each row.

        The final logit position is the last real token of every row because
        the tokenizer pads on the left.
        """
        with torch.inference_mode():
            outputs = self.model(**inputs, **_without_decoding(inference_kwargs))
        return torch.softmax(outputs.logits[:, -1, :].float(), dim=-1)

    def _check_left_padded(self, inputs):
        """Raise if a batch row does not end on a real token.

        Answers are read at the last position, so a processor that ignores
        ``padding_side`` and pads on the right would return a pad token's
        answer.
        """
        attention_mask = inputs.get("attention_mask")
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
            return
        if not bool(attention_mask[:, -1].all()):
            raise ValueError(
                f"The processor of {self.model_id} padded a batch on the right, "
                f"so batched answers would be read from padding. Use batch_size=1."
            )

    def _format_token_probs(self, probs):
        """Convert per-row probability tensors into token->probability dicts."""
        if self.num_logprobs is None:
            selected_probs = probs
            selected_indices = torch.arange(
                probs.shape[-1], device=probs.device
            ).expand(probs.shape[0], -1)
        else:
            selected_probs, selected_indices = torch.topk(
                probs, min(self.num_logprobs, probs.shape[-1]), dim=-1
            )

        selected_probs = selected_probs.detach().cpu().tolist()
        selected_indices = selected_indices.detach().cpu().tolist()
        flat_indices = [int(idx) for row in selected_indices for idx in row]
        decoded_tokens = self._decode_token_ids(flat_indices)

        results = []
        offset = 0
        for row_probs, row_indices in zip(selected_probs, selected_indices):
            row_tokens = decoded_tokens[offset : offset + len(row_indices)]
            offset += len(row_indices)

            token_probs = {}
            for token_str, prob in zip(row_tokens, row_probs):
                token_probs[token_str] = token_probs.get(token_str, 0.0) + float(prob)
            results.append(token_probs)

        return results

    def _decode_token_ids(self, token_ids: list[int]) -> list[str]:
        """Decode token IDs, preferring batch decoding when it behaves correctly."""
        if not token_ids:
            return []

        batch_decode = getattr(self.processor, "batch_decode", None)
        if callable(batch_decode):
            try:
                decoded = batch_decode(
                    [[int(token_id)] for token_id in token_ids],
                    skip_special_tokens=False,
                )
                if len(decoded) == len(token_ids):
                    return list(decoded)
            except Exception:
                pass

        return [self.processor.decode(int(token_id)) for token_id in token_ids]

    def _decode_sequence(self, token_ids, skip_special_tokens: bool) -> str:
        """Decode one token-id sequence into a single string."""
        if not token_ids:
            return ""
        return self.processor.decode(
            [int(token_id) for token_id in token_ids],
            skip_special_tokens=skip_special_tokens,
        )

    @staticmethod
    def _infer_batch_size(inputs) -> int:
        input_ids = inputs.get("input_ids")
        if input_ids is not None and hasattr(input_ids, "shape") and input_ids.shape:
            return int(input_ids.shape[0])
        return 1

    def _trim_generated_sequences(self, output_ids, inputs):
        """Remove prompt tokens from decoder-only generation outputs."""
        if self._model_is_encoder_decoder():
            return [row for row in output_ids]
        input_len = inputs["input_ids"].shape[-1]
        return [row[input_len:] for row in output_ids]

    @staticmethod
    def _select_generated_sequences_for_prompts(sequences, batch_size: int):
        """Keep one generated sequence per input prompt."""
        sequence_count = len(sequences)
        if sequence_count == batch_size:
            return sequences
        if batch_size > 0 and sequence_count > 0 and sequence_count % batch_size == 0:
            group_size = sequence_count // batch_size
            return [sequences[i * group_size] for i in range(batch_size)]
        return None

    def _model_is_encoder_decoder(self) -> bool:
        config = getattr(self.model, "config", None)
        return getattr(config, "is_encoder_decoder", False) is True

    def _decode_generated_sequences(self, sequences) -> list[str]:
        """Decode generated token sequences, preferring batch decoding."""
        batch_decode = getattr(self.processor, "batch_decode", None)
        if callable(batch_decode):
            try:
                decoded = batch_decode(sequences, skip_special_tokens=True)
                if len(decoded) == len(sequences):
                    return list(decoded)
            except Exception:
                pass

        return [
            self.processor.decode(sequence, skip_special_tokens=True)
            for sequence in sequences
        ]
