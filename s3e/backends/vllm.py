# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""vLLM VLM backend.

A :class:`VLMBackend` implementation that runs a local HuggingFace
vision-language model through `vLLM <https://docs.vllm.ai/>`_ for transparent,
high-throughput, single-node multi-GPU inference. Construct
``VLLMBackend(...)`` explicitly and pass it as the ``vlm`` argument to
:class:`QueryEngine` or :class:`SemanticStateEstimator`.

Design notes (kept in code on purpose so future maintainers can change the
design with full context):

* The module is named ``vllm.py`` to match the existing backend naming
  convention (``openai.py`` imports ``openai``; ``huggingface.py`` uses
  ``transformers``). Python 3 uses absolute imports, so ``from vllm import ...``
  below resolves to the installed *package*, not this module -- the same safe
  pattern ``openai.py`` already relies on.
* ``vllm`` is an optional dependency; this module is imported lazily (from
  ``s3e.backends``) so importing s3e never requires it. Importing this module
  directly raises a helpful :class:`ImportError` when it is missing.
* Thinking models (see :mod:`s3e.backends.utils.thinking`): the chat
  template's thinking switch, found once by rendering a probe conversation
  with the engine's tokenizer, travels with every ``LLM.chat`` call. Rows
  whose answer would still come after a thinking block are re-run through
  ``LLM.generate`` on a text prompt. ``LLM.chat`` cannot continue a
  conversation from text we append, and re-sending the token ids it returns
  does not work either: they hold the *expanded* image placeholders, which
  vLLM would expand a second time. The text prompt is
  ``RequestOutput.prompt``, the conversation exactly as ``LLM.chat`` rendered
  it (placeholders unexpanded), plus the closed block, with the images as
  ``multi_modal_data``, vLLM's documented offline multimodal input.
  Re-rendering with the tokenizer's chat template is only a fallback for
  outputs without that text: vLLM's chat renderer differs from it (e.g. it
  puts a newline after Qwen's image placeholder), and the answer then shifts.
  Since the engine tokenizes the text again, the continuation's token ids are
  checked against those ``LLM.chat`` scored, and a mismatch raises instead of
  reading the answer from another prompt: older vLLM versions return no prompt
  text, or text holding the expanded placeholders, and a text-only engine's
  tokenizer may add a second BOS token to a text prompt. Only thinking rows
  pay for the extra calls; other models never leave the ``LLM.chat`` path.
"""

import math

from .._deps import require

require("vllm", "vllm", "VLLMBackend")

import torch
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

from .backend import (
    DEFAULT_MAX_REPLY_TOKENS,
    VLMOutput,
    _validate_num_logprobs,
)
from .local import _PROBE_PROMPT, LocalBackend, Row
from .utils.thinking import (
    DEFAULT_MAX_THINKING_TOKENS,
    MAX_SEPARATOR_TOKENS,
    leading_whitespace_tokens,
)
from .utils.token_index import build_token_reverse_index, decode_single_token_ids

# SamplingParams fields that the library's own passes (reasoning, separator) inherit.
_DECODING_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                            "presence_penalty", "frequency_penalty", "seed"})


def _decoding(inference_kwargs) -> dict:
    return {"temperature": 0.0,
            **{k: v for k, v in inference_kwargs.items() if k in _DECODING_KEYS}}


class VLLMBackend(LocalBackend):
    """VLM backend backed by a local vLLM engine.

    The estimator always sends the *same* images with *many* prompts (one per
    grounded predicate); vLLM batches them in a single ``chat`` call and shards
    each layer across GPUs under the hood, so the user can treat a multi-GPU box
    as one big GPU.

    Args:
        model_id: HuggingFace model identifier loaded by vLLM.
        tensor_parallel_size: Number of GPUs to shard each layer across. When
            ``None`` (default), uses all locally visible GPUs
            (``torch.cuda.device_count()``), so the user need not specify a
            count. Multi-node execution is intentionally out of scope but can be
            reached by passing vLLM engine kwargs (e.g. ``pipeline_parallel_size``,
            ``distributed_executor_backend``) through ``engine_kwargs``.
        num_logprobs: Number of top tokens to include in ``token_probs``.
            ``None`` (default) returns the full-vocabulary distribution,
            mirroring :class:`HuggingFaceVLM`. This maps to vLLM ``logprobs=-1``
            with the engine built using ``max_logprobs=-1`` -- note the docs' OOM
            caveat for full-vocab logprobs. A finite ``k`` returns the top ``k``.
            With ``interest_tokens`` queries this stays the exactness knob:
            ``None`` keeps the id-matched masses exact over the full
            vocabulary, while a finite ``k`` bounds the omitted interest
            mass by the ``k``-th ranked probability. Interest mode also requests
            ``detokenize=False``; whether the installed vLLM honors it for
            logprobs can be smoke-tested by checking that returned
            ``Logprob.decoded_token`` values are ``None``.
        chat_template_kwargs: Extra variables for the chat template. They
            override the thinking switch ``thinking`` sets. Defaults to None.
        thinking: Whether a thinking model reasons before it answers.
            ``False`` (default) turns thinking off through the chat
            template's switch where it has one (``enable_thinking``, ...;
            see :data:`~s3e.backends.utils.thinking.KNOWN_THINKING_SWITCHES`),
            and otherwise closes any thinking block at once, so the answer
            follows an empty block. ``True`` turns the switch on and lets the
            model reason first, up to ``max_thinking_tokens``, in
            logprobs and text mode alike. Either way, the block's text goes
            in :attr:`VLMOutput.reasoning`. A warning says when ``True``
            cannot make the model think.
        max_thinking_tokens: Reasoning budget per query with
            ``thinking=True``; a block still open after this many tokens is
            closed (:attr:`VLMOutput.thinking_truncated` is then True), and
            the answer scored or the reply generated after it.
            The prompt plus this budget (plus the notice, if set, and the
            reply, in text mode) must fit in the engine's ``max_model_len``.
            Defaults to 1024.
        thinking_truncation_notice: Text put inside a block the budget cut
            off, on its own line before the closing delimiter, e.g.
            ``"THINKING TRUNCATED"``. ``None`` (default) closes the block with nothing added. It never appears
            in :attr:`VLMOutput.reasoning` and must not contain a thinking
            delimiter.
        thinking_delimiters: The tokens that open and close a thinking
            block, active only when both are single tokens of the model's
            vocabulary. ``"auto"`` (default) uses the first such pair among
            those of known model families: ``<think>``/``</think>`` (Qwen3,
            DeepSeek-R1, GLM, ...), ``<|channel>``/``<channel|>`` (Gemma 4),
            ``[THINK]``/``[/THINK]`` (Mistral, with HF tokenizer files), and
            ``<seed:think>``/``</seed:think>``. Pass a pair to use only that
            one, or ``None`` to turn thinking handling off.
        **engine_kwargs: Forwarded verbatim to the ``vllm.LLM`` constructor
            (e.g. ``gpu_memory_utilization``, ``dtype``, ``max_model_len``,
            ``quantization``), mirroring how :class:`HuggingFaceVLM` forwards
            ``**model_kwargs``.

    Notes:
        There is intentionally no ``max_new_tokens`` parameter (the HF backend
        makes the same choice): generation length is controlled per call
        through ``inference_kwargs`` (vLLM ``SamplingParams.max_tokens``). A
        text-mode query that sets no ``max_tokens`` gets
        :data:`~s3e.backends.backend.DEFAULT_MAX_REPLY_TOKENS`, not vLLM's
        default of 16. With ``thinking=True`` that length applies to the
        reply only.

        This backend relies on the model's chat template (see
        :meth:`query_batch`); a model without one is unsupported on this path.
    """

    def __init__(
        self,
        model_id: str,
        tensor_parallel_size: int | None = None,
        num_logprobs: int | None = None,
        chat_template_kwargs: dict | None = None,
        thinking: bool = False,
        max_thinking_tokens: int = DEFAULT_MAX_THINKING_TOKENS,
        thinking_delimiters: tuple[str, str] | str | None = "auto",
        thinking_truncation_notice: str | None = None,
        **engine_kwargs,
    ):
        self.model_id = model_id
        self.num_logprobs = _validate_num_logprobs(num_logprobs)
        self._set_thinking(
            thinking, max_thinking_tokens, thinking_delimiters,
            thinking_truncation_notice, chat_template_kwargs,
        )
        self._token_reverse_index: dict[str, list[int]] | None = None
        self._tokenizer = None
        if engine_kwargs.get("logprobs_mode", "raw_logprobs") != "raw_logprobs":
            raise ValueError("logprobs_mode must be 'raw_logprobs': answers are exact reads")

        # Default to every locally visible GPU so the user does not have to
        # specify a count; an explicit value always wins. max(..., 1) keeps a
        # sane value when no CUDA device is visible.
        if tensor_parallel_size is None:
            tensor_parallel_size = max(torch.cuda.device_count(), 1)
        elif (
            isinstance(tensor_parallel_size, bool)
            or not isinstance(tensor_parallel_size, int)
            or tensor_parallel_size < 1
        ):
            raise ValueError(
                "tensor_parallel_size must be a positive int or None; "
                f"got {tensor_parallel_size!r}"
            )
        self.tensor_parallel_size = tensor_parallel_size

        # max_logprobs is fixed at engine-construction time, and num_logprobs is
        # also a constructor arg, so the two are always consistent. None means
        # "full vocab" (-1), matching HuggingFaceVLM's default; a finite k caps
        # at k. Requesting more logprobs per call than max_logprobs makes vLLM
        # raise, which is why we size the cap from num_logprobs here.
        self.llm = LLM(
            model=model_id,
            tensor_parallel_size=tensor_parallel_size,
            max_logprobs=(-1 if num_logprobs is None else num_logprobs),
            **engine_kwargs,
        )

        self._find_thinking(self._get_tokenizer())

    def query_batch(
        self,
        images: list,
        prompts: list[str],
        system_prompt: str | None = None,
        generate: bool = False,
        interest_tokens=None,
        **inference_kwargs,
    ) -> list[VLMOutput]:
        """Send multiple prompts against the same images in one batched call.

        We use ``LLM.chat`` (not ``LLM.generate`` + ``multi_modal_data``) so
        vLLM applies the model's own chat template and performs the
        resolution-dependent image-placeholder expansion -- mirroring how
        :class:`HuggingFaceVLM` relies on ``processor.apply_chat_template`` and
        owning zero per-model placeholder logic. The trade-off: a model without
        a chat template is unsupported here. Rows that would answer after a
        thinking block are re-scored through ``LLM.generate`` (see the module
        notes).
        """
        if not prompts:
            return []

        # Every prompt shares the same images, so build the image content once
        # and reuse it across the per-prompt conversations.
        image_content = [{"type": "image_pil", "image_pil": image} for image in images]
        conversations = []
        for prompt in prompts:
            messages = []
            if system_prompt is not None:
                messages.append({"role": "system", "content": system_prompt})
            messages.append(
                {
                    "role": "user",
                    "content": image_content + [{"type": "text", "text": prompt}],
                }
            )
            conversations.append(messages)

        # chat() accepts a batched list of conversations and returns outputs in
        # input order. Template kwargs are passed only when set, so engines
        # and templates that predate them see the same call as before.
        template_kwargs = self._template_kwargs()
        chat_kwargs = (
            {"chat_template_kwargs": template_kwargs} if template_kwargs else {}
        )
        if generate:
            outputs, rows = self._start_replies(conversations, chat_kwargs, inference_kwargs)
        else:
            outputs, rows = self._start_scores(
                conversations, chat_kwargs, interest_tokens, inference_kwargs
            )
        for prompt, output, row in zip(prompts, outputs, rows):
            if row.opened_by or row.output is None:
                row.prompt_ids = output.prompt_token_ids or []
                row.text = self._prompt_text(output, images, prompt, system_prompt)
        return self._finish(images, rows, generate, interest_tokens, inference_kwargs)

    def _start_scores(self, conversations, chat_kwargs, interest_tokens, inference_kwargs):
        """Score every prompt, and find the rows about to think."""
        outputs = self.llm.chat(
            conversations,
            self._build_sampling_params(False, interest_tokens is not None, **inference_kwargs),
            **chat_kwargs,
        )
        rows = [Row(output=self._to_vlm_output(output, interest_tokens)) for output in outputs]
        tokens = self._thinking_tokens
        if tokens is not None:
            for output, row in zip(outputs, rows):
                start_entry = output.outputs[0].logprobs[0].get(tokens.start_id)
                if self._opens_block(output.prompt_token_ids or []):
                    row.opened_by = "prompt"
                elif start_entry is not None and start_entry.rank == 1:
                    row.opened_by = "model"
        return outputs, rows

    def _start_replies(self, conversations, chat_kwargs, inference_kwargs):
        """Generate the replies that need no thinking block ended first.

        When the chat template opens the block, ``LLM.chat`` only renders the
        prompts (one greedy token), and every reply is generated later: past
        the block, or as is where the template left it closed after all.
        Otherwise a reply stops at a token that opens a block.
        """
        tokens = self._thinking_tokens
        if self._template_opens_block():
            outputs = self.llm.chat(
                conversations, SamplingParams(max_tokens=1, temperature=0.0), **chat_kwargs
            )
            return outputs, [
                Row(opened_by="prompt" if self._opens_block(output.prompt_token_ids or []) else None)
                for output in outputs
            ]
        if tokens is not None:
            stops = [*(inference_kwargs.get("stop_token_ids") or []), tokens.start_id]
            inference_kwargs = {**inference_kwargs, "stop_token_ids": stops}
        outputs = self.llm.chat(
            conversations, self._build_sampling_params(True, **inference_kwargs), **chat_kwargs
        )
        return outputs, [
            Row(opened_by="model")
            if tokens is not None and list(output.outputs[0].token_ids[:1]) == [tokens.start_id]
            else Row(output=self._text_output(output))
            for output in outputs
        ]

    def _get_tokenizer(self):
        """The engine's tokenizer, fetched once."""
        if self._tokenizer is None:
            self._tokenizer = self.llm.get_tokenizer()
        return self._tokenizer

    def _render_probe(self, template_kwargs: dict) -> str:
        """Render a fixed conversation with ``template_kwargs``.

        Multimodal templates take content as a list of parts, text-only ones
        (e.g. Seed-OSS) as a plain string; ``LLM.chat`` converts to the form
        a template expects, so both are tried.
        """
        try:
            return self._render_prompt([], _PROBE_PROMPT, template_kwargs=template_kwargs)
        except Exception:
            return self._get_tokenizer().apply_chat_template(
                [{"role": "user", "content": _PROBE_PROMPT}],
                add_generation_prompt=True,
                tokenize=False,
                **template_kwargs,
            )

    def _prompt_text(self, output, images, prompt, system_prompt) -> str:
        """The prompt text ``LLM.chat`` rendered for ``output``.

        Falls back to the tokenizer's chat template for outputs without it.
        """
        if isinstance(output.prompt, str):
            return output.prompt
        return self._render_prompt(images, prompt, system_prompt)

    def _render_prompt(
        self, images, prompt, system_prompt=None, template_kwargs=None
    ) -> str:
        """Render one conversation to text with the tokenizer's chat template.

        A fallback for outputs that lack ``LLM.chat``'s own rendering, which
        it may not match exactly (see the module notes). Images become
        ``{"type": "image"}`` parts, which multimodal chat templates turn
        into the model's placeholder text; ``LLM.generate`` expands the
        placeholders when the images come with the prompt.
        ``template_kwargs`` default to the queries' chat-template variables.
        """
        messages = []
        if system_prompt is not None:
            # A plain string, as query_batch sends it: some templates render
            # the list form differently (Gemma 4 adds a space).
            messages.append({"role": "system", "content": system_prompt})
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        if template_kwargs is None:
            template_kwargs = self._template_kwargs()
        return self._get_tokenizer().apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **template_kwargs,
        )

    @staticmethod
    def _engine_prompt(text: str, images) -> dict:
        """A text prompt for ``LLM.generate``, with the scene's images."""
        if not images:
            return {"prompt": text}
        return {"prompt": text, "multi_modal_data": {"image": list(images)}}

    def _generate_thinking(self, images, prompts, inference_kwargs):
        tokenizer, end_id = self._get_tokenizer(), self._thinking_tokens.end_id
        outputs = self.llm.generate(
            [self._engine_prompt(text, images) for text in prompts],
            SamplingParams(
                **_decoding(inference_kwargs),
                max_tokens=self.max_thinking_tokens,
                stop_token_ids=[end_id],
            ),
        )
        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        thoughts = []
        for output in outputs:
            completion = output.outputs[0]
            ids = [int(token_id) for token_id in completion.token_ids]
            truncated = False
            if end_id in ids:
                ids = ids[: ids.index(end_id) + 1]
            elif completion.stop_reason == end_id:
                ids.append(end_id)
            else:
                truncated = completion.finish_reason == "length"
                while ids and ids[-1] in special_ids:
                    ids.pop()
            thoughts.append((ids, truncated))
        return thoughts

    def _answer_rows(self, images, rows, generate, interest_tokens, inference_kwargs):
        if not generate:
            return self._score_after(images, rows, interest_tokens, inference_kwargs)
        outputs = self._continue(
            images, rows, self._build_sampling_params(True, **inference_kwargs)
        )
        return [VLMOutput(token_probs=None, text=output.outputs[0].text) for output in outputs]

    def _template_opens_block(self) -> bool:
        """Whether the chat template ends prompts by opening a thinking block."""
        if self._thinking_tokens is None:
            return False
        try:
            rendered = self._render_probe(self._template_kwargs())
        except Exception:
            return False
        return rendered.rstrip().endswith(self._thinking_tokens.start)

    def _score_after(
        self, images, rows, interest_tokens, inference_kwargs
    ) -> list[VLMOutput]:
        """Score the answer token after each row's closed block.

        Chat templates put whitespace between a closed block and the answer
        (``"\\n\\n"`` for Qwen). A few generated steps find it, and the answer
        is then scored with the same one-token pass as every other query, on
        the continuation plus that whitespace. Reading it after a decode step
        instead would differ: vLLM's prefill and decode kernels disagree
        slightly for some architectures (e.g. Qwen3.5's linear attention).
        """
        tokenizer = self._get_tokenizer()
        separator_outputs = self._continue(
            images, rows,
            SamplingParams(**_decoding(inference_kwargs), max_tokens=MAX_SEPARATOR_TOKENS),
        )
        texts, stuck = [], []
        for row, output in zip(rows, separator_outputs):
            ids = [int(token_id) for token_id in output.outputs[0].token_ids]
            count = leading_whitespace_tokens(decode_single_token_ids(tokenizer, ids))
            stuck.append(count == len(ids))
            texts.append(row.text + tokenizer.decode(ids[:count], skip_special_tokens=False))

        sampling_params = self._build_sampling_params(
            False, interest_tokens is not None, **inference_kwargs
        )
        outputs = self.llm.generate(
            [self._engine_prompt(text, images) for text in texts], sampling_params
        )
        return [
            VLMOutput(
                token_probs=dict.fromkeys(interest_tokens or (), 0.0),
                argmax_in_interest=False if interest_tokens is not None else None,
            ) if is_stuck else self._to_vlm_output(output, interest_tokens)
            for output, is_stuck in zip(outputs, stuck)
        ]

    def _continue(self, images, rows, sampling_params):
        """``LLM.generate`` from each row's text, which must extend its prompt."""
        outputs = self.llm.generate(
            [self._engine_prompt(row.text, images) for row in rows], sampling_params
        )
        for row, output in zip(rows, outputs):
            self._check_continuation(row.prompt_ids, output.prompt_token_ids or [])
        return outputs

    def _check_continuation(self, chat_prompt_ids, continuation_ids) -> None:
        """Raise unless a continuation's ids extend those ``LLM.chat`` scored.

        All but the prompt's last token must match: text appended to it may
        merge with that token (Qwen's trailing ``"\\n"`` becomes ``"\\n\\n"``).
        """
        kept = max(len(chat_prompt_ids) - 1, 0)
        if list(continuation_ids[:kept]) == list(chat_prompt_ids[:kept]):
            return
        raise RuntimeError(
            f"vLLM tokenized the prompt continued past {self.model_id}'s "
            "thinking block differently from the one LLM.chat scored, so the "
            "answer would be read from another prompt. This happens with vLLM "
            "versions whose RequestOutput.prompt is missing or holds expanded "
            "image placeholders, and with text-only engines whose tokenizer "
            "adds a BOS token. Use HuggingFaceVLM for this model."
        )

    def _decode_sequence(self, token_ids, skip_special_tokens: bool) -> str:
        return self._get_tokenizer().decode(
            list(token_ids), skip_special_tokens=skip_special_tokens
        )

    def _build_sampling_params(
        self, generate: bool, interest_mode: bool = False, **inference_kwargs
    ) -> "SamplingParams":
        """Build vLLM SamplingParams for the requested mode.

        ``inference_kwargs`` are user overrides. We only *force* the settings
        the estimator's contract depends on and use ``setdefault`` for the rest
        -- the same pattern OpenAIVLM uses to force logprobs and
        HuggingFaceVLM uses to default ``logits_to_keep=1``.
        """
        if generate:
            # Text mode: vLLM's own default of 16 tokens is too short for many
            # replies. A thinking model's reasoning has its own budget.
            inference_kwargs.setdefault("max_tokens", DEFAULT_MAX_REPLY_TOKENS)
            inference_kwargs.setdefault("temperature", 0.0)
        else:
            # Logprobs mode: one decode step is the memory-minimal default and
            # the direct analog of HuggingFaceVLM's logits_to_keep=1. It is a
            # setdefault, not a force, so a user may override it. Free-form
            # reasoning belongs in text mode, not here.
            inference_kwargs.setdefault("max_tokens", 1)
            inference_kwargs.setdefault("temperature", 0.0)
            # Force logprobs on (analog of OpenAIVLM forcing logprobs=True).
            # -1 == full vocab; otherwise the configured top-k.
            inference_kwargs["logprobs"] = (
                -1 if self.num_logprobs is None else self.num_logprobs
            )
            if interest_mode and "stop" not in inference_kwargs:
                # Interest tokens are matched by token id, so the returned
                # logprob entries never need decoded strings. Skipping
                # detokenization removes vLLM's per-id string conversion on
                # the output-processor thread — the dominant cost of
                # full-vocabulary logprobs. Engines that ignore the flag for
                # logprobs still return id-keyed entries, so results stay
                # correct either way, just slower. Stop strings require
                # detokenization, so an explicit ``stop`` wins.
                inference_kwargs.setdefault("detokenize", False)
        return SamplingParams(**inference_kwargs)

    def _to_vlm_output(self, output, interest_tokens=None) -> VLMOutput:
        """Convert one scored vLLM RequestOutput into a :class:`VLMOutput`."""
        completion = output.outputs[0]

        # Logprobs mode reads the distribution over the next answer token. With
        # the default max_tokens=1 this is the only generated position and
        # reproduces HuggingFaceVLM's single-forward next-token distribution.
        logprobs_seq = completion.logprobs
        if not logprobs_seq or logprobs_seq[0] is None:
            # With logprobs forced and max_tokens>=1 this should never happen.
            # Treat it as an internal inconsistency rather than silently
            # returning empty probabilities, because downstream calibration
            # expects token_probs to be the requested next-token distribution.
            raise RuntimeError(
                "vLLM returned no logprobs for a request despite logprobs being "
                "requested. This indicates an internal inconsistency in the vLLM "
                "output; check the installed vLLM version and SamplingParams."
            )

        if interest_tokens is not None:
            return self._interest_output(logprobs_seq[0], interest_tokens)

        token_probs: dict[str, float] = {}
        for logprob in logprobs_seq[0].values():
            # Sum probabilities of duplicate decoded token strings, matching the
            # dedup HuggingFaceVLM and OpenAIVLM perform. Keeping the same
            # VLMOutput.token_probs shape is important because Platt calibration
            # consumes these per-token probabilities without backend-specific
            # handling.
            token = logprob.decoded_token
            token_probs[token] = token_probs.get(token, 0.0) + math.exp(
                logprob.logprob
            )

        return VLMOutput(token_probs=token_probs, text=None)

    def _text_output(self, output) -> VLMOutput:
        """Text-mode output, with any thinking block moved to ``reasoning``.

        A reply whose block never closed gets ``text=None``.
        """
        completion = output.outputs[0]
        tokens = self._thinking_tokens
        if tokens is None:
            return VLMOutput(token_probs=None, text=completion.text)
        reasoning_ids, answer_ids = tokens.split(
            completion.token_ids, self._opens_block(output.prompt_token_ids or [])
        )
        if reasoning_ids is None:
            return VLMOutput(token_probs=None, text=completion.text)
        tokenizer = self._get_tokenizer()
        text = (
            None
            if answer_ids is None
            else tokenizer.decode(answer_ids, skip_special_tokens=True).lstrip()
        )
        reasoning = tokenizer.decode(reasoning_ids, skip_special_tokens=True)
        return VLMOutput(token_probs=None, text=text, reasoning=reasoning.strip())

    def _interest_output(self, logprob_entries, interest_tokens) -> VLMOutput:
        """Build a VLMOutput by looking up interest ids in the logprob entries.

        Matching by token id (the logprobs dict key) instead of
        ``decoded_token`` works with ``detokenize=False`` output and sums
        duplicate ids decoding to the same string, exactly like the
        string-keyed path. vLLM ranks every returned entry (rank 1 = the
        model's most likely token, always included), so both the masses and
        the argmax flag come from interest-id lookups alone -- no scan of
        the returned distribution.
        """
        index = self._get_token_reverse_index()

        token_probs: dict[str, float] = {}
        argmax_in_interest = False
        for token in dict.fromkeys(interest_tokens):
            mass = 0.0
            for token_id in index.get(token, []):
                entry = logprob_entries.get(token_id)
                if entry is None:
                    continue
                mass += math.exp(entry.logprob)
                if entry.rank == 1:
                    argmax_in_interest = True
            token_probs[token] = mass

        return VLMOutput(
            token_probs=token_probs,
            text=None,
            argmax_in_interest=argmax_in_interest,
        )

    def unsupported_interest_tokens(self, tokens):
        """Subset of ``tokens`` with no single-token surface form here.

        Reuses the same reverse index (:meth:`_get_token_reverse_index`,
        built once from the engine's tokenizer and cached) the interest-mode
        id-lookup path uses.
        """
        index = self._get_token_reverse_index()
        return [t for t in dict.fromkeys(tokens) if t not in index]

    def close(self) -> None:
        """Shut down the vLLM engine and free its GPU memory."""
        if self.llm is None:
            return
        # Stop the engine now; garbage collection would stop it only eventually.
        self.llm.llm_engine.engine_core.shutdown()
        self.llm = None
        cleanup_dist_env_and_memory()

    def _get_token_reverse_index(self) -> dict[str, list[int]]:
        """Build (once) the decoded-string -> ids index from the tokenizer."""
        if self._token_reverse_index is None:
            tokenizer = self._get_tokenizer()
            self._token_reverse_index = build_token_reverse_index(
                lambda ids: decode_single_token_ids(tokenizer, ids),
                len(tokenizer),
            )
        return self._token_reverse_index
