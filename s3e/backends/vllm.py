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
* Reasoning models (see :mod:`s3e.backends.local`): ``LLM.chat`` renders
  and scores every query, and the protocol continues from the text it
  rendered through ``LLM.generate``. ``LLM.chat`` cannot continue a
  conversation from text we append, and re-sending the token ids it returns
  does not work either: they hold the *expanded* image placeholders, which
  vLLM would expand a second time. The text prompt is
  ``RequestOutput.prompt``, the conversation exactly as ``LLM.chat`` rendered
  it (placeholders unexpanded), plus the text appended to it, with the images as
  ``multi_modal_data``, vLLM's documented offline multimodal input.
  Re-rendering with the tokenizer's chat template is only a fallback for
  outputs without that text: vLLM's chat renderer differs from it (e.g. it
  puts a newline after Qwen's image placeholder), and the answer then shifts.
  Since the engine tokenizes the text again, the continuation's token ids are
  checked against those ``LLM.chat`` scored, and a mismatch raises instead of
  reading the answer from another prompt: older vLLM versions return no prompt
  text, or text holding the expanded placeholders. A query whose answer is read
  right where the prompt ends needs no second call.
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
from .local import Completion, LocalBackend, Row
from .utils.conventions import Convention
from .utils.token_index import build_token_reverse_index, decode_single_token_ids

# SamplingParams fields that reasoning inherits from the query.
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
        convention: How the model is asked to reason and where its answer
            starts, for a model whose chat template does not reveal it. See
            :class:`~s3e.backends.utils.conventions.Convention`.
        **engine_kwargs: Forwarded verbatim to the ``vllm.LLM`` constructor
            (e.g. ``gpu_memory_utilization``, ``dtype``, ``max_model_len``,
            ``quantization``), mirroring how :class:`HuggingFaceVLM` forwards
            ``**model_kwargs``. vLLM may load Mistral's own repos with a tokenizer
            that takes no PIL images and has no chat template to read. Those need
            ``tokenizer_mode="hf", config_format="hf", load_format="hf"``.

    Notes:
        There is intentionally no ``max_new_tokens`` parameter (the HF backend
        makes the same choice): generation length is controlled per call
        through ``inference_kwargs`` (vLLM ``SamplingParams.max_tokens``). A
        text-mode query that sets no ``max_tokens`` gets
        :data:`~s3e.backends.backend.DEFAULT_MAX_REPLY_TOKENS`, not vLLM's
        default of 16. Reasoning has its own budget
        (:attr:`Reasoning.budget <s3e.options.Reasoning.budget>`).

        This backend relies on the model's chat template (see
        :meth:`query_batch`); a model without one is unsupported on this path.
    """

    _no_template_hint = (
        " vLLM may have chosen a tokenizer without one, as it does for Mistral's own repos. If the repo ships "
        "one, pass tokenizer_mode='hf', config_format='hf', load_format='hf'."
    )

    def __init__(
        self,
        model_id: str,
        tensor_parallel_size: int | None = None,
        num_logprobs: int | None = None,
        convention: Convention | None = None,
        **engine_kwargs,
    ):
        self.model_id = model_id
        self.num_logprobs = _validate_num_logprobs(num_logprobs)
        self._set_convention(convention)
        self._token_reverse_index: dict[str, list[int]] | None = None
        self._tokenizer_cache = None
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

    def _tokenizer(self):
        """The engine's tokenizer, fetched once."""
        if self._tokenizer_cache is None:
            self._tokenizer_cache = self.llm.get_tokenizer()
        return self._tokenizer_cache

    def _templater(self):
        return self._tokenizer()

    def _start(self, images, prompts, system_prompt, variables, mode, opener, interest_tokens,
               inference_kwargs):
        # Every prompt shares the same images, so build the image content once.
        image_content = [{"type": "image_pil", "image_pil": image} for image in images]
        conversations = []
        for prompt in prompts:
            messages = []
            if system_prompt is not None:
                messages.append({"role": "system", "content": system_prompt})
            messages.append(
                {"role": "user", "content": image_content + [{"type": "text", "text": prompt}]}
            )
            conversations.append(messages)
        params = (
            self._reply_params(inference_kwargs, opener) if mode == "generate"
            else SamplingParams(max_tokens=1, temperature=0.0) if mode == "render"
            else self._build_sampling_params(False, interest_tokens is not None, **inference_kwargs)
        )
        # Template variables are passed only when set, so engines and
        # templates that predate them see the same call as before.
        chat_kwargs = {"chat_template_kwargs": variables} if variables else {}
        outputs = self.llm.chat(conversations, params, **chat_kwargs)
        first = self._first_id(opener)
        rows = []
        for output, prompt in zip(outputs, prompts):
            row = Row(
                self._prompt_text(output, images, prompt, system_prompt, variables),
                list(output.prompt_token_ids or []),
            )
            if mode == "score":
                row.output = self._to_vlm_output(output, interest_tokens)
                entry = output.outputs[0].logprobs[0].get(first)
                row.opened = entry is not None and entry.rank == 1
            elif mode == "generate":
                completion = self._completion(output, opener)
                row.output = VLMOutput(token_probs=None, text=completion.reply)
                row.opened = completion.stopped and not completion.raw.strip()
            rows.append(row)
        return rows

    def _prompt_text(self, output, images, prompt, system_prompt, variables) -> str:
        """The prompt text ``LLM.chat`` rendered for ``output``.

        Falls back to the tokenizer's chat template for outputs without it.
        """
        if isinstance(output.prompt, str):
            return output.prompt
        return self._render_prompt(images, prompt, system_prompt, variables)

    def _render_prompt(self, images, prompt, system_prompt=None, variables=None) -> str:
        """Render one conversation to text with the tokenizer's chat template.

        A fallback for outputs that lack ``LLM.chat``'s own rendering, which
        it may not match exactly (see the module notes). Images become
        ``{"type": "image"}`` parts, which multimodal chat templates turn
        into the model's placeholder text; ``LLM.generate`` expands the
        placeholders when the images come with the prompt.
        """
        messages = []
        if system_prompt is not None:
            # A plain string, as _start sends it: some templates render
            # the list form differently (Gemma 4 adds a space).
            messages.append({"role": "system", "content": system_prompt})
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        return self._tokenizer().apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **(variables or {}),
        )

    def _engine_prompt(self, text: str, images) -> dict:
        """A text prompt for ``LLM.generate``, with the scene's images.

        ``LLM.generate`` adds the tokenizer's own special tokens, such as the
        BOS token a rendered conversation already starts with.
        """
        tokenizer = self._tokenizer()
        text = text.removeprefix(tokenizer.decode(tokenizer.encode("")))
        if not images:
            return {"prompt": text}
        return {"prompt": text, "multi_modal_data": {"image": list(images)}}

    def _generate(self, images, rows, inference_kwargs, *, max_tokens=None, stop=None):
        params = (
            self._reply_params(inference_kwargs, stop) if max_tokens is None
            else SamplingParams(**_decoding(inference_kwargs), max_tokens=max_tokens, **self._stopping(stop))
        )
        return [self._completion(output, stop) for output in self._continue(images, rows, params)]

    def _score(self, images, rows, interest_tokens, inference_kwargs):
        params = self._build_sampling_params(False, interest_tokens is not None, **inference_kwargs)
        return [self._to_vlm_output(output, interest_tokens) for output in self._continue(images, rows, params)]

    def _continue(self, images, rows, params):
        """``LLM.generate`` from each row's text, checked to extend the prompt ``LLM.chat`` rendered."""
        outputs = self.llm.generate([self._engine_prompt(row.text, images) for row in rows], params)
        self._check_continuations([row.ids for row in rows], outputs)
        return outputs

    @staticmethod
    def _stopping(stop) -> dict:
        # A stop text is matched in the output, so special tokens must be in it.
        return {"stop": [stop], "skip_special_tokens": False} if stop else {}

    def _reply_params(self, inference_kwargs, stop=None):
        given = inference_kwargs.get("stop") or []
        stops = [*([given] if isinstance(given, str) else given), stop]
        return self._build_sampling_params(
            True, **{**inference_kwargs, **self._stopping(stop), **({"stop": stops} if stop else {})}
        )

    def _completion(self, output, stop) -> Completion:
        completion = output.outputs[0]
        stopped = bool(stop) and completion.finish_reason == "stop" and completion.stop_reason == stop
        reply = completion.text
        if stop:  # special tokens were kept to match it
            reply = self._tokenizer().decode(completion.token_ids, skip_special_tokens=True).partition(stop)[0]
        return Completion(reply, completion.text, stopped=stopped, cut=completion.finish_reason == "length")

    def _check_continuations(self, prefix_ids, outputs) -> None:
        """Raise unless every continuation's ids extend those ``LLM.chat`` scored.

        The prompt's last token may merge with the text appended to it
        (Qwen's trailing ``"\\n"`` becomes ``"\\n\\n"``), so only its text must match.
        """
        decode = self._tokenizer().decode
        for chat_ids, output in zip(prefix_ids, outputs):
            kept, ids = max(len(chat_ids) - 1, 0), list(output.prompt_token_ids or [])
            if ids[:kept] != list(chat_ids[:kept]) or not decode(ids[kept:]).startswith(decode(chat_ids[kept:])):
                raise RuntimeError(
                    f"vLLM tokenized the prompt continued past {self.model_id}'s "
                    "reasoning differently from the one LLM.chat scored, so the "
                    "answer would be read from another prompt. This happens with vLLM "
                    "versions whose RequestOutput.prompt is missing or holds expanded "
                    "image placeholders. Use HuggingFaceVLM for this model."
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
            # replies. Reasoning has its own budget.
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
        """Convert one vLLM RequestOutput into a :class:`VLMOutput`."""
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
            tokenizer = self._tokenizer()
            self._token_reverse_index = build_token_reverse_index(
                lambda ids: decode_single_token_ids(tokenizer, ids),
                len(tokenizer),
            )
        return self._token_reverse_index
