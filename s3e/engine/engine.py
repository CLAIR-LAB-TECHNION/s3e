# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""QueryEngine: images + queries + an answer space -> predictions."""

import json
import sys
import warnings
from collections.abc import Sequence

from PIL.Image import Image

from ..backends import VLMBackend, resolve_backend
from ..options import Options
from .answers import SCORING_MODES, AnswerSpace, BinaryAnswers
from .results import Prediction, PredictionSet


class UnmatchedAnswerWarning(UserWarning):
    """Some queries got an answer outside the answer space (see ``Prediction.matched``)."""


class ReasoningWarning(UserWarning):
    """Some queries' reasoning ran out of its budget, or never happened though asked for.

    :attr:`VLMOutput.reasoning <s3e.backends.VLMOutput.reasoning>` and
    ``VLMOutput.reasoning_truncated`` tell which.
    """


def _external_stacklevel() -> int:
    """``stacklevel`` pointing a warning at the first frame outside ``s3e``."""
    level, frame = 1, sys._getframe(1)
    while frame is not None:
        if frame.f_globals.get("__name__", "").partition(".")[0] != "s3e":
            break
        level += 1
        frame = frame.f_back
    return level


def _warn_unmatched(predictions: dict[str, Prediction], scoring: str) -> None:
    unmatched = [p for p in predictions.values() if not p.matched]
    if not unmatched:
        return
    first = unmatched[0]
    if scoring == "text_match":
        reply = first.text and first.text[:80]
        problem = "got a reply that starts with none of the answer tokens"
        example = f"{first.query!r} -> {reply!r}"
    else:
        problem = "put zero probability on every answer token"
        example = repr(first.query)
    warnings.warn(
        f"{len(unmatched)} of {len(predictions)} queries {problem}; they have "
        "no answer (P(true) = 0.5 for binary spaces, a uniform distribution "
        f"otherwise). First: {example}",
        UnmatchedAnswerWarning,
        stacklevel=_external_stacklevel(),
    )


def _warn_astray(predictions: dict[str, Prediction]) -> None:
    astray = [p for p in predictions.values() if p.matched and p.argmax_in_interest is False]
    if astray:
        warnings.warn(
            f"{len(astray)} of {len(predictions)} queries: the model's most likely next token is not an "
            "answer, so the probabilities cover only part of what it would say (unassigned_mass is the "
            f"rest). First: {astray[0].query!r}, with {astray[0].unassigned_mass:.3f} unassigned",
            UnmatchedAnswerWarning,
            stacklevel=_external_stacklevel(),
        )


def _warn_reasoning(queries: Sequence[str], outputs: Sequence) -> None:
    """Report what a call that asked for reasoning got."""
    cut = [query for query, output in zip(queries, outputs) if output.reasoning_truncated]
    absent = [query for query, output in zip(queries, outputs)
              if not (output.reasoning or output.reasoning_tokens or output.reasoning_truncated)]
    for found, problem in ((cut, "ran out of the reasoning budget, and the answer was read after it"),
                           (absent, "reported no reasoning although it was asked for")):
        if found:
            warnings.warn(
                f"{len(found)} of {len(outputs)} queries {problem}. First: {found[0]!r}",
                ReasoningWarning,
                stacklevel=_external_stacklevel(),
            )


def _validate_scoring(scoring: str) -> str:
    if scoring not in SCORING_MODES:
        raise ValueError(
            f"Unknown scoring mode {scoring!r}; expected one of {SCORING_MODES}"
        )
    return scoring


# Decoding settings a generation policy records when they are set.
_POLICY_KEYS = ("do_sample", "top_k", "top_p", "min_p", "repetition_penalty",
                "presence_penalty", "frequency_penalty", "extra_body")


class QueryEngine:
    """Answers free-form queries about images against an answer space.

    Args:
        vlm: A :class:`VLMBackend` instance or a model-id string (resolved
            through :func:`resolve_backend`).
        answers: Default answer space (default: ``BinaryAnswers()``).
        scoring: ``"logprobs"`` (token masses) or ``"text_match"``
            (generated text).
        system_prompt: Optional system prompt forwarded to the backend.
        prompt_template: Wrapper for each query; must contain ``{query}``.
        batch_size: Number of queries per backend batch call.
        options: What to ask of the model beyond the questions, such as
            reasoning (:class:`~s3e.options.Options`), the same for every
            backend. :meth:`ask` can replace it for one call.
        inference_kwargs: Default per-query kwargs forwarded verbatim to the
            backend (semantics are backend-specific; see the backend class).
        vlm_kwargs: Constructor kwargs, used only when ``vlm`` is a string.
    """

    def __init__(
        self,
        vlm: "VLMBackend | str",
        *,
        answers: "AnswerSpace | None" = None,
        scoring: str = "logprobs",
        system_prompt: "str | None" = None,
        prompt_template: str = "{query}",
        batch_size: int = 8,
        options: "Options | None" = None,
        inference_kwargs: "dict | None" = None,
        vlm_kwargs: "dict | None" = None,
    ):
        # Validate inexpensive configuration before resolving a model string:
        # backend construction may download weights or allocate GPU memory.
        validated_scoring = _validate_scoring(scoring)
        if "{query}" not in prompt_template:
            raise ValueError(
                f"prompt_template must contain '{{query}}'; got {prompt_template!r}"
            )
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 1
        ):
            raise ValueError(f"batch_size must be a positive int; got {batch_size!r}")

        self.backend = resolve_backend(vlm, **(vlm_kwargs or {}))
        self.answers = answers if answers is not None else BinaryAnswers()
        self.scoring = validated_scoring
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template
        self.batch_size = batch_size
        self.options = options or Options()
        self.inference_kwargs = dict(inference_kwargs or {})
        self.backend.prepare(self.options)  # raises now if the model cannot do it

    def close(self) -> None:
        """Close the backend, including one the caller passed in."""
        self.backend.close()

    def ask(
        self,
        images: list[Image],
        queries: Sequence[str],
        *,
        answers: "AnswerSpace | None" = None,
        scoring: "str | None" = None,
        options: "Options | None" = None,
        inference_kwargs: "dict | None" = None,
        keep_raw: bool = False,
    ) -> PredictionSet:
        """Answer each query about one scene (a list of images shown together).

        Emits one :class:`UnmatchedAnswerWarning` when any query's answer
        matched none of the answer space's options (including the null option),
        another when the model's most likely token is none of them,
        and a :class:`ReasoningWarning` when reasoning was asked for and some
        queries ran out of its budget or did not reason.
        """
        space = answers if answers is not None else self.answers
        mode = _validate_scoring(scoring) if scoring is not None else self.scoring
        merged_kwargs = self._merged_kwargs(inference_kwargs)
        plan = self.backend.prepare(options or self.options)
        if plan is not None:
            merged_kwargs["plan"] = plan
        generate = mode == "text_match"
        interest = None if generate else space.interest_tokens
        if interest is not None:
            self._reject_untokenizable_options(space)

        prompts = [self.prompt_template.format(query=q) for q in queries]
        outputs = []
        for start in range(0, len(prompts), self.batch_size):
            outputs.extend(
                self.backend.query_batch(
                    images,
                    prompts[start : start + self.batch_size],
                    system_prompt=self.system_prompt,
                    generate=generate,
                    interest_tokens=interest,
                    **merged_kwargs,
                )
            )

        predictions: dict[str, Prediction] = {}
        for query, output in zip(queries, outputs, strict=True):
            scored = space.score(output, scoring=mode)
            predictions[query] = Prediction(
                query=query,
                masses=scored.masses,
                null_mass=scored.null_mass,
                unassigned_mass=scored.unassigned_mass,
                answers=space,
                text=output.text,
                argmax_in_interest=output.argmax_in_interest,
                raw=output if keep_raw else None,
            )
        if plan is not None and plan.reasons:
            _warn_reasoning(queries, outputs)
        _warn_unmatched(predictions, mode)
        _warn_astray(predictions)
        return PredictionSet(predictions)

    def ask_each(
        self,
        scenes: Sequence[list[Image]],
        queries: Sequence[str],
        **ask_kwargs,
    ) -> list[PredictionSet]:
        """Run :meth:`ask` once per scene; combine with PredictionSet.average."""
        return [self.ask(scene, queries, **ask_kwargs) for scene in scenes]

    def generation_policy(
        self, inference_kwargs: "dict | None" = None, options: "Options | None" = None
    ) -> dict:
        """How this engine generates tokens (model, options as resolved,
        decoding), as recorded by calibrators; the arguments apply as in
        :meth:`ask`."""
        merged = self._merged_kwargs(inference_kwargs)
        policy = {"temperature": float(merged.get("temperature") or 0.0)}
        model_id = getattr(self.backend, "model_id", None)
        if model_id is not None:
            policy["model_id"] = model_id
        plan = self.backend.prepare(options or self.options)
        policy.update(plan.policy if plan is not None else {})
        policy.update({k: merged[k] for k in _POLICY_KEYS if merged.get(k) is not None})
        return json.loads(json.dumps(policy))  # as a saved calibrator holds it

    def _merged_kwargs(self, inference_kwargs: "dict | None") -> dict:
        return {**self.inference_kwargs, **(inference_kwargs or {})}

    def _reject_untokenizable_options(self, space: AnswerSpace) -> None:
        """Reject options whose every token form the backend cannot score.

        Logprob scoring reads single-token masses; an option like
        ``"dark blue"`` whose every surface form is multi-token would
        silently score 0.0. Backends that can tell report such forms via
        ``unsupported_interest_tokens``; the default reports none.
        """
        unsupported = set(self.backend.unsupported_interest_tokens(space.interest_tokens))
        if not unsupported:
            return
        options = list(space.options) + (
            [space.null_option] if space.null_option else []
        )
        dead = [o.label for o in options if set(o.tokens) <= unsupported]
        if dead:
            raise ValueError(
                f"Answer options {dead} have no single-token form this backend "
                "can score in logprobs mode; use scoring='text_match' or "
                "provide single-token surface forms"
            )
