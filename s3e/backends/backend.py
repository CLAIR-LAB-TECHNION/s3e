# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""VLM backend abstract base class and output types.

This module defines the interface that all VLM (Vision-Language Model)
backends must implement, plus the :class:`VLMOutput` dataclass that
standardizes their return values.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from PIL.Image import Image

from ..options import Options

#: Reply length, in new tokens, of a text-mode query that sets none, on the
#: local backends (:class:`~s3e.backends.HuggingFaceVLM`,
#: :class:`~s3e.backends.VLLMBackend`). It replaces the frameworks' own
#: defaults (20 for transformers, 16 for vLLM). Reasoning has its own budget,
#: :attr:`Reasoning.budget <s3e.options.Reasoning.budget>`.
DEFAULT_MAX_REPLY_TOKENS = 256


def _validate_num_logprobs(num_logprobs: int | None) -> int | None:
    """Validate a backend's optional top-k log-probability limit."""
    if num_logprobs is not None and (
        isinstance(num_logprobs, bool)
        or not isinstance(num_logprobs, int)
        or num_logprobs < 1
    ):
        raise ValueError(
            "num_logprobs must be a positive int or None; "
            f"got {num_logprobs!r}"
        )
    return num_logprobs


@dataclass
class VLMOutput:
    """Result from a single VLM query.

    Attributes:
        token_probs: Mapping of token strings to their probabilities.
            When the query was made with ``interest_tokens``, the keys are
            exactly those tokens (tokens absent from the model's vocabulary
            or returned distribution get probability 0.0); otherwise the
            keys are whatever distribution the backend returns. ``None`` in
            generate mode, where backends produce text only.
        text: The generated text response, if available.
        argmax_in_interest: Whether the model's single most likely next
            token is one of the requested ``interest_tokens``. ``None``
            when the query did not request interest tokens. A ``False``
            here means the model answered outside the expected token set,
            so the reported masses cover almost none of the distribution.
        reasoning: What the model wrote before its answer, ``""`` when a
            backend ended reasoning the model started unasked, and ``None``
            when there was none or an API does not return it.
        reasoning_truncated: Whether the reasoning ran out of its budget, so
            the backend ended it. ``None`` when the model did not reason.
        reasoning_tokens: How many tokens an API says it spent on reasoning,
            ``None`` when it does not say.
    """

    token_probs: dict[str, float] | None = field(default_factory=dict)
    text: str | None = None
    argmax_in_interest: bool | None = None
    reasoning: str | None = None
    reasoning_truncated: bool | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class Plan:
    """:class:`~s3e.options.Options` as one backend will carry them out.

    Attributes:
        policy: What was resolved, JSON-serializable. The engine adds it to its
            generation policy, so whatever changes an answer belongs here.
        reasons: Whether the model was asked to reason.
    """

    policy: Mapping = field(default_factory=dict)
    reasons: bool = False


class VLMBackend(ABC):
    """Abstract base class for Vision-Language Model backends.

    Subclasses must implement :meth:`query`. The :meth:`query_batch` method
    has a default sequential implementation that can be overridden.

    The ``interest_tokens`` contract: when a caller passes a sequence of
    token strings, the backend reports probability mass for exactly those
    strings (summing over every vocabulary id that decodes to the string,
    normalized over the full vocabulary) instead of materializing a full or
    top-k distribution. This is semantics-free data (backends never learn
    what the tokens mean), and it lets each backend skip decoding the rest of
    the vocabulary.
    """

    def prepare(self, options: Options) -> "Plan | None":
        """Resolve ``options`` for this backend's model.

        The engine passes the result to :meth:`query_batch` as ``plan``. Raises
        a ``ValueError`` for what the model or the backend cannot do. The
        default supports no options and returns None, and such a backend is
        never passed a ``plan``.
        """
        if options != Options():
            raise ValueError(f"{type(self).__name__} supports no options; got {options}")
        return None

    @abstractmethod
    def query(
        self,
        images: list[Image],
        prompt: str,
        system_prompt: str | None = None,
        generate: bool = False,
        interest_tokens: Sequence[str] | None = None,
        **inference_kwargs,
    ) -> VLMOutput:
        """Send a single query to the VLM."""
        ...

    def query_batch(
        self,
        images: list[Image],
        prompts: list[str],
        system_prompt: str | None = None,
        generate: bool = False,
        interest_tokens: Sequence[str] | None = None,
        **inference_kwargs,
    ) -> list[VLMOutput]:
        """Send multiple queries against the same set of images.

        Default implementation calls :meth:`query` sequentially.
        """
        return [
            self.query(
                images,
                p,
                system_prompt,
                generate,
                interest_tokens=interest_tokens,
                **inference_kwargs,
            )
            for p in prompts
        ]

    def unsupported_interest_tokens(self, tokens: Sequence[str]) -> list[str]:
        """Subset of ``tokens`` this backend cannot score as a single token.

        Default: assume everything is scorable (unknown strings already get
        0.0 mass under the interest-token contract). Backends with a reverse
        token index (HuggingFace, vLLM) should override this to report token
        strings that no single vocabulary id decodes to.
        """
        return []

    def close(self) -> None:  # noqa: B027 (deliberate no-op default)
        """Release the model and the memory it holds. The backend is unusable afterwards."""

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
