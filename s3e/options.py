# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""What a caller asks of a model, the same for every backend.

:class:`Options` is given to a :class:`~s3e.engine.QueryEngine` or
:class:`~s3e.estimator.SemanticStateEstimator`, and may be replaced per call.
Each backend resolves it for its model
(:meth:`VLMBackend.prepare <s3e.backends.VLMBackend.prepare>`). A new capability
is one new field here and its resolution in the backends that support it.
"""

from dataclasses import dataclass

#: Reasoning levels in increasing order, as the OpenAI API and vLLM name them.
LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
#: Most tokens a local backend lets a model reason, unless told otherwise.
DEFAULT_REASONING_BUDGET = 1024


@dataclass(frozen=True)
class Reasoning:
    """How a model reasons before it answers.

    Args:
        effort: ``"on"`` (default) for the model's own level, ``"off"``, or one
            of :data:`LEVELS`. A model offers only some levels, and asking for
            another raises a ``ValueError`` that lists them, unless its chat
            template accepts any word.
        budget: Most tokens the reasoning may take. A local backend then ends
            it and reads the answer (:attr:`VLMOutput.reasoning_truncated
            <s3e.backends.VLMOutput.reasoning_truncated>`). An API enforces its
            own limits, so there it must stay ``None``.
        truncation_notice: Text a local backend puts after reasoning the
            budget cut off, on its own line. It never appears in
            :attr:`VLMOutput.reasoning <s3e.backends.VLMOutput.reasoning>`.
    """

    effort: str = "on"
    budget: "int | None" = None
    truncation_notice: "str | None" = None

    def __post_init__(self):
        if self.effort not in ("off", "on", *LEVELS):
            raise ValueError(f"effort must be 'off', 'on' or one of {LEVELS}; got {self.effort!r}")
        if self.budget is not None and (
            isinstance(self.budget, bool) or not isinstance(self.budget, int) or self.budget < 1
        ):
            raise ValueError(f"budget must be a positive int or None; got {self.budget!r}")
        notice = self.truncation_notice
        if notice is not None and (not isinstance(notice, str) or not notice.strip()):
            raise ValueError(f"truncation_notice must be a non-empty string or None; got {notice!r}")


@dataclass(frozen=True)
class Options:
    """Everything a caller asks of a model beyond the question.

    Args:
        reasoning: A :class:`Reasoning`, or just its effort (``"on"``, ``"low"``,
            ...). ``None`` (default) means no reasoning on a local backend and
            the server's own default on an API.
    """

    reasoning: "Reasoning | str | None" = None

    def __post_init__(self):
        if isinstance(self.reasoning, str):
            object.__setattr__(self, "reasoning", Reasoning(self.reasoning))
        elif self.reasoning is not None and not isinstance(self.reasoning, Reasoning):
            raise TypeError(f"reasoning must be a Reasoning, an effort or None; got {self.reasoning!r}")
