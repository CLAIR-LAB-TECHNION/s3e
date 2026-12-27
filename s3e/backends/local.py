# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""How a query runs on a model S3E runs itself.

:class:`LocalBackend` resolves :class:`~s3e.options.Options` against the model's
chat template (see :mod:`s3e.backends.utils.conventions`) and runs every query
the same way. A model's turn has up to two parts, its reasoning and its answer,
and the template says what text leads to each. Without reasoning, the answer is
read right after the text that leads to it. With reasoning, the model generates
it first, up to the budget, and the answer is read after it. A model that starts
to reason unasked has that reasoning ended at once.

A backend supplies the primitives: applying the chat template, and rendering,
scoring and generating batches.
"""

from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field

from ..options import DEFAULT_REASONING_BUDGET, Options, Reasoning
from .backend import Plan, VLMBackend, VLMOutput
from .utils.conventions import (
    KNOWN_CONVENTIONS,
    Convention,
    Turn,
    answer_lead,
    discover_controls,
    read_preamble,
    read_tags,
    read_turn,
)


# Most tokens of whitespace a model is followed through to reach its answer.
_MAX_GAP_TOKENS = 8


@dataclass(frozen=True)
class LocalPlan(Plan):
    """:class:`~s3e.options.Options` resolved for one local model.

    ``forced`` says to start the reasoning with ``turn.reason`` instead of leaving
    that to the model. ``stop`` is the text that ends reasoning, and ``resume`` what
    then leads to the answer, starting with ``stop``.
    """

    variables: Mapping = field(default_factory=dict)
    preamble: "str | None" = None
    turn: Turn = Turn()
    forced: bool = False
    stop: str = ""
    resume: str = ""
    budget: int = DEFAULT_REASONING_BUDGET
    notice: "str | None" = None

    def system(self, system_prompt: "str | None") -> "str | None":
        """The system prompt, behind the model's own instructions to reason."""
        return "\n\n".join(filter(None, (self.preamble, system_prompt))) or system_prompt


@dataclass
class Row:
    """One query on its way through a backend.

    ``prompt`` is the rendered prompt, or what renders it if it is needed, and ``ids``
    the token ids it was scored as (empty when the backend does not tell). ``output``
    is what was read after it, and ``opened`` whether the model started to reason
    there instead.
    """

    prompt: "str | Callable[[], str]"
    ids: "list[int]" = field(default_factory=list)
    output: "VLMOutput | None" = None
    opened: bool = False

    @property
    def text(self) -> str:
        return self.prompt if isinstance(self.prompt, str) else self.prompt()


@dataclass
class Completion:
    """One generated text: ``reply`` without special tokens (None when it cannot be
    aligned with its prompt), ``raw`` with them and cut at the stop text. ``stopped``
    says the stop text ended it, ``cut`` that the length did."""

    reply: "str | None"
    raw: str = ""
    stopped: bool = False
    cut: bool = False


class LocalBackend(VLMBackend):
    """A backend that runs the model itself (see the module notes)."""

    #: What to try when no chat template is found, for the error that says so.
    _no_template_hint = ""

    # --- primitives -------------------------------------------------------

    @abstractmethod
    def _templater(self):
        """The object whose ``apply_chat_template`` renders prompts."""

    @abstractmethod
    def _tokenizer(self):
        """The model's tokenizer."""

    @abstractmethod
    def _model_type(self) -> str:
        """The ``model_type`` in the model's config."""

    @abstractmethod
    def _start(self, images, prompts, system_prompt, variables, mode, opener, interest_tokens,
               inference_kwargs) -> "list[Row]":
        """Render each prompt as a conversation, and read what follows it.

        ``mode`` is ``"score"`` (the next-token distribution), ``"generate"``
        (a reply) or ``"render"`` (nothing). With an ``opener``, rows where the
        model starts with that text are marked ``opened``.
        """

    @abstractmethod
    def _generate(self, images, rows, inference_kwargs, *, max_tokens=None,
                  stop=None) -> "list[Completion]":
        """Generate after each row's text: a reply, or with ``max_tokens`` the
        reasoning, which keeps only the decoding settings."""

    @abstractmethod
    def _score(self, images, rows, interest_tokens, inference_kwargs) -> "list[VLMOutput]":
        """The next-token distribution after each row's text."""

    # --- options ----------------------------------------------------------

    def _set_convention(self, convention: "Convention | None") -> None:
        """Store what the caller knows about the model's convention."""
        self._convention = convention or Convention()
        self._controls: "dict | None" = None
        self._plans: "dict[Options, LocalPlan]" = {}

    def _apply_template(self, messages, generate, variables) -> str:
        """Render messages, giving content as parts or, to templates that want it, as text."""
        def render(messages):
            return self._templater().apply_chat_template(
                messages, add_generation_prompt=generate, tokenize=False, **variables
            )

        try:
            return render(messages)
        except Exception as error:
            try:
                return render([
                    {**m, "content": m["content"][0]["text"]} if m["role"] != "assistant" else m
                    for m in messages
                ])
            except Exception:
                raise error from None

    def prepare(self, options: Options) -> LocalPlan:
        if options not in self._plans:
            self._plans[options] = self._resolve(options.reasoning or Reasoning("off"))
        return self._plans[options]

    def _resolve(self, reasoning: Reasoning) -> LocalPlan:
        """How to ask this model for ``reasoning``, and where its answer starts."""
        known, effort = self._convention, reasoning.effort
        owners = (self._templater(), self._tokenizer())
        sources = (getattr(owner, "chat_template", None) for owner in owners)
        template = next((source for source in sources if isinstance(source, str)), None)
        if template is None and known == Convention():
            known = KNOWN_CONVENTIONS.get(self._model_type(), known)
        if effort != "off" and template is None and known.controls is None:
            raise ValueError(
                f"{self.model_id} cannot be asked to reason: it has no chat template that says how."
                + self._no_template_hint
            )
        if self._controls is None:
            found = known.controls
            if found is None:
                found = discover_controls(template, self._apply_template)
            self._controls = dict(found)
        controls = self._controls
        variables = dict(controls.get(effort, controls.get("on", {}) if effort != "off" else {}))
        turn = read_turn(self._apply_template, variables, known.block)
        if not turn.close:  # some templates never write the reasoning (InternVL3.5)
            turn = read_turn(self._apply_template, variables, read_tags(self._tokenizer()))
        if effort != "off" and (turn.reason is None or not turn.close):
            raise ValueError(
                f"{self.model_id} cannot be asked to reason: its chat template shows no reasoning. "
                "If the model does reason, describe how with convention=Convention(...)."
            )
        if effort not in ("off", "on") and effort not in controls:
            offered = [level for level in controls if level != "off"] or ["on"]
            raise ValueError(f"{self.model_id} has no reasoning effort {effort!r}; it offers {offered}")
        stop = self._delimiter(turn.close)
        plan = dict(
            variables=variables, turn=turn, stop=stop, resume=turn.close[turn.close.find(stop):]
        )
        policy = {"effort": effort, "variables": variables, "turn": asdict(turn)}
        if effort == "off":
            return LocalPlan({"reasoning": policy}, **plan)

        if reasoning.truncation_notice and stop in reasoning.truncation_notice:
            raise ValueError(
                f"truncation_notice contains {stop!r}, which ends {self.model_id}'s reasoning"
            )
        preamble = known.preamble
        if preamble is None and effort not in controls:
            preamble = read_preamble(self._apply_template)
        budget = reasoning.budget or DEFAULT_REASONING_BUDGET
        # Starting the reasoning for a model that was not told to reason can cost it
        # accuracy, so without a signal that is left to the model.
        forced = effort in controls or bool(preamble) or not turn.reason
        notice = reasoning.truncation_notice
        policy.update(forced=forced, preamble=preamble, budget=budget, truncation_notice=notice)
        return LocalPlan(
            {"reasoning": policy}, reasons=True, preamble=preamble, forced=forced, budget=budget,
            notice=notice, **plan,
        )

    def _delimiter(self, close: str) -> str:
        """The text in ``close`` that ends the reasoning: its first added token, else all of it."""
        text = close.strip()
        first = self._added_id(text)
        return text if first is None else self._tokenizer().decode([first])

    def _added_id(self, text: "str | None") -> "int | None":
        """The token ``text`` starts with, if it is an added one, which other text does not hold."""
        first = self._first_id(text)
        return first if first in getattr(self._tokenizer(), "added_tokens_decoder", {}) else None

    def _opens(self, raw: str, opener: "str | None") -> bool:
        """Whether a reply, with its special tokens, starts with ``opener`` or stopped inside it."""
        raw = raw.lstrip()
        return bool(opener and raw) and (raw.startswith(opener) or opener.startswith(raw))

    def _first_id(self, text: "str | None") -> "int | None":
        """The first token of ``text``, which a model that starts with it writes first."""
        tokenizer = self._tokenizer()
        if not text or tokenizer is None:
            return None
        return int(tokenizer.encode(text, add_special_tokens=False)[0])

    def _score_answers(self, images, rows, interest_tokens, inference_kwargs) -> "list[VLMOutput]":
        """Score each row's answer, past whitespace the model still puts before it.

        The text that leads to an answer may lack that whitespace, as when a
        :class:`Convention` names only the block.
        """
        outputs = self._score(images, rows, interest_tokens, inference_kwargs)
        astray = [i for i, output in enumerate(outputs) if output.argmax_in_interest is False]
        if astray:
            ahead = self._generate(
                images, [rows[i] for i in astray], inference_kwargs, max_tokens=_MAX_GAP_TOKENS
            )
            gaps = {
                i: answer_lead(c.raw[: len(c.raw) - len(c.raw.lstrip())])
                for i, c in zip(astray, ahead)
            }
            moved = [i for i, gap in gaps.items() if gap]
            if moved:
                further = [Row(rows[i].text + gaps[i], rows[i].ids) for i in moved]
                scored = self._score(images, further, interest_tokens, inference_kwargs)
                for i, output in zip(moved, scored):
                    outputs[i] = output
        return outputs

    # --- the protocol -----------------------------------------------------

    def query(self, images, prompt, system_prompt=None, generate=False, interest_tokens=None,
              plan=None, **inference_kwargs):
        """Send a single query."""
        return self.query_batch(
            images, [prompt], system_prompt, generate, interest_tokens=interest_tokens, plan=plan,
            **inference_kwargs,
        )[0]

    def query_batch(self, images, prompts, system_prompt=None, generate=False, interest_tokens=None,
                    plan=None, **inference_kwargs):
        """Send multiple prompts against the same images (see the module notes)."""
        if not prompts:
            return []
        plan = plan or self.prepare(Options())
        turn = plan.turn
        # What the model does at the end of the prompt matters when its answer is read
        # there, or when whether to reason is left to it.
        look = not plan.forced and (plan.reasons or not turn.direct)
        rows = self._start(
            images, prompts, plan.system(system_prompt), plan.variables,
            "render" if not look else "generate" if generate else "score",
            turn.reason if look and turn.close else None, interest_tokens, inference_kwargs,
        )

        def read(rows):
            if not generate:
                return self._score_answers(images, rows, interest_tokens, inference_kwargs)
            return [
                VLMOutput(token_probs=None, text=c.reply and c.reply.lstrip())
                for c in self._generate(images, rows, inference_kwargs)
            ]

        def after(rows, texts):
            return [Row(row.text + text, row.ids) for row, text in zip(rows, texts)]

        unopened = [row for row in rows if not (plan.forced or row.opened)]
        if turn.direct and unopened:
            for row, output in zip(unopened, read(after(unopened, [turn.direct] * len(unopened)))):
                row.output = output
        todo = [row for row in rows if plan.forced or row.opened]
        if not todo:
            return [row.output for row in rows]

        started = after(todo, [turn.reason] * len(todo))
        if plan.reasons:
            thoughts = self._generate(
                images, started, inference_kwargs, max_tokens=plan.budget, stop=plan.stop
            )
            notice = f"{plan.notice}\n" if plan.notice else ""
            ended = after(started, [
                t.raw + plan.resume if t.stopped
                # The budget can cut a character in half, which decodes to U+FFFD.
                else t.raw.rstrip("\ufffd") + "\n" + (notice if t.cut else "") + plan.resume
                for t in thoughts
            ])
            seen = [(t.raw.strip(), t.cut) for t in thoughts]
        else:
            ended, seen = after(started, [turn.close] * len(todo)), [("", None)] * len(todo)
        for row, output, (reasoning, truncated) in zip(todo, read(ended), seen):
            output.reasoning, output.reasoning_truncated = reasoning, truncated
            row.output = output
        return [row.output for row in rows]
