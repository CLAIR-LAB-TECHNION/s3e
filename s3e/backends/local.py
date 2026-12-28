# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Answering past a thinking block, for the backends that run a model themselves.

A backend answers its queries as usual and says which ones opened a thinking
block (:class:`Row`). :class:`LocalBackend` ends those blocks, at once or after
the model's reasoning, and has the backend answer again after them. How a model
is run and its answer read stays with the backend.
"""

from abc import abstractmethod
from dataclasses import dataclass
from functools import partial

from .backend import VLMBackend, VLMOutput
from .utils.thinking import (
    close_truncated_block,
    find_thinking_switch,
    resolve_thinking_tokens,
    thinking_template_kwargs,
    validate_thinking_options,
    warn_if_thinking_unavailable,
)

# The conversation rendered to find a chat template's thinking switch.
_PROBE_PROMPT = "Is the switch on?"


@dataclass
class Row:
    """One query on its way through a local backend.

    Attributes:
        output: The answer, or None when it is still to be read after ``text``.
        text: The rendered prompt, which later includes the ended thinking
            block. Needed only for a row that is answered again.
        opened_by: What opened a thinking block, ``"prompt"`` or ``"model"``,
            or None when nothing did.
        prompt_ids: The token ids the engine scored for the prompt, for
            backends that check them.
    """

    output: VLMOutput | None = None
    text: str | None = None
    opened_by: str | None = None
    prompt_ids: list[int] | None = None


class LocalBackend(VLMBackend):
    """Base of the backends that run a model themselves.

    A subclass calls :meth:`_set_thinking` before it loads the model and
    :meth:`_find_thinking` after, and passes its rows to :meth:`_finish`.
    """

    def query(
        self,
        images,
        prompt,
        system_prompt=None,
        generate=False,
        interest_tokens=None,
        **inference_kwargs,
    ):
        """Send a single query to the model."""
        return self.query_batch(
            images,
            [prompt],
            system_prompt,
            generate,
            interest_tokens=interest_tokens,
            **inference_kwargs,
        )[0]

    @abstractmethod
    def _render_probe(self, template_kwargs: dict) -> str:
        """Render a fixed conversation with ``template_kwargs``."""

    @abstractmethod
    def _decode_sequence(self, token_ids, skip_special_tokens: bool) -> str:
        """Decode one token-id sequence into a single string."""

    @abstractmethod
    def _generate_thinking(self, images, prompts, inference_kwargs) -> list[tuple[list[int], bool]]:
        """Generate each prompt's reasoning, up to ``max_thinking_tokens``.

        Every prompt ends inside an open block. Returns, per prompt, the token
        ids up to and including the closing delimiter (or all of them, without
        end-of-sequence and padding, if the model did not close the block), and
        whether they ran out of the budget.
        """

    @abstractmethod
    def _answer_rows(
        self, images, rows, generate, interest_tokens, inference_kwargs
    ) -> list[VLMOutput]:
        """Read or generate the answer after each row's ``text``."""

    def _set_thinking(
        self, thinking, max_thinking_tokens, thinking_delimiters,
        thinking_truncation_notice, chat_template_kwargs,
    ) -> None:
        """Validate and store the thinking arguments."""
        self._delimiter_candidates = validate_thinking_options(
            thinking, max_thinking_tokens, thinking_delimiters,
            thinking_truncation_notice,
        )
        self.thinking = thinking
        self.max_thinking_tokens = max_thinking_tokens
        self.thinking_truncation_notice = thinking_truncation_notice
        self.thinking_delimiters = thinking_delimiters
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    def _find_thinking(self, tokenizer) -> None:
        """Find the loaded model's thinking tokens and switch."""
        self._thinking_tokens = resolve_thinking_tokens(self._delimiter_candidates, tokenizer)
        self._thinking_switch = (
            None
            if self._delimiter_candidates is None
            else find_thinking_switch(self._render_probe)
        )
        template_kwargs = self._template_kwargs()
        try:
            rendered_probe = self._render_probe(template_kwargs)
        except Exception:
            rendered_probe = None
        warn_if_thinking_unavailable(
            self.model_id,
            self.thinking,
            self._thinking_tokens,
            self._thinking_switch,
            template_kwargs,
            rendered_probe,
        )

    def _template_kwargs(self) -> dict:
        """Chat-template variables: the thinking switch, then the caller's."""
        return thinking_template_kwargs(
            self.thinking,
            self._thinking_tokens,
            self._thinking_switch,
            self.chat_template_kwargs,
        )

    def _opens_block(self, prompt_ids) -> bool:
        """Whether a prompt ends by opening a thinking block."""
        tokens = self._thinking_tokens
        return tokens is not None and tokens.opens_block(
            prompt_ids, partial(self._decode_sequence, skip_special_tokens=False)
        )

    def _finish(
        self, images, rows, generate, interest_tokens, inference_kwargs
    ) -> list[VLMOutput]:
        """Every row's answer, read after its thinking block if it has one."""
        blocks = [row for row in rows if row.opened_by]
        waiting = blocks + [row for row in rows if not row.opened_by and row.output is None]
        if not waiting:
            return [row.output for row in rows]

        thoughts = self._end_blocks(images, blocks, inference_kwargs) if blocks else []
        outputs = self._answer_rows(images, waiting, generate, interest_tokens, inference_kwargs)
        for row, output in zip(waiting, outputs):
            row.output = output
        for row, (reasoning, truncated) in zip(blocks, thoughts):
            row.output.reasoning, row.output.thinking_truncated = reasoning, truncated
            if row.output.text is not None:
                row.output.text = row.output.text.lstrip()
        return [row.output for row in rows]

    def _end_blocks(self, images, rows, inference_kwargs) -> list[tuple[str, bool | None]]:
        """Continue each row's text past its thinking block.

        With thinking on, the model reasons first, and a block it leaves open
        is closed for it, with the truncation notice, if any, when the budget
        ran out. With it off, the block is closed at once. Returns each row's
        reasoning and whether it ran out of the budget (None with thinking
        off).
        """
        tokens = self._thinking_tokens
        if not self.thinking:
            for row in rows:
                row.text += tokens.closing_text(row.text, row.opened_by == "prompt")
            return [("", None)] * len(rows)

        for row in rows:
            if row.opened_by == "model":
                # Open the block where the model was about to, so the reasoning
                # is generated inside it even if generation starts differently.
                row.text += tokens.start
        thoughts = []
        generated = self._generate_thinking(images, [row.text for row in rows], inference_kwargs)
        for row, (ids, truncated) in zip(rows, generated):
            row.text += self._decode_sequence(ids, skip_special_tokens=False)
            if not ids or ids[-1] != tokens.end_id:
                row.text += close_truncated_block(
                    tokens.end, self.thinking_truncation_notice if truncated else None
                )
            reasoning_ids, _ = tokens.split(ids, prompt_open=True)
            reasoning = self._decode_sequence(reasoning_ids, skip_special_tokens=True)
            thoughts.append((reasoning.strip(), truncated))
        return thoughts
