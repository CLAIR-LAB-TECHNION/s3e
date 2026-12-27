# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""How a model is asked to reason, and where its answer starts.

Every family has its own convention, and its chat template spells it out. This
module reads the convention by rendering the template:

* :func:`discover_controls` finds what turns reasoning on, off, or to a level,
  by watching which template variables change the prompt.
* :func:`read_turn` finds what surrounds the reasoning and the answer, by having
  the template write an assistant turn around two markers.

A convention the template does not reveal is stated by the user as a
:class:`Convention`. Models published without a template are listed in
:data:`KNOWN_CONVENTIONS`.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ...options import LEVELS

_USER = "Is the switch on?"
_REASONING, _ANSWER = "s3e-reasoning-marker", "s3e-answer-marker"
_UNKNOWN = "s3e-unknown-value"
_ABOUT_REASONING = re.compile(r"think|reason", re.IGNORECASE)
# A prompt that ends by opening a tag about reasoning, such as ``<think>`` or ``[THINK]``.
_OPENED = re.compile(r"([<\[][^<>\[\]/]*(?:think|reason)[^<>\[\]/]*[>\]])(\s*)$", re.IGNORECASE)
# How chat templates accept a past turn's reasoning.
_TURNS = (
    {"content": _ANSWER, "reasoning_content": _REASONING},
    {"content": _ANSWER, "reasoning": _REASONING},
    {"content": _ANSWER, "thinking": _REASONING},
    {"content": [{"type": "thinking", "thinking": _REASONING}, {"type": "text", "text": _ANSWER}]},
)

#: ``render(messages, add_generation_prompt, variables)`` applies a chat template.
Render = Callable[[list, bool, Mapping], str]


@dataclass(frozen=True)
class Turn:
    """What to append to a prompt to reach each part of the model's turn.

    Attributes:
        reason: Leads to the reasoning (``""`` when the prompt already does).
            None when the template cannot write reasoning after this prompt.
        close: Ends the reasoning and leads to the answer.
        direct: Leads to an answer given without reasoning.
    """

    reason: "str | None" = None
    close: str = ""
    direct: str = ""


@dataclass(frozen=True)
class Convention:
    """A model's reasoning convention, for what its chat template does not reveal.

    Fields left ``None`` are discovered.

    Args:
        controls: Chat-template variables per request: ``"off"``, ``"on"``, and
            any of :data:`~s3e.options.LEVELS`, e.g.
            ``{"off": {"cogitation": "skip"}, "on": {"cogitation": "deep"}}``.
        preamble: Instructions to reason, put ahead of the system prompt.
        block: The texts that open and close the reasoning.
    """

    controls: "Mapping[str, Mapping] | None" = None
    preamble: "str | None" = None
    block: "tuple[str, str] | None" = None


#: Conventions by ``model_type``, for models that have no chat template to read them from.
KNOWN_CONVENTIONS = {
    "qwen4_moe": Convention(
        controls={
            "off": {"enable_thinking": False},
            "on": {},
            "low": {"reasoning_effort": "low"},
            "high": {"reasoning_effort": "high"},
            "xhigh": {"reasoning_effort": "xhigh"},
        },
        block=("<think>", "</think>"),
    ),
}


def _user(text: str = _USER) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _try(render: Render, messages: list, generate: bool, variables: Mapping) -> "str | None":
    """The rendered text, or None when the template rejects the request."""
    try:
        return render(messages, generate, variables)
    except Exception:
        return None


def read_turn(render: Render, variables: Mapping, block: "tuple[str, str] | None" = None) -> Turn:
    """Read a model's turn off its chat template, as rendered with ``variables``.

    ``block`` names the reasoning delimiters when the caller knows them, which
    then replace what the template says about reasoning.
    """
    prompt = _try(render, [_user()], True, variables)
    if prompt is None or _USER not in prompt:
        return Turn()

    def lead(turn: Mapping, marker: str) -> "tuple[str, str] | None":
        """The turn's text from the end of the prompt to ``marker``, and the whole text."""
        text = _try(render, [_user(), {"role": "assistant", **turn}], False, variables)
        if text is None or text.count(marker) != 1 or _USER not in text:
            return None
        start = text.rindex(_USER)
        return text[start:text.index(marker)], text

    tail = prompt[prompt.rindex(_USER):]

    def beyond(text: str) -> "str | None":
        """What ``text`` adds to the prompt, None when it departs from it."""
        return text[len(tail):] if text.startswith(tail) else None

    plain = lead({"content": _ANSWER}, _ANSWER)
    direct = beyond(plain[0]) if plain else None
    reason = close = None
    for turn in _TURNS:
        found = lead(turn, _REASONING)
        if found is None or _ANSWER not in found[1].split(_REASONING, 1)[1]:
            continue
        parts = turn["content"]
        if isinstance(parts, list) and lead({"content": parts[1:]}, _ANSWER) != plain:
            continue  # the template prints content parts as they are instead of reading them
        reason = beyond(found[0])
        close = found[1].split(_REASONING, 1)[1].split(_ANSWER, 1)[0]
        break
    if block is None and close is None and (opened := _OPENED.search(tail)):
        # The template leaves reasoning out of past turns, but the tag it opens names its closing one.
        block = _block(*opened.groups())
    if block is not None:
        opened = tail.rstrip().endswith(block[0].strip())
        reason, close = "" if opened else block[0], block[1]
    close = close or ""
    if direct is None:
        # The prompt holds a block the template leaves out of past turns. Its answer
        # follows the rest of ``close``: all of it, or what a closed block still lacks.
        heads = (close[:n] for n in range(len(close), 0, -1))
        held = next((len(head) for head in heads if tail.endswith(head) and head.strip()), 0)
        direct = close[held:] if held or reason == "" else ""
    return Turn(reason, answer_lead(close), answer_lead(direct))


def answer_lead(text: str) -> str:
    """``text`` without a last space, which belongs to the answer's first token (``" Yes"``)."""
    return text.rstrip(" ")


def _block(tag: str, space: str = "\n") -> "tuple[str, str]":
    """The texts that open and close reasoning in a ``tag``, spaced the way most families do."""
    return tag + space, f"{space}{tag[0]}/{tag[1:]}{space * 2}"


def read_tags(tokenizer) -> "tuple[str, str] | None":
    """The block of the reasoning tags in a model's vocabulary, None unless it has exactly one pair."""
    added = {str(token) for token in getattr(tokenizer, "added_tokens_decoder", {}).values()}
    blocks = [_block(tag) for tag in added if _OPENED.fullmatch(tag)]
    blocks = [block for block in blocks if block[1].strip() in added]
    return blocks[0] if len(blocks) == 1 else None


def read_preamble(render: Render) -> "str | None":
    """The instructions to reason in the template's default system prompt.

    Some families reason only when told to there, and any system prompt
    replaces it.
    """
    probe = "s3e-system-probe"
    system = {"role": "system", "content": [{"type": "text", "text": probe}]}
    given, default = _try(render, [system, _user()], True, {}), _try(render, [_user()], True, {})
    if given is None or default is None or given.count(probe) != 1:
        return None
    before, after = given.split(probe)
    if not (default.startswith(before) and default.endswith(after)):
        return None
    text = default[len(before):len(default) - len(after)].strip()
    return text if _ABOUT_REASONING.search(text) else None


def discover_controls(template: "str | None", render: Render) -> dict:
    """The template variables that turn reasoning off, on, or to a level.

    A variable is a candidate when its name is about reasoning and changing it
    changes the prompt. ``"on"`` keeps the model's own default whenever that
    already reasons, and otherwise asks for the most the template offers.
    """
    default = _try(render, [_user()], True, {})
    controls: dict[str, dict] = {}
    if not template or default is None:
        return controls
    on: dict = {}
    levels: dict[str, dict] = {}
    from jinja2 import meta
    from transformers.utils.chat_template_utils import _compile_jinja_template

    parsed = _compile_jinja_template(template).environment.parse(template)
    names = sorted(meta.find_undeclared_variables(parsed))
    for name in filter(_ABOUT_REASONING.search, names):
        seen = {value: _try(render, [_user()], True, {name: value}) for value in (False, True, _UNKNOWN)}
        echoes = seen[_UNKNOWN] is not None and _UNKNOWN in seen[_UNKNOWN]
        if not echoes and None not in (seen[False], seen[True]) and seen[False] != seen[True]:
            controls.setdefault("off", {})[name] = False
            if seen[False] == default:
                on[name] = True
            continue
        texts = {level: _try(render, [_user()], True, {name: level}) for level in ("none", *LEVELS)}
        # A level counts when the template treats it differently from a word it does not know. One that
        # prints any word back takes every level, but shows no way to turn reasoning off.
        known = {
            level: text for level, text in texts.items()
            if text not in (None, seen[_UNKNOWN]) and not (echoes and level == "none")
        }
        if known:  # so does the level the template names as what it does with any other word
            known |= {
                level: text for level, text in texts.items()
                if text == default == seen[_UNKNOWN] and re.search(rf"""['"]{level}['"]""", template)
            }
        if "none" in known:
            controls.setdefault("off", {})[name] = "none"
        offered = [level for level in LEVELS if level in known]
        for level in offered:
            levels.setdefault(level, {})[name] = level
        if offered:
            top = {name: offered[-1]}
            # The default may be off under an unknown word: then only a level leads to reasoning.
            silent = read_turn(render, {}).reason is None and read_turn(render, top).reason is not None
            if known.get("none") == default or silent:
                on.update(top)
    if controls or levels:
        controls["on"] = on
    return {**controls, **{level: {**on, **levels[level]} for level in LEVELS if level in levels}}
