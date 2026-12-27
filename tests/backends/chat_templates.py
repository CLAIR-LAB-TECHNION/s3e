# SPDX-FileCopyrightText: CLAIR Lab Technion
# SPDX-License-Identifier: MIT

"""Small chat templates, one per kind of reasoning convention, and a way to render them.

``reasoning_content`` is how a past turn carries its reasoning. A turn the
template does not know how to render keeps its answer only.
"""

import pytest

pytest.importorskip("jinja2")
from jinja2.sandbox import ImmutableSandboxedEnvironment

_TEXT = ("{% macro text(c) %}{% if c is string %}{{ c }}{% else %}{% for p in c %}"
         "{% if p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endmacro %}")
_TURNS = ("{% for m in messages %}{% if m.role == 'assistant' %}<|assistant|>PAST<|end|>\n"
          "{% else %}<|{{ m.role }}|>{{ text(m.content) }}<|end|>\n{% endif %}{% endfor %}"
          "{% if add_generation_prompt %}<|assistant|>PROMPT{% endif %}")
_PAST = "{{ text(m.content) }}"
_BLOCK_PAST = "{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}" + _PAST
_ONLY = "{% if reasoning_effort is defined and reasoning_effort not in [ALLOWED] %}{{ raise_exception('unsupported') }}{% endif %}"


def chat(prompt="", past=_BLOCK_PAST, head=""):
    """A template whose generation prompt ends in ``prompt`` and whose past turns render as ``past``."""
    return _TEXT + head + _TURNS.replace("PAST", past).replace("PROMPT", prompt)


def renderer(source):
    """``render(messages, add_generation_prompt, variables)`` for a template source."""
    env = ImmutableSandboxedEnvironment()

    def reject(message):
        raise ValueError(message)

    env.globals["raise_exception"] = reject
    template = env.from_string(source)

    def render(messages, generate, variables):
        return template.render(messages=messages, add_generation_prompt=generate, **variables)

    return render


OPEN, SHUT = "<think>\n", "\n</think>\n\n"
EMPTY_BLOCK = "<think>\n\n</think>\n\n"

#: A boolean switch that is off by default.
SWITCH_OFF = chat("{% if enable_reasoning %}" + OPEN + "{% endif %}")
#: A boolean switch that is on by default: it opens the block or closes it empty.
SWITCH_ON = chat("{% if enable_reasoning is defined and not enable_reasoning %}"
                 + EMPTY_BLOCK + "{% else %}" + OPEN + "{% endif %}")
#: ``reasoning_effort`` is ``none`` or ``high``, and anything else is an error.
NONE_OR_HIGH = chat("{% if reasoning_effort == 'high' %}" + OPEN + "{% endif %}", head=_ONLY.replace("ALLOWED", "'none', 'high'"))
#: ``reasoning_effort`` is a level, and there is no way to turn reasoning off.
LEVELS_ONLY = chat("{% if reasoning_effort is defined %}" + OPEN + "{% endif %}", head=_ONLY.replace("ALLOWED", "'low', 'medium', 'high'"))
#: Words other than ``low`` and ``medium`` mean the top level.
UNKNOWN_IS_TOP = chat("{% if reasoning_effort is defined %}" + OPEN + "{% endif %}", head=(
    "{% if reasoning_effort == 'low' %}brief{% elif reasoning_effort == 'medium' %}some{% elif reasoning_effort is defined %}deep{% endif %}"))
#: Any word is printed back, as in ``Reasoning: {word}``.
PRINTS_ANY_WORD = chat(OPEN, head="Reasoning: {{ reasoning_effort | default('medium') }}\n")
#: A variable about reasoning that takes a number and changes nothing the template can show.
INTEGER_BUDGET = chat(OPEN, head="{% if thinking_budget is integer %}Budget {{ thinking_budget }}\n{% endif %}")
#: The default system prompt asks for reasoning. Any system prompt replaces it.
ASKED_BY_SYSTEM = chat(head=("{% if messages[0].role != 'system' %}"
                             "<|system|>Think step by step, then answer.<|end|>\n{% endif %}"))
#: The default system prompt only describes the assistant.
SYSTEM_NOT_ABOUT_REASONING = chat(head=("{% if messages[0].role != 'system' %}"
                                        "<|system|>You are helpful.<|end|>\n{% endif %}"))
#: A block that is never opened for the model: it may begin one itself.
BLOCK_NOT_OPENED = chat()
#: A past turn keeps its answer only, though the model reasons.
REASONING_LEFT_OUT = chat(OPEN, past=_PAST)
#: The answer comes after a channel marker, whether or not the model reasoned first.
ANSWER_AFTER_MARKER = chat(past="{% if m.reasoning_content %}<|analysis|>{{ m.reasoning_content }}<|end|>\n"
                                "<|assistant|>{% endif %}<|final|>{{ text(m.content) }}")
#: The answer comes after a channel marker, and the model never reasons.
ANSWER_AFTER_MARKER_ONLY = chat(past="<|final|>{{ text(m.content) }}")
#: A model that does not reason.
NO_REASONING = chat(past=_PAST)
# The answer follows a space, which a tokenizer keeps in the answer's first token.
ANSWER_AFTER_SPACE = chat(past=" " + _PAST)
# Any word but "low" is the default, which the template names.
DEFAULT_IS_TOP = chat(OPEN, head="Effort {{ reasoning_effort if reasoning_effort is defined and reasoning_effort == 'low' else 'max' }}\n")
# Off by default under a word of the template's own.
OFF_BY_ANOTHER_WORD = chat("{% if reasoning_effort | default('skip') == 'skip' %}" + EMPTY_BLOCK + "{% else %}" + OPEN + "{% endif %}",
                           head="{% if reasoning_effort is defined and reasoning_effort not in ['skip', 'low', 'high'] %}"
                                "{{ raise_exception('unsupported') }}{% endif %}{{ reasoning_effort | default('skip') }}")
# Content parts are printed instead of read, so a structured turn comes out as its Python text.
PRINTS_CONTENT_AS_IS = chat(past="{{ m.content }}")
