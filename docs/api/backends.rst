Backends
========

.. currentmodule:: s3e

Every model is accessed through the :class:`VLMBackend` interface. Pass a
backend instance, or a model-id string resolved by :func:`resolve_backend`
(``OpenAI/``-prefixed ids select :class:`OpenAIVLM`; any other string selects
:class:`HuggingFaceVLM`). Construct :class:`VLLMBackend` explicitly.

Interface
---------

.. autoclass:: VLMBackend

.. autoclass:: VLMOutput

.. autofunction:: resolve_backend

Implementations
---------------

:class:`HuggingFaceVLM` needs the ``hf`` extra, :class:`OpenAIVLM` the
``openai`` extra, and :class:`VLLMBackend` the ``vllm`` extra (CUDA only).

.. autoclass:: HuggingFaceVLM

.. autoclass:: OpenAIVLM

.. autoclass:: VLLMBackend

.. autodata:: s3e.backends.backend.DEFAULT_MAX_REPLY_TOKENS

Thinking models
---------------

Some models reason in a delimited block before they answer (e.g.
``<think>...</think>``), opened by the chat template (Qwen3.5-4B and larger),
by a default system prompt (Mistral reasoning models), or on request (Gemma 4
with ``enable_thinking=True``). :class:`HuggingFaceVLM` and
:class:`VLLMBackend` take a ``thinking`` flag: ``False`` (the default) turns
thinking off through the chat template's switch, or closes any block that
still appears; ``True`` turns the switch on and lets the model reason first.
Their ``max_thinking_tokens``, ``thinking_truncation_notice``,
``thinking_delimiters``, and ``chat_template_kwargs`` arguments refine this,
:attr:`VLMOutput.reasoning` holds the block's text, and
:attr:`VLMOutput.thinking_truncated` says whether the budget cut it off. The user guide's
*Thinking models* section covers the options and the models they do not
cover.

.. autodata:: s3e.backends.utils.thinking.KNOWN_THINKING_SWITCHES
   :no-value:

.. autodata:: s3e.backends.utils.thinking.KNOWN_THINKING_DELIMITERS
   :no-value:

The base class of the backends that run a model themselves, and its helpers (see
the developer guide):

.. autoclass:: s3e.backends.local.LocalBackend

.. autoclass:: s3e.backends.local.Row

.. autofunction:: s3e.backends.utils.thinking.validate_thinking_options

.. autofunction:: s3e.backends.utils.thinking.find_thinking_switch

.. autoclass:: s3e.backends.utils.thinking.ThinkingSwitch
   :members: template_kwargs

.. autofunction:: s3e.backends.utils.thinking.thinking_template_kwargs

.. autofunction:: s3e.backends.utils.thinking.warn_if_thinking_unavailable

.. autofunction:: s3e.backends.utils.thinking.resolve_thinking_tokens

.. autoclass:: s3e.backends.utils.thinking.ThinkingTokens
   :members: opens_block, closing_text, split

.. autofunction:: s3e.backends.utils.thinking.close_truncated_block

.. autofunction:: s3e.backends.utils.thinking.leading_whitespace_tokens
