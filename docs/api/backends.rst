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

.. autoclass:: s3e.backends.backend.Plan

Models that run locally
-----------------------

.. autoclass:: Convention

.. automodule:: s3e.backends.local
   :no-members:

.. autoclass:: s3e.backends.local.LocalBackend
   :members: prepare, query_batch
   :private-members: _templater, _tokenizer, _start, _generate, _score

.. autoclass:: s3e.backends.local.LocalPlan

.. autoclass:: s3e.backends.local.Row

.. autoclass:: s3e.backends.local.Completion

.. automodule:: s3e.backends.utils.conventions
   :no-members:

.. autofunction:: s3e.backends.utils.conventions.discover_controls

.. autofunction:: s3e.backends.utils.conventions.read_turn

.. autofunction:: s3e.backends.utils.conventions.read_preamble

.. autoclass:: s3e.backends.utils.conventions.Turn
