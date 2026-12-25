# User guide

How to configure S3E and read its results: the estimator and engine
arguments, reasoning models, answer spaces, the decision rule behind each
prediction, calibration, the translators, and environment settings. For a
hands-on introduction, start with {doc}`getting-started` and the
{doc}`walkthrough notebook <s3e_walkthrough>`. Every class and function is in
the {doc}`API reference <api/index>`.

## `SemanticStateEstimator`

`SemanticStateEstimator(predicates, vlm=..., translator=...)` builds from an explicit predicate list; `SemanticStateEstimator.from_pddl(domain, problem, vlm=..., translator=...)` grounds predicates from PDDL. Key arguments:

- `predicates` (constructor only): grounded predicate strings to estimate.
- `domain`, `problem` (`from_pddl` only): PDDL domain and problem, as strings or `.pddl` file paths.
- `vlm`: a `VLMBackend` instance or a model-id string (see `resolve_backend`). Strings prefixed with `OpenAI/` select `OpenAIVLM`; any other string selects `HuggingFaceVLM`. For vLLM, construct `VLLMBackend(...)` explicitly and pass the instance.
- `translator`: predicate-to-query strategy (default: `IdentityTranslator`).
- `answers`: the answer space (default: `BinaryAnswers()`; identity translation defaults to `BinaryAnswers("true", "false")`).
- `confidence`: default acceptance threshold used by `__call__`/`to_state`, for binary answer spaces only. A predicate is `True` when `P(true) >= confidence` and `False` otherwise, so every predicate gets a value. A predicate with no answer (see [Results](#results)) has `P(true) = 0.5`: it is `True` at the default `0.5` and `False` for any higher threshold.
- `scoring`: `"logprobs"` (default) scores the masses of the answer tokens; `"text_match"` lets the model generate and matches the reply's *start* against the answer tokens (whole words, case-sensitive, surrounding whitespace ignored, longest token first). A reply such as `"Answer: yes"`, `"**Yes**"`, or one that reasons before answering (e.g. a `<think>` block) matches nothing; prompt for a bare answer.
- `system_prompt`, `prompt_template`, `additional_instructions`: prompt construction; `prompt_template` must contain `{query}`.
- `true_tokens`, `false_tokens`, `null_tokens`: convenience overrides for the default binary answer space; ignored when `answers` is passed explicitly.
- `batch_size`, `options`, `vlm_kwargs`, `inference_kwargs`: forwarded to the underlying `QueryEngine` (see below).

Common methods:

- `estimator(images, confidence=None) -> dict[str, bool]`: estimate and threshold into a boolean state.
- `estimator.estimate(images, *, predicates=None, calibrator=None, keep_raw=False, options=None, inference_kwargs=None, allow_calibrator_policy_mismatch=False) -> PredictionSet`: full per-predicate detail.
- `estimator.estimate_averaged(scenes, **estimate_kwargs) -> PredictionSet`: estimate each scene separately and average the stored masses.
- `estimator.set_problem(domain, problem)`: re-ground a new PDDL problem; the engine/backend is untouched.
- `estimator.to_up_state(state)`: convert a boolean state dict into a Unified Planning state object (PDDL-built estimators only).

## `QueryEngine`

`QueryEngine(vlm, *, answers=None, scoring="logprobs", system_prompt=None, prompt_template="{query}", batch_size=8, options=None, inference_kwargs=None, vlm_kwargs=None)` is the PDDL-free engine `SemanticStateEstimator` is built on. `resolve_backend(vlm, **vlm_kwargs)` is the public model-string-to-backend factory it uses internally.

- `engine.ask(images, queries, *, answers=None, scoring=None, options=None, inference_kwargs=None, keep_raw=False) -> PredictionSet`: answer each query about one scene (a list of images shown together).
- `engine.ask_each(scenes, queries, **ask_kwargs) -> list[PredictionSet]`: run `ask` once per scene; combine with `PredictionSet.average(sets)`.

`options` say what to ask of the model beyond the questions, the same way for every backend (see [Reasoning models](#reasoning-models)). `ask` and `estimate` can replace them for one call. `vlm_kwargs` and `inference_kwargs` are specific to a backend:

- `vlm_kwargs` configure backend/client construction, used only when `vlm` is a model string.
  - OpenAI backend: forwarded to `openai.OpenAI(...)` (e.g. `api_key`, `base_url`, `timeout`).
  - HuggingFace backend: forwarded to model construction (e.g. `device_map`, `torch_dtype`, `attn_implementation`).
  - vLLM backend: pass these directly to `VLLMBackend(...)` (e.g. `tensor_parallel_size`, `gpu_memory_utilization`).
- `inference_kwargs` configure runtime inference and are forwarded on every query.
  - OpenAI: request arguments for `chat.completions.create` (e.g. `temperature`, `max_completion_tokens`).
  - HuggingFace: forwarded to `model(...)` in logprobs mode and `model.generate(...)` in generation (`text_match`) mode.
  - vLLM: forwarded to `vllm.SamplingParams` (e.g. `temperature`, `max_tokens`).
  - In `text_match` mode, a query that sets no length gets 256 new tokens on both local backends (`DEFAULT_MAX_REPLY_TOKENS`), not the frameworks' defaults of 20 (transformers) and 16 (vLLM).

Decoding follows one rule on every backend: `temperature` is the switch (absent or 0 decodes greedily; above 0 samples from the full, untruncated distribution), and other decoding settings (`top_p`, `top_k`, penalties, ...) are off unless passed. `HuggingFaceVLM` ignores the decoding settings in a checkpoint's `generation_config.json`, keeping only its token ids, length and token constraints. Every token the library generates, including a model's reasoning, follows this rule, while a logprobs-mode answer is an exact read of the next-token probabilities. OpenAI models that reject `temperature` are queried without it, with a warning.

## Reasoning models

Some VLMs reason before they answer, and some do so by default. Read naively, the next token is then the start of the reasoning and not the answer. Whether a model reasons is one option, with the same meaning on every backend:

```python
from s3e import Options, Reasoning, SemanticStateEstimator

estimator = SemanticStateEstimator(predicates, vlm="Qwen/Qwen3.8-27B", options=Options(reasoning="on"))
results = estimator.estimate(images, options=Options(reasoning=Reasoning("low", budget=256)))
```

- `Options()` (default): a local model answers without reasoning, and an API uses its own default.
- `reasoning="off"`, `"on"`, or a level from `"minimal"` to `"max"`. `"on"` keeps the model's own default level when that already reasons, and otherwise asks for the highest level it offers. Models offer different levels, and asking for one a model lacks raises a `ValueError` that lists those it has.
- `Reasoning(budget=...)`: the most tokens a local model may reason for, 1024 unless set. The reasoning is then ended and the answer read after it. The query's own length applies to the reply only. Expect a full generation per query. Greedy reasoning can repeat itself until the budget runs out, and the answer then follows unfinished reasoning.
- `Reasoning(truncation_notice=...)`: text put after reasoning the budget cut off. It shifts the answer, and whether it helps depends on the model and the text. On Blocksworld queries cut off at 64 reasoning tokens, `"(Reasoning cut short; answering now.)"` raised Qwen3.5-4B's accuracy by about 4 points and lowered Qwen3.5-0.8B's by about 30, so measure it on held-out data first.
- `VLMOutput.reasoning` (via `keep_raw=True`) holds what the model wrote before its answer, and `VLMOutput.reasoning_truncated` says whether the budget cut it off. A call that asked for reasoning emits a `ReasoningWarning` with the count of queries that were cut off, and one with the count that did not reason.

`HuggingFaceVLM` and `VLLMBackend` read how to ask for reasoning, and where the answer starts, off the model's chat template. For a model whose template does not show it, pass a `Convention`:

```python
from s3e import Convention, HuggingFaceVLM

vlm = HuggingFaceVLM(model_path, convention=Convention(
    controls={"off": {"cogitation": "skip"}, "on": {"cogitation": "deep"}},  # chat-template variables
    block=("<think>", "</think>"),
))
```

When nothing in the template asks the model to reason, S3E leaves the choice to the model, since starting the reasoning for it can make its answers worse.

`OpenAIVLM` sends the level as `reasoning_effort`, with `"on"` as `"medium"`. The API does not say which token probabilities belong to the answer of a model that reasoned, so such a query needs `scoring="text_match"`.

Reasoning trades compute for a chance at better answers. On 310 yes/no questions about rendered Blocksworld scenes, with `HuggingFaceVLM` and a budget of 512 tokens, it changed accuracy from 0.81 to 0.88 for Ministral-3-3B-Reasoning, from 0.88 to 0.92 for Qwen3.5-4B, and from 0.75 to 0.77 for Gemma 4 E2B, at 19 to 36 times the time per query. Keep the default unless held-out labeled data shows that reasoning pays for its cost on your task.

## Answer spaces

- `BinaryAnswers(true_label="yes", false_label="no", *, true_tokens=None, false_tokens=None, null_label="unknown", null_tokens=None)`: two options with boolean semantics.
- `CategoricalAnswers(options, *, null_label="unknown", null_tokens=None)`: N options, given as labels or explicit `AnswerOption`s.
- `AnswerOption(label, tokens)` / `AnswerOption.make(label, tokens=None)`: a label plus the token strings that express it; labels auto-expand into case/leading-whitespace variants when `tokens` is omitted.

## Results

`Prediction` (one query's outcome) and `PredictionSet` (an ordered mapping of query/predicate → `Prediction`) are both immutable, with lazily cached derivations:

- `prediction.masses`, `.null_mass`, `.unassigned_mass`, `.probability_override` (a calibrator's output): the stored raw data, never altered by the decision rule.
- `prediction.probability`, `.answer`, `.has_answer`, `.null_dominated`, `.matched`, `.confident(threshold)`, `.distribution()`, `.score`, `.log_odds(eps)`: derived on demand.
- `prediction_set.probabilities()`, `.to_state(confidence=0.5)`, `.where(predicate)`.
- `prediction_set.to_dict()` / `PredictionSet.from_dict(d)`: backend-free round trip (e.g. for offline recalibration).

`probability` is `T / (T + F)` over the true and false masses, or the calibrated value when a calibrator was applied. A prediction has **no answer** (`has_answer` is `False`) when the null option is the model's top answer (`null_dominated`) or no answer token got any mass (`matched` is `False`, e.g. a `text_match` reply that starts with none of the tokens). Then `probability` is `0.5` even after calibration, `distribution()` is uniform, and `answer` falls to the first option on the resulting tie (`True` for binary). The engine emits one `UnmatchedAnswerWarning` per call that had unmatched queries; replies that match the null option do not warn. In `logprobs` mode it also emits one when the model's most likely next token is no answer at all, because `probability` normalizes even a tiny answer mass. `unassigned_mass` then says how much of the distribution lies elsewhere.

Because the stored data is untouched, other rules can be derived from it. For example, to count null mass as half true and half false instead: `(T + n/2) / (T + F + n)` from `masses` and `null_mass`, or `w * probability_override + (1 - w) * 0.5` with `w = (T + F) / (T + F + n)` for calibrated predictions (use `0.5` when `T + F + n == 0`). Apply such rules per scene, before `PredictionSet.average`: averaging already applies the built-in rule to which overrides it keeps.

## Calibration

Calibration maps a predicate's score to a probability, fitted on labeled
examples. {doc}`getting-started` shows the whole cycle of collecting data,
fitting a calibrator, and applying it. This section gives the rules each step
follows.

`CalibrationSet.collect` skips predictions with no answer: their probability stays `0.5` whatever the calibrator says, so they are not training points.

`scope` groups samples for fitting: `"global"` (one calibrator for everything), `"lifted"` (one per predicate name, e.g. all `on(...)` instances share a fit), or `"grounded"` (one per fully-grounded predicate). Every group needs both true and false labels and at least two distinct scores, unless you pass `pass_through_single_class=True` to leave such groups uncalibrated; since `collect` drops unanswered predictions, check this on small datasets. When examples span multiple problem instances, set `CalibrationExample.problem` on each; `CalibrationSet.collect` re-grounds the estimator against that problem before querying it, and the saved sample carries the problem string alongside its score and label.

Calibration works the same way in both scoring modes. A calibrator applies only in the mode its data was collected in.

Scores also depend on how the model generates, so `collect` records a generation policy (`QueryEngine.generation_policy()`): the backend's `model_id` when it has one, the `options` as the backend carried them out, the `temperature`, and whichever decoding settings (`do_sample`, `top_k`, `top_p`, ...) are set. `estimate(..., calibrator=...)` refuses, with a `ValueError` naming each difference, a calibrator fitted under another policy than the call's (constructor `inference_kwargs` merged with the call's, and the call's `options` or else the constructor's). `allow_calibrator_policy_mismatch=True` applies it anyway with a warning, e.g. for a local copy of the same model; it never bypasses the scoring-mode, domain or answer-space checks. Calibrators saved without a policy apply unchecked.


## Translators

- `IdentityTranslator`: use grounded predicates as-is.
- `TemplateTranslator`: format grounded predicates with per-predicate templates.
- `PrewrittenTranslator`: provide explicit prompts for each grounded predicate.
- `LLMTranslator`: generate natural-language prompts with an LLM and optionally cache them (`cache_dir=...`).

## Environment variables and optional configuration

- `OPENAI_API_KEY`: required for `OpenAIVLM` and OpenAI-backed `LLMTranslator` usage.
- `cache_dir` on `LLMTranslator`: enables on-disk caching of generated predicate translations.
