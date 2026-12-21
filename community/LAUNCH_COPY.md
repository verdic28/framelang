# FrameLang launch copy (evidence-first)

These are drafts, not a promise of reach or stars. Be transparent that you are the author. Respect each community's self-promotion rules, avoid cross-post spam, and answer technical criticism with reproducible details. Do not buy stars, manufacture engagement, or claim independent validation that has not happened.

## Show HN

**Title**

> Show HN: FrameLang – a model-agnostic DSL and runtime for contract-checked LLM outputs

**Body**

> I built FrameLang to make the workflow around an LLM more testable: describe the task and output contract in a small `.fl` file, plug in a model adapter, validate the candidate with deterministic checks, and retry with bounded feedback when it fails.
>
> The base package has no mandatory model SDK dependencies. It currently includes a callable adapter, OpenAI-compatible HTTP adapter, Ollama adapter and an optional Hugging Face Transformers adapter. CPU-only tests run without a GPU or network.
>
> The repo also preserves my earlier Qwen3-8B prototype audit. Its v10.1 report records 9/12 hidden-grader passes on a 12-task, one-model-family evaluation. That is preliminary: the reported paired McNemar p-value versus the raw thinking baseline is 0.0625, the confidence interval is wide, three tasks still fail, and the new 0.1.0 package has not independently reproduced those results. The SQL example is a useful validator false-positive fix; it is not evidence of universal correctness.
>
> I would particularly value independent adapter tests, adversarial validator tests and a larger matched-budget benchmark across model families. What would make this useful in your stack?

## r/LocalLLaMA discussion

**Title**

> I built a small DSL/runtime to run a bounded validate-and-repair loop around local LLMs; looking for independent Qwen/llama.cpp/vLLM tests

**Body**

> The original motivation was my Qwen3-8B prototype audit, where a thinking-mode run could spend the cap without producing a usable candidate. The v10.1 report on 12 tasks reports 9/12 hidden-grader passes and 0/12 hangs for that configuration, but the sample is small and the paired comparison is not conventionally significant. Three tasks still fail. I have not claimed the new package reproduces those metrics.
>
> The new FrameLang package separates the DSL, adapter protocol, deterministic validators and bounded repair loop. The Qwen-specific logit processor is intentionally not treated as a universal feature: API-only and other local backends need their own supported controls. I'd appreciate criticism of the adapter contract and benchmark design.

Check subreddit rules before posting. If direct self-promotion is not allowed, ask moderators or contribute useful technical discussion first.

## X / LinkedIn

> LLM apps often accept plausible output before checking the invariants that actually matter. FrameLang is my attempt to separate the task contract, model adapter, deterministic validators and bounded repair loop. It supports local/hosted adapters and CPU-only tests. The prototype audit is documented with its small sample, failures and limitations—not marketed as zero hallucinations. Repo: https://github.com/verdic28/framelang

## Launch checklist

- [ ] Confirm the public repository exists and all links work.
- [ ] Confirm CI is green from a fresh clone.
- [ ] Check the PyPI distribution name before creating a release.
- [ ] Replace any placeholder contact/social URLs with real ones.
- [ ] Record a real terminal demo from the released code; do not fake model output or claim it is the historical Qwen experiment.
- [ ] Include the audit reports and exact caveats in every post that quotes metrics.
- [ ] Be available to respond to questions and publish failed replications as well as successful ones.
