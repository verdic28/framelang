# Public project presentation checklist

These steps improve how the project appears to first-time visitors without manufacturing popularity or unverified performance claims.

## Repository About panel

Suggested description (use as-is or shorten to fit GitHub's description limit):

> A model-agnostic language and runtime for contract-driven LLM output, deterministic validation and bounded repair.

Suggested topics: `llm`, `ai`, `python`, `model-context-protocol`, `mcp`, `agent-skills`, `structured-output`, `verification`, `llm-orchestration`, `ollama`, `transformers`, `dsl`.

Suggested homepage: `https://github.com/verdic28/framelang#readme` until a standalone docs/demo site exists.

## Social preview

Upload `assets/social-preview.png` in the GitHub repository under **Settings → General → Social preview**. Confirm that the preview is readable in both light and dark surroundings and that the repository link unfurl displays the image. This repository image is also included in the README.

## Developer conversion path

The first viewport should answer three questions: what problem does FrameLang address, how do I try it, and how do I use it without learning a new DSL? The README now leads with the plain-English assistant workflow, then shows the technical installation and verification paths.

Keep the following above or immediately below the first scroll:

1. Clear repository description and topic tags.
2. Passing CI badge after the latest commit is green.
3. One-line natural-language starter prompt.
4. A copy/paste local quickstart and one real provider example.
5. Evidence with sample size, baseline, limitations and negative results.
6. A visible contributor path: focused issues, PR instructions, security policy and discussion/contact route.

Do not add fake star counts, testimonials, user logos, benchmark badges without CI verification, claims of zero hallucinations, or promises of viral growth. Do not ask users to star before they can understand or try the software.

## Community launch checklist

- Enable GitHub Discussions only if someone will monitor and answer them.
- Pin one short issue explaining good first contributions (new model adapter, domain oracle, expanded benchmark task).
- Keep issue templates focused and ask reporters to remove tokens, private prompts and customer data.
- Post the reproducible benchmark task definitions and harness before inviting independent comparisons.
- Ask for adversarial tests and negative results, not only stars.
- Keep the launch hook specific: **“Use ordinary English to define what your model must produce; FrameLang checks the answer before your application accepts it.”**
