# Plain-English FrameLang starter prompt for ChatGPT

Use FrameLang for this task: **[describe what you want in ordinary English]**.

Read the FrameLang repository at https://github.com/verdic28/framelang. Inspect the relevant README, language specification, architecture and security documentation, plus the implementation modules needed for this task. Do not assume the whole repository was read if your connector did not retrieve it.

Use my existing target model/provider unless I explicitly choose another. Translate my request into an appropriate FrameLang contract without asking me to write DSL syntax. Declare output constraints and deterministic validators/property oracles. Generate the result, validate the exact candidate using the FrameLang MCP validation tool when available, and perform only bounded repair attempts. If the MCP server is unavailable, be explicit about which checks you can run and do not claim that a remote validation occurred.

Return the artifact, model/provider used, contract summary, validators and their results, repair attempts, resource use where available, and remaining limitations. A passing validator proves only that the configured checks passed. Stronger models may improve output quality but do not guarantee correctness. Never expose secrets or execute model-generated code in the host environment.
