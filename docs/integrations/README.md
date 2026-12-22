# Use FrameLang through natural language

You do **not** need to learn `.fl` syntax to ask an AI assistant to use FrameLang. The repository provides reusable agent instructions, a Claude Skill, and an optional Model Context Protocol (MCP) server.

## Three ways to start

| Where you work | Lowest-friction path | What it provides |
|---|---|---|
| Claude Code | Install `.claude/skills/framelang/SKILL.md` as a project or personal skill | Natural-language workflow plus repository-aware coding guidance |
| Claude Desktop / claude.ai | Add the MCP server for callable validation tools, or upload the provided Skill ZIP to claude.ai | A `/framelang` workflow and optional callable validators |
| ChatGPT | Connect the public GitHub repository and use the one-prompt instruction; add the MCP server for callable validation | Repository context through the connector; optional contract/output validation tools |
| Codex / compatible coding agents | Use the root `AGENTS.md` instructions and the skill folder | Agent workflow for understanding and integrating FrameLang |

Assistant products change their supported connectors and skill surfaces. A GitHub repository URL alone does not grant an assistant access to private files, execute code, or install tools. Give it repository access through a supported connector, clone the repository into its workspace, or install the appropriate MCP/Skill integration.

## The plain-English prompt

After connecting the repository or installing the skill, start with:

> Use FrameLang for this task: [describe your task in ordinary English]. Read the relevant FrameLang docs and implementation, use my existing target model/provider unless I say otherwise, define deterministic acceptance checks, generate the result, validate it, and repair only within a bounded budget. Show the model used, checks performed, failures and limitations. Do not claim correctness if the checks do not prove it.

No DSL syntax needs to be typed by the user. The assistant should translate this request into a contract internally and create a `.fl` file only when the user needs a reusable artifact.

## What actually executes the model?

There are two valid modes:

1. **Host-assistant generation:** Claude/ChatGPT generates a candidate using its own chat model, then calls `framelang_validate_output` through MCP. This validates that candidate; FrameLang does not intercept the assistant's private token stream or change its internal decoder.
2. **Configured target-model generation:** `framelang_run` sends the task to the model provider configured in the MCP server process. This is how a Claude/ChatGPT conversation can ask FrameLang to use a separate local Ollama or OpenAI-compatible model. The target model and provider are configured by the server operator, not selected through arbitrary tool arguments.

For any other model, implement the small Python `ModelAdapter` protocol. The main runtime accepts any adapter that implements `generate(GenerationRequest) -> GenerationResponse`.

## MCP server installation

The MCP extra requires Python 3.11+ because the current official MCP Python SDK 2.x requires that version. The base FrameLang package continues to support Python 3.10+ and has no MCP dependency.

Install from the public Git repository (Python 3.11+):

```bash
python -m pip install "framelang-ai[mcp] @ git+https://github.com/verdic28/framelang.git"
```

Or install an editable development clone:

```bash
git clone https://github.com/verdic28/framelang.git
cd framelang
python -m pip install -e ".[mcp]"
framelang-mcp --help
```

The server exposes four tools:

- `framelang_validate_contract`: parse and summarize a contract without calling a model.
- `framelang_validate_output`: check a candidate produced by the host assistant against the contract.
- `framelang_model_status`: show the configured provider/model and whether credentials are present; it never returns secret values.
- `framelang_run`: call the server-configured model with bounded budgets.

The server reads provider configuration from its process environment. The included Claude Code sample assumes Ollama is already installed and listening locally. For an OpenAI-compatible target, change the provider variables as shown below. The server does not include built-in HTTP authentication; keep HTTP bound to localhost or put it behind a trusted authenticated tunnel/reverse proxy before remote use. A compatible endpoint may be configured without a key (for example, a private local inference server); when the provider requires authentication, supply the key through the server environment:

| Variable | Meaning | Default |
|---|---|---|
| `FRAMELANG_PROVIDER` | `ollama` or `openai-compatible` | `ollama` |
| `FRAMELANG_MODEL` | Target model identifier | `qwen3:1.7b` for Ollama; required for compatible endpoints |
| `FRAMELANG_BASE_URL` | Provider endpoint | `http://127.0.0.1:11434` for Ollama |
| `FRAMELANG_API_KEY` | Optional secret for compatible endpoint | unset |
| `FRAMELANG_API_KEY_ENV` | Name of environment variable holding the secret | `FRAMELANG_API_KEY` |

Example for local Ollama:

```bash
ollama pull qwen3:1.7b
FRAMELANG_PROVIDER=ollama FRAMELANG_MODEL=qwen3:1.7b framelang-mcp
```

On Windows PowerShell:

```powershell
$env:FRAMELANG_PROVIDER = "ollama"
$env:FRAMELANG_MODEL = "qwen3:1.7b"
framelang-mcp
```

Example for an OpenAI-compatible endpoint (use shell environment variables or a secret manager; never commit real credentials):

```bash
export FRAMELANG_PROVIDER="openai-compatible"
export FRAMELANG_BASE_URL="https://YOUR-PROVIDER.example/v1"
export FRAMELANG_MODEL="YOUR-MODEL-ID"
export FRAMELANG_API_KEY="YOUR-SECRET"
framelang-mcp
```

### Claude Code

Add a project `.mcp.json` or user-level MCP server entry:

```json
{
  "mcpServers": {
    "framelang": {
      "command": "framelang-mcp",
      "args": ["--transport", "stdio"],
      "env": {
        "FRAMELANG_PROVIDER": "ollama",
        "FRAMELANG_MODEL": "qwen3:1.7b",
        "FRAMELANG_BASE_URL": "http://127.0.0.1:11434"
      }
    }
  }
}
```

Make sure `framelang-mcp` is on the PATH of the process launching Claude Code. If not, use the absolute Python executable and `-m framelang.mcp_server` instead. The repository Skill is at `.claude/skills/framelang/SKILL.md`.

### Claude Desktop

Add the same stdio server entry to Claude Desktop's MCP configuration. On Windows, use the full path to `python.exe` and set `args` to `["-m", "framelang.mcp_server"]` if the entry-point command is not available in that application's PATH. Restart Claude Desktop and confirm the four FrameLang tools appear in the connector/tool picker.

### ChatGPT

ChatGPT custom MCP connections use a reachable Streamable HTTP or SSE endpoint, not a local stdio process. FrameLang supports Streamable HTTP:

```bash
framelang-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

The MCP endpoint is `http://127.0.0.1:8000/mcp` for local inspection only. To connect ChatGPT, use a supported Secure MCP Tunnel or deploy behind a stable HTTPS endpoint with authentication. Do **not** expose an unauthenticated model-calling endpoint to the public internet. Restrict who can call `framelang_run`, configure provider spend limits, and protect logs. ChatGPT's custom MCP setup is under Plugins / Apps → Add custom MCP server (exact labels vary by workspace and rollout). Follow the prompts to configure the endpoint/tunnel and authentication, install the app, and call it with `@FrameLang`.

If you only need repository-guided assistance, connect `verdic28/framelang` through the ChatGPT GitHub connector and paste the plain-English prompt above; MCP installation is not required for reading the repo or designing an integration. The GitHub connector and MCP server are separate capabilities.

## Skill distribution

- Claude Code project skill: `.claude/skills/framelang/SKILL.md`.
- Portable Agent Skill: `integrations/agent-skills/framelang/SKILL.md`.
- A ZIP of the portable skill is provided in the GitHub release assets when published. To create it locally, zip the `integrations/agent-skills/framelang/` directory while preserving its top-level `framelang/SKILL.md` path.
- claude.ai supports user-uploaded custom Skills on eligible plans/features; upload the skill ZIP through Claude's Skills settings.

See [Claude](CLAUDE.md), [ChatGPT](CHATGPT.md), and the [security notes](../SECURITY.md).

## Observability and evaluation integrations

FrameLang can attach a compact, verified Validation Receipt reference to existing observability traces without copying raw prompts or outputs:

- [Opik trace and span integration](OPIK.md)
- [Langfuse v5 span integration](LANGFUSE.md)
- [DeepEval deterministic contract metric](DEEPEVAL.md)

The full receipt remains an artifact for CI/audit retention. These adapters publish only an allow-listed set of identifiers, verdicts, risk tier and hashes. They do not convert a runtime check into regulatory certification.


## Agent framework integrations

FrameLang also provides optional adapters for common agent and evaluation frameworks. Install only the SDKs you use:

| Framework | Optional extra | Adapter |
|---|---|---|
| OpenAI Agents SDK | `framelang-ai[openai-agents]` | Final-output and tool input/output guardrails |
| Agno | `framelang-ai[agno]` | Blocking input guardrail and explicit RunOutput validation |
| LangGraph | `framelang-ai[langgraph]` | Checkpointable validation node and accept/repair/reject router |
| Microsoft Semantic Kernel (Python) | `framelang-ai[semantic-kernel]` | Pre-execution function-invocation filter |
| Inspect AI | `framelang-ai[inspect-ai]` | Deterministic contract-compliance scorer |
| PydanticAI | `framelang-ai[pydantic-ai]` | Output validator that raises ModelRetry on contract failure |

See [Agent framework integration guide](FRAMEWORKS.md) for examples and limitations. The base FrameLang package does not import these SDKs; each adapter imports its framework lazily.
