# Claude setup

## Claude Code

1. Clone `https://github.com/verdic28/framelang` or copy its `.claude/skills/framelang/` folder and `AGENTS.md` into your existing project. When you run Claude Code in this repository, its project skill is available as `/framelang`.
2. Install the FrameLang MCP extra in a Python 3.11+ environment: `python -m pip install -e ".[mcp]"`.
3. Copy the project skill from `.claude/skills/framelang/SKILL.md` into your target repository under `.claude/skills/framelang/SKILL.md`, or install it into your personal `~/.claude/skills/framelang/SKILL.md` directory.
4. Add the stdio server configuration shown in [the integration guide](README.md#claude-code).
5. Restart Claude Code, run `/mcp` to confirm the server is connected, then ask: `Use FrameLang to validate this JSON response and repair it if the schema fails: ...`.

Skills provide instructions; MCP supplies callable tools. They complement one another. A skill does not force the model to comply, so keep executable checks and tests in the project. See [Claude Code's extension overview](https://code.claude.com/docs/en/features-overview).

## Claude Desktop

Install the MCP server with a stdio configuration. Claude Desktop's exact extension and MCP configuration UI can change; use the Claude Help Center's current local MCP server instructions. Confirm the FrameLang tool names are visible after restart.

## claude.ai

Upload the portable FrameLang Agent Skill ZIP through the Skills/Features settings where custom Skills are available. If you want model-backed `framelang_run`, also connect an MCP server endpoint supported by your plan/workspace. Uploading a Skill does not itself install Python dependencies or connect a model provider.
