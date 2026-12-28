# AI Developer Workstation

The `termux-agent` command adds a provider-backed agent loop on top of the
existing Termux-MCP server. It discovers MCP tools, asks an OpenAI-compatible
chat-completions provider to plan tool calls, executes those calls through MCP,
and returns the provider's final response.

## Quick start

The Termux Debian package installs `termux-mcp`, `termux-native-mcp`, and `termux-agent`. The agent's default stdio transport launches `termux-native-mcp`, so this launcher is required for the packaged agent to connect to the MCP server. For a
source checkout, install the project in the active Python environment, then
configure a provider:

```sh
export TERMUX_AGENT_API_KEY="your-provider-key"
export TERMUX_AGENT_MODEL="your-tool-calling-model"
# Optional for Groq or another OpenAI-compatible endpoint:
export TERMUX_AGENT_BASE_URL="https://api.groq.com/openai/v1"

termux-agent "Inspect the current project and report its stack and test commands."
```

Run `termux-agent` without a task to enter an interactive session. The agent
keeps bounded conversation context between prompts; use `/clear` to reset it
and `/exit` to leave the session.

By default, the CLI starts `termux-native-mcp --stdio`. To connect to an
already-running HTTP MCP server:

```sh
termux-agent --http --mcp-url http://127.0.0.1:8081/mcp \
  "Inspect the current project and identify its main risks."
```

Set `TERMUX_AGENT_MCP_TOKEN` or pass `--mcp-token` when the HTTP server
requires bearer authentication.

## Safety defaults

The CLI exposes a conservative read-only tool set by default. This includes
project profiling, file discovery and reading, graph queries, command linting,
and other inspection tools. The agent also checks nested calls through the
upstream `smart` dispatcher against an explicit read-only allowlist.

By default, the agent cannot modify files or run commands. Passing
`--allow-write` exposes only recoverable `file_edit` operations, the upstream
`run_digest` command tool, and `out_read` for inspecting that command's captured output. The agent refuses model-supplied
`confirmed: true`; risky commands must go through the upstream MCP approval
workflow. Destructive file operations, Git mutations (including add/commit/push), package
publishing, and production deployments remain blocked in this initial integration. This flag does **not** disable or
bypass the upstream kernel, policy checks, risk assessment, snapshots, or
confirmation requirements. Keep the MCP server's own authentication and policy
controls enabled.

The allowlist is enforced again immediately before a tool call, so a provider
cannot bypass the advertised tool list by returning an unexpected tool name.
Each task also has a bounded iteration count and a 40-call tool budget by default.

The `run_digest` command path is deliberately conservative: shell chaining, pipelines, redirections, command substitutions, and shell-variable expansion are rejected. Run one simple command per tool call; the agent can sequence calls itself. This reduces shell-parser bypass opportunities but is not a kernel/container sandbox, so keep the upstream MCP policy and approval controls enabled.

The CLI also scopes file-oriented tools to the configured project root
(default: the directory from which `termux-agent` is launched; override with
`--project-root`). Path traversal,
symlink escapes, common credential directories, and `.env` files are blocked.
Content-wide indexed file search is disabled in default safe mode; the agent can
locate files by name and read selected project files instead.

## Architecture

- `termux_mcp.agent.mcp_client`: stdio and Streamable HTTP MCP clients.
- `termux_mcp.agent.providers`: OpenAI-compatible chat-completions adapter,
  including MCP-to-OpenAI tool schema normalization.
- `termux_mcp.agent.agent`: bounded multi-step tool loop and execution trace.
- `termux_mcp.agent.cli`: `termux-agent` command-line entry point.

The agent uses upstream MCP tool definitions and dispatch. Project discovery
and file operations should use upstream capabilities rather than maintaining
a parallel set of custom handlers.

## Current scope and limitations

This is the first integration slice, not a v1.0 release claim. The provider
adapter supports OpenAI-compatible chat-completions endpoints; native provider
adapters, durable task recovery, stronger capability-token provisioning,
end-to-end Android runtime validation, and broader developer workflows remain
follow-up work. The MCP client and agent tests run in the repository's normal
GitHub Actions test workflow, but a successful CI run does not replace
on-device Termux validation.
