# TMX work journal

The agent records each one-shot task and each task entered in an interactive session in a local SQLite database.

## Commands

- `tmx` starts an interactive agent session.
- `tmx how did the work go?` shows the local report without making an LLM request.
- `tmx report` and `tmx status` are equivalent report shortcuts.
- `termux-agent --report` shows the same report.
- `TERMUX_AGENT_JOURNAL=/path/to/file.sqlite3` overrides the journal location.

By default the journal is stored at `~/.local/state/termux-mcp/work-journal.sqlite3` (or under `$XDG_STATE_HOME` when set). The directory is created with owner-only permissions and the database is set to mode 0600 where the platform supports POSIX permissions.

## What is recorded

For each task the journal stores its project root, prompt, start/end timestamps, status (success, failed, interrupted, or still running), final response or error, and a compact tool trace containing tool names and success flags.

Tool arguments and tool result payloads are intentionally excluded from the trace because they may contain private project data or credentials. The task prompt and final response are kept locally so the operator can review what was asked and what the agent reported.

## Report evidence

The report combines:
- task records from the local SQLite journal for the current project path;
- a read-only Git working-tree snapshot and up to five recent commit subjects, when the current directory is a Git repository.

Git metadata is collected by the CLI using read-only Git commands. The MCP agent is not granted access to the `.git` directory, and this feature does not weaken the existing sensitive-path protections.

A task left in `running` state has no completion record and may have been interrupted. The report distinguishes this from success. The report is local and does not call Groq or any other LLM.

## Limitations

The journal records tasks run through the Termux agent after this feature is installed. It cannot reconstruct work performed before installation, work done manually outside the agent, or activity while the phone/agent was not running. Git commits and working-tree state provide additional current evidence, but do not prove that a test or build passed.
