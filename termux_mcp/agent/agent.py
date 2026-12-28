"""Tool-using agent loop built on top of MCP transports."""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

from .mcp_client import MCPTransport


class AgentError(RuntimeError):
    """Raised when the agent cannot complete an operation."""


@dataclass
class ToolCall:
    """A tool invocation requested by the model/provider."""

    name: str
    arguments: Dict[str, Any]
    id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ProviderResponse:
    """Provider-neutral response from an LLM."""

    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)


class AgentProvider(Protocol):
    """Interface an LLM provider must implement."""

    def complete(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Sequence[Dict[str, Any]],
    ) -> ProviderResponse:
        ...


class Agent:
    """General-purpose tool-using agent backed by an MCP transport."""

    def __init__(
        self,
        client: MCPTransport,
        provider: AgentProvider,
        *,
        max_iterations: int = 20,
        max_tool_calls: int = 40,
        max_history_messages: int = 100,
        allowed_tools: Optional[Sequence[str]] = None,
        allowed_smart_tools: Optional[Sequence[str]] = None,
        project_root: Optional[str] = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1.")
        if max_history_messages < 2:
            raise ValueError("max_history_messages must be at least 2.")

        self.client = client
        self.provider = provider
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.max_history_messages = max_history_messages
        self._conversation_messages: List[Dict[str, Any]] = []
        self._tool_call_sequence = 0
        self.allowed_tools = (
            frozenset(str(name) for name in allowed_tools)
            if allowed_tools is not None else None
        )
        self.allowed_smart_tools = (
            frozenset(str(name) for name in allowed_smart_tools)
            if allowed_smart_tools is not None else None
        )
        self.project_root = os.path.realpath(
            os.path.expanduser(project_root or os.getcwd())
        )
        if self.project_root == os.path.sep:
            raise ValueError("project_root cannot be the filesystem root.")
        if not os.path.isdir(self.project_root):
            raise ValueError("project_root must be an existing directory.")

        self._tools: Optional[List[Dict[str, Any]]] = None
        self.last_run_trace: List[Dict[str, Any]] = []

    @property
    def tools(self) -> List[Dict[str, Any]]:
        """Return the discovered MCP tools."""
        if self._tools is None:
            raise AgentError("Agent has not discovered MCP tools yet.")
        return list(self._tools)

    def connect(self) -> Dict[str, Any]:
        """Connect to MCP and discover available tools."""
        result = self.client.connect()
        self._tools = self._filter_tools(self.client.list_tools())
        return result

    def close(self) -> None:
        """Close the underlying MCP transport."""
        self.client.close()
        self._tools = None

    def run(self, task: str) -> str:
        """Run a task through the provider/tool execution loop."""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        self.last_run_trace = []

        if not self.client.running:
            raise AgentError("Agent is not connected.")

        if self._tools is None:
            self._tools = self._filter_tools(self.client.list_tools())

        messages: List[Dict[str, Any]] = list(self._conversation_messages)
        messages.append(
            {
                "role": "user",
                "content": task,
            }
        )

        for _ in range(self.max_iterations):
            response = self.provider.complete(
                messages,
                self._tools,
            )

            if response.tool_calls:
                call_ids = [
                    call.id or "call_{}".format(self._tool_call_sequence + index + 1)
                    for index, call in enumerate(response.tool_calls)
                ]
                self._tool_call_sequence += len(response.tool_calls)
                assistant_message: Dict[str, Any] = {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [],
                }

                for index, call in enumerate(response.tool_calls):
                    call_id = call_ids[index]

                    tool_call_message: Dict[str, Any] = {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }

                    if call.metadata is not None:
                        tool_call_message["extra_content"] = call.metadata

                    assistant_message["tool_calls"].append(
                        tool_call_message
                    )

                messages.append(assistant_message)

                for index, call in enumerate(response.tool_calls):
                    call_id = call_ids[index]

                    if len(self.last_run_trace) >= self.max_tool_calls:
                        raise AgentError(
                            "Agent exceeded the maximum number of tool calls ({}).".format(
                                self.max_tool_calls
                            )
                        )

                    trace_entry: Dict[str, Any] = {
                        "type": "tool_call",
                        "id": call_id,
                        "name": call.name,
                        "arguments": dict(call.arguments),
                        "success": False,
                    }

                    try:
                        if self.allowed_tools is not None and call.name not in self.allowed_tools:
                            raise AgentError(
                                "Tool {!r} is not enabled for this agent session.".format(call.name)
                            )
                        if call.name == "smart" and self.allowed_smart_tools is not None:
                            nested_name = str(call.arguments.get("tool", ""))
                            if nested_name not in self.allowed_smart_tools:
                                raise AgentError(
                                    "Smart tool {!r} is not enabled for this agent session.".format(nested_name)
                                )
                        if call.name == "run_digest" and bool(call.arguments.get("confirmed")):
                            raise AgentError(
                                "The model cannot self-approve a risky command; use the MCP approval workflow."
                            )
                        self._validate_project_paths(call.name, call.arguments)
                        result = self.client.call_tool(
                            call.name,
                            call.arguments,
                        )
                        result_text = self._tool_result_text(result)
                    except Exception as exc:
                        trace_entry["error"] = str(exc)
                        self.last_run_trace.append(trace_entry)
                        raise

                    if result.get("isError") is True:
                        trace_entry["success"] = False
                        trace_entry["error"] = result_text
                    else:
                        trace_entry["success"] = True
                        trace_entry["result"] = result_text
                    self.last_run_trace.append(trace_entry)

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": call.name,
                            "content": result_text,
                        }
                    )

                continue

            if response.content is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                    }
                )
                self._conversation_messages = self._trim_history(messages)
                return response.content

            raise AgentError(
                "Provider returned neither content nor tool calls."
            )

        raise AgentError(
            "Agent exceeded the maximum number of iterations ({}).".format(
                self.max_iterations
            )
        )

    def clear_history(self) -> None:
        """Clear conversation context and reset generated tool-call IDs."""
        self._conversation_messages = []
        self._tool_call_sequence = 0

    def _trim_history(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if len(messages) <= self.max_history_messages:
            return list(messages)

        cutoff = len(messages) - self.max_history_messages
        user_indices = [
            index for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]
        start = next(
            (index for index in user_indices if index >= cutoff),
            user_indices[-1] if user_indices else cutoff,
        )
        return list(messages[start:])

    def _validate_project_paths(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        if self.project_root is None:
            return

        params = arguments
        nested_name = tool_name
        if tool_name == "smart":
            nested_name = str(arguments.get("tool", ""))
            nested = arguments.get("params")
            if not isinstance(nested, dict):
                nested = {}
                arguments["params"] = nested
            params = nested

        path_tools = {
            "ls", "read", "write", "delete", "mkdir", "move", "copy",
            "search", "project_profile", "file_find", "file_edit", "project_run", "run_digest",
        }
        if nested_name not in path_tools:
            return

        if nested_name == "run_digest":
            self._validate_command_scope(params.get("cmd"))

        if (
            nested_name == "file_find"
            and self.allowed_smart_tools is not None
            and str(params.get("kind") or "name") == "content"
        ):
            raise AgentError(
                "Content-wide file search is disabled in the default safe mode."
            )

        if nested_name == "run_digest" and not params.get("cwd"):
            params["cwd"] = self.project_root

        path_keys = ("path", "file", "src", "dest", "target", "root", "dir", "cwd")
        path_values = [
            (key, params.get(key))
            for key in path_keys
            if isinstance(params.get(key), str) and params.get(key).strip()
        ]
        if not path_values and nested_name == "run_digest":
            params["cwd"] = self.project_root
            path_values = [("cwd", self.project_root)]
        elif not path_values and nested_name in ("ls", "search", "project_profile", "file_find"):
            params["path"] = self.project_root
            path_values = [("path", self.project_root)]
        if not path_values:
            raise AgentError(
                "Tool {!r} requires a project-relative path.".format(nested_name)
            )

        sensitive_names = {
            ".git", ".ssh", ".aws", ".gnupg", ".config", ".kube", ".docker",
            ".gcloud", ".vercel", ".npmrc", ".pypirc", ".netrc", "secrets",
            "id_rsa", "id_ecdsa", "id_ed25519", "credentials.json", "service-account.json",
        }
        for key, raw_path in path_values:
            expanded = os.path.expanduser(raw_path)
            if not os.path.isabs(expanded):
                expanded = os.path.join(self.project_root, expanded)
            resolved = os.path.realpath(expanded)

            try:
                inside_root = os.path.commonpath(
                    [self.project_root, resolved]
                ) == self.project_root
            except ValueError:
                inside_root = False
            if not inside_root:
                raise AgentError(
                    "Path {!r} is outside the configured project root.".format(raw_path)
                )

            for part in os.path.normpath(resolved).split(os.sep):
                lowered = part.lower()
                if lowered in sensitive_names or (
                    lowered.startswith(".env")
                    and lowered not in (".env.example", ".env.sample")
                ):
                    raise AgentError(
                        "Access to sensitive path {!r} is blocked.".format(raw_path)
                    )

    def _validate_command_scope(self, command: Any) -> None:
        if not isinstance(command, str) or not command.strip():
            return

        # The upstream command runner invokes a shell. Reject shell composition and
        # expansion syntax here so a model cannot hide a second command or an
        # out-of-scope path behind substitutions, pipelines, or redirections.
        if any(char in command for char in (";", "|", "&", "<", ">", "$", "\x60", "(", ")", "\\n", "\\r")):
            raise AgentError(
                "Shell control syntax, substitutions, and redirections are blocked; run one simple command at a time."
            )

        sensitive_pattern = re.compile(
            r"""(?i)(?:^|[\s"'=/])(?:\.env(?:[.\w-]+)?|\.ssh|\.aws|\.git|\.gnupg|\.config|\.kube|\.docker|\.gcloud|\.vercel|\.npmrc|\.pypirc|\.netrc|credentials\.json|service-account\.json)(?=$|[\s"'/ :])"""
        )
        if sensitive_pattern.search(command):
            raise AgentError("Commands that access common secret paths are blocked.")

        restricted_command = re.compile(
            r"(?i)\bgit\s+(?:add|am|apply|branch|cherry-pick|clean|commit|config|fetch|init|merge|mv|pull|push|rebase|reset|restore|rm|stash|submodule|switch|tag|worktree|checkout)\b|"
            r"\b(?:vercel\s+(?:deploy|--prod)|firebase\s+deploy|wrangler\s+deploy|"
            r"fly\s+deploy|railway\s+up|docker\s+push|npm\s+publish|pnpm\s+publish|"
            r"yarn\s+publish|twine\s+upload|supabase\s+db\s+push)\b"
        )
        if restricted_command.search(command):
            raise AgentError(
                "Git mutations, publishing, and production deployments require a separate approval workflow."
            )

        if re.search(r"(?i)\$HOME(?:/|\b)|~[/\\]", command):
            raise AgentError(
                "Commands using home-relative paths are blocked outside the configured project scope."
            )
        if re.search(r"(?<![A-Za-z0-9_])\.\./", command):
            raise AgentError("Parent-directory traversal in commands is blocked.")

        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            raise AgentError("Could not safely parse the requested shell command.") from exc

        restricted_git_subcommands = {
            "add", "am", "apply", "branch", "cherry-pick", "clean", "commit",
            "config", "fetch", "init", "merge", "mv", "pull", "push", "rebase",
            "reset", "restore", "rm", "stash", "submodule", "switch", "tag",
            "worktree", "checkout",
        }
        for index, token in enumerate(tokens):
            if os.path.basename(token) != "git":
                continue
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor].startswith("-"):
                if tokens[cursor] in ("-C", "-c", "--git-dir", "--work-tree"):
                    cursor += 2
                else:
                    cursor += 1
            if cursor < len(tokens) and tokens[cursor].lower() in restricted_git_subcommands:
                raise AgentError(
                    "Git mutations require a separate approval workflow."
                )

        candidates = []
        for match in re.finditer(r"""(?<![A-Za-z0-9_])/(?:[^\s"'\x60;&|)]+)""", command):
            raw_path = match.group(0).rstrip(",]")
            if raw_path and not raw_path.startswith("//"):
                candidates.append(raw_path)

        for token in tokens:
            candidate = token.split("=", 1)[-1] if "=" in token else token
            if candidate in ("..", "../", "..\\"):
                raise AgentError("Parent-directory traversal in commands is blocked.")
            if candidate.startswith(("/", "~", "./", "../")):
                candidates.append(candidate)

        for raw_path in candidates:
            expanded = os.path.expanduser(raw_path)
            if not os.path.isabs(expanded):
                expanded = os.path.join(self.project_root, expanded)
            resolved = os.path.realpath(expanded)
            try:
                inside_root = os.path.commonpath(
                    [self.project_root, resolved]
                ) == self.project_root
            except ValueError:
                inside_root = False
            if not inside_root:
                raise AgentError(
                    "Command path {!r} is outside the configured project root.".format(raw_path)
                )

    def _filter_tools(self, tools: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.allowed_tools is None:
            return list(tools)
        return [tool for tool in tools if tool.get("name") in self.allowed_tools]

    @staticmethod
    def _tool_result_text(result: Dict[str, Any]) -> str:
        """Convert an MCP tool result into text for an LLM tool message."""
        content = result.get("content")

        if isinstance(content, list):
            parts: List[str] = []

            for item in content:
                if not isinstance(item, dict):
                    continue

                if item.get("type") == "text":
                    text = item.get("text")
                    if text is not None:
                        parts.append(str(text))

            if parts:
                return "\n".join(parts)

        if "text" in result:
            return str(result["text"])

        return json.dumps(result, ensure_ascii=False)
