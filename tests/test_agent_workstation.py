import os
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from termux_mcp.agent.agent import (
    Agent,
    AgentError,
    ProviderResponse,
    ToolCall,
)


class FakeMCPClient:
    def __init__(self):
        self.running = False
        self.connect_calls = 0
        self.list_tools_calls = 0
        self.tool_calls = []

    def connect(self):
        self.connect_calls += 1
        self.running = True
        return {
            "serverInfo": {
                "name": "fake-mcp",
            }
        }

    def list_tools(self):
        self.list_tools_calls += 1
        return [
            {
                "name": "echo",
                "description": "Echo text.",
                "inputSchema": {
                    "type": "object",
                },
            }
        ]

    def call_tool(self, name, arguments=None):
        self.tool_calls.append((name, arguments or {}))
        return {
            "content": [
                {
                    "type": "text",
                    "text": arguments.get("text", ""),
                }
            ]
        }

    def close(self):
        self.running = False


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, tools):
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
            }
        )

        if not self.responses:
            raise AssertionError("Provider ran out of responses.")

        return self.responses.pop(0)


class AgentTests(unittest.TestCase):

    def test_connect_discovers_tools(self):
        client = FakeMCPClient()
        provider = FakeProvider([])

        agent = Agent(client, provider)

        result = agent.connect()

        self.assertEqual(result["serverInfo"]["name"], "fake-mcp")
        self.assertEqual(client.connect_calls, 1)
        self.assertEqual(client.list_tools_calls, 1)
        self.assertEqual(agent.tools[0]["name"], "echo")

    def test_run_returns_provider_content(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(content="Done."),
            ]
        )

        agent = Agent(client, provider)
        agent.connect()

        result = agent.run("Say hello.")

        self.assertEqual(result, "Done.")
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(
            provider.calls[0]["messages"][0]["content"],
            "Say hello.",
        )

    def test_run_executes_tool_then_returns_final_response(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="echo",
                            arguments={"text": "hello"},
                        )
                    ]
                ),
                ProviderResponse(content="The tool returned hello."),
            ]
        )

        agent = Agent(client, provider)
        agent.connect()

        result = agent.run("Echo hello.")

        self.assertEqual(result, "The tool returned hello.")
        self.assertEqual(
            client.tool_calls,
            [
                (
                    "echo",
                    {
                        "text": "hello",
                    },
                )
            ],
        )
        self.assertEqual(len(provider.calls), 2)

        second_messages = provider.calls[1]["messages"]

        self.assertEqual(second_messages[0]["role"], "user")
        self.assertEqual(second_messages[1]["role"], "assistant")
        self.assertEqual(
            second_messages[1]["tool_calls"][0]["function"]["name"],
            "echo",
        )

        # The tool result follows the assistant tool call.
        self.assertEqual(second_messages[2]["role"], "tool")
        self.assertEqual(second_messages[2]["tool_call_id"], "call_1")
        self.assertEqual(second_messages[2]["name"], "echo")
        self.assertEqual(second_messages[2]["content"], "hello")

    def test_run_preserves_tool_call_metadata(self):
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="inspect_project",
                            arguments={"path": "."},
                            id="call_1",
                            metadata={
                                "google": {
                                    "thought_signature": "TEST_SIGNATURE",
                                }
                            },
                        )
                    ]
                ),
                ProviderResponse(content="done"),
            ]
        )
        client = FakeMCPClient()

        agent = Agent(client, provider)
        agent.connect()

        result = agent.run("Inspect this project.")

        self.assertEqual(result, "done")
        second_messages = provider.calls[1]["messages"]

        self.assertEqual(
            second_messages[1]["tool_calls"][0]["extra_content"],
            {
                "google": {
                    "thought_signature": "TEST_SIGNATURE",
                }
            },
        )

    def test_run_records_actual_tool_execution_trace(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="echo",
                            arguments={"text": "hello"},
                        )
                    ]
                ),
                ProviderResponse(content="Finished."),
            ]
        )

        agent = Agent(client, provider)
        agent.connect()

        result = agent.run("Echo hello.")

        self.assertEqual(result, "Finished.")
        self.assertEqual(
            agent.last_run_trace,
            [
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "echo",
                    "arguments": {"text": "hello"},
                    "success": True,
                    "result": "hello",
                }
            ],
        )

    def test_run_trace_records_tool_failure(self):
        class FailingClient(FakeMCPClient):
            def call_tool(self, name, arguments=None):
                raise RuntimeError("tool failed")

        client = FailingClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="echo",
                            arguments={"text": "hello"},
                        )
                    ]
                )
            ]
        )

        agent = Agent(client, provider)
        agent.connect()

        with self.assertRaises(RuntimeError):
            agent.run("Echo hello.")

        self.assertEqual(
            agent.last_run_trace,
            [
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "echo",
                    "arguments": {"text": "hello"},
                    "success": False,
                    "error": "tool failed",
                }
            ],
        )

    def test_run_can_execute_multiple_tools_in_one_response(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall("echo", {"text": "one"}),
                        ToolCall("echo", {"text": "two"}),
                    ]
                ),
                ProviderResponse(content="Finished."),
            ]
        )

        agent = Agent(client, provider)
        agent.connect()

        result = agent.run("Do both.")

        self.assertEqual(result, "Finished.")
        self.assertEqual(
            client.tool_calls,
            [
                ("echo", {"text": "one"}),
                ("echo", {"text": "two"}),
            ],
        )

    def test_run_requires_connection(self):
        client = FakeMCPClient()
        provider = FakeProvider([])

        agent = Agent(client, provider)

        with self.assertRaises(AgentError):
            agent.run("Do something.")

    def test_run_rejects_empty_task(self):
        client = FakeMCPClient()
        provider = FakeProvider([])

        agent = Agent(client, provider)

        with self.assertRaises(ValueError):
            agent.run("")

    def test_provider_empty_response_is_error(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(),
            ]
        )

        agent = Agent(client, provider)
        agent.connect()

        with self.assertRaises(AgentError):
            agent.run("Do something.")

    def test_conversation_history_persists_across_tasks_and_can_be_cleared(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(content="First answer."),
                ProviderResponse(content="Second answer."),
                ProviderResponse(content="Fresh conversation."),
            ]
        )
        agent = Agent(client, provider)
        agent.connect()

        self.assertEqual(agent.run("First task."), "First answer.")
        self.assertEqual(agent.run("Follow-up task."), "Second answer.")
        second_messages = provider.calls[1]["messages"]
        self.assertEqual(second_messages[0]["content"], "First task.")
        self.assertEqual(second_messages[1]["content"], "First answer.")
        self.assertEqual(second_messages[2]["content"], "Follow-up task.")

        agent.clear_history()
        self.assertEqual(agent.run("Start over."), "Fresh conversation.")
        third_messages = provider.calls[2]["messages"]
        self.assertEqual(len(third_messages), 2)
        self.assertEqual(third_messages[0]["content"], "Start over.")
        self.assertEqual(third_messages[1]["content"], "Fresh conversation.")

    def test_total_tool_call_limit_applies_within_one_response(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall("echo", {"text": "one"}),
                        ToolCall("echo", {"text": "two"}),
                    ]
                )
            ]
        )
        agent = Agent(client, provider, max_tool_calls=1)
        agent.connect()

        with self.assertRaisesRegex(AgentError, "maximum number of tool calls"):
            agent.run("Call too many tools.")
        self.assertEqual(len(client.tool_calls), 1)
        self.assertEqual(len(agent.last_run_trace), 1)

    def test_iteration_limit(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall("echo", {"text": "loop"})
                    ]
                ),
                ProviderResponse(
                    tool_calls=[
                        ToolCall("echo", {"text": "loop"})
                    ]
                ),
            ]
        )

        agent = Agent(
            client,
            provider,
            max_iterations=2,
        )
        agent.connect()

        with self.assertRaises(AgentError):
            agent.run("Loop.")

        self.assertEqual(len(client.tool_calls), 2)


    def test_run_digest_blocks_git_mutations_and_deployments(self):
        class CommandClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "run_digest", "inputSchema": {"type": "object"}}]

        for command in ("git push origin main", "git -C . push origin main", "git commit -am done", "vercel --prod"):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as root:
                client = CommandClient()
                provider = FakeProvider(
                    [
                        ProviderResponse(
                            tool_calls=[ToolCall("run_digest", {"cmd": command})]
                        )
                    ]
                )
                agent = Agent(
                    client, provider, allowed_tools=["run_digest"], project_root=root
                )
                agent.connect()

                with self.assertRaisesRegex(AgentError, "separate approval workflow"):
                    agent.run("Run a release command.")
                self.assertEqual(client.tool_calls, [])

    def test_run_digest_blocks_secret_file_reads(self):
        class CommandClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "run_digest", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = CommandClient()
            provider = FakeProvider(
                [ProviderResponse(tool_calls=[ToolCall("run_digest", {"cmd": "cat src/.env"})])]
            )
            agent = Agent(client, provider, allowed_tools=["run_digest"], project_root=root)
            agent.connect()

            with self.assertRaisesRegex(AgentError, "secret paths"):
                agent.run("Read a secret file.")
            self.assertEqual(client.tool_calls, [])

    def test_run_digest_blocks_absolute_paths_outside_project(self):
        class CommandClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "run_digest", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = CommandClient()
            provider = FakeProvider(
                [
                    ProviderResponse(
                        tool_calls=[
                            ToolCall(
                                "run_digest",
                                {"cmd": "python -c \"open('/etc/passwd').read()\""},
                            )
                        ]
                    )
                ]
            )
            agent = Agent(client, provider, allowed_tools=["run_digest"], project_root=root)
            agent.connect()

            with self.assertRaisesRegex(AgentError, "outside the configured project root"):
                agent.run("Read a system file.")
            self.assertEqual(client.tool_calls, [])

    def test_run_digest_blocks_shell_composition_and_expansion(self):
        class CommandClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "run_digest", "inputSchema": {"type": "object"}}]

        commands = (
            "cat .env; echo done",
            'cat "$(printf /etc/passwd)"',
            "printf safe > /tmp/agent-output",
            "printf safe | tee output.txt",
        )
        for command in commands:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as root:
                client = CommandClient()
                provider = FakeProvider(
                    [ProviderResponse(tool_calls=[ToolCall("run_digest", {"cmd": command})])]
                )
                agent = Agent(client, provider, allowed_tools=["run_digest"], project_root=root)
                agent.connect()

                with self.assertRaisesRegex(AgentError, "Shell control syntax"):
                    agent.run("Run a composed shell command.")
                self.assertEqual(client.tool_calls, [])

    def test_run_digest_uses_project_root_for_safe_commands(self):
        class CommandClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "run_digest", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = CommandClient()
            provider = FakeProvider(
                [
                    ProviderResponse(tool_calls=[ToolCall("run_digest", {"cmd": "npm test"})]),
                    ProviderResponse(content="Tests completed."),
                ]
            )
            agent = Agent(client, provider, allowed_tools=["run_digest"], project_root=root)
            agent.connect()

            self.assertEqual(agent.run("Run the tests."), "Tests completed.")
            self.assertEqual(client.tool_calls[0][1]["cwd"], root)

    def test_model_cannot_self_approve_risky_command(self):
        class CommandClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "run_digest", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = CommandClient()
            provider = FakeProvider(
                [
                    ProviderResponse(
                        tool_calls=[
                            ToolCall(
                                "run_digest",
                                {"cmd": "rm -rf build", "confirmed": True},
                            )
                        ]
                    )
                ]
            )
            agent = Agent(
                client,
                provider,
                allowed_tools=["run_digest"],
                project_root=root,
            )
            agent.connect()

            with self.assertRaisesRegex(AgentError, "cannot self-approve"):
                agent.run("Run a risky command.")
            self.assertEqual(client.tool_calls, [])

    def test_project_profile_defaults_to_configured_root(self):
        class SmartClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "smart", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = SmartClient()
            provider = FakeProvider(
                [
                    ProviderResponse(
                        tool_calls=[ToolCall("smart", {"tool": "project_profile"})]
                    ),
                    ProviderResponse(content="Profile inspected."),
                ]
            )
            agent = Agent(
                client,
                provider,
                allowed_tools=["smart"],
                allowed_smart_tools=["project_profile"],
                project_root=root,
            )
            agent.connect()

            self.assertEqual(agent.run("Profile this project."), "Profile inspected.")
            self.assertEqual(client.tool_calls[0][1]["params"]["path"], root)

    def test_filesystem_root_is_not_an_allowed_project_root(self):
        with self.assertRaisesRegex(ValueError, "filesystem root"):
            Agent(FakeMCPClient(), FakeProvider([]), project_root=os.path.sep)

    def test_project_root_blocks_reads_outside_project(self):
        class ReadClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "read", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = ReadClient()
            provider = FakeProvider(
                [ProviderResponse(tool_calls=[ToolCall("read", {"path": "../outside.txt"})])]
            )
            agent = Agent(client, provider, allowed_tools=["read"], project_root=root)
            agent.connect()

            with self.assertRaisesRegex(AgentError, "outside the configured project root"):
                agent.run("Read outside the project.")
            self.assertEqual(client.tool_calls, [])

    def test_project_root_blocks_secret_files(self):
        class ReadClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "read", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = ReadClient()
            provider = FakeProvider(
                [ProviderResponse(tool_calls=[ToolCall("read", {"path": ".env"})])]
            )
            agent = Agent(client, provider, allowed_tools=["read"], project_root=root)
            agent.connect()

            with self.assertRaisesRegex(AgentError, "sensitive path"):
                agent.run("Read the environment file.")
            self.assertEqual(client.tool_calls, [])

    def test_safe_mode_blocks_content_wide_file_search(self):
        class SmartClient(FakeMCPClient):
            def list_tools(self):
                return [{"name": "smart", "inputSchema": {"type": "object"}}]

        with tempfile.TemporaryDirectory() as root:
            client = SmartClient()
            provider = FakeProvider(
                [
                    ProviderResponse(
                        tool_calls=[
                            ToolCall(
                                "smart",
                                {
                                    "tool": "file_find",
                                    "params": {"path": root, "kind": "content", "query": "token"},
                                },
                            )
                        ]
                    )
                ]
            )
            agent = Agent(
                client,
                provider,
                allowed_tools=["smart"],
                allowed_smart_tools=["file_find"],
                project_root=root,
            )
            agent.connect()

            with self.assertRaisesRegex(AgentError, "Content-wide file search"):
                agent.run("Search every file for a token.")
            self.assertEqual(client.tool_calls, [])

    def test_disallowed_nested_smart_tool_is_rejected(self):
        class SmartClient(FakeMCPClient):
            def list_tools(self):
                return [
                    {
                        "name": "smart",
                        "description": "Dispatch a smart tool.",
                        "inputSchema": {"type": "object"},
                    }
                ]

        client = SmartClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            "smart",
                            {"tool": "file_edit", "params": {"path": "x"}},
                        )
                    ]
                )
            ]
        )
        agent = Agent(
            client,
            provider,
            allowed_tools=["smart"],
            allowed_smart_tools=["project_profile", "file_find"],
        )

        agent.connect()
        with self.assertRaises(AgentError):
            agent.run("Attempt a write through smart.")
        self.assertEqual(client.tool_calls, [])

    def test_fallback_tool_call_ids_are_unique_across_iterations(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(tool_calls=[ToolCall("echo", {"text": "one"})]),
                ProviderResponse(tool_calls=[ToolCall("echo", {"text": "two"})]),
                ProviderResponse(content="Finished."),
            ]
        )
        agent = Agent(client, provider)
        agent.connect()

        self.assertEqual(agent.run("Run two steps."), "Finished.")
        first_id = provider.calls[1]["messages"][1]["tool_calls"][0]["id"]
        assistant_messages = [
            message for message in provider.calls[2]["messages"]
            if message.get("tool_calls")
        ]
        second_id = assistant_messages[-1]["tool_calls"][0]["id"]
        self.assertNotEqual(first_id, second_id)

    def test_allowed_tools_filters_discovery(self):
        client = FakeMCPClient()
        provider = FakeProvider([ProviderResponse(content="No tools needed.")])

        agent = Agent(client, provider, allowed_tools=[])

        agent.connect()
        self.assertEqual(agent.tools, [])
        self.assertEqual(agent.run("Hello."), "No tools needed.")
        self.assertEqual(provider.calls[0]["tools"], [])

    def test_mcp_error_result_is_recorded_as_failed_tool_call(self):
        class ErrorClient(FakeMCPClient):
            def call_tool(self, name, arguments=None):
                self.tool_calls.append((name, arguments or {}))
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "permission denied"}],
                }

        client = ErrorClient()
        provider = FakeProvider(
            [
                ProviderResponse(tool_calls=[ToolCall("echo", {"text": "x"})]),
                ProviderResponse(content="I cannot perform that action."),
            ]
        )
        agent = Agent(client, provider)
        agent.connect()

        self.assertEqual(agent.run("Try a tool."), "I cannot perform that action.")
        self.assertFalse(agent.last_run_trace[0]["success"])
        self.assertEqual(agent.last_run_trace[0]["error"], "permission denied")

    def test_disallowed_tool_call_is_rejected_before_mcp_invocation(self):
        client = FakeMCPClient()
        provider = FakeProvider(
            [
                ProviderResponse(
                    tool_calls=[ToolCall("echo", {"text": "blocked"})]
                )
            ]
        )
        agent = Agent(client, provider, allowed_tools=["read"])

        agent.connect()
        with self.assertRaises(AgentError):
            agent.run("Try to call a disallowed tool.")

        self.assertEqual(client.tool_calls, [])
        self.assertFalse(agent.last_run_trace[0]["success"])


if __name__ == "__main__":
    unittest.main()
