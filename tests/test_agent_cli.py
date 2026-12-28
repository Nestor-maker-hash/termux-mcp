import unittest

from termux_mcp.agent.cli import (
    READ_ONLY_SMART_TOOLS,
    READ_ONLY_TOOLS,
    WRITE_ENABLED_SMART_TOOLS,
    WRITE_ENABLED_TOOLS,
    build_parser,
)


class AgentCLITests(unittest.TestCase):
    def test_no_task_selects_interactive_mode(self):
        args = build_parser().parse_args([])
        self.assertIsNone(args.task)

    def test_write_access_is_opt_in(self):
        args = build_parser().parse_args(["Inspect the current project."])
        self.assertFalse(args.allow_write)
        self.assertEqual(args.max_tool_calls, 40)

    def test_report_mode_does_not_require_a_task(self):
        args = build_parser().parse_args(["--report", "--report-limit", "5"])
        self.assertTrue(args.report)
        self.assertEqual(args.report_limit, 5)

    def test_default_allowlist_exposes_only_read_only_smart_tools(self):
        self.assertIn("smart", READ_ONLY_TOOLS)
        self.assertIn("tool_search", READ_ONLY_TOOLS)
        self.assertIn("project_profile", READ_ONLY_SMART_TOOLS)
        self.assertIn("file_find", READ_ONLY_SMART_TOOLS)
        self.assertNotIn("file_edit", READ_ONLY_SMART_TOOLS)
        self.assertNotIn("project_run", READ_ONLY_SMART_TOOLS)
        self.assertIn("file_edit", WRITE_ENABLED_SMART_TOOLS)
        self.assertIn("run_digest", WRITE_ENABLED_TOOLS)
        self.assertIn("out_read", WRITE_ENABLED_TOOLS)
        self.assertNotIn("out_read", READ_ONLY_TOOLS)
        self.assertNotIn("delete", WRITE_ENABLED_TOOLS)
        self.assertNotIn("git_commit", WRITE_ENABLED_SMART_TOOLS)

    def test_operator_can_explicitly_enable_write_tools(self):
        args = build_parser().parse_args(["--allow-write", "Fix the bug."])
        self.assertTrue(args.allow_write)


if __name__ == "__main__":
    unittest.main()
