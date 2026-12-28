import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from termux_mcp.agent.journal import WorkJournal
from termux_mcp.agent.cli import render_report, tmx_main


class WorkJournalTests(unittest.TestCase):
    def test_records_success_failure_and_running_tasks_per_project(self):
        with tempfile.TemporaryDirectory() as temp:
            db = str(Path(temp) / "journal.sqlite3")
            project = str(Path(temp) / "project")
            other = str(Path(temp) / "other")
            Path(project).mkdir()
            Path(other).mkdir()
            journal = WorkJournal(db)

            session = journal.start_session(project)
            successful = journal.start_task(session, project, "Inspect README")
            journal.finish_task(
                successful,
                status="success",
                output="README inspected",
                trace=[
                    {
                        "name": "read",
                        "success": True,
                        "arguments": {"path": ".env"},
                        "result": "must not be stored",
                    }
                ],
            )
            failed = journal.start_task(session, project, "Run tests")
            journal.finish_task(failed, status="failed", error="AssertionError")
            running = journal.start_task(session, project, "Long task")
            journal.finish_session(session)

            rows = journal.recent_tasks(project)
            self.assertEqual([row["status"] for row in rows],
                             ["running", "failed", "success"])
            self.assertEqual(rows[2]["output"], "README inspected")
            self.assertEqual(rows[2]["tool_trace"], [
                {"name": "read", "success": True, "error": None}
            ])
            self.assertEqual(journal.recent_tasks(other), [])

            self.assertEqual(rows[2]["tool_trace"][0]["name"], "read")
            self.assertNotIn("must not be stored", json.dumps(rows))

    def test_concurrent_startup_serializes_schema_initialization(self):
        with tempfile.TemporaryDirectory() as temp:
            db = str(Path(temp) / "journal.sqlite3")
            barrier = __import__("threading").Barrier(8)

            def start_session(_):
                barrier.wait()
                return WorkJournal(db).start_session(temp)

            with ThreadPoolExecutor(max_workers=8) as pool:
                sessions = list(pool.map(start_session, range(8)))

            self.assertEqual(len(set(sessions)), 8)
            self.assertEqual(len(WorkJournal(db).recent_tasks(temp)), 0)

    def test_report_read_does_not_require_writer_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            db = str(Path(temp) / "journal.sqlite3")
            journal = WorkJournal(db)
            journal.start_session(temp)

            # A concurrent writer may hold SQLite's RESERVED lock. A report
            # performs only SELECTs and must remain available in that case.
            blocker = sqlite3.connect(db, timeout=1)
            try:
                blocker.execute("BEGIN IMMEDIATE")
                self.assertEqual(journal.recent_tasks(temp), [])
            finally:
                blocker.rollback()
                blocker.close()

    def test_concurrent_writes_and_report_reads_remain_consistent(self):
        with tempfile.TemporaryDirectory() as temp:
            db = str(Path(temp) / "journal.sqlite3")
            project = str(Path(temp) / "project")
            Path(project).mkdir()
            setup = WorkJournal(db)
            sessions = [
                setup.start_session(project)
                for _ in range(4)
            ]
            barrier = __import__("threading").Barrier(7)
            failures = []
            failure_lock = __import__("threading").Lock()

            def record_failure(exc):
                with failure_lock:
                    failures.append(repr(exc))

            def writer(session_id, worker):
                journal = WorkJournal(db)
                try:
                    barrier.wait()
                    for index in range(20):
                        task = journal.start_task(
                            session_id, project, f"writer-{worker}-task-{index}"
                        )
                        journal.finish_task(
                            task,
                            status="success",
                            output=f"completed-{worker}-{index}",
                        )
                except Exception as exc:
                    record_failure(exc)

            def reader():
                journal = WorkJournal(db)
                try:
                    barrier.wait()
                    for _ in range(80):
                        rows = journal.recent_tasks(project, limit=100)
                        self.assertLessEqual(len(rows), 80)
                except Exception as exc:
                    record_failure(exc)

            with ThreadPoolExecutor(max_workers=7) as pool:
                futures = [
                    pool.submit(writer, session_id, worker)
                    for worker, session_id in enumerate(sessions)
                ]
                futures.extend(pool.submit(reader) for _ in range(3))
                for future in futures:
                    future.result(timeout=60)

            self.assertEqual(failures, [])
            rows = WorkJournal(db).recent_tasks(project, limit=100)
            self.assertEqual(len(rows), 80)
            self.assertTrue(all(row["status"] == "success" for row in rows))
            self.assertEqual(
                len({row["task"] for row in rows}),
                80,
            )

    def test_rejects_unknown_task_status(self):
        with tempfile.TemporaryDirectory() as temp:
            journal = WorkJournal(str(Path(temp) / "journal.sqlite3"))
            session = journal.start_session(temp)
            task = journal.start_task(session, temp, "Do work")
            with self.assertRaises(ValueError):
                journal.finish_task(task, status="maybe")


class TmxReportTests(unittest.TestCase):
    def test_report_works_without_llm_and_includes_recorded_tasks(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp) / "project"
            project.mkdir()
            db = str(Path(temp) / "journal.sqlite3")
            with patch.dict(os.environ, {"TERMUX_AGENT_JOURNAL": db}):
                journal = WorkJournal()
                session = journal.start_session(str(project))
                task = journal.start_task(session, str(project), "Check README")
                journal.finish_task(task, status="success", output="Verified README")
                journal.finish_session(session)

                report = render_report(str(project))
            self.assertIn("TMX WORK REPORT", report)
            self.assertIn("Check README", report)
            self.assertIn("Verified README", report)

    def test_tmx_natural_language_routes_to_local_report(self):
        with patch("termux_mcp.agent.cli.main", return_value=0) as mocked:
            self.assertEqual(tmx_main(["how", "did", "the", "work", "go?"]), 0)
            mocked.assert_called_once_with(["--report"])


if __name__ == "__main__":
    unittest.main()
