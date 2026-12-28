import importlib.util
import io
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "termux_mcp_build_deb",
    ROOT / "scripts" / "build_deb.py",
)
BUILD_DEB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD_DEB)


class AgentDebPackagingTests(unittest.TestCase):
    def test_deb_contains_parent_directories_for_installed_modules(self):
        data_tar, _ = BUILD_DEB.make_data_tar()
        with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:") as archive:
            names = {member.name for member in archive.getmembers() if member.isdir()}
        self.assertIn("./data/data/com.termux/files/usr/lib", names)
        self.assertIn("./data/data/com.termux/files/usr/lib/termux-mcp", names)
        self.assertIn("./data/data/com.termux/files/usr/lib/termux-mcp/termux_mcp", names)

    def test_deb_contains_termux_agent_launcher(self):
        data_tar, _ = BUILD_DEB.make_data_tar()
        with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:") as archive:
            launcher = archive.extractfile("./data/data/com.termux/files/usr/bin/termux-agent")
            self.assertIsNotNone(launcher)
            content = launcher.read().decode("utf-8")
            self.assertIn("python -m termux_mcp.agent", content)

    def test_deb_contains_tmx_launcher(self):
        data_tar, _ = BUILD_DEB.make_data_tar()
        with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:") as archive:
            launcher = archive.extractfile("./data/data/com.termux/files/usr/bin/tmx")
            self.assertIsNotNone(launcher)
            content = launcher.read().decode("utf-8")
            self.assertIn("tmx_main", content)

    def test_deb_contains_tmx_launcher(self):
        data_tar, _ = BUILD_DEB.make_data_tar()
        with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:") as archive:
            launcher = archive.extractfile("./data/data/com.termux/files/usr/bin/tmx")
            self.assertIsNotNone(launcher)
            self.assertIn("tmx_main", launcher.read().decode("utf-8"))

    def test_deb_contains_native_mcp_launcher(self):
        data_tar, _ = BUILD_DEB.make_data_tar()
        with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:") as archive:
            launcher = archive.extractfile("./data/data/com.termux/files/usr/bin/termux-native-mcp")
            self.assertIsNotNone(launcher)
            content = launcher.read().decode("utf-8")
            self.assertIn("python -m termux_mcp.mcp_main", content)

    def test_native_mcp_module_launcher_displays_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "termux_mcp.mcp_main", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("termux-native-mcp", result.stdout)

    def test_agent_module_launcher_displays_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "termux_mcp.agent", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True, errors="replace",
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("termux-agent", result.stdout)

    def test_agent_module_has_python_module_entry_point(self):
        self.assertTrue((ROOT / "termux_mcp" / "agent" / "__main__.py").is_file())


if __name__ == "__main__":
    unittest.main()
