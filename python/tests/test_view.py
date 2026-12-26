"""The neo2p-view command (neo2p/_view.py): which program it starts, and what it says when the package has none.

    python -m unittest discover -s python/tests -p "test_view.py"
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neo2p import _view  # noqa: E402


class ViewTests(unittest.TestCase):
    def test_no_program_inside(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(_view, "__file__", str(Path(tmp) / "_view.py")):
            self.assertIsNone(_view.view_path())
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                self.assertEqual(_view.main(["recording.tif"]), 1)
            self.assertIn("no window program", said.getvalue())
            self.assertIn("https://github.com/rysk-t/neo2p/releases", said.getvalue())

    def test_the_program_inside_gets_the_arguments(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(_view, "__file__", str(Path(tmp) / "_view.py")):
            name = "neo2p-view.exe" if os.name == "nt" else "neo2p-view.app/Contents/MacOS/neo2p-view"
            program = Path(tmp).resolve() / "bin" / name
            program.parent.mkdir(parents=True)
            program.write_bytes(b"")
            self.assertEqual(_view.view_path(), program)
            args = ["--post", "out/detection_history/a run", "--screenshot", "shot.png"]
            if os.name == "nt":
                with mock.patch.object(_view.subprocess, "call", return_value=3) as call:
                    self.assertEqual(_view.main(args), 3)
                call.assert_called_once_with([os.fspath(program), *args])
            else:
                with mock.patch.object(_view.os, "execv") as execv:
                    _view.main(args)
                execv.assert_called_once_with(program, [os.fspath(program), *args])


if __name__ == "__main__":
    unittest.main()
