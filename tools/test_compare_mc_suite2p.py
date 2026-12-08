"""Regression test for selecting the table that produced a registered movie."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compare_mc_suite2p import read_neo2p_shifts


class MotionProvenanceTest(unittest.TestCase):
    def test_current_ops_not_root_alias(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            first = root / "recording_motion.json"
            current = root / "_run_artifacts" / "run2" / first.name
            current.parent.mkdir(parents=True)

            def table(n, path, x):
                return {"t": n, "z": 1, "planes": [
                    {"plane": path, "frames": [[x, 0]] * n}]}

            first.write_text(json.dumps(table(4, 0, 1.0)), encoding="utf-8")
            current.write_text(json.dumps(table(3, 1, 0.2537)), encoding="utf-8")
            ops = {"nframes": 3, "path": 1, "channel": 0,
                   "motion_file": str(current)}
            np.testing.assert_array_equal(read_neo2p_shifts(root, ops),
                                          [[0.2537, 0]] * 3)
            ops["motion_file"] = str(current.relative_to(root))
            np.testing.assert_array_equal(read_neo2p_shifts(root, ops),
                                          [[0.2537, 0]] * 3)
            for wrong in ({"nframes": 4}, {"path": 0}):
                with self.assertRaises(ValueError):
                    read_neo2p_shifts(root, dict(ops, **wrong))
            with self.assertRaises(FileNotFoundError):
                read_neo2p_shifts(root, dict(ops, motion_file="missing.json"))
            np.testing.assert_array_equal(
                read_neo2p_shifts(root, {"nframes": 4, "path": 0}),
                [[1, 0]] * 4)


if __name__ == "__main__":
    unittest.main()
