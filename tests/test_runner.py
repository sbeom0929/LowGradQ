import contextlib
import io
import tempfile
from pathlib import Path
import unittest

from lowgradq.checkpoints import read_checkpoint, save_checkpoint
from lowgradq.train import main


class RunnerTests(unittest.TestCase):
    def test_save_resume_and_no_overwrite(self):
        config = Path(__file__).resolve().parents[1] / "cifar10/configs/resnet20.json"
        base = ["--config", str(config), "--smoke", "--workers", "0", "--threads", "2"]
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            first, second = Path(temp) / "first", Path(temp) / "second"
            main(base + ["--output", str(first)])
            payload = read_checkpoint(first / "last.pt")
            self.assertEqual(payload["epoch"], 1)
            self.assertTrue(payload["optimizer"]["state"])
            self.assertTrue(payload["smoke"])
            # Resume checkpoints written before descriptive config notes changed.
            payload["config"]["provenance_note"] = "Earlier configuration metadata"
            save_checkpoint(first / "last.pt", payload)
            main(base + ["--resume", str(first / "last.pt"), "--output", str(second)])
            resumed = read_checkpoint(second / "last.pt")
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(resumed["scheduler"]["last_epoch"], 2)
            self.assertTrue((second / "metrics.jsonl").is_file())
            with self.assertRaises(FileExistsError):
                main(base + ["--output", str(first)])
            with self.assertRaises(ValueError):
                main(base + ["--resume", str(first / "last.pt"), "--bits", "6"])
            result = main(base + ["--weights", str(first / "last.pt"), "--evaluate"])
            self.assertEqual(result["evaluation"]["samples"], 2)


if __name__ == "__main__":
    unittest.main()
