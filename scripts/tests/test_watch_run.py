"""Tests for scripts/watch_run.sh with stand-ins for ssh (runs the command locally), systemctl, nvidia-smi and
sleep, over a run dir in a temp folder. Covers both backends' startup markers and the done/failed states.

Run: python3 -m unittest discover -s scripts/tests -v
"""
import os
import subprocess
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "watch_run.sh")
NAME = "r18-i46-cos4f-lr1e-4-seed7-1456-adapter-ds-v0.3"
STUBS = {
    "ssh": '#!/bin/sh\nshift\nexec sh -c "$*"\n',
    "systemctl": '#!/bin/sh\n[ "$FAKE_UNIT" = active ]\n',
    "nvidia-smi": "#!/bin/sh\necho '40000 MiB'\n",
    "sleep": "#!/bin/sh\nexit 0\n",
}


class WatchRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.bin = os.path.join(self.tmp.name, "bin")
        os.makedirs(self.bin)
        for name, text in STUBS.items():
            path = os.path.join(self.bin, name)
            with open(path, "w") as fh:
                fh.write(text)
            os.chmod(path, 0o755)
        self.run_dir = os.path.join(self.tmp.name, "runs", NAME)
        os.makedirs(self.run_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def files(self, log="", job=True, marker=None):
        with open(os.path.join(self.run_dir, "run.log"), "w") as fh:
            fh.write(log)
        if job:
            open(os.path.join(self.run_dir, "job.yaml"), "w").close()
        if marker:
            open(os.path.join(self.run_dir, marker), "w").close()

    def watch(self, mode, unit="active", backend=None):
        env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", FAKE_UNIT=unit)
        argv = ["bash", SCRIPT, mode, "host", self.run_dir, "i46-r18"] + ([backend] if backend else [])
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout

    TRAIN = f"=== 2026-12-16T20:00:00+00:00 start {NAME} job=x\n=== 2026-12-16T20:00:01+00:00 train {NAME}\n"

    def test_ai_toolkit_startup_needs_marker_and_ten_steps(self):
        self.files(self.TRAIN + f"caching latents\r{NAME}:   1%|▏    | 12/1651 [00:40<1:31:00,  3.3s/it, lr: 1.0e-04]")
        rc, out = self.watch("startup")
        self.assertEqual(rc, 0, out)
        self.assertIn("training running (ai_toolkit)", out)

    def test_ai_toolkit_saving_line_confirms(self):
        self.files(self.TRAIN + "\nSaving at step 20\n")
        self.assertEqual(self.watch("startup")[0], 0)

    def test_ai_toolkit_too_early_times_out(self):
        self.files(self.TRAIN + f"{NAME}:   0%|      | 9/1651 [00:30<1:31:00]")
        rc, out = self.watch("startup")
        self.assertEqual(rc, 2, out)

    def test_ai_toolkit_progress_without_train_marker_is_not_enough(self):
        self.files(f"{NAME}:   1%|▏    | 12/1651 [00:40<1:31:00]")
        self.assertEqual(self.watch("startup")[0], 2)

    def test_ai_toolkit_errors(self):
        for line in ("Error running job: CUDA out of memory", "Traceback (most recent call last):"):
            self.files(self.TRAIN + line + "\n")
            rc, out = self.watch("startup")
            self.assertEqual(rc, 1, (line, out))
            self.assertIn("error in log", out)

    def test_failed_file_and_stopped_unit(self):
        self.files(self.TRAIN, marker="FAILED")
        self.assertEqual(self.watch("startup")[0], 1)
        os.remove(os.path.join(self.run_dir, "FAILED"))
        self.assertEqual(self.watch("startup", unit="inactive")[0], 1)

    def test_done_mode(self):
        self.files(self.TRAIN, marker="DONE")
        rc, out = self.watch("done")
        self.assertEqual(rc, 0, out)
        self.assertIn("state=done", out)
        os.remove(os.path.join(self.run_dir, "DONE"))
        rc, out = self.watch("done", unit="inactive")  # unit gone without DONE: failed
        self.assertEqual(rc, 1, out)
        self.assertIn("state=stopped", out)
        open(os.path.join(self.run_dir, "FAILED"), "w").close()
        self.assertEqual(self.watch("done")[0], 1)

    def test_musubi_mode_unchanged(self):
        self.files("steps:  1%| | 25/1650 [01:00<1:00:00, avr_loss=0.1]", job=False)
        rc, out = self.watch("startup")
        self.assertEqual(rc, 0, out)
        self.assertIn("(musubi)", out)
        self.files("steps:  0%| | 5/1650 [00:10<1:00:00, avr_loss=0.1]", job=False)
        self.assertEqual(self.watch("startup", backend="musubi")[0], 2)


if __name__ == "__main__":
    unittest.main()
