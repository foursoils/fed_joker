import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import ours, monitor
from fedlara.storage import read_json, snapshots
from fedlara.core.config import Runtime


class TrainingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "trial"
        self.out.mkdir()
        self.task = Mock()
        self.server = SimpleNamespace(completed_rounds=3)
        self.cfg = dict(
            rounds=3,
            clients=5,
            per_round=12,
            affected=1,
            accumulate=4,
            batch=1,
            eval_batch=7,
            paired_per_round=1,
        )
        self.meta = dict(config=self.cfg, policy={"sensitive_fraction": 0.1})
        ours.save(self.out / "run.json", self.meta)

    def run_trial(self):
        ours.run_training(
            self.task,
            Mock(),
            self.server,
            [],
            [],
            [],
            self.out,
            self.meta,
            Runtime(workers=2, gpus=1, eval_batch=7),
        )

    def test_last_checkpoint_only_validates(self):
        with patch("scripts.parallel_clients.pool") as pool, patch(
            "scripts.ours.evaluate", return_value={"n": 2}
        ) as evaluate, patch("scripts.ours.archive") as archive:
            self.run_trial()
            pool.assert_not_called()
            evaluate.assert_called_once_with(self.task, [], self.out, "validation", 7)
            self.assertEqual(read_json(self.out / "validation.json"), {"n": 2})
            archive.assert_called_once()
            self.run_trial()
            evaluate.assert_called_once()
            self.task.model.save_pretrained.assert_called_once()

    def test_verify_failure_closes_pool_and_preserves_checkpoint(self):
        self.server.completed_rounds = 1
        ours.save(self.out / "dev-00.json", {})
        with patch("scripts.parallel_clients.pool") as pool, patch(
            "scripts.verify_parallel.verify", side_effect=RuntimeError("check failed")
        ), self.assertRaisesRegex(RuntimeError, "check failed"):
            self.run_trial()
        pool.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        self.assertEqual(self.server.completed_rounds, 1)
        self.assertFalse((self.out / "validation.json").exists())

    def test_monitor_uses_config_and_latest_checkpoint(self):
        (self.out / "round-02.npz").touch()
        self.out.with_suffix(".log").write_text(
            "PID 1 workers 2\nParallel checks passed\nround-03 client 4 sample 12 loss 1 elapsed 1 s\n"
        )
        with patch("scripts.monitor.gpu"), patch(
            "scripts.monitor.psutil.pid_exists", return_value=True
        ):
            status = monitor.snapshot(self.out)
        self.assertEqual(status["step"], 3)
        self.assertEqual(status["clients"], [0, 0, 0, 0, 12])
        self.assertEqual(status["per_round"], 12)
        self.assertEqual(status["rounds"], 3)

    def test_execution_settings_stay_out_of_resume_config(self):
        args = SimpleNamespace(
            config=Path("configs/ours_4090_48g.toml"),
            policy=Path("configs/dual_sf01_asym.toml"),
            workers=10,
            gpus=2,
            parallel=False,
            parallel_eval_batch=32,
        )
        cfg, policy, runtime = Runtime.load(args)
        self.assertEqual(runtime, Runtime(10, 2, 32))
        self.assertNotIn("parallel_workers", cfg)
        self.assertEqual(policy["beta"], 0.15)
        args.workers = cfg["clients"] + 1
        with self.assertRaisesRegex(ValueError, "workers"):
            Runtime.load(args)

    def test_multiple_devices_and_numeric_checkpoint_order(self):
        with patch(
            "scripts.monitor.subprocess.check_output",
            return_value="95, 123, 49152, 60, 300\n88, 234, 49152, 55, 280\n",
        ):
            self.assertEqual([row[0] for row in monitor.gpu()], [95, 88])
        (self.out / "checkpoints").mkdir()
        (self.out / "round-99.npz").touch()
        (self.out / "checkpoints/round-100.npz").touch()
        self.assertEqual(snapshots(self.out)[-1].name, "round-100.npz")

    def test_completed_cli_rebuilds_archive_without_gpu(self):
        ours.save(self.out / "validation.json", {"n": 2})
        with patch("sys.argv", ["scripts.ours", str(self.out), "--resume"]), patch.object(
            Runtime, "load", return_value=(self.cfg, self.meta["policy"], Runtime(2, 1, 7))
        ), patch("scripts.ours.archive") as archive, patch("torch.cuda.device_count") as devices:
            (self.out / "round-02.npz").touch()
            with self.assertRaisesRegex(ValueError, "without the final checkpoint"):
                ours.main()
            (self.out / "round-03.npz").touch()
            ours.main()
            devices.assert_not_called()
            archive.assert_called_once_with(self.out)
