"""Offline measurement contract and benchmark regressions."""
import contextlib
import hashlib
from pathlib import Path
import tempfile
import io
import json
import subprocess
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import bench_decide as bench
import scorecard


class Scorecard(unittest.TestCase):
    def setUp(self):
        case = dict(protocol_sha256="f" * 64, n=8)
        self.p = dict(version="redeye-scorecard-1", suites=dict(cpu=dict(case, limits=dict(
            accuracy=dict(min=.8, max=1), p95_ms=dict(min=0, max=300)))))
        self.kit = "c" * 64
        self.c = dict(version=self.p["version"], kit_sha256=self.kit, suites=dict(cpu=dict(
            case, metrics=dict(accuracy=.8, p95_ms=300))))

    def test_boundary_and_regression(self):
        self.assertEqual(scorecard.check(self.p, self.c, self.kit)["verdict"], "PASS")
        self.c["suites"]["cpu"]["metrics"].update(accuracy=.79, p95_ms=301)
        result = scorecard.check(self.p, self.c, self.kit)
        self.assertEqual(result["verdict"], "HOLD")
        self.assertEqual(result["failures"], ["cpu.accuracy", "cpu.p95_ms"])

    def test_cli_holds_missing_reports_and_changed_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            policy, candidate = (Path(directory) / name for name in ("policy", "candidate"))
            policy.write_text(json.dumps(self.p))
            pin = hashlib.sha256(policy.read_bytes()).hexdigest()
            argv = ["scorecard", "--kit-sha256", self.kit, "--policy", str(policy),
                    "--policy-sha256", pin, "--candidate", str(candidate)]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(scorecard.main(), 2)
                candidate.write_text(json.dumps(self.c))
                self.assertEqual(scorecard.main(), 0)
                self.c["suites"]["cpu"]["metrics"]["accuracy"] = .5
                candidate.write_text(json.dumps(self.c))
                self.assertEqual(scorecard.main(), 1)
                policy.write_text(policy.read_text() + " ")
                self.assertEqual(scorecard.main(), 2)

    def test_incompatible(self):
        for key, bad in [("n", 7), ("n", True), ("protocol_sha256", "b" * 64), ("metrics", {}),
                         ("metrics", {"accuracy": .8}), ("metrics", {"accuracy": True, "p95_ms": 3}),
                         ("metrics", {"accuracy": float("nan"), "p95_ms": 1})]:
            c = deepcopy(self.c)
            c["suites"]["cpu"][key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                scorecard.check(self.p, c, self.kit)
        with self.assertRaises(ValueError):
            scorecard.check(self.p, self.c, "e" * 64)
        with self.assertRaises(ValueError):
            scorecard.unique([("a", 1), ("a", 2)])
        self.c["suites"].clear()
        with self.assertRaises(ValueError):
            scorecard.check(self.p, self.c, self.kit)


class Bench(unittest.TestCase):
    def call(self, **kwargs):
        return bench.run_question_set("redeye", "kit", None, task=None, payload="x",
                                      questions=[], temperature=None, abstain_below=None,
                                      min_margin=None, threads=1, **kwargs)

    @patch.object(subprocess, "run")
    def test_socket_selects_resident_unless_explicitly_off(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, '{"daemon":false}')
        self.call()
        self.assertNotIn("--daemon", run.call_args.args[0])
        with self.assertRaises(RuntimeError):
            self.call(socket="/fixture")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--daemon")+1], "require")
        self.call(socket="/fixture", daemon="off")
        self.assertNotIn("--daemon", run.call_args.args[0])
        run.return_value = subprocess.CompletedProcess([], 0, '{"daemon":true}')
        self.assertTrue(self.call(socket="/fixture")["daemon"])

    @patch.object(bench, "run_question_set")
    def test_early_mismatch_survives_later_success(self, run):
        args = SimpleNamespace(questions_json=None, task=None, payload_file=None, kit="kit",
                               deep_kit=None, daemon="off", socket=None, threads=2, deep_socket=None,
                               temperature=None, abstain_below=None, min_margin=None,
                               bench_iters=2, redeye_bin="redeye")
        def answers(*_, questions, **kwargs):
            bits = "3f800000" if run.call_count == 2 else "00000000"
            rows = [dict(id=q["id"], winner="a", confidence=.5,
                         options=[dict(label=o, bits_hex=bits) for o in q["options"]])
                    for q in questions]
            return dict(infer_ms=1, questions=rows)
        run.side_effect = answers
        self.assertFalse(bench.run_multi_question_benchmark(args)["zero_ulp_non_interference_exact"])

    @patch.object(bench, "run_case")
    def test_clarification_after_reordering(self, run):
        row = dict(options=["use_tool", "answer", "request_for_info: ask for date"],
                   target_index=2, should_abstain=True, id="fixture")
        reply = dict(confidence=.9, winner_index=2,
                     options=[dict(bits_hex="00000000", logit=0)] * 3)
        run.return_value = dict(infer_ms=1, questions=[reply])
        buf = io.StringIO()
        with patch.object(bench, "build_builtin_smoke_when2call", return_value=[row]), \
             patch("sys.argv", ["bench", "--kit", "kit"]), contextlib.redirect_stdout(buf):
            bench.main()
        self.assertEqual(json.loads(buf.getvalue())["abstain_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
