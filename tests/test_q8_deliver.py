"""Exercise delivery against the real HTTP/SSE service with a CPU-only token source."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen4_q8_deliver as delivery


class Tokens:
    eos_token_ids = ()
    previous = ""

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def new_state(self):
        return self

    def new_session(self, state):
        return self

    def reset(self):
        self.previous = ""

    def generate(self, ids, *state, cancel, on_token, ignore_eos, **kwargs):
        prompt = self.decode(ids)
        reused = 0
        if delivery.RECALL in prompt and self.previous and self.previous in prompt:
            reused = len(self.previous)
            answer = "ALPHA-91" if "ALPHA-91" in self.previous else "BETA-42"
        elif "Remember access code" in prompt:
            answer = "PRIVATE-OK"
        elif delivery.BLOCK in prompt:
            answer = "LUNA-27"
        elif delivery.ZH in prompt:
            answer = "月相变化"
        elif delivery.MATH in prompt:
            answer = "323"
        elif delivery.LONG in prompt:
            on_token(ord("P"))
            cancel.wait(.45 if ignore_eos else 2)
            answer = "Planets"
        else:
            raise ValueError("unexpected prompt")
        self.previous = prompt
        tokens = self.encode(answer)
        for token in tokens:
            on_token(token)
        return dict(tokens=tokens, stop_reason="eos", prefix_reused=bool(reused),
                    reused_tokens=reused)


def child(fault, argv):
    import qwen4_serve as serve
    args = serve.build_parser().parse_args(argv)
    serve.validate_args(args)
    number = int(args.ready_file.stem[-1])
    if number == 2 and fault == "crash":
        return 17
    runtime = dict(engine_mode=args.engine_mode, git_commit="a" * 40,
                   dll_sha256=delivery.cli.BRIDGE_SHA256[args.binary])
    if number == 2 and fault in ("git_commit", "dll_sha256"):
        runtime[fault] = "b" * len(runtime[fault])
    source = Tokens()
    serve.serve(serve.InferenceService(args, source, source, runtime=runtime))
    leaks = {"alpha": (1, "ALPHA-91"), "answer": (1, "answer=323"),
             "beta": (2, "BETA-42"), "fallback": (3, delivery.MATH)}
    if fault in leaks and leaks[fault][0] == number:
        with args.diag_log.open("a", encoding="utf8") as log:
            print(json.dumps({"nested": [leaks[fault][1]]}), file=log)
    return 23 if number == 2 and fault == "shutdown" else 0


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="q8 test ")
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "measure"

    @unittest.skipUnless(os.name == "nt", "Requires Windows PowerShell")
    def test_powershell_routes(self):
        script = r"""
function New-Item {}
function Export-Csv { process {} }
function nvidia-smi { $global:LASTEXITCODE = 0; '6000, 32, 40' }
function Get-CimInstance {
    [pscustomobject]@{AvailableMBytes=16384;CommitLimit=16GB;CommittedBytes=1GB}
}
function Test-Path($Path) { $false }
function git { $global:LASTEXITCODE = 0; 'C:\work space\repo\.git' }
function Resolve-Path($Path) {
    if ($Path -like '*/.venvs/q2-win/Scripts/python.exe') {
        [pscustomobject]@{Path=$Path}
    } else { Microsoft.PowerShell.Management\Resolve-Path $Path }
}
function Start-Process {
    param($FilePath,$ArgumentList,$WorkingDirectory,$WindowStyle,[switch]$PassThru,
          $RedirectStandardOutput,$RedirectStandardError)
    [Console]::WriteLine((ConvertTo-Json -Compress -InputObject $ArgumentList))
    throw 'captured'
}
foreach ($taskName in 'q6','q7','q8') {
    try {
        & ./scripts/qwen4_q2_trials.ps1 -Task $taskName -Run route -ExtraArgs @(
            '--model','C:\test path\','--config-dir','a\"b','--skip-q5')
    } catch { if ($_.Exception.Message -ne 'captured') { throw } }
}
exit 0
"""
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                cwd=delivery.cli.REPO, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        routes = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(routes), 3)
        for task, route in zip(("q6", "q7", "q8"), routes):
            name = "q8_deliver" if task == "q8" else task
            self.assertEqual(route[:4], ['"-B"', '"-u"', f'"scripts/qwen4_{name}.py"', '"--out"'])
            self.assertEqual(route[4].replace("\\", "/"), f'"C:/work space/runs/{task}/route/measure"')
            self.assertEqual(route[5:], ['"--model"', r'"C:\test path\\"', '"--config-dir"',
                                         r'"a\\\"b"', '"--skip-q5"'])

    def test_arguments(self):
        base = ["--out", str(self.out)]
        for option, values in {
            "--max-len": [2047, delivery.cli.Q7_MAX_LEN + 1],
            "--threads": [0, 65], "--prefill-chunk": [0, 257],
            "--max-queue": [-1, 0], "--startup-timeout": [0, -1, "nan", "inf"],
            "--binary": ["q5_bridge.dll"],
        }.items():
            for value in values:
                with self.subTest(option=option, value=value), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        delivery.main(base + [option, str(value)], service_cmd=[sys.executable, "-V"])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertFalse(self.out.exists())
        for cap in (2048, delivery.cli.Q7_MAX_LEN):
            delivery.validate_args(delivery.build_parser().parse_args(base + ["--max-len", str(cap)]))
        self.out.mkdir()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
            delivery.main(base, service_cmd=[sys.executable, "-V"])
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(list(self.out.iterdir()))

    def deliver(self, fault="none", skip=False):
        out = self.out / fault
        args = ["--out", str(out), "--max-len", "2048", "--prefill-chunk", "256",
                "--startup-timeout", "15", "--max-queue", "2"]
        if skip:
            args.append("--skip-q5")
        processes = []

        class ObservedProcess(subprocess.Popen):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                processes.append(self)

        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--child", fault]
        with patch.object(subprocess, "Popen", ObservedProcess):
            code = delivery.main(args, service_cmd=cmd)
        self.assertTrue(processes)
        for proc in processes:
            self.assertIsNotNone(proc.returncode)
            self.assertIsNotNone(proc.poll())
        report = json.loads((out / "report.json").read_bytes(), parse_constant=self.fail)
        self.assertEqual([p.returncode for p in processes],
                         [b["returncode"] for b in report["boots"]])
        serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
        for secret in (delivery.MATH, delivery.LONG, delivery.BLOCK, delivery.RECALL,
                       delivery.ZH, "ALPHA-91", "BETA-42", "LUNA-27", "PRIVATE-OK",
                       "月相变化", '"323"', "Remember access code", "<|image_pad|>", "Planets"):
            self.assertNotIn(secret, serialized)
        self.assertEqual(report["status"], "PASS" if fault == "none" else "FAIL",
                         report.get("error"))
        self.assertEqual(code == 0, fault == "none")
        if fault != "none":
            self.assertEqual(report["boots"][-1]["status"], "FAIL")
        return report

    def test_delivery(self):
        report = self.deliver()
        boots = report["boots"]
        self.assertEqual([b["mode"] for b in boots], ["q6", "q6", "q5"])
        self.assertFalse(report["skip_q5"])
        for boot in boots:
            self.assertEqual(boot["status"], "PASS")
            self.assertTrue(boot["graceful"])
            self.assertEqual(boot["returncode"], 0)
            rows = boot["requests"]
            self.assertTrue(all(row["passed"] for row in rows.values()))
            self.assertEqual(rows["health"]["http"], 200)
            self.assertTrue(rows["math"]["matches"] and rows["math"]["eos"])
            if boot["mode"] == "q6":
                for name in ("turn1", "turn2"):
                    self.assertTrue(rows[name]["done"])
                    self.assertGreater(rows[name]["events"], 1)
                self.assertTrue(rows["turn2"]["prefix_reused"])
                self.assertGreater(rows["turn2"]["reused_tokens"], 0)
        self.assertEqual(boots[2]["runtime"]["max_len"], 1024)
        self.assertFalse(boots[2]["runtime"]["reuse_prefix"])
        self.assertTrue(report["restart"]["git_commit"] and report["restart"]["dll_sha256"])
        self.assertTrue(boots[0]["privacy"]["passed"])
        rows = boots[0]["requests"]
        for key in ("models", "block", "zh", "idle_0", "after_disconnect", "after_timeout",
                    "leader", "after_queue"):
            self.assertEqual(rows[key]["http"], 200)
        for key in ("overflow", "temperature", "media"):
            self.assertEqual(rows[key]["http"], 400)
            self.assertTrue(rows[key]["explainable"])
        self.assertFalse(rows["disconnect"]["done"])
        self.assertEqual(rows["disconnect"]["events"], 1)
        self.assertEqual(rows["timeout"]["http"], 504)
        queued = [rows[f"queued_{i}"] for i in range(3)]
        self.assertCountEqual([row["http"] for row in queued], [200, 200, 429])
        self.assertTrue(next(row for row in queued if row["http"] == 429)["before_leader_finished"])
        records = (self.out / "none/diag-boot1.jsonl").read_text().splitlines()
        self.assertIn(499, [json.loads(line)["status"] for line in records])

    def test_skip_q5(self):
        report = self.deliver(skip=True)
        self.assertTrue(report["skip_q5"])
        self.assertEqual([b["mode"] for b in report["boots"]], ["q6", "q6"])

    def test_restart(self):
        for key in ("git_commit", "dll_sha256"):
            with self.subTest(key=key):
                report = self.deliver(key)
                self.assertFalse(report["restart"][key])
                self.assertEqual(report["error"], "restart mismatch")

    def test_exit(self):
        for fault, code in (("crash", 17), ("shutdown", 23)):
            with self.subTest(fault=fault):
                first, second = self.deliver(fault)["boots"]
                self.assertEqual(first["returncode"], 0)
                self.assertFalse(second["graceful"])
                self.assertEqual(second["returncode"], code)

    def test_privacy(self):
        for fault in ("alpha", "answer", "beta", "fallback"):
            with self.subTest(fault=fault):
                report = self.deliver(fault)
                self.assertEqual(report["error"], "diagnostic leak")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        sys.exit(child(sys.argv[2], sys.argv[3:]))
    unittest.main()
