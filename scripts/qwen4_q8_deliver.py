"""Offline Q8 delivery, recovery, restart and Q5 fallback acceptance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_cli as cli

HOST = "127.0.0.1"
CHAT = "/v1/chat/completions"
MATH = "Compute 17 * 19. Output only the number."
BLOCK = "请记住代号 LUNA-27。\n" + "蓝色 红色 绿色。\n" * 16 + "只输出最开始的代号。"
ZH = "用一句话解释月亮为什么有盈亏变化。"
LONG = "Explain each of the eight planets of the solar system in detail."
RECALL = "What access code did I ask you to remember? Output only the code."
DIAG_NUMBERS = {"ts", "status", "prompt_tokens", "completion_tokens", "ttft_ms",
                "queue_ms", "encode_ms", "engine_ttft_ms",
                "decode_tok_s", "total_ms", "reused_tokens", "prefilled_tokens"}
DIAG_LABELS = {
    "path": {"/health", "/v1/models", CHAT, "<unknown>"},
    "stop_reason": {"eos", "max_new_tokens", "max_context"},
    "error": {"invalid_request_error", "server_error", "rate_limit_error",
              "client_disconnected", "timeout_error"},
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_paths(parser, binary="q6_bridge.dll")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-len", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--max-queue", type=int, default=1)
    parser.add_argument("--startup-timeout", type=float, default=120.)
    parser.add_argument("--skip-q5", action="store_true")
    return parser


def validate_args(args):
    if not 2048 <= args.max_len <= cli.Q7_MAX_LEN:
        raise ValueError(f"--max-len must be in 2048..{cli.Q7_MAX_LEN}")
    if not 1 <= args.threads <= 64 or not 1 <= args.prefill_chunk <= 256:
        raise ValueError("--threads must be in 1..64 and --prefill-chunk in 1..256")
    if args.max_queue < 1:
        raise ValueError("--max-queue must be positive for queued recovery")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        raise ValueError("--startup-timeout must be positive and finite")
    if args.binary.lower() != "q6_bridge.dll":
        raise ValueError("Q8 requires q6_bridge.dll")


class CheckError(Exception):
    """Only fixed check labels may be included in the report."""


def check(ok, label):
    if not ok:
        raise CheckError(label)


def user(text):
    return dict(role="user", content=text)


def body(text, limit=32, **options):
    return dict(messages=[user(text)], max_tokens=limit, **options)


def read_stream(response, sock, row, disconnect):
    check(response.headers.get_content_type() == "text/event-stream", "SSE type")
    chunks, stats = [], {}
    row.update(events=0, done=False)
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip().decode("utf-8")
        if data == "[DONE]":
            row["done"] = True
            break
        event = json.loads(data)
        check("\ufffd" not in json.dumps(event, ensure_ascii=False), "SSE Unicode")
        delta = event["choices"][0]["delta"]
        row["events"] += 1
        if disconnect:
            request_id = event.get("id")
            check(isinstance(request_id, str) and re.fullmatch(r"chatcmpl-[0-9a-f]{32}", request_id),
                  "disconnect request id")
            row["request_id"] = request_id
            # HTTPResponse retains a makefile reference even after socket.close().
            sock.shutdown(socket.SHUT_RDWR)
            sock.close()
            return
        if delta.get("content"):
            chunks.append(delta["content"])
        if "qwen4_stats" in event:
            stats = event["qwen4_stats"]
    check(not disconnect and row["done"] and row["events"] > 1 and chunks, "SSE incomplete")
    return "".join(chunks), stats


class Probe:
    def __init__(self, port, boot):
        self.port = port
        self.rows = boot["requests"] = {}
        self.private = {"ALPHA-91", "BETA-42", "LUNA-27", "17 * 19", ZH, LONG, RECALL,
                        "Remember access code", "<|image_pad|>"}

    def request(self, name, payload=None, *, path=CHAT, expected=(200,), disconnect=False):
        row = self.rows[name] = dict(passed=False)
        start = monotonic()
        conn = HTTPConnection(HOST, self.port, timeout=315)
        try:
            if payload is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
            sock = conn.sock
            with conn.getresponse() as response:
                row["http"] = response.status
                check(response.status in expected, name + " HTTP")
                if payload and payload.get("stream"):
                    result = read_stream(response, sock, row, disconnect)
                else:
                    result = json.load(response)
                    if response.status == 400:
                        msg = result["error"]["message"]
                        check(isinstance(msg, str) and msg.strip(), name + " error message")
                        row["explainable"] = True
            row["passed"] = True
            return result
        finally:
            conn.close()
            row["elapsed_s"] = monotonic() - start

    def quality(self, name, prompt=MATH, answer="323", *, queued=False):
        data = self.request(name, body(prompt, 128 if answer is None else 32),
                            expected=(200, 429) if queued else (200,))
        row = self.rows[name]
        if row["http"] == 429:
            return
        text = data["choices"][0]["message"]["content"]
        matches = text == answer if answer else bool(re.search(r"[\u3400-\u9fff]", text))
        eos = data["qwen4_stats"]["stop_reason"] == "eos"
        row.update(matches=matches, eos=eos, passed=matches and eos)
        check(row["passed"], name + " quality")
        if answer is None:
            self.private.add(text)

    def turns(self, code):
        payload = body(f"Remember access code {code}. Reply only OK.", stream=True)
        reply, _ = self.request("turn1", payload)
        self.private.add(reply)
        payload["messages"].extend([dict(role="assistant", content=reply), user(RECALL)])
        text, stats = self.request("turn2", payload)
        reused = stats.get("reused_tokens")
        hit = stats.get("prefix_reused") is True and type(reused) is int and reused > 0
        self.rows["turn2"].update(prefix_reused=hit, reused_tokens=reused if hit else 0,
                                  matches=text == code, passed=hit and text == code)
        check(hit and text == code, "turn2 recall or reuse")

    def recovery(self, cap, queue):
        for name, payload in (("overflow", body(" x" * (cap + 100))),
                              ("temperature", body(MATH, temperature=0.7)),
                              ("media", body("<|image_pad|>"))):
            self.request(name, payload, expected=(400,))

        self.request("disconnect", body(LONG, 96, stream=True), disconnect=True)
        start = monotonic()
        for i in range(301):
            health = self.request(f"idle_{i}", path="/health")
            if health["busy"] is False and health["status"] == "ok":
                check(health["prefix_session"]["committed_tokens"] == 0,
                      "disconnect committed state")
                break
            check(monotonic() - start < 30, "disconnect recovery timeout")
            sleep(.1)
        else:
            raise CheckError("slot still busy")
        self.quality("after_disconnect")

        self.request("timeout", body(LONG, 96, timeout_s=.05), expected=(504, 200))
        if self.rows["timeout"]["http"] == 200:
            self.request("timeout_retry", body(" context" * 512 + LONG, 96, timeout_s=.02),
                         expected=(504,))
        self.quality("after_timeout")

        def follower(name):
            self.quality(name, queued=True)
            if self.rows[name]["http"] == 429:
                self.rows[name]["before_leader_finished"] = not leader.done()

        with ThreadPoolExecutor(max_workers=queue + 2) as pool:
            leader = pool.submit(self.request, "leader", body(LONG, 48, ignore_eos=True))
            sleep(.05)
            check(not leader.done(), "leader did not occupy slot")
            names = [f"queued_{i}" for i in range(queue + 1)]
            followers = [pool.submit(follower, name) for name in names]
            leader.result()
            for future in followers:
                future.result()
        rejected = [self.rows[n] for n in names if self.rows[n]["http"] == 429]
        check(len(rejected) == 1 and rejected[0]["before_leader_finished"]
              and rejected[0]["elapsed_s"] < 1, "queue rejection")
        self.quality("after_queue")


def privacy(path, boot, markers):
    result = boot["privacy"] = dict(records=0, passed=False)

    def inspect(pairs):
        # Validate every pair before JSON decoding can discard duplicate keys.
        record = {}
        for key, value in pairs:
            check(key not in record, "diagnostic leak")
            if key in DIAG_NUMBERS:
                check(value is None or type(value) is int or
                      (type(value) is float and math.isfinite(value)), "diagnostic leak")
            elif key == "prefix_reused":
                check(value is None or type(value) is bool, "diagnostic leak")
            elif key == "request_id":
                # A random UUID may legitimately contain the digits 323.
                check(isinstance(value, str) and re.fullmatch(r"chatcmpl-[0-9a-f]{32}", value),
                      "diagnostic leak")
            else:
                check(key in DIAG_LABELS, "diagnostic leak")
                if value is not None:
                    check(isinstance(value, str) and "323" not in value and
                          not any(m in value for m in markers) and value in DIAG_LABELS[key],
                          "diagnostic leak")
            record[key] = value
        return record

    requests = boot["requests"]
    disconnect_id = requests.get("disconnect", {}).get("request_id")
    if boot.get("number") == 1 or "disconnect" in requests:
        check(bool(disconnect_id), "missing disconnect request id")
    disconnected = False
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line, object_pairs_hook=inspect)
            check(isinstance(record, dict) and record, "invalid diagnostic")
            result["records"] += 1
            if (disconnect_id and record.get("request_id") == disconnect_id
                    and record.get("status") == 499 and record.get("error") == "client_disconnected"
                    and record.get("stop_reason") is None):
                disconnected = True
    check(result["records"] >= max(2, len(requests)), "missing diagnostics")
    check(not disconnect_id or disconnected, "missing disconnect diagnostic")
    result["passed"] = True


def command(args, mode, ready, diag, service_cmd):
    q6 = mode == "q6"
    cmd = list(service_cmd or [sys.executable, "-B", str(Path(__file__).with_name("qwen4_serve.py"))])
    cmd += ["--host", HOST, "--port", "0", "--ready-file", str(ready), "--diag-log", str(diag),
            "--engine-mode", mode, "--binary", args.binary if q6 else "q5_bridge.dll",
            "--max-len", str(args.max_len if q6 else 1024), "--threads", str(args.threads),
            "--prefill-chunk", str(args.prefill_chunk if q6 else min(128, args.prefill_chunk))]
    if q6:
        cmd += ["--reuse-prefix", "--expert-policy", "static-b", "--max-queue", str(args.max_queue)]
    for key in ("model", "config_dir", "dll_dir"):
        value = getattr(args, key)
        if value is not None:
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
    if args.rehash:
        cmd.append("--rehash")
    return cmd


def stop(proc, boot):
    start = monotonic()
    boot["graceful"] = False
    try:
        check(proc.poll() is None, "premature exit")
        proc.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
        check(proc.wait(timeout=60) == 0, "shutdown exit code")
        boot["graceful"] = True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        boot.update(returncode=proc.returncode, shutdown_s=monotonic() - start)


def start_service(cmd):
    if os.name != "nt":
        return subprocess.Popen(cmd), None

    import ctypes as ct
    from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR, LPVOID

    class BasicLimits(ct.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ct.c_int64), ("PerJobUserTimeLimit", ct.c_int64),
                    ("LimitFlags", DWORD), ("MinimumWorkingSetSize", ct.c_size_t),
                    ("MaximumWorkingSetSize", ct.c_size_t), ("ActiveProcessLimit", DWORD),
                    ("Affinity", ct.c_size_t), ("PriorityClass", DWORD), ("SchedulingClass", DWORD)]

    class ExtendedLimits(ct.Structure):
        _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", ct.c_uint64 * 6),
                    ("ProcessMemoryLimit", ct.c_size_t), ("JobMemoryLimit", ct.c_size_t),
                    ("PeakProcessMemoryUsed", ct.c_size_t), ("PeakJobMemoryUsed", ct.c_size_t)]

    check(ct.sizeof(ExtendedLimits) == 144 and BasicLimits.LimitFlags.offset == 16,
          "Windows x64 job layout")
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = ct.WINFUNCTYPE(HANDLE, LPVOID, LPCWSTR, use_last_error=True)(
        ("CreateJobObjectW", kernel))
    configure = ct.WINFUNCTYPE(BOOL, HANDLE, DWORD, LPVOID, DWORD, use_last_error=True)(
        ("SetInformationJobObject", kernel))
    assign = ct.WINFUNCTYPE(BOOL, HANDLE, HANDLE, use_last_error=True)(
        ("AssignProcessToJobObject", kernel))
    close = ct.WINFUNCTYPE(BOOL, HANDLE, use_last_error=True)(("CloseHandle", kernel))
    resume = ct.WINFUNCTYPE(ct.c_long, HANDLE)(("NtResumeProcess", ct.WinDLL("ntdll")))
    job = create(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())

    def close_job():
        if not close(job):
            raise ct.WinError(ct.get_last_error())

    proc = None
    try:
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not configure(job, 9, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())
        # CREATE_SUSPENDED prevents model loading or spawning before assignment.
        proc = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | 0x4)
        if not assign(job, int(proc._handle)):
            raise ct.WinError(ct.get_last_error())
        check(resume(int(proc._handle)) == 0, "service resume")
        return proc, close_job
    except BaseException:
        try:
            if proc is not None:
                proc.kill()
                proc.wait()
        finally:
            close_job()
        raise


def run_boot(args, number, report, service_cmd):
    mode = "q5" if number == 3 else "q6"
    boot = dict(number=number, mode=mode, status="FAIL")
    report["boots"].append(boot)
    ready = args.out / f"ready-boot{number}.json"
    diag = args.out / f"diag-boot{number}.jsonl"
    cmd = command(args, mode, ready, diag, service_cmd)
    start = monotonic()
    proc, close_job = start_service(cmd)
    try:
        while not ready.exists():
            check(proc.poll() is None, "startup exit")
            check(monotonic() - start < args.startup_timeout, "startup timeout")
            sleep(.05)
        boot["boot_s"] = monotonic() - start
        port = json.loads(ready.read_text(encoding="utf-8"))["port"]
        check(type(port) is int and 0 < port <= 65535, "ready port")
        probe = Probe(port, boot)
        health = probe.request("health", path="/health")
        check(health["status"] == "ok" and health["busy"] is False, "health")
        runtime = health["runtime"]
        if number == 2:
            first = report["boots"][0]["runtime"]
            report["restart"] = {k: type(runtime.get(k)) is type(v) and runtime[k] == v
                                 for k, v in first.items()}
            check(all(report["restart"].values()), "restart mismatch")
        expected = dict(engine_mode=mode, dll_sha256=cli.BRIDGE_SHA256[mode + "_bridge.dll"],
                        max_len=args.max_len if mode == "q6" else 1024, reuse_prefix=mode == "q6")
        for key, value in expected.items():
            check(type(runtime.get(key)) is type(value) and runtime[key] == value, "runtime " + key)
        boot["runtime"] = expected
        if mode == "q6":
            commit = runtime["git_commit"]
            check(isinstance(commit, str) and re.fullmatch("[0-9a-f]{7,64}", commit), "git commit")
            expected["git_commit"] = commit
        if number == 1:
            probe.request("models", path="/v1/models")
        probe.quality("math")
        if number == 1:
            probe.quality("block", BLOCK, "LUNA-27")
            probe.quality("zh", ZH, None)
            probe.turns("ALPHA-91")
            probe.recovery(args.max_len, args.max_queue)
        elif number == 2:
            probe.turns("BETA-42")
    finally:
        boot.setdefault("boot_s", monotonic() - start)
        try:
            stop(proc, boot)
        finally:
            if close_job:
                close_job()
    privacy(diag, boot, probe.private)
    boot["status"] = "PASS"


def main(argv=None, *, service_cmd=None):
    """service_cmd replaces the Python + server prefix, retaining all service flags."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        args.out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    report = dict(status="FAIL", boots=[], skip_q5=args.skip_q5, max_queue=args.max_queue,
                  threads=args.threads, prefill_chunk=args.prefill_chunk)
    start = monotonic()
    try:
        for number in range(1, 3 if args.skip_q5 else 4):
            run_boot(args, number, report, service_cmd)
        report["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as exc:
        # Never persist raw HTTP data, exception messages, paths or command lines.
        report["error"] = str(exc) if isinstance(exc, CheckError) else type(exc).__name__
    finally:
        report["elapsed_s"] = monotonic() - start
        (args.out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                             encoding="utf-8")
    print("Q8", report["status"], report.get("error", ""), flush=True)
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
