"""Q8 local HTTP/SSE contracts, CPU transactions and gated Windows smoke."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from http.client import HTTPConnection, RemoteDisconnected
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from time import monotonic, sleep
import unittest

import torch

from nanovllm.weights.tokenizer import Qwen4Tokenizer, render_chat, render_followup, render_messages
from scripts import qwen4_serve as serve
from scripts.qwen4_q7 import fingerprint
from tests import test_q6_engine as q6

MODEL = os.getenv("Q4_MODEL_DIR")
CHAT = "/v1/chat/completions"
MATH = "Compute 17 * 19. Output only the number."


def msg(text, role="user"):
    return dict(role=role, content=text)


def request(port, path=CHAT, data=None, method=None, timeout=10):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = data if isinstance(data, bytes) or data is None else json.dumps(data).encode()
        conn.request(method or ("GET" if body is None else "POST"), path, body,
                     {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            raw = response.read().decode("utf-8")
            mime = response.headers.get_content_type()
            if mime == "text/event-stream":
                return response.status, raw
            if mime != "application/json":
                raise AssertionError(mime)
            return response.status, json.loads(raw)
    finally:
        conn.close()


class Protocol(unittest.TestCase):
    def chat(self, messages, **options):
        status, body = request(self.port, data=dict(messages=messages, **options), timeout=180)
        self.assertEqual(status, 200, body)
        if options.get("stream"):
            self.assertIsInstance(body, str)
            *frames, done, end = body.split("\n\n")
            self.assertEqual((done, end), ("data: [DONE]", ""))
            self.assertTrue(all(f.startswith("data: ") for f in frames))
            *chunks, final = [json.loads(f[6:]) for f in frames]
            self.assertTrue(chunks)
            for chunk in chunks:
                self.assertEqual(chunk["id"], final["id"])
                self.assertEqual(chunk["object"], "chat.completion.chunk")
                self.assertIsNone(chunk["choices"][0]["finish_reason"])
            text = "".join(c["choices"][0]["delta"]["content"] for c in chunks)
            self.assertNotIn("\ufffd", text)
            self.assertEqual(final["choices"][0]["delta"], {})
        else:
            final = body
            self.assertEqual(final["object"], "chat.completion")
            message = final["choices"][0]["message"]
            self.assertEqual(message["role"], "assistant")
            text = message["content"]
        stats = final["qwen4_stats"]
        self.assertEqual(final["choices"][0]["finish_reason"],
                         "stop" if stats["stop_reason"] == "eos" else "length")
        usage = final["usage"]
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])
        return text, stats

    def health(self, expected=200):
        status, data = request(self.port, "/health")
        self.assertEqual(status, expected)
        self.assertEqual(data["status"], "ok" if expected == 200 else "shutting_down")
        return data


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(), "Windows CUDA weights")
class NativeTests(Protocol):
    def smoke(self, mode, length):
        runtime = os.getenv("Q4_RUNTIME_DIR") or Path(MODEL).resolve().parents[2] / "runtime/b13735/win"
        # A redirected CI parent may have no console for GenerateConsoleCtrlEvent.
        kernel = ctypes.windll.kernel32
        if not kernel.GetConsoleCP():
            self.assertTrue(kernel.AllocConsole())
            self.addCleanup(kernel.FreeConsole)
        with TemporaryDirectory() as tmp:
            ready = Path(tmp) / "ready.json"
            cmd = [sys.executable, "-B", str(Path(serve.__file__).resolve()), "--model", MODEL,
                   "--dll-dir", str(runtime), "--engine-mode", mode, "--max-len", str(length),
                   "--port", "0", "--ready-file", str(ready)]
            if mode == "q6":
                cmd.append("--reuse-prefix")
            proc = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            try:
                deadline = monotonic() + 240
                while not ready.exists():
                    self.assertIsNone(proc.poll(), "server exited before readiness")
                    self.assertLess(monotonic(), deadline, "server startup timed out")
                    sleep(.1)
                info = json.loads(ready.read_text(encoding="utf-8"))
                self.assertGreater(info["pid"], 0)  # venv redirector may have its own PID
                self.port = info["port"]
                health = self.health()
                self.assertEqual(health["runtime"], info["runtime"])
                self.assertEqual(health["runtime"]["engine_mode"], mode)
                self.assertEqual(health["runtime"]["max_len"], length)
                self.assertEqual(health["prefix_session"]["enabled"], mode == "q6")
                self.assertEqual(self.chat([msg(MATH)], max_tokens=16)[0].strip(), "323")
                if mode == "q6":
                    turns = [msg("Reply with just the word BLUE.")]
                    first, _ = self.chat(turns, stream=True, max_tokens=16)
                    self.assertTrue(first.strip())
                    turns.extend([msg(first, "assistant"), msg(MATH)])
                    answer, stats = self.chat(turns, stream=True, max_tokens=16)
                    self.assertEqual(answer.strip(), "323")
                    self.assertIs(stats["prefix_reused"], True)
                    self.assertGreater(stats["reused_tokens"], 0)
                    self.assertGreater(self.health()["prefix_session"]["hits"], 0)
            finally:
                if proc.poll() is None:
                    try:
                        proc.send_signal(signal.CTRL_BREAK_EVENT)
                        proc.wait(timeout=90)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=15)
            self.assertEqual(proc.returncode, 0)

    def test_q5_fallback(self):
        self.smoke("q5", 1024)

    def test_q6_reuse(self):
        self.smoke("q6", 4096)


class ContractTests(unittest.TestCase):
    def test_render(self):
        for thinking in (False, True):
            opts = dict(enable_thinking=thinking)
            for system in (None, "规则\n甲"):
                turns = [] if system is None else [msg(system, "system")]
                self.assertEqual(render_messages(turns + [msg("你好")], **opts),
                                 render_chat("你好", system=system, **opts))
            turns = [msg("a", "system"), msg("b", "system"), msg("1")]
            expected = render_chat("1", system="b", **opts).replace(
                "<|im_start|>system\nb", "<|im_start|>system\na<|im_end|>\n<|im_start|>system\nb")
            for reply, question in (("甲\n", "2"), (" 乙", "3")):
                turns.extend([msg(reply, "assistant"), msg(question)])
                expected += ("</think>" if thinking else "") + reply + "<|im_end|>"
                expected += render_followup(question, **opts)
                self.assertEqual(render_messages(turns, **opts), expected)

    def test_reasoning_history(self):
        for content, reasoning, expected in (
                ("A", "R", "R</think>A"), ("", "R", "R</think>"),
                ("R</think>A", None, "R</think>A"), ("<think>R</think>A", None, "R</think>A")):
            reply = msg(content, "assistant")
            if reasoning is not None:
                reply["reasoning_content"] = reasoning
            turns = [msg("1"), reply, msg("2")]
            self.assertEqual(render_messages(turns, enable_thinking=True),
                             render_chat("1", enable_thinking=True) + expected + "<|im_end|>"
                             + render_followup("2", enable_thinking=True))
        for turns in ([dict(msg("u"), reasoning_content="R")],
                      [dict(msg("s", "system"), reasoning_content="R"), msg("u")],
                      *([msg("u"), dict(msg(c, "assistant"), reasoning_content=r), msg("v")]
                        for c, r in (("", ""), (" ", "\n"), ("A", 1), ("</think>A", "R")))):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                render_messages(turns, enable_thinking=True)

    def test_reasoning_field_requires_assistant(self):
        for role in ("user", "system"):
            turns = [dict(msg("a", role), reasoning_content=None)]
            if role == "system":
                turns.append(msg("b"))
            with self.subTest(role=role), self.assertRaises(ValueError):
                render_messages(turns, enable_thinking=True)

    def test_no_empty_assistant_when_thinking_disabled(self):
        # Without thinking the reasoning is omitted, leaving no assistant text.
        reply = dict(msg("", "assistant"), reasoning_content="R")
        with self.assertRaises(ValueError):
            render_messages([msg("a"), reply, msg("b")], enable_thinking=False)

    def test_invalid_messages(self):
        u, a, s = msg("u"), msg("a", "assistant"), msg("s", "system")
        for turns in (None, [], {}, [None], [{}], [msg("")], [msg([])], [msg({"image": "x"})],
                      [msg(None)], [msg(1)], [msg("x", "tool")], [s], [a, u], [u, s, a, u],
                      [u, a, s, u], [u, u], [u, a, a, u], [u, a]):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                render_messages(turns)

    def test_guardrails(self):
        def check(*argv):
            serve.validate_args(serve.build_parser().parse_args(argv))

        for host in ("127.0.0.1", "localhost", "::1"):
            check("--host", host)
        for host in ("0.0.0.0", "192.168.1.2", "::"):
            with self.assertRaises(ValueError):
                check("--host", host)
            check("--host", host, "--allow-non-loopback")
        check("--engine-mode", "q5", "--max-len", "1024")
        for n in (2, 1024, 1025, 8192, 32768):
            check("--engine-mode", "q6", "--expert-policy", "static-b", "--max-len", str(n),
                  "--reuse-prefix")
        for args in ("--engine-mode q5 --reuse-prefix", "--engine-mode q5 --max-len 1025",
                     "--engine-mode q6 --max-len 1", "--engine-mode q6 --max-len 32769",
                     "--max-queue -1", "--default-max-tokens -1", "--request-timeout -1",
                     "--request-timeout 0", "--request-timeout nan", "--request-timeout inf"):
            with self.subTest(args=args), self.assertRaises(ValueError):
                check(*args.split())


class TinyCodec:
    eos_token_ids = (248046, 248044)
    split = False

    def encode(self, text):
        # Private-use characters round-trip all 32 synthetic model tokens.
        return [ord(ch) % 32 for ch in text]

    def decode(self, ids, **kwargs):
        if self.split:
            return bytes("雪".encode()[i] for i in ids).decode(errors="replace")
        return "".join(chr(0xe000 + i) for i in ids)


class HttpTests(Protocol):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        q6.SyntheticTests.setUp(self)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "diag.jsonl"
        self.codec = TinyCodec()
        self.pool = ThreadPoolExecutor(3)
        self.addCleanup(self.pool.shutdown)
        self.turns = [msg("private-prompt-8334")]

    def start(self, queue=0):
        args = serve.build_parser().parse_args([
            "--port", "0", "--reuse-prefix", "--max-len", "300", "--request-timeout", "8",
            "--max-queue", str(queue), "--diag-log", str(self.log), "--max-body-bytes", "1024",
            "--default-max-tokens", "3"])
        serve.validate_args(args)
        self.service = serve.InferenceService(args, self.model, self.codec,
                                              runtime={"engine_mode": "q6"})
        self.server = serve.InferenceServer(self.service)
        self.port = self.server.server_port
        self.loop = threading.Thread(target=self.server.serve_forever, args=(.02,))
        self.loop.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.close()
        self.loop.join(3)
        self.assertFalse(self.loop.is_alive())
        self.assertFalse(self.server.clients)

    def wait_for(self, predicate, timeout=3):
        deadline = monotonic() + timeout
        while not predicate():
            self.assertLess(monotonic(), deadline)
            sleep(.01)

    def test_completion_options(self):
        self.start()
        status, body = request(self.port, data=dict(messages=self.turns, max_completion_tokens=1))
        self.assertEqual(status, 200)
        self.assertEqual(body["usage"]["completion_tokens"], 1)
        self.assertEqual(len(body["choices"][0]["message"]["content"]), 1)
        before = self.snapshot()
        for opts in (dict(max_tokens=2, max_completion_tokens=1), dict(enable_mtp=True),
                     dict(top_p=.9), dict(tools=[]), dict(max_completion_tokens=True),
                     dict(max_completion_tokens=-1), dict(max_completion_tokens=1.5)):
            with self.subTest(opts=opts):
                status, body = request(self.port, data=dict(messages=self.turns, **opts))
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["type"], "invalid_request_error")
                self.assertEqual(self.snapshot(), before)

    @unittest.skipUnless(MODEL, "Qwen4 tokenizer metadata")
    def test_thinking_roundtrip(self):
        self.codec = Qwen4Tokenizer.from_dir(Path(MODEL).parent / "hf-metadata")
        self.assertEqual(self.codec.encode("</think>"), [248069])
        # Only the synthetic embedding table has a small vocabulary. Keep original
        # IDs throughout tokenization, session matching and the Q6 transaction.
        lookup = self.bank.store.lookup
        self.bank.store.lookup = lambda name, ids: lookup(name, [i % 32 for i in ids])
        self.start()
        session = self.service.session

        def complete(turns, tokens, stream, thinking=True):
            sequence = iter(tokens)

            def head(hidden):
                logits = hidden.new_zeros((len(hidden), 248070))
                logits[:, next(sequence)] = 100
                return logits

            self.bank.head_logits = head
            status, body = request(self.port, data=dict(messages=turns, stream=stream,
                                   max_tokens=len(tokens), enable_thinking=thinking))
            self.assertEqual(status, 200, body)
            if stream:
                *frames, done, end = body.split("\n\n")
                self.assertEqual((done, end), ("data: [DONE]", ""))
                *chunks, body = [json.loads(frame[6:]) for frame in frames]
                self.assertEqual(body["choices"][0]["delta"], {})
                reply = msg("", "assistant")
                for chunk in chunks:
                    delta = chunk["choices"][0]["delta"]
                    self.assertEqual(len(delta), 1)
                    key, value = next(iter(delta.items()))
                    if key == "reasoning_content":
                        self.assertFalse(reply["content"])
                    reply[key] = reply.get(key, "") + value
            else:
                reply = body["choices"][0]["message"]
            self.assertEqual(body["usage"]["completion_tokens"], len(tokens))
            return reply, body["qwen4_stats"]

        encode = self.codec.encode
        tokens = encode("思考</think>答案") + [248046]
        for stream in (False, True):
            with self.subTest(stream=stream):
                reply, _ = complete(self.turns, tokens, stream)
                self.assertEqual(reply, dict(msg("答案", "assistant"), reasoning_content="思考"))
                committed = tuple(encode(render_chat(self.turns[0]["content"], enable_thinking=True))
                                  + tokens[:-1])
                self.assertEqual(session.committed_ids, committed)
                turns = self.turns + [reply, msg("next")]
                second, stats = complete(turns, tokens, stream)
                self.assertEqual(second, reply)
                self.assertTrue(stats["prefix_reused"])
                self.assertEqual(stats["reused_tokens"], len(committed))
                reply.pop("reasoning_content")
                _, stats = complete(turns, tokens, stream)
                self.assertFalse(stats["prefix_reused"])
                expected = (render_chat(self.turns[0]["content"], enable_thinking=True)
                            + "</think>答案<|im_end|>" + render_followup("next", enable_thinking=True))
                self.assertEqual(session.committed_ids, tuple(encode(expected) + tokens[:-1]))
                repeated = encode("思考</think>A</think>B")
                self.assertEqual(complete(self.turns, repeated, stream)[0],
                                 dict(msg("AB", "assistant"), reasoning_content="思考"))
                self.assertEqual(complete(self.turns, encode("思考"), stream)[0],
                                 dict(msg("", "assistant"), reasoning_content="思考"))
                self.assertEqual(complete(self.turns, tokens, stream, False)[0],
                                 msg("思考答案", "assistant"))

    def test_routes(self):
        self.start()
        h = self.health()
        self.assertFalse(h["busy"])
        self.assertEqual(h["queue_depth"], 0)
        self.assertEqual(h["runtime"]["max_len"], 300)
        self.assertTrue(h["runtime"]["reuse_prefix"])
        self.assertEqual(h["prefix_session"], dict(enabled=True, hits=0, misses=0,
                                                   resets=0, committed_tokens=0))
        code, models = request(self.port, "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(models["data"][0]["id"], "qwen4-35b-a3b")
        self.assertEqual(models["data"][0]["max_context"], 300)
        for path, method, expected in (("/missing", "GET", 404), (CHAT, "GET", 405),
                                       ("/health", "POST", 405), ("/v1/models", "PUT", 405)):
            self.assertEqual(request(self.port, path, method=method)[0], expected)
        valid = dict(messages=self.turns)
        for body in (b"{", b" " * 1024 + json.dumps(valid).encode(), {},
                     dict(messages=[msg("<|image_pad|>")]), dict(messages=[msg("x"*301)]),
                     dict(valid, temperature=.1), dict(valid, n=2), dict(valid, model="other"),
                     dict(valid, timeout_s=9), dict(valid, timeout_s=0), dict(valid, timeout_s=-1),
                     dict(valid, stream=1), dict(valid, max_tokens=-1)):
            with self.subTest(body=str(body)[:80]):
                code, result = request(self.port, data=body)
                self.assertEqual(code, 400)
                self.assertEqual(result["error"]["type"], "invalid_request_error")
        self.service.scheduler.close()
        self.health(503)

    def test_utf8_split(self):
        self.check_utf8([0, 1, 2])

    def test_utf8_length_cutoff(self):
        # One complete character and two bytes of the next at the token limit.
        self.check_utf8([0, 1, 2, 0, 1])

    def test_utf8_length_cutoff_nonstream(self):
        self.check_utf8([0, 1, 2, 0, 1], stream=False)

    def check_utf8(self, tokens, *, stream=True):
        self.start()
        self.codec.split = True
        original = self.bank.head_logits
        sequence = iter(tokens)

        def head(hidden):
            scores = original(hidden)
            scores[:, next(sequence)] = 1e6
            return scores

        self.bank.head_logits = head
        text, stats = self.chat(self.turns, stream=stream, max_tokens=len(tokens))
        self.assertEqual(text, "雪")
        self.assertEqual(stats["stop_reason"], "max_new_tokens")

    def followup(self):
        reply, stats = self.chat(self.turns)
        self.assertFalse(stats["prefix_reused"])
        self.assertEqual(len(reply), 3)
        return self.turns + [msg(reply, "assistant"), msg("next")]

    def test_reuse_cold_and_privacy(self):
        self.start()
        turns = self.followup()
        warm, stats = self.chat(turns, stream=True)
        self.assertIs(stats["prefix_reused"], True)
        self.assertGreater(stats["reused_tokens"], 0)
        self.assertEqual(self.health()["prefix_session"]["hits"], 1)
        self.service.session.reset()
        cold, stats = self.chat(turns)
        self.assertFalse(stats["prefix_reused"])
        self.assertEqual(cold, warm)
        request(self.port, "/private-prompt-8334", method="GET")
        self.stop()
        raw = self.log.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(rows), 5)
        for secret in ("private-prompt-8334", turns[1]["content"], warm, "messages"):
            self.assertNotIn(secret, raw)
            self.assertNotIn(secret, json.dumps(rows, ensure_ascii=False))
        for row in rows:
            self.assertEqual(set(row), {"ts", "request_id", "path", "prompt_tokens",
                                        "completion_tokens", "error", "status", *serve.STATS})
        hits = [r for r in rows if r["prefix_reused"]]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["status"], 200)
        self.assertEqual(hits[0]["completion_tokens"], 3)
        self.assertGreater(hits[0]["ttft_ms"], 0)


    def gate(self, decode=False):
        """Pause once inside a real transaction, after the bank mutates GDN."""
        self.entered = threading.Event()
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        original = self.bank.gdn_moe_layer

        def layer(i, experts, hidden, conv, rec, *, cancel):
            out = original(i, experts, hidden, conv, rec, cancel=cancel)
            if not self.entered.is_set() and (not decode or len(hidden) == 1):
                # Q6 checks the request event between layers, outside the bank.
                self.cancel = self.service.scheduler.active_cancel
                self.entered.set()
                end = monotonic() + 6
                while not self.cancel.is_set() and not self.release.wait(.005):
                    if monotonic() > end:
                        raise RuntimeError("test gate timed out")
            return out

        self.bank.gdn_moe_layer = layer

    def active(self):
        self.gate()
        first = self.pool.submit(request, self.port, data=dict(messages=self.turns))
        self.assertTrue(self.entered.wait(3))
        self.assertTrue(self.health()["busy"])
        return first

    def test_no_queue(self):
        self.start()
        first = self.active()
        self.assertEqual(request(self.port, data=dict(messages=self.turns), timeout=1)[0], 429)
        self.assertFalse(first.done())
        self.release.set()
        self.assertEqual(first.result(3)[0], 200)

    def test_queue(self):
        self.start(1)
        first = self.active()
        second = self.pool.submit(request, self.port, data=dict(messages=self.turns))
        self.wait_for(lambda: self.health()["queue_depth"] == 1)
        self.assertEqual(request(self.port, data=dict(messages=self.turns), timeout=1)[0], 429)
        self.assertFalse(second.done())
        self.release.set()
        self.assertEqual(first.result(3)[0], 200)
        self.assertEqual(second.result(3)[0], 200)
        self.assertEqual(self.health()["queue_depth"], 0)

    def test_queue_timeout(self):
        self.start(1)
        first = self.active()
        queued = self.pool.submit(request, self.port, data=dict(messages=self.turns, timeout_s=.5))
        self.wait_for(lambda: self.health()["queue_depth"] == 1)
        self.assertEqual(queued.result(2)[0], 504)
        self.assertEqual(self.health()["queue_depth"], 0)
        self.assertFalse(self.cancel.is_set())
        self.release.set()
        self.assertEqual(first.result(3)[0], 200)

    def snapshot(self):
        return self.service.session.committed_ids, fingerprint(self.service.state)

    def recovered(self, before, turns):
        self.assertTrue(self.cancel.is_set())
        self.assertFalse(self.health()["busy"])
        self.assertEqual(self.snapshot(), before)
        reply, stats = self.chat(turns)
        self.assertTrue(reply)
        self.assertTrue(stats["prefix_reused"])

    def test_timeout_after_commit(self):
        self.start()
        original = self.service.session.generate
        observed = []

        def hold_committed(*args, **kwargs):
            result = original(*args, **kwargs)
            observed.append((self.snapshot(), kwargs["cancel"].wait(3)))
            return result

        self.service.session.generate = hold_committed
        status, body = request(self.port, data=dict(messages=self.turns, timeout_s=.75))
        self.assertEqual(status, 200, body)
        self.assertTrue(self.service.session.committed_ids)
        self.assertEqual(observed, [(self.snapshot(), True)])
        self.assertEqual(body["usage"]["completion_tokens"], 3)
        self.wait_for(lambda: self.log.exists() and self.log.stat().st_size)
        row = json.loads(self.log.read_bytes())
        self.assertEqual((row["request_id"], row["status"], row["error"]), (body["id"], 200, None))

    def test_active_timeout(self):
        self.start()
        turns = self.followup()
        before = self.snapshot()
        self.gate(decode=True)
        status, body = request(self.port, data=dict(messages=turns, timeout_s=.75), timeout=3)
        self.assertTrue(self.entered.is_set())
        self.assertEqual(status, 504)
        self.assertEqual(body["error"]["type"], "timeout_error")
        self.recovered(before, turns)

    def test_disconnect(self):
        self.start()
        turns = self.followup()
        before = self.snapshot()
        self.gate(decode=True)
        body = json.dumps(dict(messages=turns, stream=True, max_tokens=64)).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as sock:
            sock.sendall((f"POST {CHAT} HTTP/1.0\r\nContent-Type: application/json\r\n"
                          f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
            raw = b""
            while b"\n\n" not in raw:
                part = sock.recv(4096)
                self.assertTrue(part)
                raw += part
            sock.close()
        self.assertIn(b" 200 ", raw)
        self.assertIn(b"data: ", raw)
        self.assertNotIn(b"[DONE]", raw)
        self.assertTrue(self.entered.wait(1))
        self.assertTrue(self.cancel.wait(1))
        self.wait_for(lambda: not self.health()["busy"], timeout=1)
        self.recovered(before, turns)

    def test_shutdown(self):
        self.start(1)
        first = self.active()
        second = self.pool.submit(request, self.port, data=dict(messages=self.turns))
        self.wait_for(lambda: self.health()["queue_depth"] == 1)
        closing = self.pool.submit(self.server.close)
        closing.result(3)
        self.assertTrue(self.cancel.is_set())
        self.loop.join(1)
        self.assertFalse(self.loop.is_alive())
        self.assertFalse(self.server.clients)
        for future in (first, second):
            try:
                self.assertEqual(future.result(1)[0], 503)
            except (RemoteDisconnected, ConnectionResetError):
                pass
        self.assertEqual(self.service.scheduler.active, 0)
        self.assertEqual(self.service.scheduler.waiting, 0)

