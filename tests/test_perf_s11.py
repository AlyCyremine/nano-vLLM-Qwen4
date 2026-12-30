"""CPU-only S1.1 contracts for byte decoding, CLI output and local HTTP/SSE."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from io import StringIO
import json
import math
from statistics import median
import threading
from time import monotonic, perf_counter_ns, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nanovllm.weights.tokenizer import IncrementalUTF8Decoder, Qwen4Tokenizer
from scripts import qwen4_cli as cli, qwen4_q8_deliver as delivery, qwen4_serve as serve


END_THINK = 248069
EOS = 248046
REPLACEMENT = 5513
TIMINGS = {"queue_ms", "encode_ms", "engine_ttft_ms", "ttft_ms", "total_ms"}
INVALID_FLAGS = (None, 0, 1, 1.0, "false", [])
SECRET = "private-s11-prompt"


def tokenizer():
    # Single-byte IDs are their own byte values. Also allow a merged, real U+FFFD.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    vocab = {chr(i if i in visible else next(extra)): i for i in range(256)}
    a, b, c = map(chr, b"\xef\xbf\xbd")
    vocab.update({a + b: 256, a + b + c: REPLACEMENT})
    markers = {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": EOS,
               "<think>": 248068, "</think>": END_THINK}
    return Qwen4Tokenizer(dict(vocab=vocab, merges=[[a, b], [a + b, c]]),
                          [dict(id=i, content=s, special=True) for s, i in markers.items()])


def legacy(tok):
    """The same reversible codec, exposed through the pre-S1.1 API."""
    return SimpleNamespace(encode=tok.encode, decode=tok.decode, eos_token_ids=tok.eos_token_ids)


class Source:
    """Supply model callbacks only. The tokenizer, scheduler and handlers run normally."""
    def __init__(self, tokens=()):
        self.tokens = tokens
        self.step = self.resets = 0
        self.before_token = None

    def new_state(self):
        return self

    def reset(self):
        self.resets += 1
        self.step = 0

    def generate(self, ids, *state, max_new_tokens, on_token, cancel, **kwargs):
        tokens = list(self.tokens[:max_new_tokens])
        for self.step, token in enumerate(tokens, 1):
            if self.before_token:
                self.before_token(self.step, cancel)
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            on_token(token)
        self.step += 1  # Distinguish a final flush from the last token callback.
        return dict(tokens=tokens, stop_reason="max_new_tokens",
                    decode_step_ms=[1.] * (len(tokens) - 1), decode_tok_s=1000.)


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.tok = tokenizer()

    def test_cache_special_tokens_and_unknown_ids(self):
        tok = self.tok
        self.assertEqual(tok.encode("\ufffd"), [REPLACEMENT])
        raw = tok.token_bytes(REPLACEMENT)
        self.assertIsInstance(raw, bytes)
        self.assertEqual(raw, b"\xef\xbf\xbd")
        self.assertIs(tok.token_bytes(REPLACEMENT, skip_special_tokens=True), raw)
        self.assertEqual(tok.token_bytes(EOS, skip_special_tokens=True), b"")
        self.assertEqual(tok.token_bytes(EOS), b"<|im_end|>")
        self.assertEqual(tok.token_bytes(END_THINK), b"</think>")
        self.assertEqual(tok.token_bytes(END_THINK, skip_special_tokens=True), b"")
        for skip in (True, False):
            dec = tok.incremental_decoder(skip_special_tokens=skip)
            self.assertIsInstance(dec, IncrementalUTF8Decoder)
            expected = "AB" if skip else "A</think>B<|im_end|>"
            ids = [65, END_THINK, 66, EOS]
            self.assertEqual("".join(map(dec.push, ids)) + dec.flush(), expected)
            self.assertEqual(dec.text(), tok.decode(ids, skip_special_tokens=skip))
            for bad in (-1, 999999):
                with self.assertRaises(ValueError):
                    tok.token_bytes(bad, skip_special_tokens=skip)
                with self.assertRaises(ValueError):
                    tok.decode([bad], skip_special_tokens=skip)
                with self.assertRaises(ValueError):
                    dec.push(bad)
                self.assertEqual(dec.text(), expected)

    def test_each_delta_and_final_bytes(self):
        cases = [
            (b"", []),
            ("中🙂".encode(), ["", "", "中", "", "", "", "🙂"]),
            (b"\xef\xbf\xbd\xef\xbf\xbd", ["", "", "\ufffd"] * 2),
            (b"\x80\xff\xc0\xaf", ["\ufffd"] * 4),
            (b"\xe4A\xf0\x9fB", ["", "\ufffdA", "", "", "\ufffdB"]),
            (b"A\xe4\xb8", ["A", "", ""]),
            (b"\xef\xbf\xbd\xf0\x9f\x99", ["", "", "\ufffd", "", "", ""]),
        ]
        for raw, deltas in cases:
            with self.subTest(raw=raw):
                dec = self.tok.incremental_decoder()
                for i, byte in enumerate(raw):
                    self.assertEqual(dec.push(byte), deltas[i])
                    self.assertEqual(dec.text(), "".join(deltas[:i + 1]))
                final = raw.decode(errors="replace")
                self.assertEqual(dec.flush(), final[len("".join(deltas)):])
                self.assertEqual(dec.flush(), "")
                self.assertEqual(dec.text(), final)
                self.assertEqual(dec.text().encode(), self.tok.decode(raw, True).encode())

    def test_pending_bytes_are_per_decoder_and_reset_drops_them(self):
        a, b = self.tok.incremental_decoder(), self.tok.incremental_decoder()
        self.assertEqual("".join(map(a.push, b"A\xe4\xb8")), "A")
        self.assertEqual(a.push(END_THINK), "")
        self.assertEqual("".join(map(b.push, b"B\xf0\x9f")), "B")
        self.assertEqual(a.push(0xAD), "中")
        self.assertEqual(a.text(), "A中")
        b.reset()
        self.assertEqual(b.text(), "")
        self.assertEqual(b.flush(), "")
        self.assertEqual(b.push(0x99), "\ufffd")
        self.assertEqual(b.push(REPLACEMENT), "\ufffd")
        self.assertEqual(b.text(), "\ufffd\ufffd")
        self.assertEqual(a.text(), "A中")


class CliTests(unittest.TestCase):
    def test_reject_flag_before_state_change(self):
        model = Source([65])
        for bad in INVALID_FLAGS:
            with self.subTest(flag=bad), self.assertRaisesRegex(TypeError, "incremental_decode"):
                cli.run_request(model, tokenizer(), model, [1], incremental_decode=bad)
        self.assertEqual((model.resets, model.step), (0, 0))

    def check_output(self, tok, tokens, first, *, thinking=False, incremental=True, stream=True):
        model = Source(tokens)
        out, seen = StringIO(), []
        tick_ns = 1_234_567

        def now():
            return model.step * tick_ns

        with (patch.object(cli, "perf_counter_ns", now),
              patch.object(cli, "perf_counter", lambda: now() / 1e9),
              redirect_stdout(out)):
            result = cli.run_request(model, tok, model, [1], stream=stream,
                                     enable_thinking=thinking, incremental_decode=incremental,
                                     on_token=lambda i: seen.append((i, out.getvalue())))
        expected = tok.decode(tokens, skip_special_tokens=True)
        self.assertEqual([i for i, text in seen], list(tokens))
        self.assertEqual(result["text"].encode(), expected.encode())
        self.assertEqual(out.getvalue().encode(), expected.encode() if stream else b"")
        self.assertEqual(result["first_text_ms"], None if first is None else first * tick_ns / 1e6)
        return [text for i, text in seen]

    def test_streaming_prefixes_and_incomplete_final_character(self):
        tok = tokenizer()
        raw = " \n中🙂\ufffd".encode() + b"\xff\xf0\x9f"
        for inc in (True, False):
            for stream in (True, False):
                with self.subTest(incremental=inc, stream=stream):
                    seen = self.check_output(tok, raw, 5, incremental=inc, stream=stream)
                    expected = [" ", " \n", " \n", " \n"] + [" \n中"] * 4 + [" \n中🙂"] * 3
                    expected += [" \n中🙂\ufffd"] + [" \n中🙂\ufffd\ufffd"] * 3
                    self.assertEqual(seen, expected if stream else [""] * len(raw))
                    self.check_output(tok, b"\xe4\xb8", 3, incremental=inc, stream=stream)
                    self.check_output(tok, b"\xef\xbf\xbdZ", 3, incremental=inc, stream=stream)

    def test_first_nonblank_body_character(self):
        cases = [
            ([], None),
            ([65, EOS], None),
            ([65, END_THINK, 32, 10, EOS], None),
            ([65, END_THINK, 32, 10, *"🙂".encode(), 66], 8),
            ([REPLACEMENT, END_THINK, END_THINK, REPLACEMENT, 66], 4),
            # CLI decodes one continuous stream. The pending prefix belongs to reasoning.
            ([0xE4, END_THINK, 0xB8, 0xAD, 32, 65], 6),
            ([0xE4, END_THINK, 65], 3),
            ([0xE4, END_THINK], None),
        ]
        for tokens, first in cases:
            for inc in (True, False):
                with self.subTest(tokens=tokens, incremental=inc):
                    self.check_output(tokenizer(), tokens, first, thinking=True, incremental=inc)

    def test_invalid_reasoning_tail_cannot_start_body_clock(self):
        # A buffered ED A0 can expand to TWO U+FFFD characters. Neither is body text.
        tok = tokenizer()
        prefix = [0xED, 0xA0, END_THINK]
        self.assertEqual(tok.decode(prefix, True), "\ufffd\ufffd")
        for inc in (True, False):
            for suffix, first in (([], None), ([32, 65], 5)):
                with self.subTest(incremental=inc, suffix=suffix):
                    self.check_output(tok, prefix + suffix, first, thinking=True, incremental=inc)

    def test_cli_serve_prints_once(self):
        tokens = "中🙂\ufffd".encode() + b"\xe4"
        for stream in (True, False):
            args = SimpleNamespace(max_new_tokens=32, max_len=128, prefill_chunk=32,
                                   stream=stream, ignore_eos=False, enable_thinking=False,
                                   diag_log=None)
            out, err = StringIO(), StringIO()
            with self.subTest(stream=stream), redirect_stdout(out), redirect_stderr(err):
                cli.serve(Source(tokens), tokenizer(), [[1]], args, load_s=0.)
                self.assertEqual(out.getvalue(), "中🙂\ufffd\ufffd\n")
                self.assertEqual(json.loads(err.getvalue())["text"], out.getvalue()[:-1])

    def test_abort_does_not_flush_or_reuse_partial_bytes(self):
        for error in (CancelledError, RuntimeError, ValueError):
            with self.subTest(error=error):
                tok, stop, out = tokenizer(), threading.Event(), StringIO()
                model = Source([65, 0xE4, 999999 if error is ValueError else 66])

                def stop_at_partial(token):
                    if token == 0xE4:
                        if error is CancelledError:
                            stop.set()
                        elif error is RuntimeError:
                            raise RuntimeError("observer failed")

                with redirect_stdout(out), self.assertRaises(error):
                    cli.run_request(model, tok, model, [1], cancel=stop, stream=True,
                                    on_token=stop_at_partial)
                self.assertEqual(out.getvalue(), "A")
                model.tokens = [66]
                self.assertEqual(cli.run_request(model, tok, model, [1])["text"], "B")

    def test_legacy_split_and_cutoff(self):
        tok = legacy(tokenizer())
        for inc in (True, False):
            seen = self.check_output(tok, "雪".encode() + b"\xe9", 3, incremental=inc)
            self.assertEqual(seen, ["", "", "雪", "雪"])

    def test_legacy_literal_replacement_starts_text(self):
        tok = legacy(tokenizer())
        self.assertEqual(tok.encode("\ufffd"), [REPLACEMENT])
        self.check_output(tok, [REPLACEMENT, 65], 1)


class DiagnosticLog:
    """In-memory JSONL shared by the real handler and delivery privacy reader."""
    raw = ""

    @contextmanager
    def open(self, mode="r", *, encoding):
        with StringIO(self.raw if mode == "r" else "") as stream:
            yield stream
            if mode == "a":
                self.raw += stream.getvalue()

    def records(self):
        return [json.loads(line) for line in self.raw.splitlines()]


class ServiceTests(unittest.TestCase):
    def setUp(self):
        args = serve.build_parser().parse_args(["--port", "0", "--max-queue", "1",
                                                "--request-timeout", "8"])
        args.diag_log = self.log = DiagnosticLog()
        self.source = Source()
        self.service = serve.InferenceService(args, self.source, tokenizer(), runtime={})

    @contextmanager
    def listening(self):
        with serve.InferenceServer(self.service) as server:
            self.port = server.server_port
            loop = threading.Thread(target=server.serve_forever, args=(.01,))
            loop.start()
            try:
                yield
            finally:
                server.shutdown()
                loop.join(3)
                self.assertFalse(loop.is_alive())

    @contextmanager
    def response(self, prompt=SECRET, **options):
        data = dict(messages=[dict(role="user", content=prompt)], **options)
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", serve.CHAT, json.dumps(data).encode(),
                         {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def post(self, **options):
        with self.response(**options) as response:
            return response.status, json.load(response)

    def assert_timings(self, stats, missing=()):
        self.assertTrue(TIMINGS <= stats.keys())
        for key in TIMINGS:
            if key in missing:
                self.assertIsNone(stats[key], key)
            else:
                self.assertIn(type(stats[key]), (int, float), key)
                self.assertTrue(math.isfinite(stats[key]), key)
                self.assertGreaterEqual(stats[key], 0, key)
        if stats["ttft_ms"] is not None:
            self.assertGreaterEqual(stats["total_ms"], stats["ttft_ms"])
            split = stats["queue_ms"] + stats["encode_ms"] + stats["engine_ttft_ms"]
            self.assertGreaterEqual(stats["ttft_ms"] + 1e-9, split)

    def exchange(self, tokens, *, thinking, stream):
        self.source.tokens = tokens
        with self.response(enable_thinking=thinking, stream=stream, max_tokens=len(tokens)) as r:
            self.assertEqual(r.status, 200)
            raw = r.read().decode("utf-8")
            mime = r.headers.get_content_type()
        if not stream:
            self.assertEqual(mime, "application/json")
            final = json.loads(raw)
            message = final["choices"][0]["message"]
        else:
            self.assertEqual(mime, "text/event-stream")
            *frames, done, end = raw.split("\n\n")
            self.assertEqual((done, end), ("data: [DONE]", ""))
            self.assertTrue(all(frame.startswith("data: ") for frame in frames))
            *chunks, final = [json.loads(frame[6:]) for frame in frames]
            self.assertEqual(final["choices"][0]["delta"], {})
            message = dict(role="assistant", content="")
            if thinking:
                message["reasoning_content"] = ""
            for chunk in chunks:
                self.assertEqual(chunk["id"], final["id"])
                choice, = chunk["choices"]
                self.assertIsNone(choice["finish_reason"])
                (key, delta), = choice["delta"].items()
                self.assertTrue(delta)
                if key == "reasoning_content":
                    self.assertEqual(message["content"], "")
                message[key] += delta
        self.assertEqual(final["choices"][0]["finish_reason"], "length")
        self.assertEqual(final["usage"]["completion_tokens"], len(tokens))
        self.assertEqual(final["qwen4_stats"]["stop_reason"], "max_new_tokens")
        return message, final["qwen4_stats"]

    def check_pair(self, tokens, content, reasoning=None):
        expected = dict(role="assistant", content=content)
        if reasoning is not None:
            expected["reasoning_content"] = reasoning
        missing = () if content.strip() else ("ttft_ms", "engine_ttft_ms")
        for stream in (False, True):
            with self.subTest(tokens=tokens, stream=stream):
                message, stats = self.exchange(tokens, thinking=reasoning is not None, stream=stream)
                self.assertEqual(message, expected)
                self.assert_timings(stats, missing)

    def test_http_cutoff_and_thinking_boundaries(self):
        with self.listening():
            self.check_pair([], "")
            self.check_pair(b"\xf0\x9f\x99", "")
            self.check_pair("雪雪".encode()[:-1], "雪")
            self.check_pair("中🙂\ufffd".encode(), "中🙂\ufffd")
            self.check_pair([REPLACEMENT, REPLACEMENT, 0xE4], "\ufffd\ufffd")
            self.check_pair([0xFF, 0x80], "\ufffd\ufffd")
            self.check_pair([ord("R"), REPLACEMENT, 0xE4, 0xB8, END_THINK,
                             *"🙂".encode(), END_THINK, REPLACEMENT], "🙂\ufffd", "R\ufffd")
            # The first body byte cannot complete the partial character in reasoning.
            self.check_pair([65, 0xE4, 0xB8, END_THINK, 0xAD, 66], "\ufffdB", "A")
            self.check_pair([65, END_THINK, 32, 10, 0xF0], " \n", "A")
            self.check_pair([REPLACEMENT, 0xE4], "", "\ufffd")

    def test_legacy_split_cutoff_and_boundary(self):
        self.service.tokenizer = legacy(self.service.tokenizer)
        with self.listening():
            self.check_pair("雪雪".encode()[:-1], "雪")
            self.check_pair([65, 0xE4, END_THINK, *"🙂".encode()], "🙂", "A")

    def test_legacy_literal_replacement_at_field_ends(self):
        self.service.tokenizer = legacy(self.service.tokenizer)
        self.assertEqual(self.service.tokenizer.encode("\ufffd"), [REPLACEMENT])
        with self.listening():
            self.check_pair([REPLACEMENT, END_THINK, REPLACEMENT], "\ufffd", "\ufffd")

    def test_prefix_reference_and_invalid_flags(self):
        tokens = [REPLACEMENT, 0xE4, END_THINK, *"雪🙂".encode(), REPLACEMENT, 0xF0]
        self.source.tokens = tokens

        def generate(flag):
            metrics = dict.fromkeys(serve.STATS)
            metrics.update(completion_tokens=0)
            published = []
            message = self.service.generate([1], len(tokens), dict(enable_thinking=True),
                                            threading.Event(), published.append, metrics,
                                            perf_counter_ns(), incremental_decode=flag)
            return message, published

        for bad in INVALID_FLAGS:
            with self.subTest(flag=bad), self.assertRaisesRegex(TypeError, "incremental_decode"):
                generate(bad)
        self.assertEqual(self.source.resets, 0)
        tok = self.service.tokenizer
        with patch.object(tok, "incremental_decoder", wraps=tok.incremental_decoder) as factory:
            prefix = generate(False)
            factory.assert_not_called()
            self.assertEqual(generate(True), prefix)
            factory.assert_called_once_with(skip_special_tokens=True)
        message, chunks = prefix
        self.assertEqual(message, dict(role="assistant", reasoning_content="\ufffd",
                                       content="雪🙂\ufffd"))
        self.assertEqual(chunks, [dict(reasoning_content="\ufffd"), dict(content="雪"),
                                  dict(content="🙂"), dict(content="\ufffd")])

    def wait_queued(self):
        deadline = monotonic() + 3
        while self.service.health()[1]["queue_depth"] != 1:
            self.assertLess(monotonic(), deadline, "request never queued")
            sleep(.002)

    def test_nanosecond_stages_and_first_visible_body(self):
        # Advance only at the relevant phases. A float seconds clock loses precision here.
        now = 10**18
        queue, encode, step = 12_345_678, 2_345_679, 345_671
        real_encode = self.service.tokenizer.encode

        def timed_encode(text):
            nonlocal now
            now += encode
            return real_encode(text)

        def advance(index, cancel):
            nonlocal now
            now += step

        self.source.tokens = [REPLACEMENT, END_THINK, 32, *b"\xef\xbf\xbd", 65]
        self.source.before_token = advance
        self.service.tokenizer.encode = timed_encode
        with (patch.object(serve, "perf_counter_ns", lambda: now), self.listening(),
              ThreadPoolExecutor(1) as pool):
            with self.service.scheduler.slot(threading.Event()):
                future = pool.submit(self.post, enable_thinking=True)
                self.wait_queued()
                now += queue
            status, body = future.result(5)
            self.assertEqual(status, 200)
        row, = self.log.records()
        self.assertEqual(row["request_id"], body["id"])
        expected = dict(queue_ms=queue, encode_ms=encode, engine_ttft_ms=6 * step,
                        ttft_ms=queue + encode + 6 * step, total_ms=queue + encode + 7 * step)
        for stats in (row, body["qwen4_stats"]):
            self.assert_timings(stats)
            for key, ns in expected.items():
                self.assertEqual(stats[key], ns / 1e6, key)

    def audit(self, statuses, disconnect=None):
        self.assertTrue(TIMINGS <= delivery.DIAG_NUMBERS)
        rows = self.log.records()
        self.assertCountEqual([row["status"] for row in rows], statuses)
        self.assertNotIn(SECRET, self.log.raw)
        errors = {200: None, 400: "invalid_request_error", 429: "rate_limit_error",
                  499: "client_disconnected", 504: "timeout_error"}
        for row in rows:
            self.assertEqual(row["error"], errors[row["status"]])
        boot = dict(requests={})
        if disconnect:
            boot["requests"]["disconnect"] = dict(request_id=disconnect)
        delivery.privacy(self.log, boot, [SECRET])
        self.assertEqual(boot["privacy"], dict(records=len(rows), passed=True))
        return rows

    def test_real_queue_wait_and_rejection(self):
        self.source.tokens = "中".encode()
        with self.listening(), ThreadPoolExecutor(1) as pool:
            with self.service.scheduler.slot(threading.Event()):
                started = perf_counter_ns()
                pending = pool.submit(self.post)
                self.wait_queued()
                held = perf_counter_ns()
                self.assertEqual(self.post()[0], 429)
                sleep(.04)
                lower_bound_ms = (perf_counter_ns() - held) / 1e6
                self.assertFalse(pending.done())
            status, body = pending.result(5)
            upper_bound_ms = (perf_counter_ns() - started) / 1e6
            self.assertEqual(status, 200)
        stats = body["qwen4_stats"]
        self.assert_timings(stats)
        self.assertGreaterEqual(stats["queue_ms"], lower_bound_ms)
        self.assertLessEqual(stats["queue_ms"], upper_bound_ms)
        self.assertGreaterEqual(stats["ttft_ms"] - stats["engine_ttft_ms"], lower_bound_ms)
        for row in self.audit([429, 200]):
            if row["status"] == 429:
                self.assert_timings(row, TIMINGS - {"total_ms"})
            else:
                self.assert_timings(row)
                self.assertEqual(row["request_id"], body["id"])
                for key in TIMINGS - {"total_ms"}:
                    self.assertEqual(row[key], stats[key])
                self.assertGreaterEqual(row["total_ms"], stats["total_ms"])

    def test_bad_request_timeout_and_peer_disconnect_diagnostics(self):
        cancelled = threading.Event()

        def hold_after_first(index, cancel):
            if index == 2 and cancel.wait(5):
                cancelled.set()

        with self.listening():
            self.assertEqual(self.post(stream=1)[0], 400)
            self.assertEqual(self.post(prompt="\ud800")[0], 400)
            self.source.tokens = b"XY"
            self.source.before_token = hold_after_first
            self.assertEqual(self.post(timeout_s=.5)[0], 504)
            self.assertTrue(cancelled.is_set())
            cancelled.clear()
            with self.response(stream=True) as r:
                self.assertEqual(r.status, 200)
                frame = json.loads(r.readline().removeprefix(b"data: "))
                self.assertEqual(frame["choices"][0]["delta"], {"content": "X"})
            self.assertTrue(cancelled.wait(3), "watcher failed to detect disconnect")
        rows = self.audit([400, 400, 504, 499], frame["id"])
        bad = [row for row in rows if row["status"] == 400]
        self.assertCountEqual([row["queue_ms"] is None for row in bad], [True, False])
        for row in rows:
            if row["status"] == 400:
                present = {"total_ms"} if row["queue_ms"] is None else {"total_ms", "queue_ms"}
                self.assert_timings(row, TIMINGS - present)
            else:
                self.assert_timings(row)
                self.assertEqual(row["completion_tokens"], 1)
                self.assertIsNone(row["stop_reason"])

    def test_diagnostic_timing_keys_reject_non_numbers(self):
        for key in ("queue_ms", "encode_ms", "engine_ttft_ms"):
            for value in (SECRET, True, float("inf"), float("nan")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(
                        delivery.CheckError, "diagnostic leak"):
                    self.log.raw = (json.dumps({key: value}) + "\n") * 2
                    delivery.privacy(self.log, dict(requests={}), [SECRET])


class PerformanceTests(unittest.TestCase):
    def test_2048_tokens_incremental_vs_prefix(self):
        tok = tokenizer()
        text = "中🙂!" * 256
        ids = list(text.encode())
        self.assertEqual(len(ids), 2048)
        model = Source(ids)

        def run(**kwargs):
            start = perf_counter_ns()
            result = cli.run_request(model, tok, model, [1], max_new_tokens=len(ids),
                                     max_context=4096, **kwargs)
            elapsed = perf_counter_ns() - start
            self.assertEqual(result["tokens"], ids)
            self.assertEqual(result["text"].encode(), text.encode())
            return elapsed

        # Warm the byte cache and check that the default processes each token once.
        with patch.object(tok, "token_bytes", wraps=tok.token_bytes) as read:
            run()
            self.assertEqual(read.call_count, len(ids))
        incremental, prefix = [], []
        for _ in range(3):
            prefix.append(run(incremental_decode=False))
            incremental.append(run())
        self.assertLess(median(incremental), median(prefix), (incremental, prefix))


if __name__ == "__main__":
    unittest.main()
