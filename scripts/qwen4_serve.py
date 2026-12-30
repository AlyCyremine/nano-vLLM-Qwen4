"""Local, single-slot Qwen4 chat completions over HTTP and SSE."""
from collections import deque
from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import sys
import threading
from time import monotonic, perf_counter_ns, time
from uuid import uuid4

if __package__:
    from . import qwen4_cli as cli
else:
    import qwen4_cli as cli
from nanovllm.weights.tokenizer import render_messages, streaming_decoder

MODEL = "qwen4-35b-a3b"
CHAT = "/v1/chat/completions"
ROUTES = {"/health": "GET", "/v1/models": "GET", CHAT: "POST"}
STATS = ("queue_ms", "encode_ms", "engine_ttft_ms", "ttft_ms", "decode_tok_s", "total_ms",
         "stop_reason", "prefix_reused", "reused_tokens", "prefilled_tokens")


class _Parser(cli._EngineParser):
    def parse_known_args(self, args=None, namespace=None):
        parsed, rest = super().parse_known_args(args, namespace)
        if parsed.max_len is None:
            parsed.max_len = 8192 if parsed.engine_mode == "q6" else 1024
        return parsed, rest


def build_parser():
    parser = _Parser(description=__doc__, allow_abbrev=False)
    cli.add_paths(parser, binary=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--engine-mode", choices=("q6", "q5"), default="q6")
    parser.add_argument("--expert-policy", default="static-b")
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--max-len", type=int)
    for flag in ("allow-non-loopback", "reuse-prefix", "no-fast-qsa", "allow-unverified-binary"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--max-queue", type=int, default=0)
    parser.add_argument("--request-timeout", type=float, default=300.)
    parser.add_argument("--default-max-tokens", type=int, default=256)
    parser.add_argument("--max-body-bytes", type=int, default=2 * 1024 * 1024)
    parser.add_argument("--diag-log", type=Path)
    parser.add_argument("--ready-file", type=Path)
    return parser


def validate_args(args):
    if not args.allow_non_loopback and args.host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Non-loopback binding requires --allow-non-loopback")
    if not 0 <= args.port <= 65535:
        raise ValueError("--port must be in 0..65535")
    if args.max_queue < 0 or args.default_max_tokens < 0 or args.max_body_bytes <= 0:
        raise ValueError("Require nonnegative queue and token limits and positive body limit")
    if not 0 < args.request_timeout <= threading.TIMEOUT_MAX or not math.isfinite(args.request_timeout):
        raise ValueError("--request-timeout must be positive, finite and supported by threading")
    for path in (args.diag_log, args.ready_file):
        if path and (not path.parent.is_dir() or path.is_dir()):
            raise ValueError("Invalid diagnostic or readiness path")
    if args.diag_log and args.ready_file and args.diag_log.resolve() == args.ready_file.resolve():
        raise ValueError("Diagnostic and readiness paths must differ")
    # Delegate engine, policy, chunk, thread and binary checks to the CLI.
    check = cli.build_parser().parse_args([])
    vars(check).update(vars(args))
    check.prompt = ["validation"]
    check.diag_log = None
    cli.validate_args(check)


class RequestError(Exception):
    def __init__(self, status, message, kind="invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.kind = kind


class SingleSlotScheduler:
    def __init__(self, max_queue=0):
        self.max_queue = max_queue
        self.lock = threading.Condition()
        self.active = 0
        self.active_cancel = None
        self.closing = False
        self._queue = deque()

    @property
    def waiting(self):
        return len(self._queue)

    def close(self):
        with self.lock:
            self.closing = True
            if self.active_cancel is not None:
                self.active_cancel.set()
            self.lock.notify_all()

    @contextmanager
    def slot(self, cancel):
        with self.lock:
            if self.closing:
                raise RequestError(503, "Server shutting down", "server_error")
            if self.active + self.waiting >= 1 + self.max_queue:
                raise RequestError(429, "Server busy (single-slot queue full)", "rate_limit_error")
            self._queue.append(cancel)
            try:
                while self.active or self._queue[0] is not cancel:
                    if self.closing or cancel.is_set():
                        raise CancelledError()
                    self.lock.wait()
                if self.closing or cancel.is_set():
                    raise CancelledError()
                self.active = 1
                self.active_cancel = cancel
            finally:
                self._queue.remove(cancel)
                self.lock.notify_all()
        try:
            yield
        finally:
            with self.lock:
                self.active = 0
                self.active_cancel = None
                self.lock.notify_all()


def parse_request(data, args):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    unsupported = data.keys() - {"model", "messages", "max_tokens", "max_completion_tokens",
                                 "stream", "enable_thinking", "ignore_eos", "temperature", "n", "timeout_s"}
    if unsupported:
        raise ValueError("Unsupported fields: " + ", ".join(json.dumps(k) for k in sorted(unsupported)))
    if data.get("model", MODEL) != MODEL:
        raise ValueError(f"model must be {MODEL}")
    for key in ("stream", "enable_thinking", "ignore_eos"):
        if type(data.get(key, False)) is not bool:
            raise ValueError(f"{key} must be boolean")
    temperature = data.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("Only deterministic greedy decoding (temperature=0) is supported")
    if type(data.get("n", 1)) is not int or data.get("n", 1) != 1:
        raise ValueError("Only n=1 is supported")
    for key in ("max_tokens", "max_completion_tokens"):
        if key in data and (type(data[key]) is not int or data[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    limit = data.get("max_tokens", data.get("max_completion_tokens", args.default_max_tokens))
    if data.get("max_completion_tokens", limit) != limit:
        raise ValueError("max_tokens and max_completion_tokens must agree")
    timeout = data.get("timeout_s", args.request_timeout)
    if type(timeout) not in (float, int) or not 0 < timeout <= args.request_timeout:
        raise ValueError(f"timeout_s must be positive and at most {args.request_timeout}")
    prompt = render_messages(data.get("messages"), enable_thinking=data.get("enable_thinking", False))
    if cli.MEDIA_MARKER.search(prompt):
        raise ValueError("Multimodal input is unsupported")
    return prompt, limit, timeout


class InferenceService:
    def __init__(self, args, model, tokenizer, *, runtime=None, state=None):
        self.args = args
        self.model = model
        self.tokenizer = tokenizer
        self.state = model.new_state() if state is None else state
        self.session = model.new_session(self.state) if args.reuse_prefix else None
        self.scheduler = SingleSlotScheduler(args.max_queue)
        self.log_lock = threading.Lock()
        self.runtime = cli.runtime_metadata(args) if runtime is None else dict(runtime)
        self.runtime.pop("dll_path", None)
        torch = sys.modules.get("torch")
        self.runtime.update(max_len=args.max_len, reuse_prefix=args.reuse_prefix,
                            python=sys.version.split()[0], torch=getattr(torch, "__version__", None),
                            cuda=getattr(getattr(torch, "version", None), "cuda", None))

    def health(self):
        s = self.scheduler
        with s.lock:
            session = self.session
            prefix = dict(enabled=session is not None,
                          committed_tokens=len(getattr(session, "committed_ids", ())),
                          hits=getattr(session, "hits", 0), misses=getattr(session, "misses", 0),
                          resets=getattr(session, "resets", 0))
            return (503 if s.closing else 200), dict(
                status="shutting_down" if s.closing else "ok", busy=bool(s.active),
                queue_depth=s.waiting, max_queue=s.max_queue, runtime=self.runtime,
                prefix_session=prefix)

    def generate(self, ids, limit, data, cancel, publish, metrics, started_ns, *,
                 incremental_decode: bool = True):
        gen_start_ns = perf_counter_ns()
        decoder = streaming_decoder(self.tokenizer, incremental_decode=incremental_decode)
        message = dict(role="assistant", content="")
        field = "content"
        if data.get("enable_thinking"):
            field = "reasoning_content"

        def receive(token):
            nonlocal field
            if cancel.is_set():
                raise CancelledError()
            metrics["completion_tokens"] += 1
            if field == "reasoning_content" and token == 248069:
                message[field] = decoder.text()
                decoder.reset()
                field = "content"
                return
            delta = decoder.push(token)
            if field == "content" and metrics["ttft_ms"] is None and delta.strip():
                now_ns = perf_counter_ns()
                metrics["ttft_ms"] = (now_ns - started_ns) / 1e6
                metrics["engine_ttft_ms"] = (now_ns - gen_start_ns) / 1e6
            if publish and delta:
                publish({field: delta})

        options = dict(max_new_tokens=limit, max_context=self.args.max_len,
                       prefill_chunk=self.args.prefill_chunk, stop_token_ids=self.tokenizer.eos_token_ids,
                       ignore_eos=data.get("ignore_eos", False), cancel=cancel, on_token=receive)
        if self.session is None:
            self.state.reset()
            result = self.model.generate(ids, self.state, **options)
        else:
            result = self.session.generate(ids, **options)
        # Never flush partial UTF-8 at a field boundary or generation cutoff.
        message[field] = decoder.text()
        metrics.update(completion_tokens=len(result["tokens"]), decode_tok_s=result.get("decode_tok_s"),
                       total_ms=(perf_counter_ns() - started_ns) / 1e6, stop_reason=result["stop_reason"],
                       prefix_reused=result.get("prefix_reused", False),
                       reused_tokens=result.get("reused_tokens", 0),
                       prefilled_tokens=result.get("prefilled_tokens", len(ids) if result["tokens"] else 0))
        return message


class ChatHandler(BaseHTTPRequestHandler):
    # HTTP/1.0 closes each response, including streams without a Content-Length.
    def log_message(self, *args):
        pass  # Never log raw paths, headers or request lines.

    def __getattr__(self, name):
        if name.startswith("do_"):
            return self.dispatch
        raise AttributeError(name)

    def respond(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def event(self, payload):
        try:
            if not self.streaming:
                self.streaming = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
            raw = "[DONE]" if payload is None else json.dumps(payload, ensure_ascii=False)
            self.wfile.write(f"data: {raw}\n\n".encode())
            self.wfile.flush()
        except OSError:
            self.disconnected = True
            self.cancel.set()
            raise CancelledError() from None

    def read_body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()
                or len(lengths[0]) > 20 or "Transfer-Encoding" in self.headers):
            raise ValueError("Expected one valid Content-Length")
        length = int(lengths[0])
        if length > self.service.args.max_body_bytes:
            raise ValueError("Request body exceeds --max-body-bytes")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Incomplete request body")
        try:
            return json.loads(raw.decode("utf-8"), parse_constant=_invalid_constant)
        except (ValueError, RecursionError):
            raise ValueError("Invalid JSON body") from None

    def watch_peer(self, finished):
        # Detect abandoned queued requests and disconnects during long prefills.
        while not finished.wait(.05):
            try:
                if not select.select([self.connection], [], [], 0)[0]:
                    continue
                if self.connection.recv(1, socket.MSG_PEEK):
                    continue
            except OSError:
                pass
            self.disconnected = True
            self.cancel.set()
            with self.service.scheduler.lock:
                self.service.scheduler.lock.notify_all()
            return

    def chat(self):
        service = self.service
        try:
            data = self.read_body()
            prompt, limit, timeout = parse_request(data, service.args)
        except ValueError as exc:
            raise RequestError(400, str(exc)) from None

        stream = data.get("stream", False)
        base = dict(id=self.metrics["request_id"], created=int(time()), model=MODEL,
                    object="chat.completion.chunk" if stream else "chat.completion")

        def publish(delta):
            remaining = deadline - monotonic()
            if remaining <= 0 or self.cancel.is_set():
                self.cancel.set()
                raise CancelledError()
            self.connection.settimeout(min(30., remaining))
            self.event(dict(base, choices=[dict(index=0, delta=delta, finish_reason=None)]))

        def expire():
            self.timed_out = True
            self.cancel.set()
            with service.scheduler.lock:
                service.scheduler.lock.notify_all()

        deadline = self.started + timeout
        timer = threading.Timer(max(0., deadline - monotonic()), expire)
        finished = threading.Event()
        watcher = threading.Thread(target=self.watch_peer, args=(finished,))
        timer.start()
        try:
            watcher.start()
            queue_start_ns = perf_counter_ns()
            with service.scheduler.slot(self.cancel):
                self.metrics["queue_ms"] = (perf_counter_ns() - queue_start_ns) / 1e6
                try:
                    enc_start_ns = perf_counter_ns()
                    ids = service.tokenizer.encode(prompt)
                    self.metrics["encode_ms"] = (perf_counter_ns() - enc_start_ns) / 1e6
                    cli.validate_ids(ids, service.args.max_len)
                except UnicodeError:
                    raise RequestError(400, "Invalid Unicode text") from None
                except ValueError as exc:
                    raise RequestError(400, str(exc)) from None
                self.metrics["prompt_tokens"] = len(ids)
                if self.cancel.is_set() or monotonic() >= deadline:
                    raise CancelledError()
                message = service.generate(ids, limit, data, self.cancel, publish if stream else None,
                                           self.metrics, self.started_ns)
                # A successful return commits state, even if expiry raced with it.
                if self.disconnected:
                    raise CancelledError()
        except CancelledError:
            if self.disconnected:
                raise RequestError(499, "Client disconnected", "client_disconnected") from None
            if self.timed_out or monotonic() >= deadline:
                raise RequestError(504, "Request timed out", "timeout_error") from None
            raise RequestError(503, "Request cancelled", "server_error") from None
        finally:
            timer.cancel()
            finished.set()
            if watcher.ident is not None:
                watcher.join()

        if stream:
            self.connection.settimeout(30.)
        stats = {k: self.metrics[k] for k in STATS}
        count = self.metrics["completion_tokens"]
        usage = dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids) + count)
        choice = dict(index=0, finish_reason="stop" if stats["stop_reason"] == "eos" else "length")
        response = dict(base, usage=usage, qwen4_stats=stats, choices=[choice])
        if stream:
            choice["delta"] = {}
            self.event(response)
            self.event(None)
        else:
            choice["message"] = message
            self.respond(200, response)

    def route(self, path):
        if path not in ROUTES:
            raise RequestError(404, "Unknown path")
        if self.command != ROUTES[path]:
            raise RequestError(405, "Method not allowed")
        if path == "/health":
            status, payload = self.service.health()
            self.respond(status, payload)
            return status
        if path == "/v1/models":
            args = self.service.args
            model = dict(id=MODEL, object="model", owned_by="local", max_context=args.max_len,
                         engine_mode=args.engine_mode, reuse_prefix=args.reuse_prefix)
            self.respond(200, dict(object="list", data=[model]))
        else:
            self.chat()
        return 200

    def dispatch(self):
        self.started = monotonic()
        self.started_ns = perf_counter_ns()
        self.service = self.server.service
        self.cancel = threading.Event()
        self.streaming = self.disconnected = self.timed_out = False
        path = self.path.partition("?")[0]
        self.metrics = dict.fromkeys(STATS)
        self.metrics.update(ts=time(), request_id="chatcmpl-" + uuid4().hex,
                            path=path if path in ROUTES else "<unknown>",
                            prompt_tokens=0, completion_tokens=0, error=None)
        status = 500
        try:
            try:
                status = self.route(path)
                return
            except RequestError as exc:
                status, message, kind = exc.status, str(exc), exc.kind
            except TimeoutError:
                status, message, kind = 504, "Request timed out", "timeout_error"
            except (ConnectionError, CancelledError):
                status, message, kind = 499, "Client disconnected", "client_disconnected"
            except Exception:
                status, message, kind = 500, "Internal server error", "server_error"
            self.metrics["error"] = kind
            if status != 499:
                payload = dict(error=dict(message=message, type=kind))
                if self.streaming:
                    self.event(payload)
                    self.event(None)
                else:
                    self.respond(status, payload)
        except (OSError, CancelledError):
            status = 499
            self.metrics["error"] = "client_disconnected"
        finally:
            self.metrics.update(status=status, total_ms=(perf_counter_ns() - self.started_ns) / 1e6)
            path = self.service.args.diag_log
            if path:
                try:
                    with self.service.log_lock, path.open("a", encoding="utf-8") as log:
                        print(json.dumps(self.metrics), file=log)
                except OSError:
                    print("Cannot append diagnostic log", file=sys.stderr)


def _invalid_constant(value):
    raise ValueError("Invalid JSON number")


class InferenceServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, service):
        self.service = service
        args = service.args
        if ":" in args.host:
            self.address_family = socket.AF_INET6
        self.stopping = threading.Event()
        self.loop_lock = threading.Lock()
        self.clients = set()
        self.clients_lock = threading.Lock()
        super().__init__((args.host, args.port), ChatHandler)

    def process_request_thread(self, request, client_address):
        with self.clients_lock:
            if self.stopping.is_set():
                self.shutdown_request(request)
                return
            self.clients.add(request)
        try:
            request.settimeout(min(30., self.service.args.request_timeout))
            super().process_request_thread(request, client_address)
        finally:
            with self.clients_lock:
                self.clients.discard(request)

    def serve_forever(self, poll_interval=.1):
        # Unlike BaseServer.shutdown(), close() also works before the loop starts.
        with self.loop_lock:
            self.timeout = poll_interval
            while not self.stopping.is_set():
                self.handle_request()

    def shutdown(self):
        self.service.scheduler.close()
        self.stopping.set()
        with self.loop_lock, self.clients_lock:
            for conn in self.clients:
                try:
                    conn.shutdown(socket.SHUT_RD)
                except OSError:
                    pass

    def close(self):
        self.shutdown()
        self.server_close()  # ThreadingMixIn joins handlers before resources are released.

    def __exit__(self, *exc):
        self.close()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        cli.resolve_paths(args)
        cli.verify_bridge_binary(args.dll_dir, args.binary, allow_unverified=args.allow_unverified_binary)
        spec, tokenizer = cli.load_metadata(args.config_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    from nanovllm.weights.manifest import WeightStore
    with ExitStack() as stack:
        store = stack.enter_context(WeightStore(args.model, rehash=args.rehash))
        model, _, _ = cli.load_model(stack, store, spec, args, max_len=args.max_len, threads=args.threads)
        state = model.new_state()
        if args.engine_mode == "q6":
            cli.check_capacity(model, state, args.max_len)
        serve(InferenceService(args, model, tokenizer, state=state))
        del state


def serve(service):
    args = service.args
    with ExitStack() as stack:
        server = stack.enter_context(InferenceServer(service))

        def stop(signum, frame):
            server.stopping.set()

        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
            if sig is not None:
                stack.callback(signal.signal, sig, signal.signal(sig, stop))
        host, port = server.server_address[:2]
        ready = json.dumps(dict(host=host, port=port, pid=os.getpid(), runtime=service.runtime))
        print(ready, file=sys.stderr, flush=True)
        if args.ready_file:
            temp = args.ready_file.with_name(args.ready_file.name + "." + uuid4().hex + ".tmp")
            temp.write_text(ready, encoding="utf-8")
            temp.replace(args.ready_file)
        server.serve_forever()


if __name__ == "__main__":
    main()
