"""Offline Qwen4 text inference, one reusable state per process."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter, perf_counter_ns

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from nanovllm.qwen4_config import Qwen4Spec
from nanovllm.weights.tokenizer import Qwen4Tokenizer, render_chat, render_followup, streaming_decoder

Q7_MAX_LEN = 32768
VOCAB_SIZE = 248320
BRIDGE_SHA256 = {
    "q3_bridge.dll": "9e9e7183b370afdc1592932212a5cd074c40c6322d19b788a3960772a852ca68",
    "q5_bridge.dll": "6736f12fa6b66d730bb40043b54ecb24e65f338ba6b972a32dad2de891f3768d",
    "q6_bridge.dll": "a0658526df8ba58716fba60fd5196e60b2b47db4df07cb89e406b9be5c168b21",
}
MEDIA_IDS = {248053, 248054, 248055, 248056, 248057, 248070, 248071, 248076}
MEDIA_MARKER = re.compile(r"<\|(?:image|video|vision|audio)[^|]*\|>", re.I)


class _EngineParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        parsed, remaining = super().parse_known_args(args, namespace)
        if parsed.binary is None:
            parsed.binary = f"{parsed.engine_mode}_bridge.dll"
        return parsed, remaining


def add_paths(parser, *, binary="q5_bridge.dll"):
    parser.add_argument("--model", type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--dll-dir", type=Path)
    parser.add_argument("--binary", default=binary)
    parser.add_argument("--rehash", action="store_true")


def build_parser():
    parser = _EngineParser(description=__doc__, allow_abbrev=False)
    add_paths(parser, binary=None)
    parser.add_argument("--allow-unverified-binary", action="store_true",
                        help="Allow locally rebuilt bridges with a different SHA-256")
    parser.add_argument("--engine-mode", choices=("q5", "q6"), default="q5")
    parser.add_argument("--no-fast-qsa", action="store_true")
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--multi-turn", action="store_true")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--expert-policy", default="static-b",
                        help="static-b (recommended default), Q6 static-gpu-layers or "
                             "Q6 dynamic-cache (experimental)")
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--system")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--ids", action="append", default=[])
    parser.add_argument("--ids-file", type=Path, action="append", default=[])
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--diag-log", type=Path)
    parser.add_argument("--enable-mtp", action="store_true")
    parser.add_argument("--image", nargs="?", const="")
    parser.add_argument("--video", nargs="?", const="")
    return parser


def validate_binary(binary):
    if (not binary or binary != binary.strip() or binary in (".", "..")
            or any(c in binary for c in "/\\:\0")):
        raise ValueError("--binary requires a single DLL filename")


def verify_bridge_binary(dll_dir, binary, *, allow_unverified=False):
    validate_binary(binary)
    path = (Path(dll_dir) / binary).resolve()
    if not path.is_file():
        raise ValueError(f"Bridge DLL not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = BRIDGE_SHA256.get(binary.lower())
    if expected and not allow_unverified and digest != expected:
        raise ValueError(f"Bridge SHA-256 mismatch for {path}: actual {digest}, expected {expected}")
    return path, digest


def validate_ids(ids, max_len):
    if not 0 < len(ids) < max_len:
        raise ValueError("Expected a nonempty input shorter than --max-len")
    if any(not 0 <= token < VOCAB_SIZE for token in ids):
        raise ValueError("Token ID outside Qwen4 vocabulary")
    if MEDIA_IDS.intersection(ids):
        raise ValueError("Multimodal token IDs are unsupported")


def max_allowed_length(args):
    return Q7_MAX_LEN if args.engine_mode == "q6" and args.expert_policy == "static-b" else 1024


def validate_args(args):
    if getattr(args, "reuse_prefix", False) and args.engine_mode != "q6":
        raise ValueError("--reuse-prefix requires --engine-mode q6")
    if getattr(args, "multi_turn", False):
        if not args.reuse_prefix:
            raise ValueError("--multi-turn requires --reuse-prefix")
        if not args.prompt or args.ids or args.ids_file:
            raise ValueError("--multi-turn requires --prompt only, without --ids or --ids-file")
    if args.enable_mtp:
        raise ValueError("--enable-mtp is unsupported")
    if args.image is not None or args.video is not None:
        raise ValueError("--image and --video are unsupported")
    max_allowed = max_allowed_length(args)
    if not 2 <= args.max_len <= max_allowed:
        raise ValueError(f"--max-len must be in 2..{max_allowed}")
    q6 = args.engine_mode == "q6"
    max_chunk = 256 if q6 else 128
    if not 1 <= args.prefill_chunk <= max_chunk:
        raise ValueError(f"--prefill-chunk must be in 1..{max_chunk}")
    if args.max_new_tokens < 0 or not 1 <= args.threads <= 64:
        raise ValueError("--max-new-tokens must be nonnegative and --threads must be in 1..64")
    if args.expert_policy == "static-b":
        if args.cache_mib != 0:
            raise ValueError("static-b requires --cache-mib 0")
    elif q6 and args.expert_policy in ("static-gpu-layers", "dynamic-cache"):
        if not 0 < args.cache_mib <= 2048:
            raise ValueError("GPU experts require --cache-mib in 1..2048")
    else:
        raise ValueError(f"Unsupported --expert-policy for {args.engine_mode}")
    validate_binary(args.binary)
    if args.diag_log is not None:
        if not args.diag_log.parent.is_dir():
            raise ValueError("--diag-log parent directory does not exist")
        if args.diag_log.exists():
            raise ValueError("Existing --diag-log path")
    if not (args.prompt or args.ids or args.ids_file):
        raise ValueError("Specify --prompt, --ids or --ids-file")
    if any(not prompt.strip() for prompt in args.prompt):
        raise ValueError("Empty prompt")
    if any(MEDIA_MARKER.search(text) for text in [*args.prompt, args.system or ""]):
        raise ValueError("Multimodal input is unsupported")
    try:
        raw = args.ids + [path.read_text(encoding="utf-8-sig") for path in args.ids_file]
    except OSError as exc:
        raise ValueError(f"Cannot read --ids-file: {exc}") from exc
    fixed = []
    for value in raw:
        if not re.fullmatch(r"\s*[0-9]+(?:\s*,\s*[0-9]+|\s+[0-9]+)*\s*", value):
            raise ValueError("Expected comma or whitespace separated integer IDs")
        ids = [int(token) for token in value.replace(",", " ").split()]
        validate_ids(ids, args.max_len)
        fixed.append(ids)
    return fixed


def resolve_paths(args, root=None):
    if root is None and (args.model is None or args.dll_dir is None):
        from qwen4_q4 import deployment
        root = deployment()
    args.model = args.model or root / "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"
    args.config_dir = args.config_dir or args.model.parent / "hf-metadata"
    args.dll_dir = args.dll_dir or root / "runtime/b13735/win"


def load_metadata(config_dir):
    spec = Qwen4Spec.parse(json.loads((config_dir / "config.json").read_bytes()))
    return spec, Qwen4Tokenizer.from_dir(config_dir)


def load_model(stack, store, spec, args, *, max_len=1024, threads=8):
    args.dll_path, args.dll_sha256 = verify_bridge_binary(
        args.dll_dir, args.binary, allow_unverified=getattr(args, "allow_unverified_binary", False))
    import torch
    from qwen4_q2 import memory

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    options = {}
    q6 = getattr(args, "engine_mode", "q5") == "q6"
    if q6:
        stack.callback(_release_q6_workspaces)
        from nanovllm.models.qwen4_q6 import Qwen4Q6Model as Model
        from nanovllm.weights.q6_bridge import (Q6Backend as Backend, Q6Resident as Resident,
                                                plan_q6_memory)
        max_allowed = max_allowed_length(args)
        policy = dict(length=max_len, expert_policy=args.expert_policy, cache_mib=args.cache_mib,
                      max_length=max_allowed, prefill_chunk=args.prefill_chunk, compact_state=True,
                      chunked_attn=True)
        # Match the benchmark's pre-arena check, then verify actual backend padding below.
        initial = memory()
        if max_len <= 1024:
            # Keep the frozen Q6 benchmark's admission floor for existing slots.
            plan_q6_memory(store, None, initial, length=max_len,
                           expert_policy=args.expert_policy, cache_mib=args.cache_mib, chunked_attn=True)
        else:
            plan_q6_memory(store, None, initial, **policy)
    else:
        from nanovllm.models.qwen4_moe import Qwen4TextModel as Model
        from nanovllm.weights.grouped import GroupedBackend as Backend, ResidentV3 as Resident

    cpu = stack.enter_context(Backend(args.dll_dir, "cpu", threads, binary=args.binary))
    gpu = stack.enter_context(Backend(args.dll_dir, "cuda:0", threads, binary=args.binary))
    mem = memory()
    if q6:
        budget = plan_q6_memory(store, gpu, mem, **policy)
        expert_gpu = None
        if budget["expert_scratch"]:
            expert_gpu = stack.enter_context(Backend(
                args.dll_dir, "cuda:0", threads, binary=args.binary,
                scratch_bytes=budget["expert_scratch"]))
        options.update(expert_policy=args.expert_policy, cache_mib=args.cache_mib,
                       gpu_expert_backend=expert_gpu, fast_qsa=not args.no_fast_qsa)
        options.update(compact_index_raw=True, sparse_decode=True, chunked_attn=True)
        resident = stack.enter_context(Resident(store, gpu, mem, length=max_len,
                                                max_length=max_allowed, check_memory=False))
    else:
        resident = stack.enter_context(Resident(store, gpu, mem, length=max_len))
    model = stack.enter_context(Model.from_resident(
        store, resident, cpu, spec, max_seq_len=max_len, **options))
    torch.cuda.synchronize()
    return model, cpu, gpu


def run_request(model, tokenizer, state, prompt_ids, *, max_new_tokens=64, max_context=1024,
                prefill_chunk=128, ignore_eos=False, stream=False, cancel=None, on_token=None,
                enable_thinking=False, session=None, incremental_decode: bool = True):
    """Measure first visible UTF-8 output, letting an optional session manage the slot."""
    decoder = streaming_decoder(tokenizer, incremental_decode=incremental_decode)
    if session is None:
        state.reset()
    first_text_ms = None
    in_body = not enable_thinking
    reasoning_chars_left = 0

    def publish(delta):
        nonlocal first_text_ms, reasoning_chars_left
        if not delta:
            return
        if in_body and first_text_ms is None:
            skipped = min(reasoning_chars_left, len(delta))
            body = delta[skipped:]
            reasoning_chars_left -= skipped
            if body.strip():
                first_text_ms = (clock_ns() - started_ns) / 1e6
        if stream:
            sys.stdout.write(delta)
            sys.stdout.flush()

    def receive(token):
        nonlocal in_body, reasoning_chars_left
        publish(decoder.push(token))
        if not in_body and token == 248069:
            # CLI decodes one continuous byte stream. The old body offset
            # counted all characters from finalizing the reasoning prefix.
            reasoning_chars_left = getattr(decoder, "pending_chars", 0)
            in_body = True
        if on_token is not None:
            on_token(token)

    # Preserve the legacy clock hook for decode-only callers.
    clock_ns = (perf_counter_ns if callable(getattr(tokenizer, "incremental_decoder", None))
                else lambda: round(perf_counter() * 1e9))
    started_ns = clock_ns()
    options = dict(max_new_tokens=max_new_tokens, max_context=max_context,
                   prefill_chunk=prefill_chunk, stop_token_ids=tokenizer.eos_token_ids,
                   ignore_eos=ignore_eos, cancel=cancel, on_token=receive)
    result = (model.generate(prompt_ids, state, **options) if session is None
              else session.generate(prompt_ids, **options))
    publish(decoder.flush())
    text = decoder.text()
    steps = result["decode_step_ms"]
    result.update(text=text, first_text_ms=first_text_ms, prompt_tokens=len(prompt_ids),
                  max_context=max_context, prefill_chunk=prefill_chunk, max_new_tokens=max_new_tokens,
                  decode_tok_s=result["decode_tok_s"] if steps else None,
                  decode_median_ms=median(steps) if steps else None,
                  decode_max_ms=max(steps, default=None))
    return result


def runtime_metadata(args):
    def git(*argv):
        return subprocess.check_output(["git", *argv], cwd=REPO, stderr=subprocess.DEVNULL,
                                       timeout=3).strip()

    try:
        commit = git("rev-parse", "HEAD").decode("ascii")
        dirty = bool(git("--no-optional-locks", "status", "--porcelain"))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        commit = dirty = None
    runtime = {key: getattr(args, key, None) for key in
               ("engine_mode", "binary", "dll_sha256", "expert_policy", "cache_mib",
                "threads", "prefill_chunk")}
    # Preserve the original default 1K diagnostic schema.
    if getattr(args, "max_len", 1024) != 1024:
        runtime["max_len"] = args.max_len
    if getattr(args, "reuse_prefix", False):
        runtime["reuse_prefix"] = True
        if getattr(args, "multi_turn", False):
            runtime["multi_turn"] = True
    path = getattr(args, "dll_path", None)
    runtime.update(dll_path=str(path) if path else None, git_commit=commit, git_dirty=dirty,
                   fast_qsa=runtime["engine_mode"] == "q6" and not getattr(args, "no_fast_qsa", False))
    return runtime


def check_capacity(model, state, length):
    if (len(model.qsa) != 10 or model.qsa.keys() != state.qsa.keys()
            or any(layer.cfg.max_seq_len != length or state.qsa[i].k_cache.shape[0] != length
                   for i, layer in model.qsa.items())):
        raise RuntimeError("QSA slot capacity mismatch")


def followup_ids(tokenizer, previous, tokens, prompt, *, enable_thinking=False):
    reply = list(tokens)
    if reply and reply[-1] == 248044:
        reply[-1] = 248046
    elif not reply or reply[-1] != 248046:
        reply.append(248046)
    return previous + reply + tokenizer.encode(render_followup(prompt, enable_thinking=enable_thinking))


def serve(model, tokenizer, requests, args, load_s):
    state = model.new_state()
    if getattr(args, "engine_mode", "q5") == "q6":
        check_capacity(model, state, args.max_len)
    runtime = runtime_metadata(args)
    report = dict(load_s=load_s, runtime=runtime, requests=[])
    options = {}
    if getattr(args, "reuse_prefix", False):
        options["session"] = model.new_session(state)
    multi = getattr(args, "multi_turn", False)
    previous = None
    for turn, request in enumerate(args.prompt if multi else requests):
        if multi:
            if turn == 0:
                ids = requests[0]
            else:
                ids = followup_ids(tokenizer, previous, report["requests"][-1]["tokens"],
                                   request, enable_thinking=args.enable_thinking)
            try:
                validate_ids(ids, args.max_len)
            except ValueError as exc:
                detail = f"Turn {turn + 1} ({len(ids)} tokens, --max-len {args.max_len})"
                raise ValueError(f"{detail}: {exc}") from exc
            previous = ids
        else:
            ids = request
        result = run_request(model, tokenizer, state, ids, max_new_tokens=args.max_new_tokens,
                             max_context=args.max_len, prefill_chunk=args.prefill_chunk,
                             ignore_eos=args.ignore_eos, stream=args.stream,
                             enable_thinking=args.enable_thinking, **options)
        report["requests"].append(result)
        if not args.stream:
            sys.stdout.write(result["text"])
        print(flush=True)
        print(json.dumps(dict(load_s=load_s, runtime=runtime, **result), ensure_ascii=False),
              file=sys.stderr)
    if args.diag_log:
        with args.diag_log.open("x", encoding="utf-8") as log:
            json.dump(report, log, ensure_ascii=False, indent=2, allow_nan=False)


def _release_q6_workspaces():
    # PyTorch 2.9 retains cuBLAS workspaces after the last model tensor dies.
    import torch

    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if torch.cuda.is_initialized():
        if clear is not None:
            clear()
        # Return cached blocks before the next slot's device-wide admission check.
        torch.cuda.empty_cache()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        fixed = validate_args(args)
        resolve_paths(args)
        spec, tokenizer = load_metadata(args.config_dir)
        prompts = args.prompt[:1] if args.multi_turn else args.prompt
        requests = [tokenizer.encode(render_chat(prompt, system=args.system,
                                                enable_thinking=args.enable_thinking))
                    for prompt in prompts] + fixed
        for ids in requests:
            validate_ids(ids, args.max_len)
            tokenizer.decode(ids)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    from nanovllm.weights.manifest import WeightStore
    with ExitStack() as stack:
        started = perf_counter()
        store = stack.enter_context(WeightStore(args.model, rehash=args.rehash))
        model, _, _ = load_model(stack, store, spec, args, max_len=args.max_len, threads=args.threads)
        serve(model, tokenizer, requests, args, perf_counter() - started)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
