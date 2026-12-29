"""Offline Qwen4 text inference, one reusable state per process."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from nanovllm.qwen4_config import Qwen4Spec
from nanovllm.weights.tokenizer import Qwen4Tokenizer, render_chat

VOCAB_SIZE = 248320
MEDIA_IDS = {248053, 248054, 248055, 248056, 248057, 248070, 248071, 248076}
MEDIA_MARKER = re.compile(r"<\|(?:image|video|vision|audio)[^|]*\|>", re.I)


def add_paths(parser):
    parser.add_argument("--model", type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--dll-dir", type=Path)
    parser.add_argument("--binary", default="q5_bridge.dll")
    parser.add_argument("--rehash", action="store_true")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_paths(parser)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--expert-policy", default="static-b")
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


def validate_ids(ids, max_len):
    if not 0 < len(ids) < max_len:
        raise ValueError("Expected a nonempty input shorter than --max-len")
    if any(not 0 <= token < VOCAB_SIZE for token in ids):
        raise ValueError("Token ID outside Qwen4 vocabulary")
    if MEDIA_IDS.intersection(ids):
        raise ValueError("Multimodal token IDs are unsupported")


def validate_args(args):
    if args.enable_mtp:
        raise ValueError("--enable-mtp is unsupported")
    if args.image is not None or args.video is not None:
        raise ValueError("--image and --video are unsupported")
    if not 2 <= args.max_len <= 1024:
        raise ValueError("--max-len must be in 2..1024")
    if not 1 <= args.prefill_chunk <= 128:
        raise ValueError("--prefill-chunk must be in 1..128")
    if args.max_new_tokens < 0 or args.threads < 1:
        raise ValueError("--max-new-tokens must be nonnegative and --threads must be positive")
    if args.expert_policy != "static-b":
        raise ValueError("Only --expert-policy static-b is supported")
    if args.cache_mib != 0:
        raise ValueError("static-b requires --cache-mib 0")
    validate_binary(args.binary)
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
    import torch
    from qwen4_q2 import memory
    from nanovllm.models.qwen4_moe import Qwen4TextModel
    from nanovllm.weights.grouped import GroupedBackend, ResidentV3

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    cpu = stack.enter_context(GroupedBackend(args.dll_dir, "cpu", threads, binary=args.binary))
    gpu = stack.enter_context(GroupedBackend(args.dll_dir, "cuda:0", threads, binary=args.binary))
    resident = stack.enter_context(ResidentV3(store, gpu, memory(), length=max_len))
    model = stack.enter_context(Qwen4TextModel.from_resident(
        store, resident, cpu, spec, max_seq_len=max_len))
    torch.cuda.synchronize()
    return model, cpu, gpu


def run_request(model, tokenizer, state, prompt_ids, *, max_new_tokens=64, max_context=1024,
                prefill_chunk=128, ignore_eos=False, stream=False, cancel=None, on_token=None,
                enable_thinking=False):
    """Reset the slot and measure the first visible, complete UTF-8 output."""
    state.reset()
    emitted = []
    visible = ""
    first_text_ms = None
    body_start = None if enable_thinking else 0

    def publish(text):
        nonlocal visible, first_text_ms
        if first_text_ms is None and body_start is not None and text[body_start:].strip():
            first_text_ms = (perf_counter() - started) * 1000
        if stream:
            sys.stdout.write(text[len(visible):])
            sys.stdout.flush()
        visible = text

    def receive(token):
        nonlocal body_start
        emitted.append(token)
        text = tokenizer.decode(emitted, skip_special_tokens=True)
        if body_start is None and token == 248069:
            body_start = len(text)
        # A token can end halfway through a multibyte character.
        publish(text.rstrip("\ufffd"))
        if on_token is not None:
            on_token(token)

    started = perf_counter()
    result = model.generate(prompt_ids, state, max_new_tokens=max_new_tokens,
                            max_context=max_context, prefill_chunk=prefill_chunk,
                            stop_token_ids=tokenizer.eos_token_ids, ignore_eos=ignore_eos,
                            cancel=cancel, on_token=receive)
    text = tokenizer.decode(result["tokens"], skip_special_tokens=True)
    publish(text)
    steps = result["decode_step_ms"]
    result.update(text=text, first_text_ms=first_text_ms, prompt_tokens=len(prompt_ids),
                  max_context=max_context, prefill_chunk=prefill_chunk, max_new_tokens=max_new_tokens,
                  decode_tok_s=result["decode_tok_s"] if steps else None,
                  decode_median_ms=median(steps) if steps else None,
                  decode_max_ms=max(steps, default=None))
    return result


def serve(model, tokenizer, requests, args, load_s):
    state = model.new_state()
    report = dict(load_s=load_s, requests=[])
    for ids in requests:
        result = run_request(model, tokenizer, state, ids, max_new_tokens=args.max_new_tokens,
                             max_context=args.max_len, prefill_chunk=args.prefill_chunk,
                             ignore_eos=args.ignore_eos, stream=args.stream,
                             enable_thinking=args.enable_thinking)
        report["requests"].append(result)
        if not args.stream:
            sys.stdout.write(result["text"])
        print(flush=True)
        print(json.dumps(dict(load_s=load_s, **result), ensure_ascii=False), file=sys.stderr)
    if args.diag_log:
        with args.diag_log.open("x", encoding="utf-8") as log:
            json.dump(report, log, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        fixed = validate_args(args)
        if args.diag_log and not args.diag_log.parent.is_dir():
            raise ValueError("--diag-log parent directory does not exist")
        if args.diag_log and args.diag_log.exists():
            raise ValueError("Existing --diag-log path")
        resolve_paths(args)
        spec, tokenizer = load_metadata(args.config_dir)
        requests = [tokenizer.encode(render_chat(prompt, system=args.system,
                                                enable_thinking=args.enable_thinking))
                    for prompt in args.prompt] + fixed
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
