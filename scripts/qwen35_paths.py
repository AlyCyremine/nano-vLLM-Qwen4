"""Shared CLI paths for local Qwen3.5 experiments, independent of the caller's cwd."""

import argparse
import os
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def model_path(explicit=None) -> Path:
    path = explicit or os.getenv("QWEN3_5_2B_PATH") or ROOT / ".cache" / "Qwen3.5-2B"
    return Path(path).expanduser().resolve()


def paths(*, report=None, baseline=True, gpu_budget=False, argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, help="Overrides QWEN3_5_2B_PATH")
    if baseline:
        parser.add_argument("--baseline", type=Path, default=FIXTURES / "qwen3_5_2b_greedy_baseline.json")
    if report:
        parser.add_argument("--output-dir", type=Path, help="Fresh report directory (default: ../runs/q0-*)")
    if gpu_budget:
        parser.add_argument("--gpu-memory-utilization", type=float,
                            help="Override the original test's GPU budget, e.g. 0.90")
    args = parser.parse_args(argv)
    if gpu_budget and args.gpu_memory_utilization is not None:
        if not 0 < args.gpu_memory_utilization < 1:
            parser.error("--gpu-memory-utilization must be between 0 and 1")
        print(f"GPU budget override: {args.gpu_memory_utilization}", flush=True)
    args.model_dir = model_path(args.model_dir)
    if not (args.model_dir / "config.json").is_file():
        parser.error(f"Missing config.json under {args.model_dir}. Set --model-dir or QWEN3_5_2B_PATH.")
    if baseline:
        args.baseline = args.baseline.expanduser().resolve()
        if not args.baseline.is_file():
            parser.error(f"Missing reference: {args.baseline}")
    if report:
        if args.output_dir is None:
            runs = ROOT.parent / "runs"
            runs.mkdir(exist_ok=True)
            args.output_dir = Path(mkdtemp(prefix="q0-", dir=runs))
        args.output_dir = args.output_dir.expanduser().resolve()
        if args.output_dir.is_relative_to(FIXTURES.resolve()) or args.output_dir.is_relative_to(args.model_dir):
            parser.error("Report directory must be separate from fixtures and model files.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.report = args.output_dir / report
        if args.report.exists():
            parser.error(f"Report exists: {args.report}. Choose a new --output-dir.")
        print(f"Report: {args.report}", flush=True)
    print(f"Model: {args.model_dir}", flush=True)
    return args
