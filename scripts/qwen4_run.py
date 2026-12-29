"""Windows/WSL launcher and sampling for the b13735 Q1 reference executable."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import csv

from qwen4_download import ROOT, TARGET, REV, REPO, FILES, PREFIX

BIN = ROOT / "runtime/b13735" / ("win/q1_ref.exe" if os.name == "nt" else "llama-b13735/q1_ref")


def validate(target):
    meta = json.loads((target / "verified.json").read_text())
    if (meta["revision"], meta["repo"], len(meta["files"])) != (REV, REPO, 2):
        raise ValueError("Wrong reference revision")
    for part, (remote, size, sha) in enumerate(FILES, 1):
        name = PREFIX + f"{part:05d}-of-00002.gguf"
        entry = dict(file=name, remote=remote, bytes=size, sha256=sha)
        if meta["files"][part-1] != entry or (target/name).stat().st_size != size:
            raise ValueError(f"Wrong GGUF file or stale lock: {name}")
    return target / FILES[0][0]


def sample():
    if os.name == "nt":
        return [time.time()]
    mem = {k.rstrip(":"): int(v) for k, v, *_ in
           (s.split() for s in Path("/proc/meminfo").read_text().splitlines())}
    vm = dict(s.split() for s in Path("/proc/vmstat").read_text().splitlines())
    return [time.time(), mem["MemAvailable"]//1024, mem["SwapFree"]//1024,
            vm["pswpin"], vm["pswpout"], vm["pgmajfault"]]


def run(args):
    model = validate(args.model)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dest = out / args.mode
    frozen = json.loads((args.inputs / "inputs.json").read_text(encoding="utf-8"))
    command = [str(BIN), str(model), str(args.inputs), str(dest), args.mode, str(args.threads),
               *map(str, frozen["eos_ids"])]
    for case in frozen["cases"]:
        src = args.inputs / case["name"]
        if (src.with_suffix(".txt").read_bytes() != case["rendered"].encode() or
                list(map(int, src.with_suffix(".ids").read_text().split())) != case["ids"]):
            raise ValueError(f"Input differs from frozen prompt {src}")
    with (out / (args.mode+".log")).open("x") as log, (out / (args.mode+".csv")).open("x") as f:
        print(json.dumps(command), file=log, flush=True)
        writer = csv.writer(f)
        writer.writerow(["epoch"] if os.name == "nt" else
                        ["epoch","available_mib","swap_free_mib","pswpin","pswpout","pgmajfault"])
        writer.writerow(sample())
        env = os.environ.copy()
        if os.name != "nt":
            env["LD_LIBRARY_PATH"] = str(BIN.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
        (out / (args.mode + ".binary")).write_text(str(BIN.relative_to(ROOT).as_posix()))
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            while proc.poll() is None:
                row = sample()
                writer.writerow(row)
                f.flush()
                if os.name != "nt" and row[1] < 1024:
                    raise MemoryError("WSL low on physical memory")
                if (out / (args.mode + ".stop")).exists():
                    raise MemoryError("Host requested stop due to memory pressure")
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        writer.writerow(sample())
        if proc.returncode:
            raise RuntimeError(f"reference returned {proc.returncode}, see {log.name}")
    print(dest, "completed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["A","B","C","D","vocab","trace","36"])
    p.add_argument("--model", type=Path, default=TARGET)
    p.add_argument("--inputs", type=Path, default=ROOT / "runs/q1/inputs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args())
