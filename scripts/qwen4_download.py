"""Resumable, range-checked Q1 GGUF downloader (Windows or Linux, requests)."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"
REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REV = "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"
PREFIX = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-"
FILES = (
    (PREFIX + "00001-of-00002.gguf", 15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
)
CHUNK = 16 * 1024**2


def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fetch(target, part, check, workers):
    import requests

    remote, size, checksum = FILES[part - 1]
    dest = target / (PREFIX + f"{part:05d}-of-00002.gguf")
    if dest.exists() or check:
        if dest.stat().st_size != size or sha(dest) != checksum:
            raise ValueError(f"Bad existing file: {dest}")
    else:
        tmp = dest.with_suffix(".partial")
        log = dest.with_suffix(".ranges")
        done = set()
        if tmp.exists() and log.exists():
            # Trust only complete, newline-terminated records from the previous run.
            done = {int(i) for i in log.read_text().splitlines(keepends=True)
                    if i.endswith("\n") and i.strip().isdigit()}
        elif tmp.exists() or log.exists():
            raise ValueError(f"Unpaired partial file or range log for {dest}")
        else:
            with tmp.open("xb") as f:
                f.truncate(size)
            log.touch(exist_ok=False)
        if tmp.stat().st_size != size:
            raise ValueError("Wrong partial file size")
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{remote}"
        lock = threading.Lock()
        start = time.monotonic()
        previous = len(done)
        count = (size + CHUNK - 1) // CHUNK
        if any(i >= count for i in done):
            raise ValueError("Invalid range log")
        print(time.ctime(), part, "start", previous, "/", count, flush=True)

        def transfer(i):
            lo, hi = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
            for attempt in range(10):
                try:
                    headers = {"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"}
                    with requests.get(url, headers=headers, stream=True, timeout=(12, 20)) as r:
                        if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{size}":
                            raise ValueError(f"HTTP {r.status_code} unexpected range")
                        with tmp.open("r+b") as f:
                            f.seek(lo)
                            opened = time.monotonic()
                            for block in r.iter_content(64 * 1024):
                                if f.tell() + len(block) > hi + 1:
                                    raise ValueError("Range overflow")
                                f.write(block)
                                if (attempt < 4 and time.monotonic() - opened > 20
                                        and f.tell() - lo < 2 * 1024**2):
                                    raise ValueError("Slow connection")
                            if f.tell() != hi + 1:
                                raise ValueError("Short range")
                    break
                except (requests.RequestException, ValueError) as err:
                    print(time.ctime(), "retry", part, i, type(err).__name__,
                          str(err) if isinstance(err, ValueError) else "", flush=True)
                    if attempt == 9:
                        raise RuntimeError(f"Failed range {part}/{i}") from None
                    time.sleep(min(45, 2**attempt))
            with lock:
                with log.open("a") as out:
                    print(i, file=out)
                done.add(i)
                if len(done) % 10 == 0 or len(done) in (previous+1, count):
                    speed = (len(done) - previous) * CHUNK / 2**20 / (time.monotonic()-start)
                    print(time.ctime(), part, len(done), "/", count, round(speed, 2), "MiB/s", flush=True)

        pool = concurrent.futures.ThreadPoolExecutor(workers)
        try:
            tasks = [pool.submit(transfer, i) for i in range(count) if i not in done]
            for task in concurrent.futures.as_completed(tasks):
                task.result()
        finally:
            pool.shutdown(cancel_futures=True)
        if sha(tmp) != checksum:
            raise ValueError(f"SHA-256 mismatch: {tmp}")
        if dest.exists():
            raise FileExistsError(dest)
        tmp.rename(dest)
    print(time.ctime(), "verified", dest.name, checksum, flush=True)
    return dict(remote=remote, file=dest.name, bytes=size, sha256=checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    files = [fetch(args.target, i, args.check_only, args.workers) for i in (1, 2)]
    if not args.check_only:
        (args.target / "verified.json").write_text(json.dumps(
            dict(repo=REPO, revision=REV, files=files), indent=2) + "\n")
