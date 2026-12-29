#!/usr/bin/env python3
"""Download Qwen/Qwen3.5-2B into <repo_root>/.cache/Qwen3.5-2B."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, snapshot_download


REPO_ID = "Qwen/Qwen3.5-2B"
MIRROR_ENDPOINT = "https://hf-mirror.com"


def get_target_dir() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = repo_root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "Qwen3.5-2B"


def download_from_endpoint(target_dir: Path, endpoint: str | None) -> tuple[str, str]:
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
    active_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[download] Trying repo={REPO_ID} endpoint={active_endpoint}", flush=True)

    api = HfApi(endpoint=active_endpoint)
    info = api.model_info(REPO_ID)
    revision = info.sha or "main"
    print(f"[download] Resolved revision: {revision}", flush=True)

    local_path = snapshot_download(
        repo_id=REPO_ID,
        revision=revision,
        local_dir=str(target_dir),
        endpoint=active_endpoint,
    )
    return local_path, revision


def main() -> int:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    target_dir = get_target_dir()
    cli_endpoint = sys.argv[1] if len(sys.argv) > 1 else None
    env_endpoint = cli_endpoint or os.environ.get("HF_ENDPOINT")
    endpoints_to_try = [env_endpoint] if env_endpoint else [None, MIRROR_ENDPOINT]

    last_err: Exception | None = None
    local_path = ""
    revision = ""
    used_endpoint = ""

    for ep in endpoints_to_try:
        try:
            local_path, revision = download_from_endpoint(target_dir, ep)
            used_endpoint = ep or "https://huggingface.co"
            break
        except Exception as exc:
            last_err = exc
            print(f"[download] Failed with endpoint={ep or 'default'}: {exc}", flush=True)
    else:
        print(f"[download] All endpoints failed. Last error: {last_err}", file=sys.stderr)
        return 1

    files = []
    total_bytes = 0
    for p in sorted(target_dir.rglob("*")):
        rel = p.relative_to(target_dir)
        if p.is_file() and ".cache" not in rel.parts:
            size = p.stat().st_size
            total_bytes += size
            files.append({"path": str(rel), "bytes": size})

    meta = {
        "repo_id": REPO_ID,
        "revision": revision,
        "endpoint": used_endpoint,
        "local_dir": str(Path(local_path).resolve()),
        "total_bytes": total_bytes,
        "files": files,
    }
    meta_path = target_dir / "download_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[download] Done! Saved {len(files)} files ({total_bytes / (1024**3):.2f} GiB) "
        f"to {target_dir} (revision={revision})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
