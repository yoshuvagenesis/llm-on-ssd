"""Download a Hugging Face model into models/<name>/ and check it. Resumable: run it again to continue.

  python3 scripts/download_model.py [repo] [--jobs 4] [--verify]
  python3 scripts/download_model.py Qwen/Qwen3.6-35B-A3B

The list of files, sizes and SHA-256 checksums comes from the Hugging Face API and is saved
as models/<name>.manifest.json. Files of the right size are skipped; partial files continue
where they stopped (HTTP Range). Progress goes to logs/download_status.json (git-ignored), which a
local monitoring page can show. --verify also checks every file's SHA-256 (slow for 72 GB).
Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCK = threading.Lock()
STATE = {"files": {}, "start": time.time(), "state": "starting"}


def api(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def write_status(repo, total, dest):
    done = sum(f["done"] for f in STATE["files"].values())
    elapsed = max(time.time() - STATE["start"], 1e-6)
    new = sum(f["done"] - f["start_done"] for f in STATE["files"].values())
    rate = new / elapsed
    st = {"repo": repo, "dest": dest, "state": STATE["state"], "total_bytes": total, "done_bytes": done,
          "files_total": len(STATE["files"]), "files_done": sum(f["done"] >= f["size"] for f in STATE["files"].values()),
          "bytes_per_s": rate, "eta_s": (total - done) / rate if rate > 0 and STATE["state"] == "downloading" else None,
          "active": [n for n, f in STATE["files"].items() if 0 < f["done"] < f["size"]], "updated": time.time()}
    tmp = os.path.join(ROOT, "logs", "download_status.json.tmp")
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, os.path.join(ROOT, "logs", "download_status.json"))


def fetch(repo, path, size, dest):
    out = os.path.join(dest, path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    have = os.path.getsize(out) if os.path.exists(out) else 0
    with LOCK:
        STATE["files"][path] = {"size": size, "done": min(have, size), "start_done": min(have, size)}
    if have == size:
        return
    for attempt in range(8):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if have > size:
            os.remove(out)
            have = 0
        if have == size:
            break
        try:
            req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{path}",
                                         headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "ab" if have else "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    with LOCK:
                        STATE["files"][path]["done"] += len(chunk)
        except Exception as e:  # network hiccup: wait and continue from what we have
            print(f"{path}: {e} (attempt {attempt + 1})", flush=True)
            time.sleep(5 + 5 * attempt)
    if os.path.getsize(out) != size:
        raise RuntimeError(f"{path}: incomplete ({os.path.getsize(out)} of {size} bytes)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--verify", action="store_true", help="check SHA-256 of every file against the manifest")
    a = ap.parse_args()
    name = a.repo.split("/")[-1]
    dest = os.path.join(ROOT, "models", name)
    os.makedirs(dest, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    tree = api(f"https://huggingface.co/api/models/{a.repo}/tree/main")
    with open(os.path.join(ROOT, "models", f"{name}.manifest.json"), "w") as f:
        json.dump(tree, f, indent=1)
    files = sorted(((f.get("lfs") or {}).get("size", f["size"]), f["path"], (f.get("lfs") or {}).get("oid"))
                   for f in tree if f["type"] == "file")
    total = sum(s for s, _, _ in files)
    for s, p, _ in files:
        STATE["files"][p] = {"size": s, "done": 0, "start_done": 0}
    print(f"{len(files)} files, {total / 1e9:.1f} GB -> {dest}", flush=True)
    STATE["state"] = "downloading"
    stop = threading.Event()

    def reporter():
        while not stop.is_set():
            with LOCK:
                write_status(a.repo, total, dest)
            time.sleep(1)

    threading.Thread(target=reporter, daemon=True).start()
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(fetch, a.repo, p, s, dest) for s, p, _ in files]
        for fu in futs:
            fu.result()
    ok = True
    if a.verify:
        STATE["state"] = "verifying"
        for s, p, oid in files:
            if oid:
                got = sha256(os.path.join(dest, p))
                if got != oid:
                    ok = False
                    print(f"CHECKSUM MISMATCH: {p}", flush=True)
                else:
                    print(f"sha256 ok: {p}", flush=True)
    STATE["state"] = "done" if ok else "failed"
    stop.set()
    with LOCK:
        write_status(a.repo, total, dest)
    print(f"{'finished' if ok else 'FAILED'}: {sum(1 for _ in files)} files, {total / 1e9:.1f} GB in {(time.time() - STATE['start']) / 60:.1f} min", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
