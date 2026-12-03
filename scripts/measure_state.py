"""How long does it take to come back to a conversation, with and without saved state? (real model, real server)

  python3 scripts/measure_state.py [--runs 3] [--pack P] [--ram-gb 4.5]        -> docs/results/phase2/state_switching.txt

Each run starts a fresh server (cold), then: A1 = a ~1,600-token user message; B1 = a different ~1,600-token message; A2 = A1, its
answer and a short follow-up (coming back to A). The time that matters is A2's time to the first word: without --state-dir the server
reads A1 through the model again; with it, it loads the saved state. Also recorded: tokens read, the saved file size, peak memory of
the server against its cap, and whether the answers are identical (temperature 0).
"""
import argparse
import http.client
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--pack", default=os.path.join(ROOT, "release", "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fast.moe"))
ap.add_argument("--tokenizer", default=os.path.join(ROOT, "release", "qwen3.6-35b-a3b", "tokenizer-qwen3.6.json"))
ap.add_argument("--ram-gb", default="4.5")
ap.add_argument("--chars", type=int, default=6500)
ap.add_argument("--out", default=os.path.join(ROOT, "docs", "results", "phase2", "state_switching.txt"))
args = ap.parse_args()
ENGINE = os.path.join(ROOT, "engine", "target", "release", "moe-engine")
readme = open(os.path.join(ROOT, "models", "Qwen3.6-35B-A3B", "README.md"), encoding="utf-8").read()
TEXT_A = "Read this and answer briefly:\n\n" + readme[8000:8000 + args.chars]
TEXT_B = "Here is another text, please read it:\n\n" + readme[30000:30000 + args.chars]
FOLLOW = "In one sentence, what is this text about?"
log = open(args.out, "w")


def say(s=""):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start(state_dir, tag):
    port = free_port()
    cmd = [ENGINE, "--pack", args.pack, "--tokenizer", args.tokenizer, "--serve", "--host", "127.0.0.1", "--port", str(port),
           "--ram-gb", args.ram_gb, "--max-context", "4096", "--max-answer", "16", "--max-cpu-temp", "0"]
    if state_dir:
        cmd += ["--state-dir", state_dir]
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    errlog = os.path.join(ROOT, "logs", f"server_state_{tag}.log")
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(errlog, "w"), text=True)
    p.errlog = errlog
    for _ in range(1200):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
            return p, port
        except OSError:
            if p.poll() is not None:
                raise SystemExit("server exited: " + open(errlog).read()[-600:])
            time.sleep(0.25)
    raise SystemExit("server did not start")


class ServerDied(Exception):
    pass


def died(p):
    """Describe how the server process ended (exit code or signal) and the end of its own output."""
    rc = p.poll()
    tail = open(p.errlog).read()[-700:] if os.path.exists(p.errlog) else ""
    how = "still running" if rc is None else (f"killed by signal {-rc}" if rc < 0 else f"exit code {rc}")
    return f"server {how}; its last output: {tail!r}"


def ask(port, messages):
    """Returns (answer, seconds to first content, seconds in all, reading comment (done, total, reused), restored comment)."""
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "stream": True, "temperature": 0, "max_tokens": 16}),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    buf, first, text, reading, restored = b"", None, "", None, None
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            line = ev.decode("utf-8", "replace")
            if line.startswith(": reading") and reading is None:
                reading = tuple(int(x) for x in line.split()[2:5])
            elif line.startswith(": restored"):
                restored = tuple(float(x) for x in line.split()[2:4])
            elif line.startswith("data: ") and line[6:] != "[DONE]":
                for ch in json.loads(line[6:]).get("choices", []):
                    d = ch.get("delta", {}).get("content")
                    if d:
                        if first is None:
                            first = time.monotonic() - t0
                        text += d
    c.close()
    return text, first, time.monotonic() - t0, reading, restored


def peak_rss_mb(pid):
    for ln in open(f"/proc/{pid}/status"):
        if ln.startswith("VmHWM"):
            return int(ln.split()[1]) / 1024
    return 0.0


def one(with_state, tag):
    d = tempfile.mkdtemp(prefix="moe-state-")
    sd = os.path.join(d, "states") if with_state else None
    p, port = start(sd, tag)
    try:
        A1 = [{"role": "user", "content": TEXT_A}]
        B1 = [{"role": "user", "content": TEXT_B}]
        try:
            a1, t_a1, _, rd_a1, _ = ask(port, A1)
            b1, t_b1, _, rd_b1, _ = ask(port, B1)
        except (ConnectionError, OSError, http.client.HTTPException) as err:
            raise ServerDied(f"during A1/B1: {err}; " + died(p))
        A2 = A1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": FOLLOW}]
        try:
            a2, ttft, total, rd, rs = ask(port, A2)
        except (ConnectionError, OSError, http.client.HTTPException) as err:
            raise ServerDied(f"before/during A2: {err}; " + died(p))
        st = json.loads(http.client.HTTPConnection("127.0.0.1", port).request("GET", "/api/stats") or b"{}") if False else None
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", "/api/stats")
        st = json.loads(c.getresponse().read())["state"]
        files = [os.path.getsize(os.path.join(sd, f)) for f in os.listdir(sd) if f.endswith(".state")] if sd else []
        return dict(a1=a1, a2=a2, ttft_a1=t_a1, ttft_b1=t_b1, ttft_a2=ttft, total_a2=total, tokens_a=rd_a1[1] if rd_a1 else None,
                    read_a2=rd[1] if rd else None, reused_a2=rd[2] if rd else None, restored=rs, state=st, files=files,
                    rss_mb=peak_rss_mb(p.pid))
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        shutil.rmtree(d, ignore_errors=True)


say(f"Coming back to a conversation on the real Qwen3.6-35B-A3B fast pack, {time.strftime('%Y-%m-%d %H:%M')}; {args.runs} runs each; RAM cap {args.ram_gb} GB,")
say("12 threads, AVX2, this machine (not an N5105). A1/B1: two different ~1,600-token messages; A2: back to A with its answer and a short follow-up.")
res = {"without": [], "with": []}
for i in range(args.runs):
    for mode in ("without", "with"):
        try:
            r = one(mode == "with", f"{mode}_{i + 1}")
        except ServerDied as err:
            say(f"run {i + 1} {mode:<8} THE SERVER DIED: {err}")
            continue
        res[mode].append(r)
        say(f"run {i + 1} {mode:<8} A1 read {r['tokens_a']} tokens in {r['ttft_a1']:.0f} s | A2: first word after {r['ttft_a2']:.1f} s, read {r['read_a2']} tokens, reused {r['reused_a2']}, "
            f"restored {r['restored']} | state file(s) {[round(f / 1e6) for f in r['files']]} MB | peak memory {r['rss_mb']:.0f} MB | saves/restores {r['state']['saves']}/{r['state']['restores']}")
say()
for mode in ("without", "with"):
    if not res[mode]:
        say(f"A2 time to first word, {mode:<7} state: no run completed")
        continue
    t = [r["ttft_a2"] for r in res[mode]]
    say(f"A2 time to first word, {mode:<7} state: " + ", ".join(f"{x:.1f}" for x in t) + f" s  (median {statistics.median(t):.1f} s)")
done = [r for m in res.values() for r in m]
if done:
    allsame = len({r["a2"] for r in done}) == 1 and len({r["a1"] for r in done}) == 1
    say(f"answers identical across all completed runs, with and without saved state: {allsame}")
    say(f"A2 answer: {done[0]['a2']!r}")
    for mode in ("with", "without"):
        if res[mode]:
            say(f"peak memory of the server {mode} saved state: {max(r['rss_mb'] for r in res[mode]):.0f} MB (plan cap {float(args.ram_gb) * 1000:.0f} MB)")
say("done " + time.strftime("%H:%M"))
