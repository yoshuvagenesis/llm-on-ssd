"""Record real expert routing for the cache study (real model, real server, saved conversations on).

  python3 scripts/record_routing.py [--ram-gb 4.5] [--max-answer 48] [--out logs/routing]

Starts the server with --state-dir and --dump-routing, then sends 12 requests across 4 conversations on different subjects, interleaved
(A1 B1 C1 D1 A2 B2 C2 D2 ...), so the trace contains real conversation switches. Writes <out>/server_trace.bin (feed it to
engine/tools/cache_sim.py), <out>/server.err (the engine's own log, with the expert block size) and <out>/record.txt.
Needs the real model: about 4.5 GB of free RAM and 15-25 minutes.
"""
import argparse
import http.client
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--pack", default=os.path.join(ROOT, "release", "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fast.moe"))
ap.add_argument("--tokenizer", default=os.path.join(ROOT, "release", "qwen3.6-35b-a3b", "tokenizer-qwen3.6.json"))
ap.add_argument("--ram-gb", default="4.5")
ap.add_argument("--max-answer", type=int, default=48)
ap.add_argument("--out", default=os.path.join(ROOT, "logs", "routing"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ENGINE = os.path.join(ROOT, "engine", "target", "release", "moe-engine")
rd = lambda p, i, n: open(os.path.join(ROOT, p), encoding="utf-8").read()[i:i + n]
CODE = "Explain what this Rust code does and point out anything risky:\n\n" + rd("engine/src/store.rs", 9000, 1700)
DOCS = "Summarize this text in a few sentences:\n\n" + rd("docs/HOW_IT_WORKS.md", 600, 1700)
CARD = "Read this model card excerpt and tell me the key points:\n\n" + rd("models/Qwen3.6-35B-A3B/README.md", 8000, 1700)
CONVS = {
    "A": [CODE, "Which part is most likely to cause a bug, and why?", "Describe a simpler design in plain words."],
    "B": [DOCS, "List three limitations that the text mentions.", "Explain the main idea to a ten-year-old."],
    "C": [CARD, "What licence is mentioned, if any?", "Which numbers in the text look most important?"],
    "D": ["Give me a simple recipe for tomato soup.", "What caused the French Revolution? Keep it short.", "What is 17 times 23? Show the steps."],
}
log = open(os.path.join(a.out, "record.txt"), "w")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def ask(port, msgs):
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": msgs, "temperature": 0, "max_tokens": a.max_answer}),
              {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    return r["choices"][0]["message"]["content"], time.monotonic() - t0


s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
state = tempfile.mkdtemp(prefix="routing-state-")
trace = os.path.join(a.out, "server_trace.bin")
err = open(os.path.join(a.out, "server.err"), "w")
p = subprocess.Popen([ENGINE, "--pack", a.pack, "--tokenizer", a.tokenizer, "--serve", "--host", "127.0.0.1", "--port", str(port),
                      "--ram-gb", a.ram_gb, "--max-context", "4096", "--max-answer", str(a.max_answer), "--max-cpu-temp", "0",
                      "--state-dir", state, "--dump-routing", trace], stdout=subprocess.DEVNULL, stderr=err)
try:
    for _ in range(1200):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
            break
        except OSError:
            if p.poll() is not None:
                raise SystemExit("server exited, see " + err.name)
            time.sleep(0.25)
    msgs = {k: [] for k in CONVS}
    t_all = time.monotonic()
    for turn in range(3):
        for k, users in CONVS.items():
            if k == "D":
                msgs[k] = []  # D: three unrelated short chats, a new conversation each time
            msgs[k].append({"role": "user", "content": users[turn]})
            ans, secs = ask(port, msgs[k])
            msgs[k].append({"role": "assistant", "content": ans})
            say(f"{k}{turn + 1}: {secs:6.1f} s, {len(ans)} chars: {ans[:70]!r}")
    say(f"done in {time.monotonic() - t_all:.0f} s; trace {os.path.getsize(trace) / 1e6:.1f} MB")
finally:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()
    shutil.rmtree(state, ignore_errors=True)
