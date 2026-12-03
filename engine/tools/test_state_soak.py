"""Many conversations interleaved at random, with server restarts and a size limit that forces evictions: every answer must equal
the answer the same conversation gets when it is the only one (so nothing was ever mixed up, lost or loaded from the wrong place).

  python3 test_state_soak.py [path/to/moe-engine]        # must end with STATE SOAK TEST PASSED
"""
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_server as ts  # noqa: E402
import test_state_server as t  # noqa: E402

ts.ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")
FAILS = []
N_CONV, N_TURNS = 5, 5


def check(name, ok, detail=""):
    print(f"   {'OK ' if ok else 'FAIL'} {name}" + (f": {str(detail)[:300]}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def first(c):
    return [{"role": "user", "content": t.words(f"Topic{c}", 40 + 3 * c)}]


def follow(c, k):
    return f"Question {k} about topic {c}?"


def run(arch):
    with tempfile.TemporaryDirectory() as d:
        pack, tok = ts.build(d, arch)
        # reference: each conversation alone, never leaving memory
        ref = [t.chain(pack, tok, first(c), [follow(c, k) for k in range(1, N_TURNS)]) for c in range(N_CONV)]
        sd = os.path.join(d, "states")
        rng = random.Random(7)
        turn = [0] * N_CONV
        msgs = [first(c) for c in range(N_CONV)]
        answers = [[] for _ in range(N_CONV)]
        server = ts.Server(pack, tok, ["--state-dir", sd, "--state-max-gb", "0.003"])
        wrong, restores, requests, restarts = [], 0, 0, 0
        try:
            while any(k < N_TURNS for k in turn):
                if requests and requests % 9 == 0:
                    restores += t.state_stats(server)["restores"]
                    server.close()
                    server = ts.Server(pack, tok, ["--state-dir", sd, "--state-max-gb", "0.003"])
                    restarts += 1
                c = rng.choice([i for i in range(N_CONV) if turn[i] < N_TURNS])
                if turn[c] > 0:
                    msgs[c] = msgs[c] + [{"role": "assistant", "content": answers[c][-1]}, {"role": "user", "content": follow(c, turn[c])}]
                ans = t.ask(server, msgs[c])[0]
                answers[c].append(ans)
                if ans != ref[c][turn[c]]:
                    wrong.append((c, turn[c], ans, ref[c][turn[c]]))
                turn[c] += 1
                requests += 1
                if rng.random() < 0.15:  # the same request again (regenerate): must give the same answer
                    again = t.ask(server, msgs[c])[0]
                    requests += 1
                    if again != ans:
                        wrong.append((c, turn[c] - 1, "regenerate", again))
            restores += t.state_stats(server)["restores"]
        finally:
            server.close()
        check(f"{requests} requests over {N_CONV} interleaved conversations and {restarts} restarts: every answer equals the one-conversation-alone reference", not wrong, wrong[:2])
        check("saved conversations were actually used (restores happened)", restores >= 3, restores)
        files = [f for f in os.listdir(sd) if f.endswith(".state")]
        total = sum(os.path.getsize(os.path.join(sd, f)) for f in files)
        check(f"the size limit held ({len(files)} files, {total / 1e6:.2f} MB, limit 3 MB)", total <= 3.2e6, total)
        check("no temporary files left behind", not [f for f in os.listdir(sd) if f.endswith(".tmp")])


def main():
    for arch in ("qwen3", "qwen35"):
        print(f"===== {'Qwen3-MoE' if arch == 'qwen3' else 'Qwen3.5/3.6-MoE (DeltaNet)'}")
        run(arch)
    print("STATE SOAK TEST PASSED" if not FAILS else "STATE SOAK TEST FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
