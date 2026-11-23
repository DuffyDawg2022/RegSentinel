"""
check_ollama.py
===============
Is Ollama reachable from Python, and does the model answer?

Use it when a run says Ollama is not running, or the model cannot be reached,
though the ollama command itself works. It shows where Python is looking, tries
the same address with and without proxy settings, then asks the model one
question and times the reply (the first request after a restart is slow while
the model loads).

USAGE:
    python check_ollama.py
    python check_ollama.py --model qwen2.5:3b
    python check_ollama.py --no-generate        # only test the connection
"""
import argparse
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from sebi_analyze import ollama_base, ollama_session


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--no-generate", action="store_true")
    args = ap.parse_args(argv)
    import requests
    from urllib.request import getproxies

    print(f"OLLAMA_HOST in this window : {os.environ.get('OLLAMA_HOST') or '(not set)'}")
    print(f"Python will look at        : {ollama_base()}")
    proxies = getproxies()
    print(f"Proxy settings Python sees : {proxies if proxies else 'none'}")
    print("\nTrying to reach Ollama:")
    base = ollama_base()
    host = base.split("//")[1]
    tries = [("this tool's way (127.0.0.1, proxies ignored)", base, False),
             ("the same, but following proxy settings", base, True),
             ("the name 'localhost'", "http://localhost:" + host.split(":")[1], True),
             ("IPv6 loopback", "http://[::1]:" + host.split(":")[1], False)]
    worked = []
    for label, url, trust in tries:
        s = requests.Session()
        s.trust_env = trust
        t0 = time.time()
        try:
            r = s.get(url + "/api/tags", timeout=4)
            print(f"  {'OK    ' if r.ok else 'HTTP ' + str(r.status_code):<7}{label:<48}{time.time() - t0:.2f}s")
            worked.append(r.ok)
        except Exception as e:
            print(f"  FAILED {label:<48}{time.time() - t0:.2f}s  {type(e).__name__}")
            worked.append(False)
    if not worked[0]:
        print("\nPython cannot reach Ollama this way. If `ollama list` works in this same")
        print("window, tell me which lines above say OK: that shows what is in the way.")
        return 1
    if not all(worked[1:3]):
        print("\nNote: the default ways fail but this tool's way works, so a proxy or the name")
        print("'localhost' was the problem. The tool now avoids both.")
    if args.no_generate:
        return 0
    print(f"\nAsking {args.model} one question (the first reply after a restart is slow)...")
    t0 = time.time()
    try:
        r = ollama_session().post(base + "/api/generate", timeout=300, json={
            "model": args.model, "prompt": "Reply with the single word: ready", "stream": False,
            "options": {"num_predict": 6, "temperature": 0}})
        r.raise_for_status()
        print(f"  Answered in {time.time() - t0:.1f}s: {r.json().get('response', '').strip()[:40]!r}")
    except Exception as e:
        print(f"  FAILED after {time.time() - t0:.1f}s: {type(e).__name__}: {str(e)[:160]}")
        return 1
    print("\nOllama is reachable and the model answers. A document check can run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
