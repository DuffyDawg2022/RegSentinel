"""
sebi_offline_check.py
=====================
Proves, rather than claims, that the run phase makes no outside network
connection (design doc section 6.5: "enforce offline-only, don't just claim it").

HOW IT WORKS
  It installs a tripwire on Python's networking, then runs one clause through
  the whole pipeline: load the search models, retrieve, ask the local model,
  verify the citation. The tripwire:
    - allows connections to this computer (Ollama listens on localhost);
    - BLOCKS every other connection and every DNS lookup for an outside name;
    - records each attempt, even if a library swallows the error, so a
      background usage-report thread cannot hide.
  It then prints every outside host that something tried to reach. An empty
  list is the evidence.

  It watches the Python process it runs in, which is the whole pipeline. It
  does not need Wi-Fi turned off, though turning Wi-Fi off as well makes a good
  demonstration.

USAGE (inside the sebi_scraper folder, with Ollama running)
    python sebi_offline_check.py                  # the project as shipped
    python sebi_offline_check.py --raw            # offline settings OFF, to see
                                                  # what the libraries do by default
    python sebi_offline_check.py --scope listed_company
    python sebi_offline_check.py --clause "your clause text"

  If the shipped run fails with a message about files not found offline, the
  models have not finished downloading on this machine. Run once with
      set REGSENTINEL_ALLOW_NETWORK=1
  then run the check again without it.
"""
import argparse
import errno
import ipaddress
import os
import socket
import sys
import threading
import time
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_CLAUSE = ("Designated employees may trade in company shares at any time, "
                  "including during the period between quarter end and results "
                  "announcement.")

attempts = []                       # (host, port, how)
_lock = threading.Lock()


def is_local(host):
    """True for this computer. Any other name or address counts as outside."""
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    h = str(host).strip().strip("[]")
    if h in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def note(host, port, how):
    with _lock:
        attempts.append((str(host), port, how))


def install():
    """Block and record anything that is not local. Returns an undo function."""
    real = {
        "getaddrinfo": socket.getaddrinfo,
        "gethostbyname": socket.gethostbyname,
        "connect": socket.socket.connect,
        "connect_ex": socket.socket.connect_ex,
    }

    def getaddrinfo(host, port, *a, **k):
        if not is_local(host):
            note(host, port, "DNS lookup")
            raise socket.gaierror(socket.EAI_NONAME, "blocked by sebi_offline_check")
        return real["getaddrinfo"](host, port, *a, **k)

    def gethostbyname(host):
        if not is_local(host):
            note(host, "-", "DNS lookup")
            raise socket.gaierror(socket.EAI_NONAME, "blocked by sebi_offline_check")
        return real["gethostbyname"](host)

    def connect(self, address):
        if isinstance(address, tuple) and not is_local(address[0]):
            note(address[0], address[1] if len(address) > 1 else "-", "connect")
            raise OSError(errno.ENETUNREACH, "blocked by sebi_offline_check")
        return real["connect"](self, address)

    def connect_ex(self, address):
        if isinstance(address, tuple) and not is_local(address[0]):
            note(address[0], address[1] if len(address) > 1 else "-", "connect")
            return errno.ENETUNREACH
        return real["connect_ex"](self, address)

    socket.getaddrinfo = getaddrinfo
    socket.gethostbyname = gethostbyname
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex

    def undo():
        socket.getaddrinfo = real["getaddrinfo"]
        socket.gethostbyname = real["gethostbyname"]
        socket.socket.connect = real["connect"]
        socket.socket.connect_ex = real["connect_ex"]
    return undo


def run_pipeline(clause, scope, loader=None, analyzer=None):
    """One clause through retrieval, the local model and the citation check."""
    import sebi_run_document as rd
    from sebi_analyze import analyze_clause
    from sebi_scopes import get_exclusions
    loader = loader or rd.load_retriever
    analyzer = analyzer or analyze_clause
    exclusions = get_exclusions(scope) if scope else []
    _collection, retriever = loader()
    return analyzer(clause, retriever, rd.DEFAULT_MODEL, 5,
                    exclude_titles=exclusions or None)


def main(argv=None, loader=None, analyzer=None, settle=3.0):
    ap = argparse.ArgumentParser(description="Prove the run phase stays off the network.")
    ap.add_argument("--raw", action="store_true",
                    help="Turn the offline settings off, to see the libraries' defaults.")
    ap.add_argument("--clause", default=DEFAULT_CLAUSE)
    ap.add_argument("--scope", default=None)
    args = ap.parse_args(argv)

    if args.raw:
        os.environ["REGSENTINEL_NO_GUARD"] = "1"

    attempts.clear()
    undo = install()                       # before any model library is imported
    failure = result = None
    try:
        try:
            result = run_pipeline(args.clause, args.scope, loader, analyzer)
        except Exception as e:
            failure = e
        # Usage reports are sent from background threads; give them time to fire.
        time.sleep(settle)
    finally:
        undo()

    import sebi_offline
    mode = {"fully offline": "shipped settings (fully offline)",
            "off": "RAW: offline settings off"}.get(sebi_offline.STATE, sebi_offline.STATE)
    print(f"Mode    : {mode}")
    for var in ("ANONYMIZED_TELEMETRY", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        print(f"  {var:<22} {os.environ.get(var, '(not set)')}")

    print("\nPipeline: ", end="")
    if failure is not None:
        print("FAILED")
        print("  " + " ".join(str(failure).split())[:300])
        if any(k in str(failure).lower() for k in ("offline", "cache", "not found", "couldn't connect")):
            print("  If models are missing offline, run once with REGSENTINEL_ALLOW_NETWORK=1")
            print("  so they can finish downloading, then run this check again.")
    else:
        finding = result[0]
        cited = f", cited: {finding.cited_title[:60]}" if getattr(finding, "cited_title", None) else ""
        print(f"completed  ->  {finding.status}{cited}")

    print("\nOutside connections attempted:")
    if not attempts:
        print("  none")
    else:
        for (host, port), n in Counter((h, p) for h, p, _ in attempts).most_common():
            how = sorted({w for h, p, w in attempts if (h, p) == (host, port)})
            print(f"  {host}:{port}   x{n}   ({', '.join(how)})")

    ok = failure is None and not attempts
    print("\n" + ("PASS: the whole pipeline ran and made no outside connection."
                  if ok else
                  "NO PASS: " + ("the pipeline did not complete. " if failure is not None else "")
                  + (f"{len(attempts)} outside connection attempt(s) were blocked."
                     if attempts else "")))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
