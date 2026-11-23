"""
compare_runs.py
===============
Show, question by question, how two retrieval-evaluation runs differ.

The summary numbers (recall@5 and so on) hide how few questions moved.
With 20 test questions, one question is worth 5 points, so a change from
65% to 70% can be a single question. This lists every question with its
rank before and after, so the size of the change is visible.

USAGE (inside the sebi_scraper folder):
    python compare_runs.py                       # baseline_before.txt vs after.txt
    python compare_runs.py old.txt new.txt
"""
import re
import sys

LINE = re.compile(r"^\s*\[\s*(rank\s+\d+|NOT FOUND)\s*\]\s+(.*?)\s*$")
NOT_FOUND = 99


def read_text(path):
    raw = open(path, "rb").read()
    # PowerShell redirection writes UTF-16; cmd redirection writes UTF-8.
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def parse(path):
    """Return a list of (note, rank) in the order the questions were run."""
    rows = []
    for line in read_text(path).splitlines():
        m = LINE.match(line)
        if not m:
            continue
        status, note = m.group(1), m.group(2)
        note = re.sub(r"\s*\[TRAP\]\s*$", "", note)
        rank = NOT_FOUND if status == "NOT FOUND" else int(status.split()[1])
        rows.append((note, rank))
    return rows


def show(rank):
    return "-" if rank == NOT_FOUND else str(rank)


def main():
    before_path = sys.argv[1] if len(sys.argv) > 1 else "baseline_before.txt"
    after_path = sys.argv[2] if len(sys.argv) > 2 else "after.txt"
    try:
        before, after = parse(before_path), parse(after_path)
    except FileNotFoundError as e:
        print(f"Can't open {e.filename}. Run the evaluation first.")
        return

    if not before or not after:
        print("Found no per-question lines. Both runs need --verbose.")
        return

    # Pair by note text, which does not change; fall back to order.
    after_by_note = {n: r for n, r in after}
    pairs = []
    for i, (note, rb) in enumerate(before):
        if note in after_by_note:
            pairs.append((note, rb, after_by_note[note]))
        elif i < len(after):
            pairs.append((note, rb, after[i][1]))

    better = worse = same = 0
    print(f"{'#':>2}  {'before':>6}  {'after':>5}   {'':<7} question")
    print("-" * 74)
    for i, (note, rb, ra) in enumerate(pairs, 1):
        if ra < rb:
            tag, better = "BETTER", better + 1
        elif ra > rb:
            tag, worse = "worse", worse + 1
        else:
            tag, same = "", same + 1
        print(f"{i:>2}  {show(rb):>6}  {show(ra):>5}   {tag:<7} {note[:46]}")

    n = len(pairs)
    in5_b = sum(1 for _, rb, _ in pairs if rb <= 5)
    in5_a = sum(1 for _, _, ra in pairs if ra <= 5)
    print("-" * 74)
    print(f"{n} questions:  {better} better   {worse} worse   {same} unchanged")
    print(f"Right passage in the top 5:  {in5_b} before  ->  {in5_a} after")
    print("\n('-' means not found in the top 10.)")


if __name__ == "__main__":
    main()
