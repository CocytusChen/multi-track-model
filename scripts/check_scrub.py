"""Release check: fail if the release tree (code, docs and data) contains hardware, site, personal or coordination
details that must not be published.

Built-in patterns are generic (hardware names, absolute site paths, backup / cluster terms, e-mail addresses,
session links, coordination-style references). Personal strings (user names, host names, real names) are NOT stored
here: put one regular expression per line in a local, untracked file (default: .scrub_local at the tree root, listed in
.gitignore), so the check itself never publishes them.
Every text file under ROOT is scanned line by line (binary files, i.e. files with a NUL byte in the first 8 KiB, and
.git/ are skipped), including large .jsonl / .json data files.
Usage: python scripts/check_scrub.py [ROOT] [--local FILE] [--allow FILE] [--list-patterns]
Parquet files are scanned cell by cell (string columns; needs pyarrow). Reviewed false positives (for example
"Frankfurt am Main" in a passage) go in the allowlist, scoped to a file glob, a row id and a context regex.
Exit status: 0 = clean, 1 = hits found (printed as path:line: [pattern] text), 2 = usage error.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

BUILTIN = {
    "hardware": r"\b(A100|H100|H200|V100|A6000|RTX ?\d{4}|80 ?GB|40 ?GB|PCIe|NVLink|NVSwitch|InfiniBand)\b",
    "site path": r"(/mnt/|/nas/|/home/|/Users/|/scratch/|/dev/shm/|~/Projects|_local/)",
    "storage default": r"SM_STORAGE\s*[:=]-?\s*['\"]?/",
    "backup / cluster": r"\b(LRZ|lrz|Kerberos|kinit|NFS home|backup_lrz|restore_final)\b",
    "remote session": r"(Remote Control|claude\.ai/code|session_[0-9A-Za-z]{12,}|Claude-Session)",
    "e-mail": r"[\w.+-]+@[\w-]+(\.[\w-]+)+",
    "coordination": r"(\(Main\b|\bMain,|\bMain's\b|\bMain:|\b(from|by|to|asked|told|via) Main\b|\bMain (said|asked|approved|decided)\b"
                    r"|streaming-model-main|execution agent|\bgpu\d+ session\b)",
}


def patterns(local: str | None) -> list[tuple[str, re.Pattern]]:
    out = [(k, re.compile(v)) for k, v in BUILTIN.items()]
    if local and os.path.exists(local):
        for i, l in enumerate(open(local, encoding="utf-8")):
            l = l.strip()
            if l and not l.startswith("#"):
                out.append((f"local:{i + 1}", re.compile(l)))
    return out


def is_binary(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return b"\0" in f.read(8192)
    except OSError:
        return True


def load_allow(path):
    """Reviewed false positives, one per line: PATH_GLOB<TAB>ROW_ID or *<TAB>REGEX found in the hit's context."""
    out = []
    if path and os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            if l.strip() and not l.startswith("#"):
                g, rid, rx = l.rstrip("\n").split("\t")
                out.append((g, rid, re.compile(rx)))
    return out


def allowed(allow, rel, rid, ctx):
    import fnmatch
    return any(fnmatch.fnmatch(rel, g) and rid_ in ("*", rid) and rx.search(ctx) for g, rid_, rx in allow)


def scan_text(text, pats):
    for k, pat in pats:
        for m in pat.finditer(text):
            yield k, text[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--local", default=None, help="file of extra regexes (default ROOT/.scrub_local)")
    ap.add_argument("--allow", default=None, help="reviewed false positives (default ROOT/scripts/scrub_allow.tsv)")
    ap.add_argument("--list-patterns", action="store_true")
    a = ap.parse_args()
    local = a.local or os.path.join(a.root, ".scrub_local")
    allow_path = a.allow or os.path.join(a.root, "scripts", "scrub_allow.tsv")
    pats = patterns(local)
    allow = load_allow(allow_path)
    if a.list_patterns:
        for k, p in pats:
            print(f"{k}: {p.pattern if not k.startswith('local') else '(local pattern)'}")
        return 0
    me = os.path.abspath(__file__)
    hits = skipped = 0
    for d, dirs, files in os.walk(a.root):
        dirs[:] = [x for x in dirs if x != ".git"]
        for fn in files:
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, a.root)
            if fn == ".git" or os.path.abspath(p) in (me, os.path.abspath(local), os.path.abspath(allow_path)) \
                    or os.path.islink(p):  # .git: a worktree's gitdir pointer file (not part of a fresh repository)
                continue
            if fn.endswith(".parquet"):  # data files: every string cell is scanned
                import pyarrow.parquet as pq
                t = pq.read_table(p)
                ids = t.column("id").to_pylist() if "id" in t.column_names else list(range(t.num_rows))
                for c in t.column_names:
                    if str(t.schema.field(c).type) not in ("string", "large_string"):
                        continue  # nested columns repeat text that is also in a string column (trace_json)
                    for rid, v in zip(ids, t.column(c).to_pylist()):
                        for k, ctx in scan_text(v or "", pats):
                            if allowed(allow, rel, str(rid), ctx):
                                skipped += 1
                                continue
                            hits += 1
                            print(f"{rel}:{rid}:{c}: [{k}] {ctx[:160]}")
                continue
            if is_binary(p):
                continue
            with open(p, encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, 1):
                    for k, ctx in scan_text(line, pats):
                        if allowed(allow, rel, str(n), ctx):
                            skipped += 1
                            continue
                        hits += 1
                        print(f"{rel}:{n}: [{k}] {ctx[:160]}")
    print(f"{hits} hit(s); {skipped} allowed by {os.path.relpath(allow_path, a.root) if allow else 'no allowlist'}",
          file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
