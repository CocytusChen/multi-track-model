"""Check host memory and load before starting candidate training.

Start only when, held continuously for HOLD seconds:
  - if configured, memwatch status says can_start and is at most 15 s old;
  - MemAvailable >= MIN_GIB;
  - load1 < LOAD_MAX;
  - MemAvailable has not fallen by more than DROP_GB_PER_MIN (decimal GB) per minute over the last WINDOW seconds
    (net slope from the oldest sample in the window to now; needs a full window of samples first).
Polls every 2 s. Exit 0 when the rule holds, 1 when MAX_WAIT passes. One status line per minute to stdout.
"""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

def mem_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def load1():
    return float(Path("/proc/loadavg").read_text().split()[0])


def memwatch_ok(path, now):
    try:
        status = json.loads(path.read_text())
        return bool(status["can_start"]) and now - status["unix"] <= 15
    except (OSError, ValueError, KeyError):
        return False


def slope_gb_per_min(samples, window):
    """Net fall (positive = falling) in decimal GB per minute over the window; None until the window is full."""
    now, latest = samples[-1]
    old = [(t, m) for t, m in samples if now - t >= window and now > t]
    if not old:
        return None
    t0, m0 = old[-1]
    return (m0 - latest) / 1e9 / ((now - t0) / 60)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-gib", type=float, default=128)
    parser.add_argument("--load-max", type=float, default=100)
    parser.add_argument("--hold", type=float, default=60)
    parser.add_argument("--window", type=float, default=600)
    parser.add_argument("--drop-gb-per-min", type=float, default=2)
    parser.add_argument("--max-wait", type=float, default=10800)
    parser.add_argument("--poll", type=float, default=2)
    parser.add_argument("--memwatch", type=Path, default=os.environ.get("RTSTREAM_MEMWATCH"))
    args = parser.parse_args(argv)

    if args.memwatch is None and os.environ.get("RTSTREAM_ROOT"):
        from rtstream import paths as rtpaths

        candidate = Path(rtpaths.root()) / "ops/memwatch/status.json"
        if candidate.is_file():
            args.memwatch = candidate

    start = time.time()
    samples = deque()
    since = None
    last_print = 0.
    while True:
        now = time.time()
        mem = mem_available_bytes()
        samples.append((now, mem))
        while samples and now - samples[0][0] > args.window + 60:
            samples.popleft()
        slope = slope_gb_per_min(samples, args.window)
        load = load1()
        checks = dict(memwatch=args.memwatch is None or memwatch_ok(args.memwatch, now), mem=mem / 2 ** 30 >= args.min_gib,
                      load=load < args.load_max, trend=slope is not None and slope <= args.drop_gb_per_min)
        ok = all(checks.values())
        since = (since or now) if ok else None
        state = (f"MemAvailable {mem / 2 ** 30:.0f} GiB, load1 {load:.1f}, "
                 f"fall {'n/a' if slope is None else f'{slope:.2f}'} GB/min over {args.window:.0f}s, "
                 f"failing: {[k for k, v in checks.items() if not v] or 'none'}")
        if since is not None and now - since >= args.hold:
            print(f"host rule ok for {args.hold:.0f}s: {state}", flush=True)
            return 0
        if now - last_print >= 60:
            print(f"{time.strftime('%H:%M:%S')} waiting: {state}", flush=True)
            last_print = now
        if now - start >= args.max_wait:
            print(f"host rule not met within {args.max_wait:.0f}s: {state}", flush=True)
            return 1
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
