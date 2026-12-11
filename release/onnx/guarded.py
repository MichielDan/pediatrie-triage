"""Run a command under the pediatrie-triage memory guard (macOS): kill its whole process group as soon as the
guard says 'kill' (any of it compressed while macOS writes swap, swap thrashing, or critical pressure).

Usage: python guarded.py LOGFILE -- cmd args...
Exit code: the child's, or 99 when the guard stopped it, 98 when the preflight refused to start.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import guard  # noqa: E402

log_path, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
log = open(log_path, "a")


def note(**kw):
    log.write(json.dumps({"t": round(time.time(), 1), **kw}) + "\n")
    log.flush()


snap = guard.snapshot()
ok, why = guard.preflight(snap)
note(event="preflight", ok=ok, why=why, snap=snap)
if not ok:
    print(f"GUARD: not started: {why}", flush=True)
    sys.exit(98)

proc = subprocess.Popen(cmd, start_new_session=True)
thrash = guard.Thrash()
prev_out = snap["swapouts_mb"]
state = ("ok", "")
while proc.poll() is None:
    time.sleep(1)
    snap = guard.snapshot()
    swapout_tick, prev_out = snap["swapouts_mb"] - prev_out, snap["swapouts_mb"]
    pids = guard.group_pids(proc.pid)
    compressed = max(guard.processes_compressed_mb(pids),
                     sum(v for v in map(guard.process_swapped_mb, pids) if v is not None))
    secs = thrash.update(time.time(), snap["swapins_mb"], snap["swapouts_mb"], guard.DEFAULT_LIMITS["thrash_mb_s"])
    state = guard.decide(snap, compressed, swapout_tick, secs)
    note(event="tick", state=state[0], why=state[1], free_mb=round(snap["free_mb"]), compressed_mb=round(compressed, 1),
         swapout_mb=round(swapout_tick, 2), pressure=snap["pressure"])
    if state[0] == "kill":
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        print(f"GUARD: stopped the run: {state[1]}", flush=True)
        note(event="killed", why=state[1])
        sys.exit(99)
note(event="exit", code=proc.returncode)
sys.exit(proc.returncode)
