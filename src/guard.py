"""Memory guard for runs started from cli.py (macOS).

Goal (user's rule, 3 Dec 2026): the training must never wear the SSD. RAM is fine, including macOS's memory
compression (it stays in RAM); writing the training's memory to swap on the SSD is not.

A run is the whole process group main.py starts; "the training" = its worker processes (trainer / evaluator).
Stop when:
  1. the training has compressed pages AND macOS writes anything to swap (`swapout_mb`, default 0 MB in that
     second). macOS swaps out compressed segments and reports no per-process swap-to-disk count, so once any of
     the training is compressed, every swap-out might contain training memory: stop. While nothing of the
     training is compressed, other apps may still be swapped out (their choice of disk, not ours).
  2. thrashing: system swap-ins AND swap-outs both >= `thrash_mb_s` MB/s for `thrash_secs` seconds in a row.
  3. memory pressure critical.
"Training compressed" is the larger of two readings: vmmap's swapped_out (compressed + swapped) and top's CMPRS.
Before a run: no start below `min_free_mb` free memory or at critical pressure.
Decisions are pure functions, unit-tested without allocating anything (tests/test_guard.py).
"""
import re
import shutil
import subprocess
import sys

SUPPORTED = sys.platform == "darwin"  # elsewhere (Kaggle, Linux GPU servers) there is no SSD of ours to protect

PRESSURE = {1: "normal", 2: "warning", 4: "critical"}
DEFAULT_LIMITS = {"swapout_mb": 0, "thrash_mb_s": 16, "thrash_secs": 10, "min_free_mb": 3000, "kill_pressure": 4}
UNIT = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}


def _run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def _sysctl(name):
    return _run("sysctl", "-n", name).strip()


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)([MG])", _sysctl("vm.swapusage"))
    return float(m.group(1)) * UNIT[m.group(2)] if m else 0.0


def pressure_level():
    try:
        return int(_sysctl("kern.memorystatus_vm_pressure_level"))
    except ValueError:
        return 1


def vm_counters():
    """free MB (free + inactive + speculative) and cumulative swap-in / swap-out MB since boot."""
    out = _run("vm_stat")
    page = int(re.search(r"page size of (\d+) bytes", out).group(1)) / 2**20
    get = lambda k: int(re.search(rf"{k}:\s+(\d+)", out).group(1))  # noqa: E731
    free = sum(get(k) for k in ("Pages free", "Pages inactive", "Pages speculative")) * page
    return free, get("Swapins") * page, get("Swapouts") * page


def snapshot():
    free, sin, sout = vm_counters()
    return {"swap_mb": swap_used_mb(), "pressure": pressure_level(), "free_mb": free, "swapins_mb": sin,
            "swapouts_mb": sout}


def group_pids(pgid):
    pids = []
    for line in _run("ps", "-axo", "pid=,pgid=").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == str(pgid):
            pids.append(int(parts[0]))
    return pids


def parse_swapped_out(vmmap_summary):
    """MB swapped out (or compressed) from the 'Writable regions:' line of `vmmap -summary`; None if absent."""
    m = re.search(r"Writable regions:.*?swapped_out=([\d.]+)([KMGT])", vmmap_summary)
    return float(m.group(1)) * UNIT[m.group(2)] if m else None


def process_swapped_mb(pid):
    return parse_swapped_out(_run("vmmap", "-summary", str(pid)))


def parse_top_cmprs(top_out):
    """{pid: MB} from `top -l 1 -stats pid,cmprs` (the kernel's per-process compressed count, swapped pages included)."""
    out = {}
    for line in top_out.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)([BKMGT])\+?\s*$", line)
        if m:
            out[int(m.group(1))] = float(m.group(2)) * {"B": 1 / 2**20, **UNIT}[m.group(3)]
    return out


def processes_compressed_mb(pids):
    """Second, independent reading of the same thing as vmmap's swapped_out: used to tell a real reading from a
    Metal/GPU accounting artefact (see logs/guard.jsonl after a run)."""
    if not pids:
        return 0.0
    args = [a for p in pids for a in ("-pid", str(p))]
    return sum(parse_top_cmprs(_run("top", "-l", "1", *args, "-stats", "pid,cmprs")).values())


def own_swapped_mb(pgid):
    """Swapped-out MB over every process in the run; processes that just exited count as 0."""
    return sum(v for v in (process_swapped_mb(p) for p in group_pids(pgid)) if v is not None)


class Thrash:
    """Counts consecutive seconds in which swap-ins and swap-outs were both at or above the limit."""

    def __init__(self):
        self.prev, self.secs, self.rates = None, 0.0, (0.0, 0.0)

    def update(self, t, swapins_mb, swapouts_mb, limit_mb_s):
        if self.prev:
            dt = max(t - self.prev[0], 1e-6)
            self.rates = ((swapins_mb - self.prev[1]) / dt, (swapouts_mb - self.prev[2]) / dt)
            both = min(self.rates) >= limit_mb_s
            self.secs = self.secs + dt if both else 0.0
        self.prev = (t, swapins_mb, swapouts_mb)
        return self.secs


def preflight(snap, limits=DEFAULT_LIMITS):
    """(ok, reason) before starting a run."""
    if snap["pressure"] >= limits["kill_pressure"]:
        return False, f"memory pressure is {PRESSURE.get(snap['pressure'], snap['pressure'])}: close apps first"
    if snap["free_mb"] < limits["min_free_mb"]:
        return False, f"only {snap['free_mb']:.0f} MB free (need {limits['min_free_mb']} MB): close apps first"
    return True, "ok"


def decide(snap, own_compressed_mb, swapout_mb, thrash_secs, limits=DEFAULT_LIMITS):
    """('ok' | 'warn' | 'kill', reason) while a run is going.

    own_compressed_mb: training memory that is compressed (None = unreadable); swapout_mb: MB macOS wrote to swap
    since the previous check (system-wide)."""
    compressed = bool(own_compressed_mb) and own_compressed_mb > 0
    if compressed and swapout_mb > limits["swapout_mb"]:
        return "kill", (f"macOS wrote {swapout_mb:.1f} MB to swap while {own_compressed_mb:.0f} MB of the training "
                        "was compressed: it could be on the SSD")
    if thrash_secs >= limits["thrash_secs"]:
        return "kill", f"swap thrashing for {thrash_secs:.0f} s (in and out both >= {limits['thrash_mb_s']} MB/s)"
    if snap["pressure"] >= limits["kill_pressure"]:
        return "kill", "memory pressure critical"
    if thrash_secs > 0:
        return "warn", f"swap in and out both high for {thrash_secs:.0f} s"
    if snap["pressure"] >= 2:
        return "warn", "memory pressure warning"
    if compressed:
        return "warn", "part of the training is compressed in RAM: stops if macOS starts writing swap"
    return "ok", "nothing of the training on the SSD"


def gpu_stats():
    """[(name, used MB, total MB, utilisation %)] per NVIDIA GPU, [] without nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run("nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits")
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            try:
                rows.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                pass
    return rows
