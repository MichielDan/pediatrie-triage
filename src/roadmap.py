"""Roadmap of a run for cli.py: every job main.py plans (its `PLAN [...]` line), how much work each one is,
and time estimates for each job and the whole run.

Work is counted in units: optimizer steps for SFT/GRPO, cases for evaluation, 1 for split/aggregate.
Seconds per unit are measured live (trainer progress bar, evaluate.py's "i/n" lines) and kept in
logs/timings.json, so the next run shows estimates from the start. Pure logic, no torch (tests/test_roadmap.py).
"""
import json
import math
import re
import time

TQDM = re.compile(r"(\d+)/(\d+) \[[\d:]+<")  # "  3/177 [02:19<3:23:37, 69.82s/it]"
EVAL = re.compile(r"(\d+)/(\d+)")  # evaluate.py prints "8/103" per batch
TRAIN = ("sft", "grpo")
FIXED = {"split": 5.0, "aggregate": 5.0}  # seconds, no model involved


def label(job):
    k = job["kind"]
    if k in TRAIN:
        return f"{k.upper()} seed {job.get('seed')}"
    if k == "eval":
        return f"eval {job.get('name')} · {job.get('split')}"
    return k + (f" · {job['split']}" if job.get("split") else "")


def units(job, get, sizes):
    """Planned amount of work. get(key) reads a CLI setting ("sft:--batch"); sizes = {"train": 935, "silver_val": 103, ...}.
    Training steps follow the HF Trainer: ceil(batches / grad_accum) per epoch, times epochs (rounded up)."""
    k = job["kind"]
    if k in TRAIN:
        if (get(f"{k}:--max-steps") or -1) > 0:
            return get(f"{k}:--max-steps")
        per_step = get(f"{k}:--batch") * get(f"{k}:--grad-accum")
        items = sizes["train"] * (get("grpo:--num-generations") if k == "grpo" else 1)  # GRPO: completions
        per_epoch = math.ceil(math.ceil(items / get(f"{k}:--batch")) / get(f"{k}:--grad-accum"))
        return math.ceil(per_epoch * get(f"{k}:--epochs")) if per_step else None
    if k == "eval":
        return sizes.get(job.get("split"))
    return 1


def finish_clock(now, seconds):
    t = time.localtime(now + seconds)
    return time.strftime("%H:%M %Z" if seconds < 20 * 3600 else "%a %H:%M %Z", t)  # %Z: Kaggle runs in UTC


class Roadmap:
    def __init__(self, plan, get, sizes, timings_path):
        self.jobs = [dict(j, units=units(j, get, sizes), start=None, end=None, ok=None, prog=None, bar0=None)
                     for j in plan]
        self.cur = -1
        self.path = timings_path
        try:
            self.timings = json.loads(timings_path.read_text())
        except (OSError, ValueError):
            self.timings = {}

    # ---------------- events
    def current(self):
        return self.jobs[self.cur] if 0 <= self.cur < len(self.jobs) else None

    def next_job(self, now):
        if self.current():
            self.end(now, ok=True)
        self.cur += 1
        if self.current():
            self.current()["start"] = now

    def end(self, now, ok):
        j = self.current()
        if j and j["end"] is None:
            j["end"], j["ok"] = now, ok
            if ok and j["kind"] in FIXED:
                self.timings[j["kind"]] = {"per_unit": 0.0, "overhead": now - j["start"]}
            self.save()

    def set_total(self, n):
        """Exact step count from the trainer (live.jsonl 'begin' event)."""
        if self.current() and self.current()["kind"] in TRAIN and n:
            self.current()["units"] = n

    def line(self, text, now):
        """Feed one output line; returns True if it was progress of the current job."""
        j = self.current()
        if not j or j["kind"] not in TRAIN + ("eval",):
            return False
        m = TQDM.search(text) if j["kind"] in TRAIN else EVAL.fullmatch(text.strip())
        if not m:
            return False
        i, n = int(m.group(1)), int(m.group(2))
        if j["kind"] in TRAIN and n != j["units"]:
            return False  # another bar (e.g. the per-epoch eval loss)
        if j["kind"] == "eval":
            j["units"] = n
        if j["bar0"] is None:
            # training: the bar appears at 0/N once the model is loaded, so loading counts as overhead;
            # evaluation (or a missed 0/N line): count from the start of the job
            j["bar0"] = now if j["kind"] in TRAIN and i == 0 else j["start"]
        if not j["prog"] or j["prog"][0] != i:
            j["prog"] = (i, n, now)
            if i > 0:
                self.timings[j["kind"]] = {"per_unit": (now - j["bar0"]) / i, "overhead": j["bar0"] - j["start"]}
        return True

    def save(self):
        try:
            self.path.write_text(json.dumps(self.timings, indent=1))
        except OSError:
            pass

    # ---------------- estimates
    def per_unit(self, kind):
        return self.timings.get(kind, {}).get("per_unit")

    def estimate(self, j):
        """Full duration of a job not yet started, or None."""
        if j["kind"] in FIXED:
            return self.timings.get(j["kind"], {}).get("overhead", FIXED[j["kind"]])
        t = self.timings.get(j["kind"])
        if not t or j["units"] is None:
            return None
        return t["overhead"] + t["per_unit"] * j["units"]

    def remaining(self, j, now):
        """Seconds left for a job (0 if done), or None if unknown."""
        if j["end"] is not None:
            return 0.0
        if j["start"] is None:
            return self.estimate(j)
        if j["prog"] and j["prog"][0] > 0:
            i, n, _ = j["prog"]
            pu = (j["prog"][2] - j["bar0"]) / i
            return max(j["bar0"] + n * pu - now, 0.0)
        est = self.estimate(j)
        return None if est is None else max(est - (now - j["start"]), 0.0)

    def step_info(self, now):
        """(i, n, seconds per unit, seconds the current unit has been running) for the current job, or None."""
        j = self.current()
        if not j or not j["prog"]:
            return None
        i, n, t = j["prog"]
        pu = (t - j["bar0"]) / i if i else self.per_unit(j["kind"])
        return i, n, pu, now - t

    def totals(self, now):
        """(elapsed, remaining of the known part, number of jobs without an estimate, share done by time)."""
        start = next((j["start"] for j in self.jobs if j["start"] is not None), now)
        rem, unknown = 0.0, 0
        for j in self.jobs:
            if j["ok"] is False:
                continue
            r = self.remaining(j, now)
            if r is None:
                unknown += 1
            else:
                rem += r
        elapsed = now - start
        return elapsed, rem, unknown, elapsed / (elapsed + rem) if elapsed + rem else 0.0
