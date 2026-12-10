"""Interactive CLI: configure a run, start it with a memory guard, and watch training and scores live.

  python cli.py            menu (settings, presets, start, results)
  python cli.py --demo     same, but runs a fake pipeline (no model, no torch) to try the dashboard
Every run is a plain `python main.py ...` command (shown before it starts), so results stay reproducible without
the CLI. Only settings that differ from the scripts' own defaults are passed. Defaults are read from the scripts'
argparse calls, so they never drift. Settings are saved in .cli_config.json (not committed).
"""
import argparse
import ast
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import guard  # noqa: E402
from roadmap import Roadmap, finish_clock, label as job_label  # noqa: E402

CONFIG = ROOT / ".cli_config.json"
console = Console()
SPARK = "▁▂▃▄▅▆▇█"


# ------------------------------------------------------------------ defaults from the scripts themselves
def argparse_defaults(path):
    """{option: default} for every literal add_argument default in a script (no import, so no torch)."""
    out, tree = {}, ast.parse(Path(path).read_text())
    consts = {}  # module-level NAME = <literal>, so default=BASE resolves too
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args:
            opt = getattr(node.args[0], "value", None)
            if not isinstance(opt, str) or not opt.startswith("--"):
                continue
            kw = {k.arg: k.value for k in node.keywords}
            if kw.get("action") and getattr(kw["action"], "value", "") == "store_true":
                out[opt] = False
            elif "default" in kw and isinstance(kw["default"], ast.Name) and kw["default"].id in consts:
                out[opt] = consts[kw["default"].id]
            elif "default" in kw:
                try:
                    out[opt] = ast.literal_eval(kw["default"])
                except ValueError:
                    pass
            else:
                out[opt] = None
    return out


SCRIPTS = {"main": ROOT / "main.py", "sft": ROOT / "src/train_sft.py", "grpo": ROOT / "src/train_grpo.py",
           "eval": ROOT / "src/evaluate.py"}

# (group, script, option, label, kind, choices) ; kind: int float str bool ints floats3 stages choice
SETTINGS = [
    ("General", "main", "--base", "Base model (HF id)", "str", None),
    ("General", "main", "--seeds", "Seeds", "ints", None),
    ("General", "main", "--stages", "Stages to run", "stages", None),
    ("General", "main", "--proposal-costs", "Allow GRPO with our proposal cost matrix", "bool", None),
    ("General", "main", "--no-reference", "Skip the <=8B 4-bit reference (CUDA only)", "bool", None),
    ("General", "main", "--dev", "Also evaluate on dev", "bool", None),
    ("General", "main", "--force", "Redo stages that already have output", "bool", None),
    ("General", "main", "--sft-name", "SFT run name (runs/<name>/, results <name>_s<seed>)", "str", None),
    ("General", "main", "--grpo-name", "GRPO run name (runs/<name>/, results <name>_s<seed>)", "str", None),
    ("SFT", "sft", "--epochs", "Epochs", "float", None),
    ("SFT", "sft", "--lr", "Learning rate", "float", None),
    ("SFT", "sft", "--batch", "Batch size", "int", None),
    ("SFT", "sft", "--grad-accum", "Gradient accumulation", "int", None),
    ("SFT", "sft", "--max-length", "Max sequence length", "int", None),
    ("SFT", "sft", "--lora-r", "LoRA rank", "int", None),
    ("SFT", "sft", "--lora-alpha", "LoRA alpha", "int", None),
    ("SFT", "sft", "--grad-checkpointing", "Gradient checkpointing", "choice", ["auto", "on", "off"]),
    ("SFT", "sft", "--max-steps", "Max steps (-1 = all)", "int", None),
    ("SFT", "sft", "--logging-steps", "Log every n steps", "int", None),
    ("GRPO", "grpo", "--epochs", "Epochs", "float", None),
    ("GRPO", "grpo", "--lr", "Learning rate", "float", None),
    ("GRPO", "grpo", "--beta", "KL coefficient (beta)", "float", None),
    ("GRPO", "grpo", "--num-generations", "Answers per prompt", "int", None),
    ("GRPO", "grpo", "--batch", "Completions per step (multiple of answers)", "int", None),
    ("GRPO", "grpo", "--grad-accum", "Gradient accumulation", "int", None),
    ("GRPO", "grpo", "--generation-batch", "Answers generated at once (0 = batch x accum)", "int", None),
    ("GRPO", "grpo", "--scale-rewards", "Advantage scaling", "choice", ["group", "batch", "none"]),
    ("GRPO", "grpo", "--temperature", "Sampling temperature", "float", None),
    ("GRPO", "grpo", "--max-completion-length", "Max answer length (tokens)", "int", None),
    ("GRPO", "grpo", "--reward-weights", "Reward weights: cost alarm format", "floats3", None),
    ("GRPO", "grpo", "--lora-r", "LoRA rank", "int", None),
    ("GRPO", "grpo", "--lora-alpha", "LoRA alpha", "int", None),
    ("GRPO", "grpo", "--grad-checkpointing", "Gradient checkpointing", "choice", ["auto", "on", "off"]),
    ("GRPO", "grpo", "--max-steps", "Max steps (-1 = all)", "int", None),
    ("GRPO", "grpo", "--logging-steps", "Log every n steps", "int", None),
    ("Evaluation", "eval", "--batch-size", "Batch size", "int", None),
    ("Evaluation", "eval", "--max-new-tokens", "Max answer length (tokens)", "int", None),
    ("Evaluation", "eval", "--n-boot", "Bootstrap resamples", "int", None),
    ("Safety", "guard", "swapout_mb", "While training is compressed: stop when macOS writes more than this to swap per second (MB)", "float", None),
    ("Safety", "guard", "thrash_mb_s", "Thrashing: swap in AND out both at least (MB/s)", "float", None),
    ("Safety", "guard", "thrash_secs", "Thrashing: for this many seconds in a row", "int", None),
    ("Safety", "guard", "min_free_mb", "Don't start below this free memory (MB)", "int", None),
    ("Safety", "guard", "mps_watermark", "Mac GPU memory cap (share of RAM, 0 = off)", "float", None),
]
STAGES = ["split", "sft", "grpo", "zeroshot", "eval", "aggregate"]
GUARD_DEFAULTS = {**{k: guard.DEFAULT_LIMITS[k] for k in ("swapout_mb", "thrash_mb_s", "thrash_secs", "min_free_mb")},
                  "mps_watermark": 0.6}

PRESETS = {
    "mac": ("Mac (18 GB, safe)", "small batches, short sequences, checkpointing on, 1 seed, no 4-bit reference", {
        "main:--seeds": [1], "main:--no-reference": True,
        "sft:--batch": 1, "sft:--grad-accum": 16, "sft:--max-length": 1152, "sft:--grad-checkpointing": "on",
        "grpo:--num-generations": 4, "grpo:--batch": 4, "grpo:--grad-accum": 4,
        "grpo:--max-completion-length": 192, "grpo:--grad-checkpointing": "on",
        "eval:--batch-size": 4, "eval:--max-new-tokens": 256}),
    "smoke": ("Mac smoke test", "Mac preset + 10 SFT steps and 4 GRPO steps, to measure speed and memory", {
        "main:--seeds": [1], "main:--no-reference": True,
        "sft:--batch": 1, "sft:--grad-accum": 1, "sft:--max-length": 1152, "sft:--grad-checkpointing": "on",
        "sft:--max-steps": 10, "sft:--logging-steps": 1,
        "grpo:--num-generations": 4, "grpo:--batch": 4, "grpo:--grad-accum": 1,
        "grpo:--max-completion-length": 192, "grpo:--grad-checkpointing": "on", "grpo:--max-steps": 4,
        "grpo:--logging-steps": 1, "main:--stages": ["split", "sft", "grpo"]}),
    "gpu": ("GPU (plan defaults)", "the scripts' own defaults: 3 seeds, full batches", {}),
    "kaggle": ("Kaggle GPU", "plan defaults (3 seeds, full batches), sequences cut at 1152 tokens (longest example 1128); GRPO generates 16 answers at a time to fit the T4", {
        "sft:--max-length": 1152, "grpo:--batch": 8, "grpo:--grad-accum": 8, "grpo:--generation-batch": 16}),
    "kaggle-smoke": ("Kaggle smoke test", "1 seed, 10 SFT + 4 GRPO steps (proposal cost matrix), zero-shot + eval: "
                     "checks the whole pipeline and measures speed. Use a fresh session for the real run", {
        "main:--seeds": [1], "main:--proposal-costs": True, "sft:--max-length": 1152,
        "sft:--max-steps": 10, "sft:--logging-steps": 1, "grpo:--max-steps": 4, "grpo:--logging-steps": 1,
        "grpo:--batch": 8, "grpo:--grad-accum": 8, "grpo:--generation-batch": 16}),
}


def data_sizes():
    """Cases per split, for the roadmap's work estimate."""
    try:
        d = json.loads((ROOT / "data/train/sft_split.json").read_text())
        train, val = d["n_train"], d["n_val"]
    except (OSError, ValueError, KeyError):
        train, val = 935, 103
    return {"train": train, "silver_val": val, "dev": 50, "test": 200}


class Config:
    def __init__(self):
        self.defaults = {f"{s}:{o}": argparse_defaults(SCRIPTS[s]).get(o) for _, s, o, *_ in SETTINGS if s != "guard"}
        self.defaults.update({f"guard:{k}": v for k, v in GUARD_DEFAULTS.items()})
        self.defaults["main:--stages"] = STAGES
        self.values = {}
        if CONFIG.exists():
            self.values = {k: v for k, v in json.loads(CONFIG.read_text()).items() if k in self.defaults}

    def get(self, key):
        return self.values.get(key, self.defaults[key])

    def set(self, key, value):
        if value == self.defaults[key]:
            self.values.pop(key, None)
        else:
            self.values[key] = value
        CONFIG.write_text(json.dumps(self.values, indent=1))

    def apply_preset(self, name):
        self.values = {}
        for k, v in PRESETS[name][2].items():
            self.set(k, v)
        CONFIG.write_text(json.dumps(self.values, indent=1))

    def changed(self, script):
        return {k.split(":", 1)[1]: v for k, v in self.values.items() if k.startswith(script + ":")}

    def limits(self):
        return {**guard.DEFAULT_LIMITS, **{k: self.get(f"guard:{k}") for k in ("swapout_mb", "thrash_mb_s", "thrash_secs")},
                "min_free_mb": self.get("guard:min_free_mb")}

    def command(self):
        def opts(d):
            out = []
            for o, v in d.items():
                if v is True:
                    out.append(o)
                elif v is False or v is None:
                    continue
                elif isinstance(v, list):
                    out += [o, *map(str, v)]
                else:
                    out += [o, str(v)]
            return out
        cmd = [sys.executable, "main.py", *opts(self.changed("main"))]
        for st in ("sft", "grpo", "eval"):
            if self.changed(st):
                cmd += [f"--{st}-args", shlex.join(opts(self.changed(st)))]
        return cmd


def fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return " ".join(map(str, v))
    if isinstance(v, float):
        return f"{v:g}"
    return "–" if v is None else str(v)


def parse(kind, raw, choices):
    raw = raw.strip()
    if kind == "int":
        return int(raw)
    if kind == "float":
        return float(raw)
    if kind == "bool":
        return raw.lower() in ("y", "yes", "1", "true", "ja", "j")
    if kind == "ints":
        return [int(x) for x in raw.replace(",", " ").split()]
    if kind == "floats3":
        v = [float(x) for x in raw.replace(",", " ").split()]
        if len(v) != 3:
            raise ValueError("give 3 numbers")
        return v
    if kind == "stages":
        v = [x for x in raw.replace(",", " ").split()]
        bad = [x for x in v if x not in STAGES]
        if bad:
            raise ValueError(f"unknown stage {bad}; choose from {' '.join(STAGES)}")
        return v
    if kind == "choice" and raw not in choices:
        raise ValueError(f"choose from {' / '.join(choices)}")
    return raw


# ------------------------------------------------------------------ menus
def header(demo):
    t = Text("Pediatric triage · training console", style="bold")
    if demo:
        t.append("   DEMO (fake run, no model)", style="bold magenta")
    console.print(Panel(t, box=box.ROUNDED, style="cyan"))


def settings_menu(cfg):
    while True:
        console.clear()
        table = Table(box=box.SIMPLE_HEAD, show_lines=False, title="Settings  (yellow = changed from default)")
        table.add_column("#", justify="right", style="dim")
        table.add_column("Group")
        table.add_column("Setting")
        table.add_column("Value")
        table.add_column("Default", style="dim")
        last = None
        for i, (g, s, o, label, kind, ch) in enumerate(SETTINGS, 1):
            key = f"{s}:{o}"
            val, dflt = cfg.get(key), cfg.defaults[key]
            table.add_row(str(i), g if g != last else "", label, Text(fmt(val), style="yellow bold" if val != dflt else ""),
                          fmt(dflt))
            last = g
        console.print(table)
        a = Prompt.ask("[bold]Number[/] to change, [bold]r <n>[/] reset one, [bold]R[/] reset all, [bold]b[/] back",
                       default="b").strip()
        if a == "b":
            return
        if a == "R":
            if Confirm.ask("Reset every setting to its default?"):
                cfg.values = {}
                CONFIG.write_text("{}")
            continue
        reset = a.startswith("r ")
        try:
            g, s, o, label, kind, ch = SETTINGS[int(a[2:] if reset else a) - 1]
        except (ValueError, IndexError):
            continue
        key = f"{s}:{o}"
        if reset:
            cfg.set(key, cfg.defaults[key])
            continue
        hint = {"bool": "y/n", "ints": "e.g. 1 2 3", "floats3": "e.g. 1 0.25 0.25", "choice": "/".join(ch or []),
                "stages": " ".join(STAGES)}.get(kind, kind)
        raw = Prompt.ask(f"{label} [dim]({hint})[/]", default=fmt(cfg.get(key)))
        try:
            cfg.set(key, parse(kind, raw, ch))
        except ValueError as e:
            console.print(f"[red]{e}[/]")
            time.sleep(1.5)


def presets_menu(cfg):
    console.clear()
    t = Table(box=box.SIMPLE_HEAD)
    for c in ("#", "Preset", "What it sets"):
        t.add_column(c)
    names = list(PRESETS)
    for i, n in enumerate(names, 1):
        t.add_row(str(i), PRESETS[n][0], PRESETS[n][1])
    console.print(t)
    a = Prompt.ask("Preset number (replaces your current settings), b = back", default="b")
    if a.isdigit() and 1 <= int(a) <= len(names):
        cfg.apply_preset(names[int(a) - 1])
        console.print(f"[green]Applied {PRESETS[names[int(a) - 1]][0]}[/]")
        time.sleep(1)


def results_table(root, split=None):
    t = Table(box=box.SIMPLE_HEAD, title="Scores" + (f" · {split}" if split else ""), expand=True)
    for c, j in (("System", "left"), ("Split", "left"), ("Acc", "right"), ("κw", "right"), ("F1", "right"),
                 ("Cost↓", "right"), ("U1-2↓", "right"), ("JSON", "right")):
        t.add_column(c, justify=j)
    files = sorted((root / "results").glob("*/*.metrics.json"), key=lambda p: p.stat().st_mtime)
    for f in files:
        if split and f.parent.name != split:
            continue
        try:
            m = json.loads(f.read_text())["metrics"]["all"]
        except (ValueError, KeyError):
            continue
        p = lambda k: "–" if m.get(k) is None else f"{m[k]:.2f}"  # noqa: E731
        t.add_row(f.name.removesuffix(".metrics.json"), f.parent.name, p("accuracy"), p("linear_weighted_kappa"),
                  p("macro_f1"), p("mean_cost"), p("undertriage_u1u2"), p("json_validity"))
    if not t.row_count:
        t.add_row("[dim]no results yet[/]", "", "", "", "", "", "", "")
    return t


# ------------------------------------------------------------------ live run
class Run:
    STAGE_NAMES = {"make_dev_split": "split", "train_sft": "SFT", "train_grpo": "GRPO", "evaluate": "eval",
                   "aggregate": "aggregate"}

    def __init__(self, cmd, root, cfg, env):
        self.cmd, self.root, self.cfg = cmd, root, cfg
        self.lines = deque(maxlen=200)
        self.steps = []  # [name, start, end]
        self.live_path, self.live_pos = None, 0
        self.metrics, self.begin = {}, None
        self.eval_prog = None
        self.t0 = time.time()
        self.snap = guard.snapshot() if guard.SUPPORTED else {}
        self.start_swap = self.snap.get("swap_mb", 0)
        self.road, self.gpu = None, []
        self.guard_state = ("ok", "starting")
        self.own_swap, self.own_cmprs, self.thrash = 0.0, 0.0, guard.Thrash()
        self.last_swapouts, self.swapout_tick = None, 0.0
        (ROOT / "logs").mkdir(exist_ok=True)
        self.guard_log = open(ROOT / "logs" / "guard.jsonl", "a")
        self.out_log = open(ROOT / "logs" / "run.log", "w")  # full output of the last run (the panel shows only the tail)
        self.stopped_by = None
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._guard if guard.SUPPORTED else self._gpu_watch, daemon=True).start()

    def finish(self):
        if self.steps and self.steps[-1][2] is None:
            self.steps[-1][2] = time.time()
        self.poll_live()
        if self.road and self.proc.poll() is not None:
            self.road.end(time.time(), ok=self.proc.returncode == 0 and not self.stopped_by)

    def kill(self, reason):
        self.stopped_by = self.stopped_by or reason
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def compressed(self):
        return max(self.own_swap, self.own_cmprs)

    def _gpu_watch(self):
        """Linux / Kaggle: no swap guard (not our SSD); just show the GPU memory and load."""
        while self.proc.poll() is None:
            self.gpu = guard.gpu_stats()
            time.sleep(3)

    def _guard(self):
        """The trainer/evaluator processes (not the idle main.py that starts them) may never be swapped out."""
        while self.proc.poll() is None:
            lim = self.cfg.limits()
            self.snap = guard.snapshot()
            self.thrash.update(time.time(), self.snap["swapins_mb"], self.snap["swapouts_mb"], lim["thrash_mb_s"])
            workers = [p for p in guard.group_pids(self.proc.pid) if p != self.proc.pid]
            self.own_swap = sum(v for v in map(guard.process_swapped_mb, workers) if v is not None)
            self.own_cmprs = guard.processes_compressed_mb(workers)
            prev_out = self.last_swapouts if self.last_swapouts is not None else self.snap["swapouts_mb"]
            self.swapout_tick = max(self.snap["swapouts_mb"] - prev_out, 0.0)
            self.last_swapouts = self.snap["swapouts_mb"]
            self.guard_state = guard.decide(self.snap, self.compressed(), self.swapout_tick, self.thrash.secs, lim)
            self.guard_log.write(json.dumps({"t": round(time.time() - self.t0, 1), "workers": workers,
                                             "vmmap_swapped_mb": round(self.own_swap, 1), "swapout_tick_mb": round(self.swapout_tick, 1),
                                             "top_cmprs_mb": round(self.own_cmprs, 1), **self.snap,
                                             "decision": self.guard_state[0]}) + "\n")
            self.guard_log.flush()
            if self.guard_state[0] == "kill":
                self.kill("memory guard: " + self.guard_state[1])
            time.sleep(1)

    def _read(self):
        buf = b""
        for chunk in iter(lambda: self.proc.stdout.read1(4096), b""):
            buf += chunk
            *parts, buf = re.split(rb"[\r\n]", buf)
            for p in parts:
                line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", p.decode(errors="replace")).rstrip()
                if line:
                    self._line(line)

    def _line(self, line):
        self.out_log.write(line + "\n")
        self.out_log.flush()
        now = time.time()
        if line.startswith("PLAN "):
            try:
                (self.root / "logs").mkdir(exist_ok=True)
                self.road = Roadmap(json.loads(line[5:]), self.cfg.get, data_sizes(), self.root / "logs" / "timings.json")
            except ValueError:
                pass
            return
        self.lines.append(line)
        if self.road:
            if line.startswith("+ "):
                self.road.next_job(now)
            else:
                self.road.line(line, now)
        if line.startswith("+ "):
            words = line[2:].split()
            script = next((Path(w).stem for w in words if w.endswith(".py")), "?")
            arg = lambda o: words[words.index(o) + 1] if o in words else None  # noqa: E731
            name = self.STAGE_NAMES.get(script, script)
            if arg("--seed"):
                name += f" seed {arg('--seed')}"
            if arg("--name"):
                name += f" {arg('--name')} on {arg('--split')}"
            if self.steps and self.steps[-1][2] is None:
                self.steps[-1][2] = time.time()
            self.steps.append([name, time.time(), None])
            self.eval_prog = None
            out = arg("--out")
            if script in ("train_sft", "train_grpo"):
                out = Path(out) if out else self.root / f"runs/{'sft' if script == 'train_sft' else 'grpo'}/seed{arg('--seed')}"
                self.live_path, self.live_pos, self.metrics, self.begin = (out if out.is_absolute() else ROOT / out) / "live.jsonl", 0, {}, None
            else:
                self.live_path = None
        elif re.fullmatch(r"\d+/\d+", line):
            i, n = map(int, line.split("/"))
            started = self.steps[-1][1] if self.steps else self.t0
            self.eval_prog = (i, n, started, time.time())

    def poll_live(self):
        if not self.live_path or not self.live_path.exists():
            return
        with open(self.live_path) as f:
            f.seek(self.live_pos)
            data = f.read()
            self.live_pos = f.tell()
        for line in data.splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") == "begin":
                self.begin = r
                if self.road:
                    self.road.set_total(r.get("max_steps"))
                self.metrics = {}
            for k, v in r.items():
                if k in ("t", "stage", "seed", "event", "step", "max_steps", "epochs") or not isinstance(v, (int, float)):
                    continue
                self.metrics.setdefault(k, []).append(v)
            if "step" in r:
                self.last_step = (r["step"], r.get("max_steps") or 0, r["t"])

    # ---------------- rendering
    def roadmap_panel(self):
        road, now = self.road, time.time()
        running = self.proc.poll() is None
        rows = []
        j, info = road.current(), road.step_info(now)
        if not running:
            rows.append(Text("finished" if self.proc.returncode == 0 and not self.stopped_by else "stopped", style="bold"))
        elif j and info:
            i, n, pu, this = info
            unit = "step" if j["kind"] in ("sft", "grpo") else "case"
            rem = road.remaining(j, now)
            pace = f"{pu:.1f} s/{unit}" if pu else "measuring"
            cur = f" · this {unit} {hms(this)}" + (f" (≈ {hms(pu)})" if pu else "") if unit == "step" else ""
            rows += [Text(f"{job_label(j)}: {unit} {i}/{n} · {pace}{cur} · ETA {hms(rem) if rem is not None else '?'}"),
                     ProgressBar(total=max(n, 1), completed=i, width=None)]
        elif j:
            rows.append(Text(f"{job_label(j)}: loading… {hms(now - j['start'])}"))
        t = Table.grid(padding=(0, 1), expand=True)
        t.add_column(width=1)
        t.add_column(ratio=1, overflow="ellipsis", no_wrap=True)
        t.add_column(justify="right")
        for k in road.jobs:
            if k["end"] is not None:
                icon, when = ("[green]✓[/]" if k["ok"] else "[red]✗[/]"), Text(hms(k["end"] - k["start"]), style="dim")
            elif k["start"] is not None:
                rem = road.remaining(k, now)
                icon = "[yellow]▶[/]" if running else "[red]✗[/]"
                when = Text(hms(now - k["start"]) + (f" / ≈ {hms(now - k['start'] + rem)}" if rem is not None else ""))
            else:
                est = road.estimate(k)
                icon, when = "[dim]·[/]", Text(f"≈ {hms(est)}" if est is not None else "?", style="dim")
            t.add_row(Text.from_markup(icon), job_label(k) + (f"  [{k['units']} {'steps' if k['kind'] in ('sft', 'grpo') else 'cases'}]"
                                                          if k["units"] and k["kind"] not in ("split", "aggregate") else ""), when)
        elapsed, rem, unknown, share = road.totals(now)
        total = Text(f"Total {hms(elapsed)} elapsed · ≈ {hms(rem)} to go · ready ≈ {finish_clock(now, rem)}"
                     + (f" · {unknown} step(s) not yet estimated" if unknown else ""), style="bold" if running else "dim")
        rows += [Text(""), t, Text(""), total, ProgressBar(total=1000, completed=int(share * 1000), width=None)]
        return Panel(Group(*rows), title=f"Roadmap · {hms(now - self.t0)}", border_style="cyan")

    def status_line(self):
        """One line for headless runs (Kaggle log viewer)."""
        now = time.time()
        if not self.road:
            return f"[{hms(now - self.t0)}] {self.steps[-1][0] if self.steps else 'starting'}"
        j, info = self.road.current(), self.road.step_info(now)
        elapsed, rem, unknown, _ = self.road.totals(now)
        cur = job_label(j) if j else "done"
        if j and info:
            i, n, pu, _ = info
            cur += f" {i}/{n}" + (f" ({pu:.1f} s each)" if pu else "")
        last = {k: v[-1] for k, v in self.metrics.items() if k in ("loss", "eval_loss", "reward")}
        gpu = " · GPU " + ", ".join(f"{u / 1024:.1f}/{t / 1024:.0f} GB {g:.0f}%" for _, u, t, g in self.gpu) if self.gpu else ""
        return (f"[{hms(elapsed)}] {cur} · ≈ {hms(rem)} to go (ready ≈ {finish_clock(now, rem)})"
                + (f" +{unknown} unestimated" if unknown else "")
                + "".join(f" · {k} {v:.4g}" for k, v in last.items()) + gpu)

    def progress_panel(self):
        if self.road:
            return self.roadmap_panel()
        rows = []
        cur = self.steps[-1][0] if self.steps else "starting"
        if self.proc.poll() is not None:
            cur = "stopped" if self.stopped_by or self.proc.returncode else "finished"
        if self.proc.poll() is not None:
            rows.append(Text(cur, style="bold"))
        elif self.live_path and getattr(self, "last_step", None) and self.begin:
            s, n, t = self.last_step
            rate = s / max(t - self.begin["t"], 1e-6)
            eta = (n - s) / rate if rate and n else 0
            rows += [Text(f"{cur}: step {s}/{n}  ·  {rate * 60:.1f} steps/min  ·  ETA {hms(eta)}"),
                     ProgressBar(total=max(n, 1), completed=s, width=None)]
        elif self.eval_prog:
            i, n, t0, t1 = self.eval_prog
            eta = (n - i) * (t1 - t0) / max(i, 1)
            rows += [Text(f"{cur}: {i}/{n} cases  ·  ETA {hms(eta)}"), ProgressBar(total=n, completed=i, width=None)]
        else:
            rows.append(Text(f"{cur} …"))
        done = Table.grid(padding=(0, 1))
        for name, st, en in self.steps[-8:]:
            failed = self.proc.poll() not in (None, 0) and (name, st, en) == tuple(self.steps[-1])
            icon = "[red]✗[/]" if failed else "[green]✓[/]" if en else "[yellow]▶[/]"
            done.add_row(Text.from_markup(icon), name, Text(hms((en or time.time()) - st), style="dim"))
        rows += [Text(""), done]
        return Panel(Group(*rows), title=f"Progress · {hms(time.time() - self.t0)}", border_style="cyan")

    def metrics_panel(self):
        t = Table(box=box.SIMPLE, expand=True, pad_edge=False)
        t.add_column("Metric")
        t.add_column("Now", justify="right")
        t.add_column("Trend")
        order = lambda k: (0 if k in ("loss", "eval_loss", "reward") else 1 if k.startswith("rewards/") else 2, k)  # noqa: E731
        for k in sorted(self.metrics, key=order)[:14]:
            v = self.metrics[k]
            t.add_row(re.sub(r"/mean$", "", k).replace("rewards/", "reward · "), f"{v[-1]:.4g}", spark(v[-40:]))
        if not self.metrics:
            t.add_row("[dim]waiting for the first logged step[/]", "", "")
        return Panel(t, title="Live training metrics", border_style="magenta")

    def system_panel(self):
        if not guard.SUPPORTED:
            g = Table.grid(padding=(0, 1))
            for name, used, tot, util in self.gpu or []:
                g.add_row(name, f"{used / 1024:.1f} / {tot / 1024:.1f} GB", f"{util:.0f}% busy")
            if not self.gpu:
                g.add_row(Text("no NVIDIA GPU found (nvidia-smi)", style="yellow"))
            return Panel(g, title="GPU", border_style="green")
        s, (state, why) = self.snap, self.guard_state
        lim = self.cfg.limits()
        color = {"ok": "green", "warn": "yellow", "kill": "red"}[state]
        sin, sout = self.thrash.rates
        g = Table.grid(padding=(0, 1))
        c = self.compressed()
        g.add_row("Training on SSD", Text("none" if state != "kill" or "swap" not in why else "possibly",
                                          style="green" if state != "kill" else "red bold"))
        g.add_row("Compressed (RAM)", Text(f"{c:.0f} MB  (vmmap {self.own_swap:.0f} / top {self.own_cmprs:.0f}), allowed",
                                           style="green" if not c else "yellow"))
        g.add_row("Swap writes now", Text(f"{self.swapout_tick:.1f} MB/s" + ("  (stop if > " + f"{lim['swapout_mb']:g} while compressed)" if c else ""),
                                          style="dim" if not c else ("red" if self.swapout_tick > lim["swapout_mb"] else "green")))
        g.add_row("Thrashing", Text(f"{self.thrash.secs:.0f}/{lim['thrash_secs']} s  · in {sin:.1f} / out {sout:.1f} MB/s",
                                    style="green" if not self.thrash.secs else "yellow"))
        g.add_row("Pressure", Text(guard.PRESSURE.get(s["pressure"], "?"), style={1: "green", 2: "yellow"}.get(s["pressure"], "red")))
        g.add_row("Free memory", f"{s['free_mb'] / 1024:.1f} GB")
        g.add_row("Other apps' swap", Text(f"{s['swap_mb'] / 1024:.1f} GB ({s['swap_mb'] - self.start_swap:+.0f} MB, allowed)", style="dim"))
        g.add_row("Guard", Text(f"{state.upper()}  {why}", style=color))
        return Panel(g, title="Memory guard", border_style=color)

    def log_panel(self, n=9):
        lines = [l[:160] for l in list(self.lines)[-n:]]
        return Panel(Text("\n".join(lines) or "…", style="dim"), title="Output", border_style="grey50")

    def render(self):
        lay = Layout()
        lay.split_column(Layout(name="top", ratio=3), Layout(self.log_panel(), name="log", size=11))
        lay["top"].split_row(Layout(name="left", ratio=1), Layout(name="right", ratio=1))
        lay["left"].split_column(Layout(self.progress_panel(), size=min(len(self.road.jobs) + 10, 26) if self.road else 14), Layout(self.metrics_panel()))
        lay["right"].split_column(Layout(self.system_panel(), size=9), Layout(Panel(results_table(self.root), border_style="green")))
        return lay


def spark(vals):
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    return "".join(SPARK[int((v - lo) / (hi - lo) * 7) if hi > lo else 3] for v in vals)


def hms(s):
    s = int(max(s, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def start(cfg, demo, yes=False, headless=False):
    snap = guard.snapshot() if guard.SUPPORTED else None
    ok, why = guard.preflight(snap, cfg.limits()) if snap else (True, "ok")
    if demo:
        root = Path(tempfile.mkdtemp(prefix="triage-demo-"))
        cmd = [sys.executable, "-u", str(ROOT / "src/demo_run.py"), str(root), "--speed", "3" if headless else "1"]
    else:
        root, cmd = ROOT, cfg.command()
    console.print(Panel(Text(shlex.join(["python", *cmd[1:]]) if not demo else "demo: fake pipeline, nothing is loaded"),
                        title="Command", border_style="cyan"))
    if not snap:
        gpus = guard.gpu_stats()
        console.print("GPU: " + (", ".join(f"{n} ({t / 1024:.0f} GB)" for n, _, t, _ in gpus) or "none found")
                      + " · no swap guard here (not a Mac).")
    else:
        console.print(f"Free memory {snap['free_mb'] / 1024:.1f} GB · swap {snap['swap_mb'] / 1024:.1f} GB · pressure "
                  f"{guard.PRESSURE.get(snap['pressure'])}.\nGuard: the training may use RAM (compression too) but never the SSD: it stops if macOS writes "
                  f"to swap while any training memory is compressed, on swap thrashing ({cfg.limits()['thrash_mb_s']:g} MB/s in and out for {cfg.limits()['thrash_secs']} s) or at "
                  f"critical pressure. Other apps may go to swap while none of the training is compressed.")
    if not ok:
        console.print(f"[red bold]Not starting:[/] {why}")
        return
    if "--final" in cmd and not Confirm.ask("[red]This evaluates on the TEST set. Sure?[/]", default=False):
        return
    if not yes and not Confirm.ask("Start?", default=True):
        return
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if sys.platform == "darwin" and cfg.get("guard:mps_watermark"):
        high = float(cfg.get("guard:mps_watermark"))
        env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(high)
        # PyTorch requires low <= high; its default low (1.4) is above any cap below 1.4, which makes MPS refuse to start.
        env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = str(round(high * 0.8, 3))
    run = Run(cmd, root, cfg, env)
    try:
        if headless:  # e.g. Kaggle: a status line every `every` seconds plus each new stage, readable in the log viewer
            every, last, seen = 60, 0.0, 0
            while run.proc.poll() is None:
                time.sleep(2)
                run.poll_live()
                new = [x for x in run.steps[seen:]]
                seen += len(new)
                if new or time.time() - last >= every:
                    print(run.status_line(), flush=True)
                    last = time.time()
            run.finish()
            console.print(run.render(), height=40)
            console.print(results_table(root))
        else:
            with Live(run.render(), console=console, screen=True, refresh_per_second=4) as live:
                while run.proc.poll() is None:
                    run.poll_live()
                    live.update(run.render())
                    time.sleep(0.25)
                run.finish()
                live.update(run.render())
                time.sleep(1)
    except KeyboardInterrupt:
        run.kill("stopped by you (Ctrl-C)")
        run.proc.wait()
    code = run.proc.wait()
    run.finish()
    console.print(run.render(), height=40) if not headless else None
    if run.stopped_by:
        console.print(f"[red bold]Run stopped:[/] {run.stopped_by}")
    else:
        console.print(f"[{'green' if code == 0 else 'red'} bold]Run finished[/] (exit code {code}) in {hms(time.time() - run.t0)}"
                      + ("" if code == 0 else " · full output: logs/run.log"))
    if demo:
        shutil.rmtree(root, ignore_errors=True)
    if not headless:
        Prompt.ask("Enter to go back to the menu", default="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="fake pipeline: try the dashboard without loading a model")
    ap.add_argument("--yes", action="store_true", help="start immediately (no menu)")
    ap.add_argument("--headless", action="store_true", help="no full-screen dashboard; print it once at the end")
    ap.add_argument("--print-command", action="store_true", help="print the main.py command for the saved settings")
    ap.add_argument("--preset", choices=list(PRESETS), help="apply this preset (saved) before anything else")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help='change one setting after the preset, e.g. --set "main:--seeds=[2]" (VALUE as JSON)')
    args = ap.parse_args()
    cfg = Config()
    if args.preset:
        cfg.apply_preset(args.preset)
    for item in args.set:
        key, _, raw = item.partition("=")
        if key not in cfg.defaults:
            sys.exit(f"--set: unknown setting {key!r}; known: {', '.join(sorted(cfg.defaults))}")
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        cfg.set(key, value)
    if args.print_command:
        print(shlex.join(["python", *cfg.command()[1:]]))
        return
    if args.yes:
        return start(cfg, args.demo, yes=True, headless=args.headless)
    while True:
        console.clear()
        header(args.demo)
        n = len(cfg.values)
        console.print(f"Settings: {n} changed from default" + (f" · base model [bold]{cfg.get('main:--base')}[/]"))
        console.print(Text(shlex.join(["python", *cfg.command()[1:]]), style="dim"))
        console.print()
        for k, label in (("1", "Start run" + (" (demo)" if args.demo else "")), ("2", "Settings"), ("3", "Presets"),
                         ("4", "Scores so far"), ("q", "Quit")):
            console.print(f"  [bold cyan]{k}[/]  {label}")
        a = Prompt.ask("\nChoose", choices=["1", "2", "3", "4", "q"], default="1" if args.demo else "2")
        if a == "1":
            console.clear()
            start(cfg, args.demo)
        elif a == "2":
            settings_menu(cfg)
        elif a == "3":
            presets_menu(cfg)
        elif a == "4":
            console.clear()
            console.print(results_table(ROOT))
            Prompt.ask("Enter to go back", default="")
        else:
            return


if __name__ == "__main__":
    main()
