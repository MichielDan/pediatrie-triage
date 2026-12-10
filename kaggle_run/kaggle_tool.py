"""Run the training console on a Kaggle GPU from this Mac, with the official `kaggle` CLI (log in once:
`kaggle auth login`).

  python kaggle_run/kaggle_tool.py upload                 # code + training data -> private Kaggle dataset (new version)
  python kaggle_run/kaggle_tool.py run --preset kaggle-smoke   # start a GPU run (Save & Run All); returns at once
  python kaggle_run/kaggle_tool.py run --preset kaggle --cli-args '--set main:--seeds=[2]'   # one seed per session
  # full run in 2 notebooks at once, one job per T4 (Kaggle's machine has 2): seeds 1+2, then seed 3 + zero-shot
  python kaggle_run/kaggle_tool.py run --preset kaggle --kernel a --job seed:1 --job seed:2
  python kaggle_run/kaggle_tool.py run --preset kaggle --kernel b --job seed:3 --job baselines
  python kaggle_run/kaggle_tool.py status --kernel a,b    # queued / running / complete / error
  python kaggle_run/kaggle_tool.py fetch --kernel a       # download the run's output to kaggle_runs/<time>-<kernel>/
  python kaggle_run/kaggle_tool.py collect --kernel a,b   # newest fetch of each: runs/ + results/ into the repo, aggregate
  python kaggle_run/kaggle_tool.py quota                  # GPU hours left this week
  # post-hoc GRPO variant (own run names, so the main results stay untouched); v2:N needs that seed's SFT adapter:
  python kaggle_run/kaggle_tool.py upload --with-runs runs/sft/seed1
  python kaggle_run/kaggle_tool.py run --preset kaggle --kernel c --job v2-1ep:1 --job v2-1ep:2
  python kaggle_run/kaggle_tool.py run --preset kaggle --kernel d --job v2-1ep:3 --job v2:1
  # test predictions (no gold needed; score here afterwards with main.py --final, CPU):
  python kaggle_run/kaggle_tool.py upload --with-runs all   # code + every trained adapter in runs/
  python kaggle_run/kaggle_tool.py upload-test             # test inputs only -> separate private dataset
  python kaggle_run/kaggle_tool.py run --kernel test --job test-a --job test-b
  python kaggle_run/kaggle_tool.py fetch --kernel test && python kaggle_run/kaggle_tool.py collect --kernel test --split test && python kaggle_run/kaggle_tool.py collect --kernel test --split dev

What is uploaded: exactly the files git would see (tracked + new files that are not git-ignored), so all test
material stays here (.gitignore excludes it). Upload refuses if any file other than CLAUDE.md / review/README.md
mentions a test id. Watch a running notebook live on kaggle.com (Notebook -> Logs): the console prints a status line
with the roadmap ETA every minute.

Jobs (--job, one per GPU, max 2): seed:N = SFT + eval, then GRPO + eval for seed N (two cli.py runs, so the SFT
result is kept even if GRPO fails); baselines = zero-shot base model + <=8B 4-bit reference. Without --job: one job
on GPU 0 running the preset as is. Merge the jobs' results/ and runs/ here and run src/aggregate.py afterwards.
Post-hoc GRPO variant "v2" (V2_GRPO below: KL anchor to the SFT model + batch-level advantage scaling; reward
unchanged): v2-1ep:N = 1-epoch SFT (sft_1ep) + eval, then GRPO v2 from it (grpo_v2_1ep) + eval; v2:N = GRPO v2 from
the existing 3-epoch SFT adapter runs/sft/seedN (grpo_v2), which must be in the dataset (upload --with-runs).
Test predictions: test-a = zero-shot + 8B reference + sft, grpo, grpo_v2; test-b = sft_1ep + grpo_v2_1ep (3 seeds
each, main.py --final --predict-only). Their notebook also mounts the test-input dataset (upload-test): only age and
message per case, no AI proposal and no label, so the gold never leaves this machine.
collect never overwrites files that already exist here (the main run's adapters and scores stay as they are).
"""
import argparse
import filecmp
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET, KERNEL = "pediatrie-triage-code", "pediatrie-triage-run"
TEST_DATASET = "pediatrie-triage-testinput"  # upload-test; never part of the code dataset
TEST_FIELDS = ("test_id", "leeftijd_kind", "beschrijving_ouder", "is_blind_shared")  # what load_test(labels=False) reads
PREDICT = ["main.py", "--stages", "eval", "--final", "--predict-only", "--dev"]  # dev (48 pediatrician-reviewed) is scored directly
TEST_JOBS = {"test-a": [["main.py", "--stages", "zeroshot", "--final", "--predict-only", "--dev"], PREDICT,
                        PREDICT + ["--grpo-name", "grpo_v2"]],
             "test-b": [PREDICT + ["--sft-name", "sft_1ep", "--grpo-name", "grpo_v2_1ep"],
                        PREDICT + ["--grpo-name", "grpo_v2", "--seeds", "1"]]}  # grpo_v2 seed 1 came after test-a
KAGGLE = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
ALLOWED_TEST_MENTIONS = {"CLAUDE.md", "review/README.md"}
RUN_FILES = ("adapter_config.json", "adapter_model.safetensors", "stack.json", "train_info.json")  # upload --with-runs
V2_GRPO = ["--set", "grpo:--beta=0.04", "--set", "grpo:--scale-rewards=batch"]
REGENERATED = {"summary.json", "summary.csv", "comparisons.csv"}  # rewritten by aggregate.py after collect


def kaggle(*args, capture=False):
    print("$ kaggle", " ".join(args), flush=True)
    r = subprocess.run([KAGGLE, *args], text=True, capture_output=capture)
    if r.returncode:
        sys.exit((r.stderr or r.stdout or "") + f"\nkaggle {args[0]} {args[1] if len(args) > 1 else ''} failed")
    return r.stdout if capture else ""


def username(given):
    if given:
        return given
    out = subprocess.run([KAGGLE, "config", "view"], text=True, capture_output=True).stdout
    m = re.search(r"username:\s*(\S+)", out)
    if not m or m.group(1) in ("None", ""):
        sys.exit("Can't read your Kaggle username (log in with `kaggle auth login`), or pass --user <name>.")
    return m.group(1)


def files_to_upload(with_runs=()):
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, text=True, capture_output=True, check=True).stdout  # noqa: E731
    names = sorted(set(git("ls-files").splitlines()) | set(git("ls-files", "--others", "--exclude-standard").splitlines()))
    names = [n for n in names if (ROOT / n).is_file() and not n.startswith("kaggle_runs/")]
    if "all" in with_runs:
        with_runs = sorted(str(p.parent.relative_to(ROOT)) for p in ROOT.glob("runs/*/seed*/stack.json"))
        if not with_runs:
            sys.exit("--with-runs all: no trained adapters in runs/")
        print(f"adapters: {', '.join(with_runs)}", flush=True)
    for d in with_runs:  # trained adapters (git-ignored), e.g. runs/sft/seed1 for a GRPO variant that starts from it
        d = d.rstrip("/")
        if not d.startswith("runs/") or not (ROOT / d / "stack.json").is_file():
            sys.exit(f"--with-runs {d}: not a run directory with stack.json under runs/")
        names += [f"{d}/{f}" for f in RUN_FILES if (ROOT / d / f).is_file()]
    leaks = [n for n in names if n not in ALLOWED_TEST_MENTIONS and n.endswith((".py", ".json", ".jsonl", ".md", ".txt", ".csv"))
             and re.search(r"TEST-\d{3}", (ROOT / n).read_text(errors="ignore"))]
    if leaks:
        sys.exit(f"Refusing to upload: test ids found in {leaks}")
    return names


def upload(user, with_runs=()):
    names = files_to_upload(with_runs)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "pediatrie-triage"
        for n in names:
            (d / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / n, d / n)
        # Speeds measured in the newest fetched Kaggle run, so the roadmap shows ETAs from the start.
        timings = sorted((ROOT / "kaggle_runs").glob("*/**/logs/timings.json"), key=lambda p: p.stat().st_mtime)
        if timings:
            (d / "logs").mkdir(exist_ok=True)
            shutil.copy2(timings[-1], d / "logs/timings.json")
            print(f"including measured speeds from {timings[-1].relative_to(ROOT)}", flush=True)
        json.dump({"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]},
                  open(Path(tmp) / "dataset-metadata.json", "w"))
        print(f"{len(names)} files, {sum((ROOT / n).stat().st_size for n in names) / 2**20:.1f} MB", flush=True)
        exists = subprocess.run([KAGGLE, "datasets", "status", f"{user}/{DATASET}"], text=True,
                                capture_output=True).returncode == 0
        if exists:
            kaggle("datasets", "version", "-p", tmp, "-m", time.strftime("code %Y-%m-%d %H:%M"), "--dir-mode", "zip")
        else:
            kaggle("datasets", "create", "-p", tmp, "--dir-mode", "zip")  # private unless --public
    print(f"Dataset {user}/{DATASET} uploaded (private). Kaggle needs a minute to process it before `run`.")


def upload_test(user):
    """Test inputs only (age + message per case) as their own private dataset, for --job test-a / test-b."""
    cases = json.load(open(ROOT / "data/test_metadata.json"))["cases"]
    with tempfile.TemporaryDirectory() as tmp:
        json.dump({"cases": [{k: c[k] for k in TEST_FIELDS} for c in cases]},
                  open(Path(tmp) / "test_metadata.json", "w"), ensure_ascii=False)
        json.dump({"title": TEST_DATASET, "id": f"{user}/{TEST_DATASET}", "licenses": [{"name": "other"}]},
                  open(Path(tmp) / "dataset-metadata.json", "w"))
        exists = subprocess.run([KAGGLE, "datasets", "status", f"{user}/{TEST_DATASET}"], text=True,
                                capture_output=True).returncode == 0
        if exists:
            kaggle("datasets", "version", "-p", tmp, "-m", time.strftime("test inputs %Y-%m-%d %H:%M"))
        else:
            kaggle("datasets", "create", "-p", tmp)  # private unless --public
    print(f"Dataset {user}/{TEST_DATASET} uploaded (private): {len(cases)} cases, fields {', '.join(TEST_FIELDS)}.")


def kernel_slug(name):
    return KERNEL if not name else f"{KERNEL}-{name}"


def plan_jobs(preset, jobs, extra):
    """[(job name, GPU, [cli.py args per run])] for kernel.py's JOBS."""
    base = ["--preset", preset]
    if not jobs:
        return [("main", 0, [base + extra])]
    if len(jobs) > 2:
        sys.exit("At most 2 jobs per notebook (one per T4).")
    out = []
    for gpu, j in enumerate(jobs):
        if j.startswith("seed:"):
            n = int(j.split(":", 1)[1])
            seed = ["--set", f"main:--seeds=[{n}]"]
            out.append((f"seed{n}", gpu, [base + seed + ["--set", 'main:--stages=["sft","eval"]'] + extra,
                                          base + seed + ["--set", 'main:--stages=["grpo","eval"]'] + extra]))
        elif j == "baselines":
            out.append(("baselines", gpu, [base + ["--set", 'main:--stages=["zeroshot"]'] + extra]))
        elif j.startswith("v2-1ep:"):
            n = int(j.split(":", 1)[1])
            v = ["--set", f"main:--seeds=[{n}]", "--set", "main:--sft-name=sft_1ep", "--set", "main:--grpo-name=grpo_v2_1ep",
                 "--set", "sft:--epochs=1", *V2_GRPO]
            out.append((f"v2-1ep-s{n}", gpu, [base + v + ["--set", 'main:--stages=["sft","eval"]'] + extra,
                                              base + v + ["--set", 'main:--stages=["grpo","eval"]'] + extra]))
        elif j in TEST_JOBS:
            out.append((j, gpu, TEST_JOBS[j]))
        elif j.startswith("v2:"):
            n = int(j.split(":", 1)[1])
            if not (ROOT / f"runs/sft/seed{n}/stack.json").is_file():
                sys.exit(f"--job {j}: runs/sft/seed{n} is not here, so it can't be in the dataset either")
            print(f"--job {j} needs runs/sft/seed{n} in the dataset: `upload --with-runs runs/sft/seed{n}` first", flush=True)
            v = ["--set", f"main:--seeds=[{n}]", "--set", "main:--grpo-name=grpo_v2", *V2_GRPO]
            out.append((f"v2-s{n}", gpu, [base + v + ["--set", 'main:--stages=["grpo","eval"]'] + extra]))
        else:
            sys.exit(f"Unknown job {j!r}: use seed:N, baselines, v2-1ep:N, v2:N, test-a or test-b.")
    return out


def run(user, preset, no_fla, extra, jobs=(), name=""):
    slug = kernel_slug(name)
    planned = plan_jobs(preset, list(jobs), extra)
    src = (ROOT / "kaggle_run/kernel.py").read_text()
    src = re.sub(r'^JOBS = .*$', lambda m: f'JOBS = {planned!r}', src, count=1, flags=re.M)
    src = re.sub(r'^FLA = .*$', f'FLA = {not no_fla!r}', src, count=1, flags=re.M)
    compile(src, "kernel.py", "exec")  # never push a notebook that can't even start
    for n, g, runs in planned:
        print(f"job {n} on GPU {g}: " + " | ".join(shlex.join(r) for r in runs), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernel.py").write_text(src)
        json.dump({"id": f"{user}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
                   "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{DATASET}"]
                   + ([f"{user}/{TEST_DATASET}"] if any(j in TEST_JOBS for j in jobs) else []),
                   "competition_sources": [], "kernel_sources": [], "model_sources": []},
                  open(Path(tmp) / "kernel-metadata.json", "w"), indent=1)
        out = kaggle("kernels", "push", "-p", tmp, capture=True)
        print(out.strip(), flush=True)
        if "error" in out.lower():  # the kaggle CLI exits 0 even when the push is refused
            sys.exit("Not started (see the error above). `kaggle_tool.py status` shows the run that is already going.")
    print(f"Started preset {preset!r}. Watch: https://www.kaggle.com/code/{user}/{slug} (Logs). "
          f"Then: kaggle_tool.py status / fetch{' --kernel ' + name if name else ''}")


def fetch(user, name=""):
    out = ROOT / "kaggle_runs" / (time.strftime("%Y%m%d-%H%M") + (f"-{name}" if name else ""))
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{user}/{kernel_slug(name)}", "-p", str(out))
    print(f"Output in {out.relative_to(ROOT)} (runs/ adapters, results/, logs/run.log, logs/timings.json)")


def merge_new(src, dst):
    """Copy files from src into dst, never overwriting: a file that is already here stays as it is."""
    added = 0
    for f in sorted(src.rglob("*")):
        t = dst / f.relative_to(src)
        if f.is_dir():
            continue
        if t.exists():
            if t.name not in REGENERATED and not filecmp.cmp(f, t, shallow=False):
                print(f"  kept the existing {t.relative_to(ROOT)} (the fetched copy differs)", flush=True)
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        added += 1
    return added


def collect(names, split="silver_val"):
    """Copy every job's new runs/ (adapters) and results/<split>/ files from the newest fetch of each notebook into
    the repo (existing files are never overwritten), then aggregate over seeds (src/aggregate.py)."""
    for name in names:
        fetched = sorted((p for p in (ROOT / "kaggle_runs").glob(f"*-{name}") if any(p.glob("job-*"))),
                         key=lambda p: p.name)
        if not fetched:
            sys.exit(f"No fetched output with jobs for notebook {name!r} in kaggle_runs/ (fetch --kernel {name} first)")
        for job in sorted(fetched[-1].glob("job-*")):
            for sub in ("runs", f"results/{split}"):
                if (job / sub).is_dir():
                    n = merge_new(job / sub, ROOT / sub)
                    print(f"{job.relative_to(ROOT)}/{sub} -> {sub}: {n} new files", flush=True)
    if split == "test":  # predictions only: score and aggregate here against the current gold
        print("Next: python main.py --stages eval aggregate --final (rescores, CPU) for each run name", flush=True)
        return
    subprocess.run([sys.executable, str(ROOT / "src/aggregate.py"), "--split", split], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["upload", "upload-test", "run", "status", "fetch", "collect", "quota"])
    ap.add_argument("--user", help="Kaggle username (default: from `kaggle config view`)")
    ap.add_argument("--preset", default="kaggle-smoke", help="cli.py preset: kaggle-smoke (first) or kaggle")
    ap.add_argument("--no-fla", action="store_true", help="don't install flash-linear-attention (if it fails on the GPU)")
    ap.add_argument("--cli-args", default="", help='extra cli.py arguments, e.g. "--set main:--seeds=[2]"')
    ap.add_argument("--kernel", default="", help="notebook name suffix, so several notebooks can run at once "
                    "(status / fetch: comma-separated list)")
    ap.add_argument("--job", action="append", default=[],
                    help="seed:N, baselines, v2-1ep:N, v2:N, test-a or test-b; one per GPU, at most 2")
    ap.add_argument("--with-runs", action="append", default=[], help="upload: also these run directories' adapters "
                    "(e.g. runs/sft/seed1, for --job v2:1; all = every runs/*/seed*)")
    ap.add_argument("--split", default="silver_val", help="collect: which results/<split>/ to bring in (test after test-a/b)")
    a = ap.parse_args()
    if a.action == "quota":
        return kaggle("quota")
    if a.action == "collect":
        return collect([n.strip() for n in a.kernel.split(",")], a.split)
    user = username(a.user)
    if a.action == "upload":
        upload(user, a.with_runs)
    elif a.action == "upload-test":
        upload_test(user)
    elif a.action == "run":
        run(user, a.preset, a.no_fla, shlex.split(a.cli_args), a.job, a.kernel)
    elif a.action == "status":
        for name in a.kernel.split(","):
            kaggle("kernels", "status", f"{user}/{kernel_slug(name.strip())}")
    else:
        for name in a.kernel.split(","):
            fetch(user, name.strip())


if __name__ == "__main__":
    main()
