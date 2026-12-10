"""Runs on Kaggle as a script notebook (pushed by kaggle_run/kaggle_tool.py; GPU + internet on).

Copies the code dataset, installs the pinned packages once (keeping Kaggle's own CUDA torch), then runs JOBS:
one job per GPU, all at the same time (Kaggle's T4 machine has 2 GPUs). A job is a list of cli.py runs done one
after the other, each with its own preset and settings, e.g. seed 1: SFT + eval, then GRPO + eval. Every job works
in its own copy of the code (/kaggle/working/job-<name>), so runs/ adapters, results/, logs/ never collide; Kaggle
keeps /kaggle/working as the notebook's output and `kaggle_tool.py fetch` downloads it. The test set is never part
of the code dataset: test-prediction jobs (kaggle_tool.py --job test-a/test-b) get the separate test-input dataset,
whose test_metadata.json is copied into each job's data/ and removed again afterwards. A run whose first argument
is main.py runs main.py directly (cli.py asks for confirmation before any --final run).
KERNEL_TEST_ROOT (local test only) replaces /kaggle and skips the GPU checks and installs.
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# [(job name, GPU index, [cli.py argument list per run, run one after the other])]; replaced by kaggle_tool.py run
JOBS = [("smoke", 0, [["--preset", "kaggle-smoke"]])]
FLA = True  # fast DeltaNet kernels; kaggle_tool.py run --no-fla turns them off if they fail on this GPU

TEST = os.environ.get("KERNEL_TEST_ROOT")
KROOT = Path(TEST or "/kaggle")


def sh(*cmd, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check)


found = sorted((KROOT / "input").rglob("cli.py"))
if not found:
    subprocess.run(["find", str(KROOT / "input"), "-maxdepth", "4"])
    sys.exit("cli.py not found under /kaggle/input: is the pediatrie-triage-code dataset attached?")
src = found[0].parent
test_input = [p for p in (KROOT / "input").rglob("test_metadata.json") if src not in p.parents]
print(f"code from {src}; jobs: " + "; ".join(f"{n} on GPU {g} ({len(r)} run(s))" for n, g, r in JOBS), flush=True)

if not TEST:
    sh("nvidia-smi", check=False)
    sh(sys.executable, "-c", "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
       "'available', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())", check=False)
    # Kaggle's torch is built for its CUDA driver: keep it, install the rest at the tested versions.
    reqs = [r for r in (src / "requirements.txt").read_text().splitlines()
            if r.strip() and not r.startswith("#") and not r.split("==")[0].strip() in ("torch", "pytest")]
    Path("/tmp/requirements-kaggle.txt").write_text("\n".join(reqs) + "\n")
    t = time.time()
    sh(sys.executable, "-m", "pip", "install", "-q", "-r", "/tmp/requirements-kaggle.txt")
    # Fast Gated DeltaNet kernels for Qwen3.5 (Triton; transformers falls back to slow PyTorch code without them).
    if FLA:
        sh(sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention", check=False)
    print(f"packages installed in {time.time() - t:.0f} s", flush=True)
    sh(sys.executable, "-c", "import torch, transformers, trl, peft; print('torch', torch.__version__, 'cuda', "
       "torch.version.cuda, 'gpus', torch.cuda.device_count(), '| transformers', transformers.__version__, 'trl', "
       "trl.__version__, 'peft', peft.__version__)", check=False)
    # Stop here rather than silently training on the CPU (e.g. a package pulled in a torch that doesn't fit the driver).
    need = max(g for _, g, _ in JOBS) + 1
    if subprocess.run([sys.executable, "-c", f"import sys, torch; sys.exit(0 if torch.cuda.device_count() >= {need} "
                       "else 1)"]).returncode:
        sys.exit(f"CUDA is not usable or has fewer than {need} GPU(s) after installing the packages (see the torch "
                 "lines above): stopping, nothing trained.")

results = {}


def run_job(name, gpu, runs):
    """The runs of one job, one after the other, on one GPU; every line of output goes to the notebook log with
    the job's name in front and to logs/kernel.log in the job's folder. Later runs still start if one fails."""
    dst = KROOT / "working" / f"job-{name}"
    shutil.copytree(src, dst, dirs_exist_ok=True)
    (dst / "logs").mkdir(exist_ok=True)
    if test_input:
        shutil.copy2(test_input[0], dst / "data" / "test_metadata.json")
    env = {**os.environ, "HF_HOME": f"/tmp/hf-{name}", "COLUMNS": "120", "CUDA_VISIBLE_DEVICES": str(gpu),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}
    codes = []
    with open(dst / "logs" / "kernel.log", "a") as log:
        for i, args in enumerate(runs, 1):
            cmd = [sys.executable, *args] if args[0] == "main.py" else [sys.executable, "cli.py", "--yes", "--headless", *args]
            t = time.time()
            head = f"[{name} gpu{gpu}] run {i}/{len(runs)}: {' '.join(cmd[1:])}"
            print(head, flush=True)
            log.write(head + "\n")
            p = subprocess.Popen(cmd, cwd=dst, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1)
            for line in p.stdout:
                print(f"[{name}] {line}", end="", flush=True)
                log.write(line)
                log.flush()
            code = p.wait()
            codes.append(code)
            # cli.py rewrites logs/run.log on every run: keep each run's full output
            if (dst / "logs" / "run.log").exists():
                shutil.copy2(dst / "logs" / "run.log", dst / "logs" / f"run{i}.log")
            msg = f"[{name} gpu{gpu}] run {i}/{len(runs)} exit code {code} after {(time.time() - t) / 60:.1f} min"
            print(msg, flush=True)
            log.write(msg + "\n")
    shutil.rmtree(env["HF_HOME"], ignore_errors=True)  # model downloads stay out of the saved output
    (dst / "data" / "test_metadata.json").unlink(missing_ok=True)  # the test inputs stay out of the saved output
    results[name] = codes


threads = [threading.Thread(target=run_job, args=job) for job in JOBS]
for i, th in enumerate(threads):
    th.start()
    if i < len(threads) - 1:
        time.sleep(0 if TEST else 20)  # stagger the starts a little (downloads, Triton compiles)
for th in threads:
    th.join()
print("exit codes per job: " + ", ".join(f"{n} {results.get(n)}" for n, _, _ in JOBS), flush=True)
sys.exit(0 if all(results.get(n) and not any(results[n]) for n, _, _ in JOBS) else 1)
