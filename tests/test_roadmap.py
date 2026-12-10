import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadmap import Roadmap, label, units  # noqa: E402

MAC = {"sft:--max-steps": -1, "sft:--batch": 1, "sft:--grad-accum": 16, "sft:--epochs": 3.0,
       "grpo:--max-steps": -1, "grpo:--batch": 4, "grpo:--grad-accum": 4, "grpo:--epochs": 1.0,
       "grpo:--num-generations": 4}
SIZES = {"train": 935, "silver_val": 103, "dev": 50, "test": 200}
PLAN = [{"kind": "sft", "seed": 1}, {"kind": "eval", "name": "zeroshot", "split": "silver_val"},
        {"kind": "eval", "name": "sft_s1", "split": "silver_val"}, {"kind": "aggregate", "split": "silver_val"}]


def test_units_match_trainer():
    assert units({"kind": "sft"}, MAC.get, SIZES) == 177  # seen in the real Mac run: 0/177
    assert units({"kind": "grpo"}, MAC.get, SIZES) == 234
    assert units({"kind": "eval", "split": "test"}, MAC.get, SIZES) == 200
    assert label(PLAN[1]) == "eval zeroshot · silver_val"


def test_estimates_from_live_progress(tmp_path):
    r = Roadmap(PLAN, MAC.get, SIZES, tmp_path / "timings.json")
    assert r.totals(0)[2] == 3  # nothing measured yet: SFT and both evals unknown
    r.next_job(0)
    assert r.line("  0%|  | 0/177 [00:00<?, ?it/s]", 60)  # model loaded after 60 s
    assert not r.line(" 50%|  | 52/103 [00:10<00:10]", 65)  # per-epoch eval bar is ignored
    assert r.line("  1%|  | 2/177 [02:20<3:23:37, 70.00s/it]", 200)
    i, n, pu, running = r.step_info(230)
    assert (i, n, pu, running) == (2, 177, 70.0, 30)
    assert r.remaining(r.jobs[0], 200) == 60 + 177 * 70 - 200
    r.next_job(12450)  # SFT done, evaluation starts
    assert r.line("8/103", 12490)  # 5 s per case including loading
    assert r.remaining(r.jobs[2], 12490) == 103 * 5  # the second eval is estimated from the first
    elapsed, rem, unknown, share = r.totals(12490)
    assert unknown == 0 and elapsed == 12490 and rem == (103 - 8) * 5 + 103 * 5 + 5


def test_timings_persist(tmp_path):
    r = Roadmap(PLAN, MAC.get, SIZES, tmp_path / "timings.json")
    r.next_job(0)
    r.line("0/177 [00:00<?", 60)
    r.line("10/177 [11:40<", 760)
    r.end(800, ok=False)  # killed: the measured rate is still kept
    again = Roadmap(PLAN, MAC.get, SIZES, tmp_path / "timings.json")
    assert again.estimate(again.jobs[0]) == 60 + 177 * 70
