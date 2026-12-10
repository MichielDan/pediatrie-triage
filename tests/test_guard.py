import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guard import DEFAULT_LIMITS, Thrash, decide, parse_swapped_out, preflight  # noqa: E402

L = DEFAULT_LIMITS


def snap(pressure=1, free=8000):
    return {"swap_mb": 4000, "pressure": pressure, "free_mb": free, "swapins_mb": 0, "swapouts_mb": 0}


def test_ok_when_training_fully_in_ram():
    assert decide(snap(), 0.0, 0.0, 0)[0] == "ok"


def test_compression_in_ram_is_allowed():
    assert decide(snap(), 4500.0, 0.0, 0)[0] == "warn"  # the 3 Dec run: compressed, nothing written to swap


def test_swap_write_while_training_compressed_kills():
    assert decide(snap(), 4500.0, 0.016, 0)[0] == "kill"  # one 16 KB page to swap
    assert decide(snap(), None, 50.0, 0)[0] == "ok"  # process gone / unreadable: nothing of ours compressed


def test_other_apps_swapping_out_is_allowed():
    t = Thrash()
    t.update(0, 0, 0, L["thrash_mb_s"])
    secs = t.update(1, 0, 500, L["thrash_mb_s"])  # 500 MB/s out, nothing in: not thrashing
    assert secs == 0 and decide(snap(), 0.0, 500.0, secs)[0] == "ok"  # training not compressed


def test_thrashing_kills_after_limit():
    t, secs, mb = Thrash(), 0, 0
    for s in range(L["thrash_secs"] + 2):
        mb += 50  # 50 MB/s in and out
        secs = t.update(s, mb, mb, L["thrash_mb_s"])
    assert decide(snap(), 0.0, 50.0, secs)[0] == "kill"
    assert decide(snap(), 0.0, 50.0, 3)[0] == "warn"


def test_thrash_counter_resets():
    t = Thrash()
    t.update(0, 0, 0, 16)
    t.update(1, 50, 50, 16)
    assert t.update(2, 50, 100, 16) == 0  # swap-ins stopped


def test_kill_on_critical_pressure():
    assert decide(snap(pressure=4), 0.0, 0.0, 0)[0] == "kill"


def test_preflight():
    assert preflight(snap())[0]
    assert not preflight(snap(free=L["min_free_mb"] - 1))[0]
    assert not preflight(snap(pressure=4))[0]


def test_parse_vmmap():
    line = "Writable regions: Total=299.9M written=203.8M(68%) resident=203.8M(68%) swapped_out=0K(0%) unallocated=96.1M"
    assert parse_swapped_out(line) == 0
    assert parse_swapped_out(line.replace("swapped_out=0K", "swapped_out=1.5M")) == 1.5
    assert parse_swapped_out("nothing here") is None


def test_parse_top_cmprs():
    from guard import parse_top_cmprs
    out = "PID    CMPRS\n23714  9856K\n501    1.5G+\n77     0B\n"
    assert parse_top_cmprs(out) == {23714: 9856 / 1024, 501: 1536.0, 77: 0.0}
