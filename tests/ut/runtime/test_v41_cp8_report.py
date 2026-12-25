# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Offline tests for the CP8 timing report. No accelerator or Simpler installation is needed."""

import csv
import json
import runpy
from collections import Counter
from pathlib import Path

import pytest

module = runpy.run_path(str(Path(__file__).parents[2] / "benchmarks/v41_cp8/report.py"))
report = module["report"]
_IDS = [13, 11, 6, 10, 9, 8, 1, 3]
_RUN = "chip.run.runner_run"


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_balanced_order(tokens: int):
    plan = module["schedule"](tokens, 48)
    assert len(plan) == 3 * (5 + 48)
    assert [entry["slot"] for entry in plan] == list(range(len(plan)))
    assert {entry["style"] for entry in plan} == {f"{tokens // 1024}k"}
    engines = {"mte", "urma", "self"}
    measured = [entry["name"] for entry in plan if entry["round"] > 0]
    for pos in range(3):
        assert Counter(measured[pos::3]) == {name: 16 for name in engines}
    # Include the transition from the last warmup to the first measured dispatch.
    transitions = Counter((a["name"], b["name"]) for a, b in zip(plan, plan[1:]) if b["round"] > 0)
    assert transitions == {(a, b): 24 for a in engines for b in engines if a != b}


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    logs = tmp_path / "hostlogs"
    logs.mkdir()
    # The slowest rank rotates and the launch order alternates.
    times = {"mte": [999, 100, 200, 300], "urma": [999, 110, 180, 210], "self": [999, 80, 140, 190]}
    plan = []
    for i in range(4):
        for name in times if i % 2 else reversed(times):
            plan.append(dict(slot=len(plan), style="2k", name=name, round=i))
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "done.json").write_text(json.dumps(dict(ids=_IDS, runs=len(plan))))
    for rank, device in enumerate(_IDS):
        lines = []
        for inv, entry in enumerate(plan, 1):
            number = entry["round"]
            layer = times[entry["name"]][number] if rank == number else 70
            prefix = f"[TIMING] emit_host_span: [STRACE] v=1 inv={inv} pid={rank + 42} name="
            lines.append(f"{prefix}chip.run ts=456 dur=1000001 run_id={inv}")
            lines.append(f"{prefix}{_RUN}.aicore_wall ts=0 dur={layer * 1000} clk=dev")
            lines.append(f"{prefix}{_RUN}.device_wall ts=0 dur=1000000 clk=dev dev_id={device}")
            # Stage maxima occur on different ranks. The slot origin is
            # independent of the AICore wall origin.
            spans = [(0, 10 + rank), (20 + rank, 2), (31, 15 - rank), (49 - rank, 3)]
            for slot, (start, dur) in enumerate(spans):
                lines.append(
                    f"{prefix}{_RUN}.device_wall.task_slot_{slot} ts={start * 1000} dur={dur * 1000} clk=dev"
                )
        (logs / f"host.{rank + 42}.log").write_text("\n".join(reversed(lines)) + "\n")
    return tmp_path


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_rank_maxima_and_matched_rounds(capture: Path, capsys: pytest.CaptureFixture[str]):
    report(capture)
    ranks = _read(capture / "ranks.csv")
    rounds = _read(capture / "rounds.csv")
    assert len(ranks) == 96 and len(rounds) == 12
    assert [int(r["slow_device"]) for r in rounds if r["name"] == "mte"] == _IDS[:4]
    assert {r["round"] for r in rounds} == {"0", "1", "2", "3"}
    summary = {r["name"]: r for r in _read(capture / "summary.csv")}
    mte = summary["mte"]
    assert mte["n"] == "3"
    assert [
        float(mte[k]) for k in ("layer_us", "a2_push_us", "a2_arrival_us", "a1_push_us", "a1_arrival_us")
    ] == [200, 17, 29, 15, 21]
    assert [float(mte[f"slow_{k}_mean_us"]) for k in ("a2_arrival", "between", "a1_arrival", "outside")] == [
        24,
        7,
        19,
        150,
    ]
    pairs = {(r["baseline"], r["test"]): r for r in _read(capture / "paired.csv")}
    assert len(pairs) == 3
    assert float(pairs["mte", "self"]["delta_us"]) == 60
    assert float(pairs["mte", "self"]["reduction_pct"]) == 30
    assert int(pairs["mte", "urma"]["wins"]) == 2
    assert "paired median" in capsys.readouterr().out


def test_pair_by_round_number(capture: Path):
    path = capture / "plan.json"
    plan = json.loads(path.read_text())
    for entry in plan:
        if entry["name"] == "self" and entry["round"] in (1, 2):
            entry["round"] = 3 - entry["round"]
    path.write_text(json.dumps(plan))
    report(capture)
    (pair,) = (r for r in _read(capture / "paired.csv") if r["baseline"] == "mte" and r["test"] == "self")
    # Matched savings are -40, 120 and 110 us.
    assert float(pair["median_paired_us"]) == 110
    assert float(pair["delta_us"]) == 60
    assert int(pair["wins"]) == 2


@pytest.mark.parametrize(
    ("needle", "replacement", "error"),
    [
        ("task_slot_0", "task_slot_2", "duplicate marker"),
        ("task_slot_0", "ignored", "Missing markers"),
        ("task_slot_2 ts=31000", "task_slot_2 ts=19000", "Inconsistent"),
        ("dur=2000 clk=dev", "dur=0 clk=dev", "positive device span"),
        ("clk=dev", "clk=host", "positive device span"),
        ("dev_id=13", "dev_id=11", "device mapping"),
        ("dev_id=13", "unidentified", "device mapping"),
        ("run_id=12", "run_id=1", "run_id"),
    ],
)
def test_invalid_capture(capture: Path, needle: str, replacement: str, error: str):
    path = capture / "hostlogs/host.42.log"
    path.write_text(path.read_text().replace(needle, replacement, 1))
    with pytest.raises(ValueError, match=error):
        report(capture)
    assert not (capture / "summary.csv").exists()


def test_reject_incomplete_pair(capture: Path):
    path = capture / "plan.json"
    plan = json.loads(path.read_text())
    plan[-1]["round"] = 0
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="matched rounds"):
        report(capture)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
