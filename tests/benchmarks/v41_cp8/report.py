# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Summarize CP8 HBG timing logs offline using only the Python standard library.

The four task slots are A2 push, A2 wait, A1 push and A1 wait. Arrival spans
start at push entry and end at wait return. Each round uses the maximum across
ranks for each reported metric. The slow_* columns share the rank with the
longest layer. Their means add up to the mean layer duration. The outside
interval combines the work before A2 and after A1.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path
from statistics import fmean, median
from typing import Any

ENGINES = ("mte", "urma", "self")
_RUN = "chip.run"
_LAYER = f"{_RUN}.runner_run.aicore_wall"
_DEVICE = f"{_RUN}.runner_run.device_wall"
_SLOT = f"{_DEVICE}.task_slot_"
_SLOTS = tuple(f"{_SLOT}{i}" for i in range(4))
_REQUIRED = {_RUN, _LAYER, _DEVICE, *_SLOTS}
_METRICS = ("layer_us", "a2_push_us", "a2_arrival_us", "a1_push_us", "a1_arrival_us")
_PARTS = ("a2_arrival_us", "between_us", "a1_arrival_us", "outside_us")
_Row = dict[str, Any]


def schedule(tokens: int, rounds: int) -> list[dict]:
    """Interleave complete layers. Each version occupies each position twice per six rounds."""
    if tokens not in (2048, 4096):
        raise ValueError(f"Expected 2048 or 4096 tokens per rank, got {tokens}")
    if rounds <= 0:
        raise ValueError(f"Expected positive measured rounds, got {rounds}")
    plan = []
    # Balance predecessors across round boundaries as well as within rounds.
    # In a cycle each directed engine pair occurs three times, with no self repeats.
    all_orders = list(permutations(ENGINES))
    orders = [all_orders[i] for i in (0, 1, 5, 2, 3, 4)]
    for number in range(-4, rounds + 1):
        for engine in orders[(number - 1) % len(orders)]:
            plan.append(dict(slot=len(plan), style=f"{tokens // 1024}k", name=engine, round=number))
    return plan


def _load_plan(out: Path) -> tuple[list[_Row], list[int]]:
    plan = json.loads((out / "plan.json").read_text())
    done = json.loads((out / "done.json").read_text())
    ids = done.get("ids")
    if (
        not isinstance(ids, list)
        or len(ids) != 8
        or any(type(d) is not int or d < 0 for d in ids)
        or len(set(ids)) != 8
    ):
        raise ValueError(f"Expected eight distinct CP8 device IDs, got {ids}")
    if not plan or done.get("runs") != len(plan):
        raise ValueError(f"Expected {len(plan)} completed dispatches, got {done.get('runs')}")
    rounds: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for slot, entry in enumerate(plan):
        style, name, number = entry.get("style"), entry.get("name"), entry.get("round")
        if (
            entry.get("slot") != slot
            or style not in ("2k", "4k")
            or name not in ENGINES
            or type(number) is not int
        ):
            raise ValueError(f"Invalid CP8 plan entry at slot {slot}: {entry}")
        seen = rounds[style]
        if number > 0:
            if (name, number) in seen:
                raise ValueError(f"Duplicate measured round at slot {slot}: {entry}")
            seen.add((name, number))
    for style, seen in rounds.items():
        count = len(seen) // len(ENGINES)
        if not count or seen != {(v, i) for v in ENGINES for i in range(1, count + 1)}:
            raise ValueError(
                f"Expected complete matched rounds starting at 1 for {style}, got {len(seen)} runs"
            )
    return plan, ids


def _read_logs(out: Path, runs: int) -> dict[tuple[int, int], dict[str, dict[str, str]]]:
    records = defaultdict(dict)
    for path in sorted((out / "hostlogs").glob("host.*.log")):
        with path.open(errors="replace") as stream:
            for line_number, line in enumerate(stream, 1):
                if "[STRACE]" not in line or " name=chip.run" not in line:
                    continue
                attrs = dict(re.findall(r"(\w+)=(\S+)", line.partition("[STRACE]")[2]))
                name = attrs["name"]
                if name not in _REQUIRED and not name.startswith(_SLOT):
                    continue
                try:
                    pid, inv = int(attrs["pid"]), int(attrs["inv"])
                    if not 1 <= inv <= runs or name not in _REQUIRED or name in records[pid, inv]:
                        raise ValueError("unexpected or duplicate marker")
                    if name == _RUN:
                        if int(attrs["run_id"]) != inv:
                            raise ValueError("run_id differs from invocation")
                    elif attrs["clk"] != "dev" or int(attrs["dur"]) <= 0 or int(attrs["ts"]) < 0:
                        raise ValueError("expected a positive device span")
                    records[pid, inv][name] = attrs
                except (KeyError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: invalid {name} marker ({error})") from error
    return records


def _timings(spans: dict[str, dict[str, str]], pid: int, inv: int) -> _Row:
    if missing := _REQUIRED.difference(spans):
        raise ValueError(f"Missing markers for pid={pid}, inv={inv}: {sorted(missing)}")
    layer = int(spans[_LAYER]["dur"])
    slots = [spans[name] for name in _SLOTS]
    start = [int(s["ts"]) for s in slots]
    dur = [int(s["dur"]) for s in slots]
    end = [a + b for a, b in zip(start, dur, strict=True)]
    # HBG can rebase the first slot to zero independently of AICore wall.
    # Only differences within the slot timeline can be used as intervals.
    outside = layer - (end[3] - start[0])
    if outside < 0 or any(end[i] > start[i + 1] for i in range(3)):
        raise ValueError(f"Inconsistent A2/A1 intervals for pid={pid}, inv={inv}: {start=}, {end=}, {layer=}")
    return {
        "layer_us": layer / 1000,
        "a2_push_us": dur[0] / 1000,
        "a2_wait_us": dur[1] / 1000,
        "a2_arrival_us": (end[1] - start[0]) / 1000,
        "between_us": (start[2] - end[1]) / 1000,
        "a1_push_us": dur[2] / 1000,
        "a1_wait_us": dur[3] / 1000,
        "a1_arrival_us": (end[3] - start[2]) / 1000,
        "outside_us": outside / 1000,
    }


def _aggregate(out: Path, plan: list[_Row], ids: list[int]) -> tuple[list[_Row], list[_Row]]:
    records = _read_logs(out, len(plan))
    pids = sorted({pid for pid, _ in records})
    if len(pids) != len(ids):
        raise ValueError(f"Expected one worker per device {ids}, got PIDs {pids}")
    ranks, rounds = [], []
    devices = {}
    for inv, entry in enumerate(plan, 1):
        meta = {k: entry[k] for k in ("style", "name", "round", "slot")}
        group = {}
        for pid in pids:
            spans = records.get((pid, inv), {})
            times = _timings(spans, pid, inv)
            device = int(spans[_DEVICE].get("dev_id", "-1"))
            if device not in ids or device in group or devices.setdefault(pid, device) != device:
                raise ValueError(f"Invalid device mapping for pid={pid}, inv={inv}, device={device}")
            group[device] = dict(meta, rank=ids.index(device), device=device, **times)
        ranks.extend(group[d] for d in ids)
        slow = max((group[d] for d in ids), key=lambda r: r["layer_us"])
        peaks = {m: max(r[m] for r in group.values()) for m in _METRICS}
        parts = {f"slow_{m}": slow[m] for m in _PARTS}
        rounds.append(dict(meta, slow_rank=slow["rank"], slow_device=slow["device"], **peaks, **parts))
    return ranks, rounds


def _save(path: Path, rows: list[_Row]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def report(out: Path) -> None:
    """Validate the complete capture and write per-rank, round, summary and paired CSVs."""
    plan, ids = _load_plan(out)
    ranks, rounds = _aggregate(out, plan, ids)
    groups = defaultdict(dict)
    for row in rounds:
        if row["round"] > 0:
            groups[row["style"], row["name"]][row["round"]] = row
    summary, pairs = [], []
    print("Medians of per-round rank maxima (us)")
    print("Tokens Engine   N       Layer    A2 push A2 arrival    A1 push A1 arrival")
    for style in sorted({s for s, _ in groups}):
        for name in ENGINES:
            rows = groups[style, name].values()
            medians = {m: median(r[m] for r in rows) for m in _METRICS}
            means = {
                f"{m.removesuffix('_us')}_mean_us": fmean(r[m] for r in rows)
                for m in ["layer_us", *(f"slow_{k}" for k in _PARTS)]
            }
            summary.append(dict(style=style, name=name, n=len(rows), **medians, **means))
            print(f"{style:6} {name:6} {len(rows):3} " + " ".join(f"{v:10.3f}" for v in medians.values()))
        for before, after in combinations(ENGINES, 2):
            a, b = groups[style, before], groups[style, after]
            x, y = ([group[i]["layer_us"] for i in a] for group in (a, b))
            deltas = [u - v for u, v in zip(x, y, strict=True)]
            saved, paired = median(x) - median(y), median(deltas)
            wins = sum(v > 0 for v in deltas)
            pct = 100 * saved / median(x)
            pairs.append(
                dict(
                    style=style,
                    baseline=before,
                    test=after,
                    n=len(a),
                    delta_us=saved,
                    reduction_pct=pct,
                    median_paired_us=paired,
                    wins=wins,
                )
            )
            print(
                f"{style} {before} -> {after}   layer saved {saved:+.3f} us ({pct:+.2f}%)   "
                f"paired median {paired:+.3f} us   wins {wins}/{len(a)}"
            )
    _save(out / "ranks.csv", ranks)
    _save(out / "rounds.csv", rounds)
    _save(out / "summary.csv", summary)
    _save(out / "paired.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
