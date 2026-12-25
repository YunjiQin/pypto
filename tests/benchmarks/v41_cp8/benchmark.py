# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Offline preparation and analysis of the DeepSeek V4.1 C1A CP8 comparison."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from fixture import HERE, PIN, export_model, metadata_digest
from host import build_host
from kernels import build_variants
from report import ENGINES, report, schedule


def _run(script: str, *args: object) -> None:
    subprocess.run([sys.executable, "-B", str(HERE / script), *map(str, args)], check=True)


def _save_manifest(out: Path, programs: dict[str, Path], host: dict) -> None:
    if set(programs) != set(ENGINES):
        raise ValueError(f"Expected {ENGINES}, got {list(programs)}")
    entries = {
        name: hashlib.sha256((folder / "orchestration/host_orch.py").read_bytes()).hexdigest()
        for name, folder in programs.items()
    }
    bundle = {
        "programs": {k: str(v.resolve()) for k, v in programs.items()},
        "host": host,
        "entries": entries,
    }
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2))
    _run("device.py", out, "--preflight")
    (out / "READY").touch(exist_ok=False)


def prepare(out: Path, repo: Path, tokens: int, rounds: int) -> None:
    """Build everything and generate all data before requesting devices."""

    plan = schedule(tokens, rounds)
    out.mkdir(parents=True, exist_ok=False)
    (out / "case.json").write_text(json.dumps({"tokens": tokens, "lib": PIN}))
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    export_model(repo, out)
    host = build_host(out, out / "lib")
    for mode in ("urma", "mte", "inputs"):
        _run("fixture.py", out, mode)
    mte, urma = (Path((out / f"{name}.path").read_text()) for name in ("mte", "urma"))
    programs = build_variants(mte, urma, out)
    _save_manifest(out, programs, host)
    print(f"Ready for one CP8 allocation: {out}")


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def compare_outputs(out: Path) -> None:
    """Compare all cache and output bytes across the three implementations."""
    info = json.loads((out / "arrays.json").read_text())
    records = {}
    bad = []
    for key in info["outputs"]:
        item = next(x for x in info["layout"] if x["name"] == key)
        checksums = {}
        for name in ENGINES:
            path = out / "data" / name / key
            if path.stat().st_size != (out / "data" / "expected" / key).stat().st_size:
                raise ValueError(f"Unexpected output length for {name}/{key} with shape {item['shape']}")
            checksums[name] = _digest(path)
        records[key] = checksums
        if len(set(checksums.values())) != 1:
            bad.append(key)
    (out / "checksums.json").write_text(json.dumps(records, indent=2))
    if bad:
        raise AssertionError(f"Output mismatch across engines: {bad}")
    print(f"Identical final state across the three engines for {len(records)} tensors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("prepare", help="Generate one complete benchmark directory without devices")
    build.add_argument("out", type=Path)
    build.add_argument("--lib", required=True, type=Path, help="Local pypto-lib Git checkout")
    build.add_argument("--tokens-per-rank", choices=(2048, 4096), type=int, required=True)
    build.add_argument("--rounds", type=int, default=48)
    analyse = commands.add_parser("report", help="Check the data and timings after device release")
    analyse.add_argument("out", type=Path)
    analyse.add_argument(
        "--golden", action="store_true", help="Also apply the model's original Torch tolerances"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == "prepare":
        prepare(out, args.lib.resolve(), args.tokens_per_rank, args.rounds)
    else:
        if not (out / "done.json").is_file():
            raise FileNotFoundError(f"Device phase incomplete in {out}")
        if (out / "preflight.sha256").read_text() != metadata_digest(out):
            raise ValueError("The benchmark configuration changed after preflight")
        compare_outputs(out)
        report(out)
        if args.golden:
            _run("fixture.py", out, "golden")


if __name__ == "__main__":
    main()
