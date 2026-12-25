# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the pinned C1A model and its Golden fixtures in isolated processes."""

import argparse
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from report import ENGINES

PIN = "a854b010505c0422648bad8fbd207213583e3c06"
MODEL = Path("models/deepseek_v4_1_flash")
HERE = Path(__file__).resolve().parent


def export_model(repo: Path, out: Path) -> None:
    """Use immutable Git objects, leaving the user's pypto-lib checkout untouched."""
    root = out / "lib"
    root.mkdir()
    archive = out / "model.tar"
    subprocess.run(
        ["git", "-C", str(repo), "archive", "-o", str(archive), PIN, "golden", "contract", str(MODEL)],
        check=True,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(root)], check=True)
    archive.unlink()
    for target, name in [(root, "model"), (out / "mte_source", "mte")]:
        if name == "mte":
            (target / MODEL).mkdir(parents=True)
            shutil.copyfile(
                root / MODEL / "prefill_cp_allgather.py", target / MODEL / "prefill_cp_allgather.py"
            )
        # Stop Git from discovering the outer PyPTO worktree and silently skipping the patch.
        subprocess.run(
            ["git", "apply", "--no-index", str(HERE / f"{name}.patch")],
            cwd=target,
            check=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(out)},
        )


def metadata_digest(out: Path) -> str:
    """Bind dispatch labels, buffer layout and the prepared program paths to one case."""
    digest = hashlib.sha256()
    for file in ("case.json", "plan.json", "arrays.json", "bundle.json", "kernels.json"):
        digest.update((out / file).read_bytes())
    # Bind each CQ configuration to that program's exact kernel and orchestration manifests.
    # PyPTO verifies the individual ELF hashes when loading the manifests.
    for name in ENGINES:
        for file in (
            "distributed_meta.json",
            "binary_manifest.json",
            "next_levels/l2_prefill_c1a_full_cp/binary_manifest.json",
        ):
            digest.update((out / name / file).read_bytes())
    return digest.hexdigest()


def _save(path: Path, tensor: torch.Tensor) -> None:
    if tensor.device.type != "cpu":
        raise ValueError(f"Expected a CPU fixture for {path.name}, got {tensor.device}")
    mapped = torch.from_file(str(path), shared=True, size=tensor.numel(), dtype=tensor.dtype)
    mapped.view(tensor.shape).copy_(tensor)


def map_tensor(path: Path, item: dict) -> torch.Tensor:
    """Map an existing file without allowing torch.from_file to create or extend it."""
    dtype = getattr(torch, item["dtype"])
    count = math.prod(item["shape"])
    if path.stat().st_size != count * dtype.itemsize:
        raise ValueError(f"Unexpected size for {path}, expected {count * dtype.itemsize} bytes")
    return torch.from_file(str(path), shared=True, size=count, dtype=dtype).view(item["shape"])


def _save_data(out: Path, artifact: Path, kwargs: dict) -> None:
    runner = import_module("golden.runner")
    spec_types = import_module("golden.spec")

    specs = kwargs["specs"]
    config = runner.normalize_config(kwargs["config"])
    dc = DistributedConfig(device_ids=list(range(8)), runtime="host_build_graph")
    program = DistributedCompiledProgram.from_dir(artifact, distributed_config=dc)
    runner._validate_compiled_spec_abi(program, specs)
    ts = [s for s in specs if isinstance(s, spec_types.TensorSpec)]
    ss = [s for s in specs if isinstance(s, spec_types.ScalarSpec)]
    tensors, scalars = runner._prepare_inputs(specs, ts, ss, None, artifact, save_data=False)
    if runner._packed_resident_inputs(program, specs, tensors):
        raise ValueError("Unexpected packed input ABI for C1A")
    for folder in ("input", "expected", *ENGINES):
        (out / "data" / folder).mkdir(parents=True)
    layout = []
    for spec in specs:
        item = {"name": spec.name, "dtype": str(spec.dtype).split(".")[-1]}
        if isinstance(spec, spec_types.ScalarSpec):
            item.update(scalar=True, value=scalars[spec.name].to_python(), runtime=spec.compile_runtime)
        else:
            tensor = tensors[spec.name]
            item.update(shape=list(tensor.shape), direction=spec.direction, resident=spec.resident)
            # Only read-only inputs are shared across variants. Keep separate writable storage.
            for name in ("input",) if spec.direction == "in" else ENGINES:
                _save(out / "data" / name / spec.name, tensor)
        layout.append(item)
    print("Computing the CPU reference", flush=True)
    expected = runner._compute_golden(
        specs, ts, scalars, tensors, artifact, None, kwargs["golden_fn"], save_data=False
    )
    if set(expected) != {s.name for s in ts if s.is_output} or len(expected) != 12:
        raise ValueError(f"Unexpected C1A output set: {list(expected)}")
    for name, tensor in expected.items():
        _save(out / "data" / "expected" / name, tensor)
    info = {"layout": layout, "outputs": list(expected), "ring_heap": config.ring_heap}
    (out / "arrays.json").write_text(json.dumps(info, indent=2))


def _check_reference(out: Path, kwargs: dict) -> None:
    runner = import_module("golden.runner")
    spec_types = import_module("golden.spec")

    info = json.loads((out / "arrays.json").read_text())
    specs = {s.name: s for s in kwargs["specs"]}
    tensors = {}
    expected = {}
    for item in info["layout"]:
        if item.get("scalar"):
            continue
        key = item["name"]
        specs[key].direction = item["direction"]
        source = "input" if item["direction"] == "in" else "mte"
        tensors[key] = map_tensor(out / "data" / source / key, item)
        if key in info["outputs"]:
            expected[key] = map_tensor(out / "data" / "expected" / key, item)
    ts = [s for s in specs.values() if isinstance(s, spec_types.TensorSpec)]
    ss = {k: s for k, s in specs.items() if isinstance(s, spec_types.ScalarSpec)}
    runner._validate(
        ts, tensors, expected, kwargs.get("rtol", 1e-5), kwargs.get("atol", 1e-5), kwargs["compare_fn"], ss
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("action", choices=["mte", "urma", "inputs", "golden"])
    args = parser.parse_args()
    out = args.out.resolve()
    tokens = str(json.loads((out / "case.json").read_text())["tokens"] * 8)
    root = out / "lib"
    model = root / MODEL / "prefill_c1a_full.py"
    # config.py reads CP during import. Isolate imports and generated paths by process.
    os.chdir(out)
    sys.path[:0] = [str(model.parent), str(root)]
    if args.action == "mte":
        sys.path.insert(0, str(out / "mte_source" / MODEL))
    sys.argv = [
        str(model),
        "-p",
        "a5",
        "--cp",
        "8",
        "--dp",
        "1",
        "--tokens",
        tokens,
        "--dp-tokens",
        tokens,
        "--start-pos",
        "0",
        "--seed",
        "17",
    ]
    golden = import_module("golden")

    run = golden.run

    def intercept(**kwargs):
        if args.action in ("mte", "urma"):
            kwargs["compile_only"] = True
            result = run(**kwargs)
            if result.passed:
                (out / f"{args.action}.path").write_text(str(Path(result.work_dir).resolve()))
            return result
        if args.action == "inputs":
            _save_data(out, Path((out / "urma.path").read_text()), kwargs)
        else:
            _check_reference(out, kwargs)
        return SimpleNamespace(passed=True)

    with patch.object(golden, "run", intercept):
        runpy.run_path(str(model), run_name="__main__")


if __name__ == "__main__":
    main()
