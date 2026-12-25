# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify a prepared bundle on CPU, or replay it once on the allocated eight cards."""

import argparse
import ast
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from fixture import map_tensor, metadata_digest
from host import load_host
from pypto.backend import BackendType
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig, distributed_runner
from pypto.runtime.kernel_compiler import KernelCompiler
from pypto.runtime.log_config import configure_log
from report import ENGINES
from simpler_setup.runtime_builder import RuntimeBuilder


def _forbid_build(*args, **kwargs):
    raise RuntimeError("Replay requires prebuilt binaries. Run prepare again outside task-submit.")


@contextmanager
def _prebuilt_only():
    existing = RuntimeBuilder.get_binaries

    def get_binaries(builder, name, build=False, **kwargs):
        if build:
            _forbid_build()
        return existing(builder, name, build=False, **kwargs)

    # Even a build=False runtime lookup constructs a compiler object. Use Simpler's
    # read-only lookup so an unavailable ISA checkout cannot trigger a network fetch.
    isa = import_module("simpler_setup.pto_isa")
    root = isa.prepared_pto_isa_root()
    with ExitStack() as stack:
        stack.enter_context(patch.object(isa, "ensure_pto_isa_root", return_value=root))
        stack.enter_context(patch.object(RuntimeBuilder, "get_binaries", get_binaries))
        stack.enter_context(patch("pypto.runtime.device_runner._compile_and_assemble", _forbid_build))
        stack.enter_context(patch("pypto.runtime._prebuilt.prepare_prebuilt", _forbid_build))
        for method in ("compile_incore", "compile_orchestration", "compile_ccu"):
            stack.enter_context(patch.object(KernelCompiler, method, _forbid_build))
        yield


def _validate_schedule(entry: Path) -> None:
    # Golden's generic recognizer predates _intermediate_specs and host tensor checks.
    # Only gate the pinned host entry with exactly one unconditional submission per rank.
    tree = ast.parse(entry.read_text())
    (fn,) = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "l3_prefill_c1a_full_cp"]
    (loop,) = [t for t in ast.walk(fn) if isinstance(t, ast.For)]
    (dispatch,) = [t for t in ast.walk(fn) if isinstance(t, ast.Call) and "submit" in ast.unparse(t.func)]
    if not (
        fn.body[-1] is loop
        and ast.unparse(fn.body[-2]) == "t__tmp_v0 = world_size"
        and ast.unparse(loop.iter) == "range(0, t__tmp_v0, 1)"
        and ast.unparse(loop.target) == "rank__idx_v0"
        and not loop.orelse
        and isinstance(loop.body[-1], ast.Expr)
        and loop.body[-1].value is dispatch
        and ast.unparse(dispatch)
        == "_submit_chip(orch, callables['l2_prefill_c1a_full_cp'], _ta_0, config, worker=rank__idx_v0)"
    ):
        raise ValueError(f"Expected uniform C1A chip dispatch in {entry}")
    for node in ast.walk(fn):
        if isinstance(node, (ast.While, ast.Return, ast.Continue, ast.Break, ast.Try, ast.AsyncFor)):
            raise ValueError(f"Unexpected control flow in {entry}")
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "array_element":
            if ast.unparse(node.args[1]) != "rank__idx_v0":
                raise ValueError(f"Unexpected tensor array index in {entry}")
        if isinstance(node, ast.If) and not (
            not node.orelse
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Raise)
            and ast.unparse(node.test).endswith("!= AddressSpace.HOST")
        ):
            raise ValueError(f"Unexpected conditional in {entry}")


def _map_data(out: Path, info: dict):
    spec = import_module("golden.spec")
    tensors = {name: {} for name in ENGINES}
    mapped = {}
    specs, scalars = [], {}
    for item in info["layout"]:
        key = item["name"]
        dtype = getattr(torch, item["dtype"])
        if item.get("scalar"):
            arg = spec.ScalarSpec(key, dtype, item["value"], compile_runtime=item["runtime"])
            scalars[key] = arg
        else:
            arg = spec.TensorSpec(key, item["shape"], dtype, resident=item["resident"])
            arg.direction = item["direction"]
            for name in ENGINES:
                path = out / "data" / ("input" if arg.direction == "in" else name) / key
                if path not in mapped:
                    mapped[path] = map_tensor(path, item)
                tensors[name][key] = mapped[path]
        specs.append(arg)
    return specs, scalars, tensors, list(mapped.values())


def _read_stacked(worker, stacked, host):
    """Bound each transfer to the HBG staging buffer and copy ranks in parallel."""
    if tuple(host.shape) != tuple(stacked.full_shape) or host.dtype != stacked.dtype:
        raise ValueError("Unexpected stacked output ABI")

    def read(rank):
        shard = stacked.shards[rank]
        chunk = 256 * 1024
        if host[rank].nbytes != shard.nbytes:
            raise ValueError(f"Wrong shard size on rank {rank}")
        for offset in range(0, shard.nbytes, chunk):
            worker.copy_from(
                host[rank],
                shard.data_ptr - shard.byte_offset,
                min(chunk, shard.nbytes - offset),
                dst_offset=offset,
                src_offset=shard.byte_offset + offset,
                worker_id=stacked.worker_ids[rank],
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(read, range(8)))


def _dispatch(worker, programs, cfg, data, plan):
    runner = import_module("golden.runner")
    specs, scalars, tensors, _ = data
    resident = [s for s in specs if s.name not in scalars and s.is_resident]
    reads = [s for s in resident if s.direction == "in"]
    writes = [s for s in resident if s.direction != "in"]
    pure = runner._l3_pure_out_names(programs["urma"])
    shared = []
    private = {name: [] for name in ENGINES}
    args = {}
    try:
        runner._upload_resident_specs(worker, reads, pure, tensors["urma"], set(), shared)
        for name in ENGINES:
            runner._upload_resident_specs(worker, writes, pure, tensors[name], set(), private[name])
            overrides = {key: handle for key, handle, _, _ in shared + private[name]}
            for meta in programs[name]._get_metadata()[0]:
                key = runner._strip_ssa_suffix(meta.name)
                if meta.array_extent is not None and key not in overrides:
                    overrides[key] = runner.bind_host_array(worker, tensors[name][key])
            args[name] = runner._ordered_args(
                specs, tensors[name], scalars, ctypes_scalars=False, overrides=overrides
            )
        for row in plan:
            name = row["name"]
            worker.run(programs[name], *args[name], config=cfg)
        # No intermediate readback in the timed loop.
        for name in ENGINES:
            runner._readback_resident_outputs(worker, writes, private[name], tensors[name])
    finally:
        for group in [*private.values(), shared]:
            for _, handle, stacked, wid in reversed(group):
                if stacked:
                    worker.free_stacked_tensor(handle)
                else:
                    worker.free_tensor(handle, worker_id=wid)


def _preflight(out, info, programs, data, plan):
    """Validate all three signatures and load prebuilt code without opening any device."""
    runner = import_module("golden.runner")
    primary = programs["urma"]
    for name, program in programs.items():
        entry = Path(program.output_dir) / "orchestration" / "host_orch.py"
        _validate_schedule(entry)
        runner._validate_compiled_spec_abi(program, data[0])
        # Golden stamps the loaded directions onto specs in place. Check each ABI separately.
        for spec, item in zip(data[0], info["layout"], strict=True):
            if not item.get("scalar") and spec.direction != item["direction"]:
                raise ValueError(f"Changed {name} tensor direction for {spec.name}")
            if spec.name in info["outputs"] and not (spec.is_resident and spec.is_output):
                raise ValueError(f"Missing resident output for {spec.name}")
        if distributed_runner._assemble_chip_callables(program)[1] != "host_build_graph":
            raise ValueError(f"Expected host_build_graph for {name}")
        if runner._packed_resident_inputs(program, data[0], data[2][name]):
            raise ValueError(f"Unexpected resident packing in {name}")
    tokens = json.loads((out / "case.json").read_text())["tokens"]
    for key, expected in (("q_token_count", tokens), ("kv_token_count", tokens * 8)):
        if not torch.all(data[2]["urma"][key] == expected):
            raise ValueError(f"Expected {key}={expected} on each rank")
    for item in info["layout"]:
        if item["name"] in info["outputs"]:
            map_tensor(out / "data" / "expected" / item["name"], item)
    if any(runner._l3_pure_out_names(p) != runner._l3_pure_out_names(primary) for p in programs.values()):
        raise ValueError("Program output signatures differ")
    if not (out / "READY").exists():
        (out / "preflight.sha256").write_text(metadata_digest(out))
    print(f"Preflight passed for {len(data[-1])} buffers and {len(plan)} dispatches")


def replay(out: Path, devices: list[int] | None) -> None:
    """Preflight uses placeholder ordinals only and never constructs a device worker."""
    if devices is not None or (out / "READY").is_file():
        if (out / "preflight.sha256").read_text() != metadata_digest(out):
            raise ValueError("The benchmark configuration changed after preflight")
    sys.path.insert(0, str(out / "lib"))
    runner = import_module("golden.runner")
    ti = import_module("simpler.task_interface")
    manifest = json.loads((out / "bundle.json").read_text())
    info = json.loads((out / "arrays.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    ids = list(range(8)) if devices is None else devices
    if len(ids) != 8 or len(set(ids)) != 8 or min(ids) < 0:
        raise ValueError(f"Expected eight distinct TASK_DEVICE ids, got {ids}")
    dc = DistributedConfig(device_ids=ids, runtime="host_build_graph", num_sub_workers=0)
    cfg = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        distributed_config=dc,
        ring_heap=tuple(info["ring_heap"]),
    )
    if os.environ.get("SIMPLER_DEVICE_STRACE_ENABLE") == "0" or "SIMPLER_PMU_EVENT_TYPE" in os.environ:
        raise ValueError("Enable device timing and unset SIMPLER_PMU_EVENT_TYPE")
    if cfg.platform != "a5" or cfg.dfx_options().any() or cfg.enable_dep_gen:
        raise ValueError("Disable profiling and dependency graph capture for time measurements")
    adapter = load_host(manifest["host"])
    programs = {}
    data = _map_data(out, info)
    if not all(t.is_shared() for t in data[-1]):
        raise RuntimeError("Expected shared file mappings")
    for name in ENGINES:
        path = Path(manifest["programs"][name])
        entry = path / "orchestration" / "host_orch.py"
        if hashlib.sha256(entry.read_bytes()).hexdigest() != manifest["entries"][name]:
            raise ValueError(f"Changed host entry {entry}")
        program = DistributedCompiledProgram.from_dir(path, distributed_config=dc)
        programs[name] = program
    primary = programs["urma"]
    if devices is None:
        _preflight(out, info, programs, data, plan)
        return

    def gate(host, directory, *, device_gate):
        if not device_gate or Path(host).parent != adapter.parent or Path(directory) != primary.output_dir:
            raise ValueError("Unexpected worker for rank-start adapter")
        return adapter

    # A failed device run must not leave a directory that looks reusable.
    if not (out / "READY").is_file():
        raise RuntimeError("Missing offline preflight. Run prepare with a fresh output directory.")
    (out / "hostlogs").mkdir()
    configure_log("timing")
    ti._native_set_host_log_directory(str(out / "hostlogs"))
    with (
        patch.object(runner, "_build_rank_start_adapter", gate),
        patch.object(runner, "_rank_start_supported", lambda p, c: p is primary and c is cfg),
        runner._rank_start(primary, cfg),
    ):
        prepared = primary.prepare(
            cfg,
            persistent=True,
            extra_compiled=[programs["mte"], programs["self"]],
            inherited_host_tensors=data[-1],
        )
    with (
        prepared as worker,
        patch.object(distributed_runner.DistributedWorker, "copy_stacked_from", _read_stacked),
    ):
        _dispatch(worker, programs, cfg, data, plan)
    (out / "done.json").write_text(json.dumps({"ids": ids, "runs": len(plan)}))


def _reject_compiler(event: str, args: tuple) -> None:
    if event in ("subprocess.Popen", "os.posix_spawn") and list(args[1][1:]) != ["--version"]:
        binary = Path(os.fsdecode(args[0])).name
        if binary.startswith(
            (
                "gcc",
                "aarch64-target-linux-gnu-gcc",
                "aarch64-target-linux-gnu-g++",
                "g++",
                "c++",
                "clang",
                "ccec",
                "bisheng",
                "cmake",
                "ninja",
                "make",
                "ptoas",
                "ld.lld",
                "ccache",
            )
        ):
            _forbid_build()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--device")
    args = parser.parse_args()
    devices = None
    if not args.preflight:
        if not args.device or args.device != os.environ.get("TASK_DEVICE"):
            parser.error("--device must match the assigned TASK_DEVICE")
        devices = [int(k) for k in args.device.split(",")]
    sys.addaudithook(_reject_compiler)
    torch.set_num_threads(1)
    with _prebuilt_only():
        replay(args.out.resolve(), devices)


if __name__ == "__main__":
    main()
