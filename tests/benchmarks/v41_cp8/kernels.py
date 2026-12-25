# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build and compare the three C1A programs offline, reusing identical code units."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pypto.ir.distributed_compiled_program import _host_entry_digest
from pypto.ir.param_info import _param_info_from_dict
from pypto.jit._artifact_manifest import BuildKind, encode_manifest
from pypto.runtime import _device_image, _prebuilt, device_runner
from pypto.runtime._artifact_sources import read_kernel_config

_CHIP = "l2_prefill_c1a_full_cp"
_RUNTIME = "host_build_graph"
_PUSH = ("cp_gather_push", "cp_gather_push_0")
_SLOTS = (_PUSH[0], "cp_gather_wait", _PUSH[1], "cp_gather_wait")


def _add_slots(orch: Path, kernels: list[dict[str, Any]]) -> None:
    """Record A2 push/wait, then A1 push/wait, without changing the task graph."""
    names = {k["func_id"]: k["name"] for k in kernels if k["name"] in _SLOTS}
    seen: list[str] = []

    def timing(match: re.Match[str]) -> str:
        indent, fid, params = match.groups()
        if int(fid) not in names:
            return match[0]
        seen.append(names[int(fid)])
        return f"{indent}{params}.set_task_timing_slot({len(seen) - 1});\n{match[0]}"

    source = orch.read_text()
    if "set_task_timing_slot(" in source:
        raise ValueError(f"Expected uninstrumented C1A orchestration in {orch}")
    source = re.sub(
        r"^([ \t]*)TaskOutputTensors \w+ = rt_submit_aiv_task\((\d+), (params_t\d+)\);",
        timing,
        source,
        flags=re.MULTILINE,
    )
    if tuple(seen) != _SLOTS:
        raise ValueError(f"Unexpected CP task order in {orch}: {seen}")
    orch.write_text(source)


def _self_domain(program: Path) -> None:
    """Select the private host's single-jetty AivSelf domain and bind the new entry."""
    entry = program / "orchestration" / "host_orch.py"
    source = entry.read_text()
    # The private host consumes 32768 as a selector, resetting the actual depth to the default.
    for old, new in (
        ('name=domain_prefix + "comm_d0",', 'name=domain_prefix + "comm_isa",'),
        (
            'workspace_engines=("urma",),',
            'workspace_engines={"urma": UrmaConfig(jetties_per_aiv=1, sq_depth=32768)},',
        ),
    ):
        if source.count(old) != 1:
            raise ValueError(f"Expected a single {old!r} in {entry}")
        source = source.replace(old, new)
    entry.write_text("from simpler.workspace_config import UrmaConfig\n" + source)
    metadata = program / "distributed_meta.json"
    meta = json.loads(metadata.read_text())
    meta["entry_digest"] = _host_entry_digest(entry, [_param_info_from_dict(p) for p in meta["params"]])
    metadata.write_text(json.dumps(meta, indent=2) + "\n")


def _self_push(chip: Path) -> None:
    """Change only native issue, completion and HBG tail publication in both push kernels."""
    patch = Path(__file__).with_name("self.patch").read_text()
    for name in _PUSH:
        path = chip / "kernels" / "aiv" / f"{name}.cpp"
        subprocess.run(
            ["git", "apply", "--no-index", "-"],
            input=patch.replace("cp_gather_push.cpp", path.name),
            text=True,
            cwd=path.parent,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(path.parent.parent)},
            check=True,
        )
        source = path.read_text()
        if "return event.Wait(session);" not in source or "wait_native_event(" in source:
            raise ValueError(f"Expected native AivSelf completion in {path}")


def _compile(programs: dict[str, Path]) -> int:
    """Compile once per PyPTO cache key in this invocation, ignoring all on-disk caches."""
    compiler = device_runner.KernelCompiler(platform="a5")
    isa = device_runner.ensure_pto_isa_root()
    units: dict[str, Future[tuple[bytes, bytes]]] = {}
    orchestrations: dict[bytes, Future[bytes]] = {}
    with ThreadPoolExecutor(max_workers=min(16, int(os.environ.get("PYPTO_BUILD_JOBS", "16")))) as pool:
        for engine, program in programs.items():
            chips = _prebuilt.chip_directories(program, BuildKind.DISTRIBUTED)
            if list(chips) != [_CHIP]:
                raise ValueError(f"Unexpected C1A chip builds: {list(chips)}")
            chip = chips[_CHIP]
            cfg = read_kernel_config(chip / "kernel_config.py")
            if cfg.RUNTIME_CONFIG["runtime"] != _RUNTIME or getattr(cfg, "CCU_MODULES", None):
                raise ValueError(f"Expected a host_build_graph program without CCU modules in {chip}")
            orch = Path(cfg.ORCHESTRATION["source"])
            _add_slots(orch, cfg.KERNELS)
            if engine == "self":
                _self_domain(program)
                _self_push(chip)
            code = orch.read_bytes()
            if code not in orchestrations:
                orchestrations[code] = pool.submit(
                    device_runner._compile_single_orchestration, orch, compiler, _RUNTIME, force_rebuild=True
                )
            registrations = []
            for kernel in cfg.KERNELS:
                key = device_runner._kernel_cache_file(chip, kernel, "a5", isa, _RUNTIME, compiler).name
                if key not in units:
                    units[key] = pool.submit(
                        device_runner._compile_single_kernel,
                        kernel,
                        compiler,
                        "a5",
                        isa,
                        _RUNTIME,
                        force_rebuild=True,
                    )
                registrations.append((kernel, units[key]))
            _prebuilt.write_chip_binaries(
                chip,
                "a5",
                cfg.ORCHESTRATION,
                [(spec, task.result()[0]) for spec, task in registrations],
                orchestrations[code].result(),
                _RUNTIME,
                cfg.RUNTIME_CONFIG,
            )
            _prebuilt._prune_build_outputs(chip)
            record = {"schema": _prebuilt._BINARY_SCHEMA, "platform": "a5", "chips": list(chips)}
            (program / _prebuilt.BINARY_MANIFEST).write_bytes(encode_manifest(record))
    return len(units)


def _inventory(program: Path) -> dict[str, Any]:
    """Verify each recorded ELF before fingerprinting the .text used by the device."""
    record = _prebuilt.read_prebuilt(program, "a5", BuildKind.DISTRIBUTED)[_CHIP]
    kernels = {}
    for kernel in record["kernels"]:
        binary = kernel["binary"]
        text = _device_image.extract_device_text(binary)
        kernels[kernel["func_id"]] = {
            "name": kernel["name"],
            "elf_bytes": len(binary),
            "elf_sha256": hashlib.sha256(binary).hexdigest(),
            "text_bytes": len(text),
            "text_sha256": hashlib.sha256(text).hexdigest(),
        }
    return {
        "entry_digest": json.loads((program / "distributed_meta.json").read_text())["entry_digest"],
        "orchestration_sha256": hashlib.sha256(record["orchestration"]["binary"]).hexdigest(),
        "kernels": kernels,
    }


def _compare(variants: dict[str, dict[str, Any]]) -> None:
    if variants["urma"]["orchestration_sha256"] != variants["self"]["orchestration_sha256"]:
        raise ValueError("URMA orchestration binaries differ")
    if len({v["entry_digest"] for v in variants.values()}) != len(variants):
        raise ValueError("Host entries must identify distinct communication domains")
    base = variants["urma"]["kernels"]
    names = {fid: k["name"] for fid, k in base.items()}
    for engine, variant in variants.items():
        kernels = variant["kernels"]
        if {fid: k["name"] for fid, k in kernels.items()} != names:
            raise ValueError(f"Mismatched device registrations in {engine}")
        if len({k["text_sha256"] for k in kernels.values() if k["name"] in _PUSH}) != 1:
            raise ValueError(f"Different A2 and A1 push implementations in {engine}")
    for fid, name in names.items():
        hashes = {v["kernels"][fid]["text_sha256"] for v in variants.values()}
        if len(hashes) != (len(variants) if name in _PUSH else 1):
            raise ValueError(f"Unexpected device .text equality for {fid} ({name})")


def build_variants(mte: Path, urma: Path, out: Path) -> dict[str, Path]:
    """Build three replayable programs from fresh MTE and URMA whole-layer source artifacts."""
    programs = {}
    for engine, source in (("mte", mte), ("urma", urma), ("self", urma)):
        target = out.resolve() / engine
        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns(
                "report", "__pycache__", "cache", "prebuilt", _prebuilt.BINARY_MANIFEST
            ),
        )
        programs[engine] = target
    count = _compile(programs)
    variants = {name: _inventory(path) for name, path in programs.items()}
    _compare(variants)
    proof = {"timing_slots": _SLOTS, "non_push_equal": True, "compiled_units": count, "variants": variants}
    (out / "kernels.json").write_text(json.dumps(proof, indent=2) + "\n")
    return programs
