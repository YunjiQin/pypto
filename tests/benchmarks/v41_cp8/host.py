# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the CP8 benchmark's private A5 host runtime and synchronized rank-start adapter."""

import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from pypto.runtime import runtime_pin_status
from simpler_setup.runtime_builder import RuntimeBuilder, _binary_digest, _write_calendar_manifest

_RUNTIME = Path(__file__).resolve().parents[3] / "runtime"
_PIN = "dc6cb311634f473dba18876740da1187ebe5f7c3"
_HBG = Path("a5/onboard/host_build_graph")
_HOST = "libhost_runtime.so"
_BINARIES = {"host": _HOST, "aicpu": "libaicpu_kernel.so", "aicore": "aicore_kernel.o"}


def _replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r} in the pinned source")
    return source.replace(old, new)


def _queue_source(source: str) -> str:
    # Simpler passes the queue configuration to the host initializer without the domain name.
    # Reserve this depth as a selector only in the benchmark. Both queues request the hardware default.
    source = _replace_once(
        source,
        "    urma_config.cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;",
        r"""    const bool self_queues = alloc.workspace_config.urma_sq_depth == 32768u;
    using Consumer = pto::comm::urma::UrmaCqConsumer;
    urma_config.cqConsumer = self_queues ? Consumer::AivSelf : Consumer::ExternalPoller;
    fprintf(stderr, "CP8_QUEUE_INIT rank=%u self=%u jetties=%u\n",
            domain_rank, unsigned(self_queues), unsigned(alloc.workspace_config.urma_jetties_per_aiv));""",
    )
    return _replace_once(
        source,
        "urma_config.sqDepth = alloc.workspace_config.urma_sq_depth;",
        "urma_config.sqDepth = self_queues ? 0U : alloc.workspace_config.urma_sq_depth;",
    )


def _link_host(cache: Path, work: Path, target: Path) -> None:
    """Rebuild one translation unit and link against the same checkout's existing HBG objects."""
    source = _RUNTIME / "src/a5/platform/onboard/host/comm_hccl.cpp"
    records = json.loads((cache / "compile_commands.json").read_text())
    (entry,) = (record for record in records if Path(record["file"]).resolve() == source)
    if Path(entry["directory"]).resolve() != cache:
        raise RuntimeError(f"Host compile database belongs to another build: {entry['directory']}")
    derived = work / source.name
    derived.write_text(_queue_source(source.read_text()))
    obj = work / "comm_hccl.cpp.o"
    compile_cmd = shlex.split(entry["command"])
    if {"-MF", "-MT", "-MD", "-MMD"} & set(compile_cmd):
        raise RuntimeError("The host compile command would write dependencies outside the private build")
    compile_cmd[compile_cmd.index("-o") + 1] = str(obj)
    compile_cmd[compile_cmd.index(str(source))] = str(derived)
    compile_cmd[1:1] = ["-iquote", str(source.parent)]
    subprocess.run(compile_cmd, cwd=work, check=True)

    # Ask Ninja for the command only. Omit its cache-local depfile and post-build staging commands.
    commands = subprocess.check_output(["ninja", "-C", cache, "-t", "commands", _HOST], text=True)
    (link,) = (cmd for cmd in commands.splitlines()[-1].split("&&") if " -shared " in cmd)
    args = [arg for arg in shlex.split(link) if not arg.startswith("-Wl,--dependency-file=")]
    if args.count(entry["output"]) != 1:
        raise RuntimeError("Expected exactly one comm_hccl object in the HBG link command")
    args[args.index(entry["output"])] = str(obj)
    args[args.index("-o") + 1] = str(target)
    subprocess.run([cache / arg if arg.endswith(".o") else arg for arg in args], cwd=work, check=True)


def _build_gate(golden: Path, work: Path, host: Path) -> Path:
    """Adapt Golden's gate to the diagnostic finalizer preferred by the pinned ChipWorker."""
    source = (golden / "rank_start.cpp").read_text()
    delivery = "simpler_finalize_run_with_delivery"
    diagnostic = "simpler_finalize_run_with_error"
    signature = f'extern "C" int {delivery}(DeviceContextHandle ctx, RuntimeHandle runtime, int deliver)'
    # Both finalizers must retire the gate epoch. The original adapter wraps only the delivery entry.
    source = _replace_once(source, signature, signature[:-1] + ", char *detail, size_t capacity)")
    source = source.replace(delivery, diagnostic)
    source = _replace_once(
        source, "finalize(ctx, runtime, deliver);", "finalize(ctx, runtime, deliver, detail, capacity);"
    )
    source += f"\n{signature} {{\n    return {diagnostic}(ctx, runtime, deliver, nullptr, 0);\n}}\n"
    gate = work / "rank_start.cpp"
    gate.write_text(source)
    common = _RUNTIME / "src/common"
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    adapter = host.parent / "libgolden_rank_start_compat.so"
    headers = [common, common / "platform/include", golden, sdk / "include"]
    flags = ["g++", "-std=c++17", "-shared", "-fPIC", "-O2", "-DDEVICE_GATE=1"]
    libs = [f"-L{host.parent}", "-lhost_runtime", f"-L{sdk / 'lib64'}", "-lascendcl", "-ldl"]
    link = ["-Wl,-z,defs", "-Wl,--disable-new-dtags,-rpath,$ORIGIN"]
    subprocess.run([*flags, *(f"-I{p}" for p in headers), gate, *libs, *link, "-o", adapter], check=True)
    deps = subprocess.check_output(["ldd", adapter], text=True)
    if f"{_HOST} => {host} " not in deps or "not found" in deps:
        raise RuntimeError(f"Unexpected gate dependencies for {adapter}\n{deps}")
    return adapter


def build_host(out: Path, lib_root: Path) -> dict:
    """Prepare a private runtime offline and return its JSON-serializable replay metadata."""
    pin = runtime_pin_status()
    if pin.installed != _PIN or pin.pinned != _PIN:
        raise RuntimeError(f"Expected Simpler {_PIN} for the private host build, got {pin}")
    cache = _RUNTIME / "build/cache" / _HBG / "host"
    if not (cache / "build.ninja").is_file():
        raise FileNotFoundError(f"Build the pinned A5 HBG runtime with Ninja in this checkout first: {cache}")
    original = RuntimeBuilder("a5").get_binaries("host_build_graph", build=False)
    original_sha = _binary_digest(original.host_path)
    if original_sha != _binary_digest(cache / _HOST):
        raise RuntimeError(f"Installed host runtime does not match this checkout's Ninja build at {cache}")

    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="host-", dir=out.resolve()))
    lib = work / "lib"
    directory = lib / _HBG
    directory.mkdir(parents=True)
    host = directory / _HOST
    _link_host(cache, work, host)
    adapter = _build_gate(lib_root.resolve() / "golden", work, host)

    # Keep the installed pin checks and A5 Calendar contract active for the private binary set.
    installed = Path(RuntimeBuilder._LIB_DIR).resolve()
    for name in ("pto_isa_build.json", "a5/dispatcher", "a5/sdma_warmup"):
        (lib / name).symlink_to(installed / name)
    for name in (
        _BINARIES["aicpu"],
        _BINARIES["aicore"],
        "ccu_event_trigger.o",
        "aicpu_cpu_topo_fallback.json",
    ):
        (directory / name).symlink_to(installed / _HBG / name)
    digests = {key: _binary_digest(directory / name) for key, name in _BINARIES.items()}
    _write_calendar_manifest(directory / "calendar.sha256", digests)
    info = dict(lib=str(lib), adapter=str(adapter), gate_sha=_binary_digest(adapter), digests=digests)
    _verify_host(info)
    return info


def _verify_host(info: dict) -> None:
    lib = Path(info["lib"])
    adapter = Path(info["adapter"])
    directory = lib / _HBG
    if adapter.parent != directory or _binary_digest(adapter) != info["gate_sha"]:
        raise RuntimeError(f"Invalid rank-start adapter at {adapter}")
    if json.loads((directory / "calendar.sha256").read_text()) != info["digests"]:
        raise RuntimeError(f"Unexpected A5 Calendar manifest at {directory}")
    builder = RuntimeBuilder("a5")
    builder._LIB_DIR = lib
    # build=False verifies the pin and recomputes all three Calendar digests without compilation.
    binaries = builder.get_binaries("host_build_graph", build=False)
    if binaries.host_path != directory / _HOST:
        raise RuntimeError(f"Expected the private host at {directory}, got {binaries.host_path}")


def load_host(info: dict) -> Path:
    """Verify the prebuilt files and select this runtime for the benchmark process and its workers."""
    _verify_host(info)
    RuntimeBuilder._LIB_DIR = Path(info["lib"])
    return Path(info["adapter"])
