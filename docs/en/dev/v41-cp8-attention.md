# Compare CP8 Attention transfers on Ascend 950

Run one **DeepSeek V4.1 Flash C1A full prefill Attention layer** with three send implementations.
The entry point in `tests/benchmarks/v41_cp8` builds a matched benchmark for a single DP group,
eight CP ranks and one request starting at position zero. The CPU inputs use seed 17.

| Name | Remote block | Completion |
| ---- | ------------ | ---------- |
| `mte` | Two pipelined synchronous PUTs with 16-row BF16 tiles | The sending block notifies the peer after the transfers |
| `urma` | PyPTO-generated one-SGE Gather PUTs, scalar WQE construction | ExternalPoller queue and Simpler `wait_native_event` |
| `self` | Contiguous Tensor PUTs, 2 KiB UB scratch, one Jetty per AIV and peer | AivSelf queue and ISA `event.Wait(session)` |

Both URMA variants defer the head without a CQE, then submit both segments with a final CQE.
The issuing AIV waits once. All variants write directly to the final row positions, with seven
remote blocks and 24 local copy blocks in parallel. A2 gathers the compressed projection first,
then A1 gathers the window KV. Each row contains 512 BF16 elements.

| Tokens per rank | Total tokens | Per peer per AllGather | Outgoing per rank, excluding local copy |
| --------------- | ------------ | ---------------------- | --------------------------------------- |
| 2,048 | 16,384 | 2 × 1 MiB | 14 MiB |
| 4,096 | 32,768 | 2 × 2 MiB | 28 MiB |

## Build environment

| Component | Revision used for the experiment |
| --------- | -------------------------------- |
| PyPTO | `7e11b74b832bb2690d66b775a30a01f644484810` |
| pypto-lib | `a854b010505c0422648bad8fbd207213583e3c06` |
| Simpler | `dc6cb311634f473dba18876740da1187ebe5f7c3` |
| PTO-ISA | `0beeffddf404c17dc7ff26e88c3e90bee1e3413a` |

Start at this branch's root in a PyPTO development environment with Python 3.11, CPU PyTorch
2.10, PTOAS 0.80, CANN 9.3.0 for A5 and the C++ build dependencies for PyPTO and Simpler.
Source CANN's `set_env.sh` and set `PTOAS_ROOT` before running these commands.
Use a dedicated virtual environment. Skip the runtime installation if the matching installation
and this checkout's HBG build already exist. Skip the clone if the sibling checkout has the pinned object.

```bash
git submodule update --init --recursive
source .claude/skills/testing/load-env.sh
export CMAKE_GENERATOR=Ninja
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export SIMPLER_DEVICE_STRACE_ENABLE=1
export PYPTO_BENCH=0
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
python -m pip install --no-build-isolation --no-deps --force-reinstall ./runtime
git clone https://github.com/hw-native-sys/pypto-lib.git ../pypto-lib
git -C ../pypto-lib cat-file -t a854b010505c0422648bad8fbd207213583e3c06
```

The benchmark reads the Ninja build in `runtime/build/cache/a5/onboard/host_build_graph/host`.
Its host library must match the installed one. Use the same checkout and environment throughout.
The scripts never patch the installed runtime or the source checkout of pypto-lib.

## Prepare off device

```bash
export CP8_ROOT="$PWD"
export CP8_OUT="$PWD/build/cp8-2k"
export CP8_PYTHON="$(command -v python)"
python tests/benchmarks/v41_cp8/benchmark.py prepare "$CP8_OUT" --lib ../pypto-lib --tokens-per-rank 2048
python tests/benchmarks/v41_cp8/device.py "$CP8_OUT" --preflight
```

Use a fresh output directory per run. For 4K, change the suffix to `cp8-4k` and the argument to
`--tokens-per-rank 4096`. Allow space for the inputs, three separate sets of outputs and the
Torch reference. CPU reference generation can take tens of minutes. Keep the directory in place.

1. `fixture.py` extracts the pinned source tree with Git. `model.patch` supplies the C1A
   direct-placement changes. `mte.patch` switches the send helper to MTE in a separate import path.
2. `kernels.py` builds both JIT programs and derives `self` from `urma` using `self.patch`
   on both generated push kernels. It adds the same four timing slots to every program and
   checks device code hashes in `kernels.json`. Only the two push kernels may differ.
3. `host.py` relinks an isolated HBG host library and a rank-start adapter. The private host
   interprets a requested SQ depth of 32768 as the benchmark's AivSelf selector. It resets the
   provider depth request to the default. Never use this convention in a general runtime.
   The AIV checks completed SQ and CQ cursors after ISA wait, then mirrors them for HBG shutdown.
   This cost is included in push timing.
4. The preflight maps the prepared buffers, validates the public signatures and loads the binaries
   with compilation disabled. Only a successful preparation creates `READY`.

## Replay on eight cards

Use the prepared environment on the same host. The following queue command requests only the
device phase. The worker takes its IDs from `TASK_DEVICE`. Do not put preparation into this command.

```bash
task-submit --device auto --device-num 8 --timeout 14400 --max-time 179 --env PATH --env CP8_ROOT --env CP8_OUT --env CP8_PYTHON --env PYTHONPATH --env LD_LIBRARY_PATH --env ASCEND_HOME_PATH --env PTOAS_ROOT --env SIMPLER_DEVICE_STRACE_ENABLE --env TORCH_DEVICE_BACKEND_AUTOLOAD --env PYPTO_BENCH 'cd "$CP8_ROOT" && "$CP8_PYTHON" -B tests/benchmarks/v41_cp8/device.py "$CP8_OUT" --device "$TASK_DEVICE"'
```

Check the queue result and wait for release before analysis. A successful replay writes `done.json`.
Each program has its own communication domains and writable buffers. All programs use the same
read-only inputs and persistent worker. After five warmups per version, the default 48 rounds
rotate all six orders. Each version appears 16 times in each position. Readback follows the last
timed round. No detailed timeline or PMU capture is enabled.

## Check results after release

```bash
python tests/benchmarks/v41_cp8/benchmark.py report "$CP8_OUT"
python tests/benchmarks/v41_cp8/benchmark.py report "$CP8_OUT" --golden
```

The first command requires byte equality of the 12 final outputs and caches across all three
implementations. The second also checks the common output against Torch with the original model
tolerances. It can fail even when all engines agree. The previous 2K runs failed on
`index_cache_scale`, `output` and `q_topk_indices`. The 4K failures were `output`,
`q_topk_indices` and `q_pool_block_ids`. The benchmark preserves these failures.

| File | Interpretation |
| ---- | -------------- |
| `checksums.json` | SHA-256 by output and engine |
| `ranks.csv` | Per-rank AICore wall and task timings in µs, including warmups |
| `rounds.csv` | Per-round maxima and the breakdown on the rank with the longest layer |
| `summary.csv` | Medians of rank maxima over measured rounds and additive slow-rank means |
| `paired.csv` | Baseline minus test, median within-round delta and win count. Positive savings mean faster execution |

Push includes the local copy and remote sends. Arrival spans the start of push through the end of
the wait for notifications. **Do not sum independent maxima or medians** to explain layer time.
Use the same slow rank in each round. Its two arrivals, interval between them and remaining
time sum to the layer wall. The clocks for slots and wall have separate origins, so the report
combines time before A2 and after A1.

## Historical reference

These whole-layer medians in µs came from **two separate paired experiments** before the
three-way benchmark. Each column pair shares a run. The original URMA kernel appears in both.

| Tokens per rank | MTE, 100 rounds | URMA, 100 rounds | URMA, 48 rounds | AivSelf, 48 rounds |
| --------------- | --------------- | ---------------- | --------------- | ------------------ |
| 2,048 | 2485.37 | 2495.52 | 2497.21 | 2485.71 |
| 4,096 | 5251.89 | 5223.23 | 5231.83 | 5219.41 |

At 2K the historical MTE and AivSelf numbers are too close to rank across runs. At 4K they
suggest a benefit. Use the new paired report for a comparison under the same conditions.
