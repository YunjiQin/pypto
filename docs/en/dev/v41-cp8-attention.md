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

### Send time from the original AllGather to Attention

At 2K tokens per rank, each peer receives 2 MiB. With the timeline disabled, steady-state
arrival took **59.171 µs** for the original single-segment URMA AllGather and **59.977 µs**
for the two-segment `self` kernel in isolation. The same `self` send code took **70.000 µs**
at A2 and **66.456 µs** at A1 in the layer. The following comparisons separate segmentation
from the effect of running among other layer tasks.

#### Original single-segment AllGather results

The [original communication report](https://pypto-v41-communication-overview.finedisc3.chatgpt.site/#roadmap-title)
measured each rank from its first push block to the end of its receive wait. This includes
notification arrival and scheduling gaps and excludes the preceding barrier. The run used two
warmups and seven measured rounds. The last column retains the site's minimum of eight rank
medians. For all other columns we recomputed the median of the seven per-round rank maxima
from the same timelines. All times are in µs.

| Per peer | Engine | Slowest remote block | Slowest local block | Push | Notify task | Receive wait | Arrival | Site arrival |
| -------- | ------ | -------------------- | ------------------- | ---- | ----------- | ------------ | ------- | ------------ |
| 2 MiB | URMA | 49.806 | 3.245 | 50.009 | 1.985 | 3.845 | 54.785 | 52.401 |
| 2 MiB | MTE | 64.752 | 2.642 | 64.898 | 2.327 | 7.374 | 67.937 | 65.780 |
| 4 MiB | URMA | 91.938 | 5.833 | 92.123 | 2.062 | 3.879 | 96.543 | 94.682 |
| 4 MiB | MTE | 130.263 | 4.854 | 130.624 | 2.975 | 16.824 | 134.713 | 131.933 |

The original URMA kernel used one contiguous Tensor PUT and called `event.Wait` on the
issuing AIV with PyPTO `e51eb8cce`, Simpler `24b0cafb0` and PTO-ISA `b226bae3f`.
The original MTE kernel used 32 KiB double buffering and Attention used 16 KiB.
Notify task spans the first block start through the last block end of the separate notification task.
Receive wait measures the receive task alone. Both depended on push and could overlap.
Attention sends notifications inside the push blocks. Use **arrival** to compare the complete
operation. Local copies overlap remote sends, so their block times cannot be added.

#### First, steady and in-layer timings

Each cell shows **push / arrival** in µs. Each metric takes the maximum across ranks per round
and then the median across rounds. The isolated first round captures one launch. Steady state
uses rounds 3–8. No hardware cache flush was forced. The old AllGather rows use a separate
replay of the original send binary with task timing slots and the timeline disabled.

| Per rank | Implementation | Isolated first | Isolated steady | In-layer A2 | In-layer A1 |
| -------- | -------------- | -------------- | --------------- | ----------- | ----------- |
| 2K | Old AllGather (URMA) | 65.584 / 74.675 | 54.474 / 59.171 | — | — |
| 2K | `mte` | 64.870 / 68.003 | 62.115 / 64.755 | 75.278 / 77.302 | 63.884 / 68.803 |
| 2K | `urma` | 78.170 / 82.122 | 61.296 / 64.059 | 70.486 / 75.680 | 67.519 / 72.218 |
| 2K | Tensor + external CQ | 68.401 / 71.884 | 57.303 / 60.234 | 69.860 / 75.034 | 65.896 / 70.437 |
| 2K | `self` | 70.104 / 73.132 | 56.713 / 59.977 | 65.040 / 70.000 | 61.736 / 66.456 |
| 4K | Old AllGather (URMA) | 100.292 / 107.463 | 92.971 / 97.385 | — | — |
| 4K | `mte` | 124.138 / 126.821 | 121.930 / 124.224 | 145.918 / 148.314 | 123.777 / 134.692 |
| 4K | `urma` | 110.740 / 113.558 | 100.578 / 103.528 | 115.394 / 119.897 | 110.857 / 115.826 |
| 4K | Tensor + external CQ | 108.604 / 111.640 | 99.089 / 102.450 | 115.350 / 119.719 | 109.428 / 114.031 |
| 4K | `self` | 105.674 / 108.780 | 96.155 / 99.805 | 109.609 / 114.089 | 104.165 / 109.119 |

- Compared with the original AllGather replay without timelines, isolated steady-state
  `self` arrival took 0.806 µs longer at 2K and 2.420 µs longer at 4K. Running the same
  `self` kernel at A2 added another 10.023 and 14.284 µs respectively.
- All three in-layer URMA results come from one interleaved run with five warmups and 48
  measured rounds per version. The additional Tensor + external CQ control used contiguous
  Tensor PUTs and 2 KiB UB while retaining ExternalPoller and Simpler wait. The three default
  versions on this branch are `mte`, `urma` and `self`.
- Isolated MTE timings come from another task-slot run. In-layer MTE has one timeline sample
  for A2 and A1, taking the maximum across ranks. Treat cross-run stage differences as indicative.
  Use the paired measurements above for layer comparisons.
- At 2K, `self` reduced A2 push from 70.486 to 65.040 µs relative to `urma`. At 4K it fell
  from 115.394 to 109.609 µs. Arrival also depends on receive wait and scheduling.

#### Isolating the cost of two segments

A separate URMA experiment used the same send binary, input and queue configuration with
the original benchmark's separate notification task. It split one PUT into two adjacent
writes, then moved the tail to its mirrored CP destination. Only the tail submitted the pair
and requested a CQE. Arrival times are in µs, taking the median of seven per-round maxima
across the eight ranks after two warmups.

| Per peer | One segment | Two adjacent segments | Two CP segments |
| -------- | ----------- | --------------------- | --------------- |
| 2 MiB | 58.921 | 61.806 | 61.895 |
| 4 MiB | 100.902 | 103.924 | 103.417 |

Going from one segment to two CP writes added 2.974 µs at 2 MiB and 2.515 µs at 4 MiB.
These differences estimate the segmentation and addressing cost in this isolated test.
They cannot account for the entire gap between builds.

### Fine-grained timings inside a remote send block

Separate diagnostic builds sampled `SYS_CNT` within each remote block. All columns are medians
in µs. The isolated first and steady rows have 56 and 336 samples respectively. Each in-layer
stage has 9 × 56 samples for `urma` and 10 × 56 for each Tensor variant. Each round covers
eight ranks and seven peers per rank. All 56 first-round samples come from the same launch.

| Per rank | Variant | Stage | Session | Head PUT | Tail PUT | Both PUTs | CQ wait | Mirror | Notify | Block |
| -------- | ------- | ----- | ------- | -------- | -------- | --------- | ------- | ------ | ------ | ----- |
| 2K | `urma` | First | 1.688 | 8.948 | 2.927 | 11.864 | 46.577 | — | 0.946 | 66.425 |
| 2K | `urma` | Steady | 0.874 | 3.936 | 2.431 | 6.359 | 46.132 | — | 0.886 | 57.069 |
| 2K | `urma` | A2 | 2.341 | 9.994 | 3.290 | 13.256 | 46.339 | — | 0.918 | 69.574 |
| 2K | `urma` | A1 | 1.548 | 8.519 | 3.026 | 11.523 | 46.969 | — | 0.918 | 65.432 |
| 2K | Tensor + external CQ | First | 2.075 | 9.860 | 2.999 | 12.763 | 48.996 | — | 1.002 | 70.012 |
| 2K | Tensor + external CQ | Steady | 0.830 | 3.804 | 2.451 | 6.214 | 47.024 | — | 0.990 | 57.793 |
| 2K | Tensor + external CQ | A2 | 2.250 | 10.529 | 3.415 | 13.975 | 46.659 | — | 1.007 | 69.871 |
| 2K | Tensor + external CQ | A1 | 1.720 | 8.959 | 3.128 | 12.106 | 46.497 | — | 1.013 | 65.967 |
| 2K | `self` | First | 2.863 | 6.357 | 1.562 | 7.963 | 45.231 | 0.476 | 1.004 | 63.089 |
| 2K | `self` | Steady | 1.207 | 2.665 | 1.305 | 3.987 | 44.394 | 0.397 | 0.970 | 53.880 |
| 2K | `self` | A2 | 3.697 | 6.971 | 2.122 | 9.126 | 44.656 | 0.535 | 0.929 | 65.630 |
| 2K | `self` | A1 | 2.011 | 6.938 | 1.638 | 8.602 | 44.388 | 0.230 | 1.007 | 60.608 |
| 4K | `urma` | First | 1.741 | 8.940 | 2.993 | 11.962 | 88.170 | — | 0.913 | 107.348 |
| 4K | `urma` | Steady | 0.876 | 4.161 | 2.627 | 6.807 | 87.691 | — | 0.894 | 98.914 |
| 4K | `urma` | A2 | 2.405 | 10.735 | 3.135 | 13.912 | 88.583 | — | 1.015 | 112.837 |
| 4K | `urma` | A1 | 2.071 | 9.025 | 3.044 | 12.084 | 88.476 | — | 0.921 | 108.195 |
| 4K | Tensor + external CQ | First | 2.015 | 9.653 | 3.062 | 12.676 | 88.856 | — | 1.027 | 109.843 |
| 4K | Tensor + external CQ | Steady | 0.807 | 3.811 | 2.436 | 6.251 | 87.837 | — | 0.993 | 98.730 |
| 4K | Tensor + external CQ | A2 | 2.741 | 11.437 | 3.834 | 15.298 | 88.974 | — | 1.223 | 114.453 |
| 4K | Tensor + external CQ | A1 | 2.327 | 9.510 | 3.129 | 12.668 | 88.185 | — | 0.994 | 109.392 |
| 4K | `self` | First | 2.328 | 7.478 | 1.520 | 8.991 | 86.947 | 0.399 | 0.937 | 104.246 |
| 4K | `self` | Steady | 1.172 | 2.837 | 1.347 | 4.198 | 86.058 | 0.338 | 0.925 | 95.394 |
| 4K | `self` | A2 | 4.257 | 7.453 | 2.229 | 9.693 | 86.430 | 0.557 | 1.008 | 109.260 |
| 4K | `self` | A1 | 2.281 | 7.169 | 1.636 | 8.821 | 86.067 | 0.323 | 0.999 | 103.244 |

- **Session** includes workspace lookup, session initialization, UB binding where applicable,
  `BuildAsyncSession` and status checks. The `self` variant also checks Jetty count and CQ ownership.
  Each remote block builds a single session for both PUTs.
- **Head PUT** and **Tail PUT** bracket individual `TPUT_ASYNC` calls. Both PUTs is the median of
  the two-call sum per sample. **CQ wait** includes the remaining transfer time and a few state
  reads. A separate receive task waits for all peers to signal.
- **Mirror** covers the completion check and HBG cursor publication in `self` only. **Block**
  spans the entry probe through the probe after notification, including argument handling,
  address calculation, synchronization and probe overhead. Do not sum the medians or substitute
  this span for uninstrumented push time.
- At 2K, going from isolated steady state to A2 added about 4.31 µs to the first `self` PUT
  and only 0.26 µs to CQ wait. The corresponding increases at 4K were 4.62 µs and 0.37 µs.
  These measurements alone cannot establish an I-cache miss as the cause.

The original AllGather and MTE records only provide task and block timings. Individual PUT API
times cannot be recovered from them. The default replay uses four task slots and does not
generate the in-core probe table. See [PTO-ISA #503](https://github.com/hw-native-sys/pto-isa/issues/503)
for the code size and CQ path analysis.
