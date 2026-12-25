# 昇腾 950 上的 CP8 Attention 通信对照

用 `tests/benchmarks/v41_cp8` 运行 **DeepSeek V4.1 Flash 的一层 C1A Full Prefill Attention**，
对比三种发送实现。固定 DP=1、CP=8，单请求从位置 0 开始，CPU 输入使用随机种子 17。

| 版本 | 每个远端 block 的发送方式 | 完成与通知 |
| ---- | ------------------------- | ---------- |
| `mte` | 两次同步 PUT，双缓冲流水搬运，每个 BF16 tile 有 16 行 | 搬完由发送 block 直接通知对端 |
| `urma` | PyPTO 直接生成的单 SGE Gather PUT，标量构造 WQE | ExternalPoller 队列与 Simpler 的 `wait_native_event` |
| `self` | 连续 Tensor PUT，用 2 KiB UB 构造 WQE，每个 AIV 对每个 peer 使用一条 Jetty | AivSelf 队列与 ISA 的 `event.Wait(session)` |

两个 URMA 版本首段暂存且不产生 CQE，末段一起提交，只产生一个 CQE，发送 AIV 在核内等待一次。
三版都直接写入目标行，7 个远端 block 与 24 个本地复制 block 并行。层内先执行 A2 压缩投影收集，
再执行 A1 窗口 KV 收集。每行有 512 个 BF16 元素。

| 每卡 token 数 | 请求总 token 数 | 每次 AllGather 向单个 peer 发送 | 每卡发往全部远端，不含本地复制 |
| ------------- | --------------- | ------------------------------- | ------------------------------ |
| 2,048 | 16,384 | 2 × 1 MiB | 14 MiB |
| 4,096 | 32,768 | 2 × 2 MiB | 28 MiB |

## 准备环境

| 组件 | 实验基线提交 |
| ---- | ------------ |
| PyPTO | `7e11b74b832bb2690d66b775a30a01f644484810` |
| pypto-lib | `a854b010505c0422648bad8fbd207213583e3c06` |
| Simpler | `dc6cb311634f473dba18876740da1187ebe5f7c3` |
| PTO-ISA | `0beeffddf404c17dc7ff26e88c3e90bee1e3413a` |

在该分支的 PyPTO 根目录操作。实验环境为 Python 3.11、CPU PyTorch 2.10、PTOAS 0.80 和 A5 的
CANN 9.3.0。请使用独立虚拟环境，安装好 PyPTO 和 Simpler 的开发依赖，先加载 CANN 的
`set_env.sh` 并设置 `PTOAS_ROOT`。当前工作树已有匹配的 HBG 构建和安装时可以跳过运行时安装。
若同级目录的 pypto-lib 已有指定提交，可以跳过克隆。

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

脚本读取 `runtime/build/cache/a5/onboard/host_build_graph/host` 下的 Ninja 构建。
其中的 host 库必须与当前安装的版本一致。全程使用同一个工作树和环境。脚本保持已安装的运行时和
pypto-lib 工作树不变。

## 卡外准备

```bash
export CP8_ROOT="$PWD"
export CP8_OUT="$PWD/build/cp8-2k"
export CP8_PYTHON="$(command -v python)"
python tests/benchmarks/v41_cp8/benchmark.py prepare "$CP8_OUT" --lib ../pypto-lib --tokens-per-rank 2048
python tests/benchmarks/v41_cp8/device.py "$CP8_OUT" --preflight
```

每次使用新目录。测 4K 时，将目录后缀改成 `cp8-4k`，参数改成 `--tokens-per-rank 4096`。
请预留输入、三套输出和 Torch 参考结果的空间。生成 CPU 参考结果可能花费几十分钟。
准备完成后不要移动目录。

1. `fixture.py` 用 Git 提取固定版本的源码。`model.patch` 提供 C1A 分段直写改动，
   `mte.patch` 在独立的导入路径下把发送函数改为 MTE。
2. `kernels.py` 编译两个 JIT 程序，从 `urma` 派生 `self`，将 `self.patch` 应用到两个生成的
   push kernel。三版添加相同的四个计时槽，通过 `kernels.json` 核对设备代码哈希。只有两个
   push kernel 的设备代码允许不同。
3. `host.py` 单独链接 HBG host 库和多卡同步启动适配器。私有库用请求值 32768 标记 AivSelf
   域，向底层申请队列时仍使用默认深度。该约定仅限本实验。ISA 等待完成后，AIV 校验 SQ 和 CQ
   的完成游标并同步 HBG 退出检查所需的尾指针，开销计入 push。
4. 预检映射已准备好的缓冲区，检查三个程序的参数签名，并在禁止编译的情况下加载二进制。
   预检成功后才会生成 `READY`。

## 申请 8 卡回放

在同一台机器的已准备环境中提交以下单行命令。队列只运行设备阶段，worker 从 `TASK_DEVICE`
读取分配的卡号。不要将准备命令放入队列。

```bash
task-submit --device auto --device-num 8 --timeout 14400 --max-time 179 --env PATH --env CP8_ROOT --env CP8_OUT --env CP8_PYTHON --env PYTHONPATH --env LD_LIBRARY_PATH --env ASCEND_HOME_PATH --env PTOAS_ROOT --env SIMPLER_DEVICE_STRACE_ENABLE --env TORCH_DEVICE_BACKEND_AUTOLOAD --env PYPTO_BENCH 'cd "$CP8_ROOT" && "$CP8_PYTHON" -B tests/benchmarks/v41_cp8/device.py "$CP8_OUT" --device "$TASK_DEVICE"'
```

等任务成功结束并释放卡后再分析。成功的回放会写入 `done.json`。三个程序分别使用独立的通信域
和可写缓冲区，共享只读输入及常驻 worker。每版先预热 5 轮，再按六种顺序轮换执行，默认正式测量
48 轮。每个版本在每个位置各出现 16 次。最后一轮结束后统一回读，不开启详细泳道图或 PMU。

## 释放卡后核对结果

```bash
python tests/benchmarks/v41_cp8/benchmark.py report "$CP8_OUT"
python tests/benchmarks/v41_cp8/benchmark.py report "$CP8_OUT" --golden
```

第一条命令逐字节核对三个版本最后一次回放的 12 项输出和缓存。第二条命令再按模型原始容差
将共同输出与 Torch 参考结果比较。三版一致时，Torch 校验仍可能失败。历史 2K 基线的失败项是
`index_cache_scale`、`output` 和 `q_topk_indices`，4K 是 `output`、`q_topk_indices`
和 `q_pool_block_ids`。脚本保留这些校验失败。

| 文件 | 含义 |
| ---- | ---- |
| `checksums.json` | 各输出在三版中的 SHA-256 |
| `ranks.csv` | 每卡 AICore wall 与任务时间，单位 µs，含预热 |
| `rounds.csv` | 每轮各指标的八卡最大值，以及该轮整层最慢卡的时间分解 |
| `summary.csv` | 正式轮八卡最大值的中位数，以及可相加的最慢卡各段均值 |
| `paired.csv` | 对照耗时减去目标耗时、轮内配对差中位数和胜出轮数，正数表示耗时降低 |

push 包含本地复制和远端发送，arrival 从 push 开始算到等待对端信号到齐的任务结束。
**不能将各阶段独立的最大值或中位数相加来解释整层耗时。** 请在每轮选出整层最慢的卡，
将该卡 A2、A1 两次到齐时间、两次通信之间的时间和剩余时间相加。计时槽与整层时钟的零点不同，
因此报告把 A2 之前和 A1 之后的时间合并在一起。

## 历史数据

下表为本次整理脚本前的**两批独立配对实验**，单位 µs，记录整层中位数。
每两个相邻的同轮数列来自同一批测量，两批都测了原版 URMA。

| 每卡 token 数 | MTE，100 轮 | 原版 URMA，100 轮 | 原版 URMA，48 轮 | AivSelf，48 轮 |
| ------------- | ----------- | ----------------- | ---------------- | -------------- |
| 2,048 | 2485.37 | 2495.52 | 2497.21 | 2485.71 |
| 4,096 | 5251.89 | 5223.23 | 5231.83 | 5219.41 |

2K 的 MTE 与 AivSelf 历史结果过于接近，跨批次数据不足以判断胜负。4K 的历史结果显示有收益。
需要在同等条件下比较三版时，请使用本脚本生成的配对报告。
