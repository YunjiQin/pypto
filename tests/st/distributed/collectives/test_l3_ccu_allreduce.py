# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Two-rank in-place CCU mesh allreduce on Ascend950."""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import passes
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig


def _program(size, dtype, op):
    byte_count = size * dtype.get_byte()

    @pl.jit.incore
    def stage_in(
        inp: pl.Tensor[[1, size], dtype],
        target: pl.InOut[pld.DistributedTensor[[1, size], dtype]],
    ) -> pld.DistributedTensor[[1, size], dtype]:
        tile = pl.load(inp, [0, 0], [1, size])
        return pl.store(tile, [0, 0], target)

    @pl.jit.incore
    def stage_out(
        target: pld.DistributedTensor[[1, size], dtype],
        out: pl.Out[pl.Tensor[[1, size], dtype]],
    ) -> pl.Tensor[[1, size], dtype]:
        tile = pl.load(target, [0, 0], [1, size])
        return pl.store(tile, [0, 0], out)

    @pl.jit
    def chip(
        inp: pl.Tensor[[1, size], dtype],
        target: pl.InOut[pld.DistributedTensor[[1, size], dtype]],
        signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[1, size], dtype]],
    ) -> None:
        target = stage_in(inp, target)
        target = pld.tensor.allreduce(target, signal, engine=pld.CommEngine.CCU_MS, op=op)
        target = pld.tensor.allreduce(target, signal, engine=pld.CommEngine.CCU_MS, op=op)
        stage_out(target, out)

    @pl.jit.host
    def host(
        inputs: pl.Tensor[[2, 1, size], dtype],
        outputs: pl.Out[pl.Tensor[[2, 1, size], dtype]],
    ) -> pl.Tensor[[2, 1, size], dtype]:
        buf = pld.alloc_window_buffer(byte_count)
        signal_buf = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
        for r in pl.range(2):
            target = pld.window(buf, [1, size], dtype=dtype)
            signal = pld.window(signal_buf, [2, 1], dtype=pl.INT32)
            chip(inputs[r], target, signal, outputs[r], worker=r)
        return outputs

    return host


@pytest.mark.platforms("a5")
@pytest.mark.parametrize(
    ("size", "dtype", "torch_dtype", "op"),
    [
        (64, pl.FP32, torch.float32, pld.ReduceOp.Sum),
        (4160, pl.FP32, torch.float32, pld.ReduceOp.Sum),
        (4160, pl.FP16, torch.float16, pld.ReduceOp.Max),
        (4160, pl.BF16, torch.bfloat16, pld.ReduceOp.Min),
    ],
)
@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
def test_ccu_allreduce(test_config, device_ids, size, dtype, torch_dtype, op, runtime):
    if len(device_ids) < 2:
        pytest.skip("CCU allreduce requires two devices")
    inputs = (torch.arange(2 * size).reshape(2, 1, size) % 97 - 48).to(torch_dtype)
    outputs = torch.empty_like(inputs)
    config = RunConfig(
        backend_type=test_config.backend_type,
        execution_mode=test_config.execution_mode,
        distributed_config=DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0),
    )
    with passes.PassContext([], runtime=runtime):
        compiled = _program(size, dtype, op).compile(inputs, outputs, config=config)
    for iteration in range(2):
        inputs.add_(iteration)
        outputs.fill_(float("nan"))
        compiled(inputs, outputs, config=config)
        # Both ranks feed the first result into the second in-place request.
        # Sum doubles it, while Max and Min leave it unchanged.
        if op == pld.ReduceOp.Sum:
            expected = 2 * inputs.sum(dim=0)
        elif op == pld.ReduceOp.Max:
            expected = inputs.amax(dim=0)
        else:
            expected = inputs.amin(dim=0)
        assert torch.equal(outputs, expected.expand_as(outputs))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
