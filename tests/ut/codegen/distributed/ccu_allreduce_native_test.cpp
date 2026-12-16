/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

// Run both generated sources with Simpler's real ABI v2 window resolver.
// Execute owners serially to detect overlapping writes and missed tails.
// The stubs check local event ordering, not hardware or cross-rank progress.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

#include "comm/ccu/ccu_device_submission.h"

namespace model {
constexpr uint32_t kPeers = TEST_RANKS;
uint64_t words[2 * (3 + kPeers)];
uint32_t owner;
uint16_t pending, records, waits, barrier;
bool submitted, done, error;
}  // namespace model

#define __gm__
#define __aicore__
struct Tensor {
  struct {
    uint64_t addr;
  } buffer;
  uint64_t start_offset, ndims, shapes[2];
};
struct AsyncCtx {};
inline AsyncCtx get_async_ctx(int64_t*) { return {}; }
constexpr int SIMPLER_ERROR_ASYNC_COMPLETION_INVALID = 1;
namespace pto2::detail {
inline void defer_error(AsyncCtx&, int) { model::error = true; }
}  // namespace pto2::detail
namespace simpler::ccu {
inline constexpr uint8_t sdk_build_id[32]{}, pto_isa_build_id[32]{};
}  // namespace simpler::ccu
inline bool submit_ccu_mission(AsyncCtx&, const CommContext* comm, uint32_t id,
                               const simpler::ccu::CcuCallArg (&args)[3 + TEST_RANKS]) {
  uint64_t bytes = 0;
  assert(id == 7 && !model::submitted);
  assert(simpler::ccu::resolve_call_args(comm, args, model::words, bytes));
  assert(bytes == (3 + 2 * TEST_RANKS) * sizeof(uint64_t));
  model::submitted = true;
  return true;
}
#include "generated_kernel.inc"

enum CcuResult { CCU_SUCCESS, CCU_E_INTERNAL };
enum DataType { HCCL_DATA_TYPE_FP32 };
enum Reduction { HCCL_REDUCE_SUM, HCCL_REDUCE_MAX, HCCL_REDUCE_MIN };

namespace AscendC::ccu {
struct Variable {
  uint64_t value = 0;
  void operator=(uint64_t v) { value = v; }
  void operator+=(Variable rhs) { value += rhs.value; }
  Variable operator+(Variable rhs) const { return {value + rhs.value}; }
  bool operator!=(uint64_t rhs) const { return value != rhs; }
};
struct Address {
  Variable addr, token;
};
using LocalAddr = Address;
using RemoteAddr = Address;
struct Event {
  uint64_t handle;
  explicit Event(uint64_t id = 0) : handle(id) {}
};
using CcuBuffer = std::array<float, 1024>;
template <typename T>
using Array = std::vector<T>;

CcuResult LoadArg(Variable& dst, uint32_t index) {
  dst = index == 0 ? reinterpret_cast<uint64_t>(model::words) : 0;
  return CCU_SUCCESS;
}
CcuResult Load(Variable src, Array<Variable>& dst, uint32_t count) {
  assert(src.value == reinterpret_cast<uint64_t>(model::words));
  assert(count == dst.size() && count == 3 + 2 * TEST_RANKS);
  for (uint32_t i = 0; i < count; ++i) dst[i] = model::words[i];
  return CCU_SUCCESS;
}
CcuResult EventWait(Event event, uint16_t mask) {
  if (event.handle == 11) {
    assert(model::submitted && !model::done && mask == 1);
    model::barrier = 1;
  } else {
    assert(event.handle == 0 && model::pending == mask);
    model::pending = 0;
  }
  return CCU_SUCCESS;
}
CcuResult EventRecord(Event event, uint16_t mask) {
  assert(event.handle == 12 && mask == 1 && model::barrier == 4 && model::pending == 0);
  model::done = true;
  return CCU_SUCCESS;
}
CcuResult NotifyRecord(uint64_t channel, uint32_t index, uint16_t mask) {
  assert(index == 0 && model::barrier == mask && channel != 100 + model::owner);
  assert(!model::pending && !model::waits);
  model::records |= 1u << (channel - 100);
  return CCU_SUCCESS;
}
CcuResult NotifyWait(uint64_t channel, uint32_t index, uint16_t mask) {
  assert(index == 0 && model::barrier == mask);
  assert(model::records == ((1u << TEST_RANKS) - 1 - (1u << model::owner)));
  model::waits |= 1u << (channel - 100);
  if (model::waits == model::records) {
    model::records = model::waits = 0;
    model::barrier *= 2;
  }
  return CCU_SUCCESS;
}
void Transfer(uint32_t rank, Address mem, CcuBuffer& buf, Variable len, uint16_t bit, bool read) {
  assert(model::barrier == 2 && !(model::pending & bit) && bit == (1u << rank));
  assert(mem.token.value == 200 + rank && len.value > 0 && len.value <= sizeof(buf));
  auto* addr = reinterpret_cast<float*>(mem.addr.value);
  if (read) {
    std::memcpy(buf.data(), addr, len.value);
  } else {
    std::memcpy(addr, buf.data(), len.value);
  }
  model::pending |= bit;
}
CcuResult Read(uint64_t channel, CcuBuffer& dst, RemoteAddr src, Variable len, Event, uint16_t bit) {
  Transfer(channel - 100, src, dst, len, bit, true);
  return CCU_SUCCESS;
}
CcuResult Write(uint64_t channel, RemoteAddr dst, CcuBuffer& src, Variable len, Event, uint16_t bit) {
  Transfer(channel - 100, dst, src, len, bit, false);
  return CCU_SUCCESS;
}
CcuResult LocalCopy(CcuBuffer& dst, LocalAddr src, Variable len, Event, uint16_t bit) {
  Transfer(model::owner, src, dst, len, bit, true);
  return CCU_SUCCESS;
}
CcuResult LocalCopy(LocalAddr dst, CcuBuffer& src, Variable len, Event, uint16_t bit) {
  Transfer(model::owner, dst, src, len, bit, false);
  return CCU_SUCCESS;
}
CcuResult LocalReduce(CcuBuffer* inputs, uint32_t ranks, DataType, DataType, Reduction op, Variable len,
                      Event, uint16_t mask) {
  assert(ranks == TEST_RANKS && !model::pending && mask == 1);
  for (uint32_t rank = 1; rank < ranks; ++rank) {
    for (size_t i = 0; i < len.value / sizeof(float); ++i) {
      float& a = inputs[0][i];
      const float b = inputs[rank][i];
      a = op == HCCL_REDUCE_SUM ? a + b : op == HCCL_REDUCE_MIN ? std::min(a, b) : std::max(a, b);
    }
  }
  model::pending = mask;
  return CCU_SUCCESS;
}
}  // namespace AscendC::ccu
// Stop at the first completion instead of waiting for the next resident trigger.
#define CCU_WHILE(condition) while (!model::done && (condition))
#define CCU_IF(condition) if (condition)
#include "generated_module.inc"

void RunCase(uint64_t columns) {
  constexpr uint32_t ranks = TEST_RANKS;
  const auto count = 3 * columns;
  constexpr size_t prefix = 8;
  std::array<std::vector<float>, ranks> data;
  CommContext comm{};
  comm.rankNum = ranks;
  CommCcuWindow windows[ranks]{};
  SimplerCcuWorkspace workspace{};
  workspace.struct_size = sizeof(workspace);
  workspace.windows_addr = reinterpret_cast<uint64_t>(windows);
  workspace.window_count = ranks;
  workspace.window_size = sizeof(CommCcuWindow);
  set_comm_workspace(comm, CommWorkspaceKind::CCU, reinterpret_cast<uint64_t>(&workspace), sizeof(workspace));
  for (uint32_t r = 0; r < ranks; ++r) {
    data[r].resize(prefix + count + 1, -12345);
    for (size_t i = 0; i < count; ++i) data[r][prefix + i] = static_cast<float>(i + r + 1);
    comm.windowsIn[r] = reinterpret_cast<uint64_t>(data[r].data());
    windows[r] = {comm.windowsIn[r], data[r].size() * sizeof(float), 200 + r, ranks - r - 1, 0};
  }
  for (uint32_t r = 0; r < ranks; ++r) {
    comm.rankId = model::owner = r;
    model::submitted = model::done = false;
    Tensor tensor{{comm.windowsIn[r] + 12}, 5, 2, {3, columns}};
    int64_t args[]{reinterpret_cast<int64_t>(&tensor), 0, 0, reinterpret_cast<int64_t>(&comm), 0};
    kernel_entry(args);
    assert(model::submitted && !model::error);
    SimplerCcuRegistrationBinding binding{};
    binding.rank_id = r;
    binding.rank_count = ranks;
    binding.trigger_event_handle = 11;
    binding.done_event_handle = 12;
    for (uint32_t p = 0; p < ranks; ++p) binding.channels[p] = 100 + p;
    assert(pypto_ccu_allreduce_test(&binding) == CCU_SUCCESS && model::done);
  }
  for (const auto& window : data) {
    for (size_t i = 0; i < prefix; ++i) assert(window[i] == -12345);
    assert(window.back() == -12345);
    for (size_t i = 0; i < count; ++i) {
      const auto sum = ranks * (i + 1) + ranks * (ranks - 1) / 2;
      const auto expected = TEST_OP == HCCL_REDUCE_SUM ? sum : TEST_OP == HCCL_REDUCE_MIN ? i + 1 : i + ranks;
      assert(window[prefix + i] == static_cast<float>(expected));
    }
  }
}

int main() {
  const auto* header = simpler_ccu_module_manifest();
  const auto* record = reinterpret_cast<const SimplerCcuKernelRecord*>(
      reinterpret_cast<const uint8_t*>(header) + header->kernel_records_offset);
  assert(record->required_rank_count == TEST_RANKS);
  assert(record->parameter_size == (3 + 2 * TEST_RANKS) * 8);
  assert(pypto_ccu_allreduce_test(nullptr) == CCU_E_INTERNAL);
  for (auto cols : {1U, 17U, 1024U * TEST_RANKS, 4097U, 32771U}) RunCase(cols);
  int64_t invalid[5]{};
  model::submitted = false;
  kernel_entry(invalid);
  assert(model::error && !model::submitted);
}
