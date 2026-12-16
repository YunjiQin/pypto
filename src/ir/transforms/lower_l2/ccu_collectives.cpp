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

#include "src/ir/transforms/lower_l2/ccu_collectives.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ccu_collective_support.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/ccu_collective_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/lower_l2/collective_lowerer.h"

namespace pypto::ir {
namespace {

bool IsOrchAt(const FunctionPtr& func, Level level) {
  return (IsOrchestrationLike(func->func_type_) || func->role_ == Role::Orchestrator) &&
         func->level_ == level;
}

ExprPtr Index(int64_t value, const Span& span) {
  return std::make_shared<ConstInt>(value, DataType::INDEX, span);
}

TypePtr OrderType(const Span& span) {
  return std::make_shared<TensorType>(std::vector<ExprPtr>{Index(1, span)}, DataType::UINT8);
}

// Discovery also rejects control flow before rewriting it. A branch may make
// participants execute different CCU sequences; repeated device execution is
// not qualified yet. Host rank-dispatch loops are handled separately below.
class CcuFinder : public IRVisitor {
 public:
  explicit CcuFinder(FunctionPtr func) : func_(std::move(func)) {}
  CallPtr last_call;

  void VisitStmt(const StmtPtr& op) override {
    const bool nested = IsA<ControlFlowStmt>(op);
    depth_ += nested;
    IRVisitor::VisitStmt(op);
    depth_ -= nested;
  }

 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (IsCcuCollective(call)) {
      CHECK_SPAN(IsOrchAt(func_, Level::CHIP), call->span_)
          << "CCU collective is supported only in CHIP orchestration, not HOST/InCore";
      CHECK_SPAN(depth_ == 0, call->span_) << "CHIP CCU collective requires a straight-line sequence; loops "
                                              "and conditional calls are unsupported";
      last_call = call;
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    CHECK_SPAN(!IsCcuCollective(submit), submit->span_)
        << "CCU collective direct-op Submit is unsupported; submit a CHIP callable instead";
    IRVisitor::VisitExpr_(submit);
  }

 private:
  FunctionPtr func_;
  int depth_ = 0;
};

// CCU lowering requires static positive packed ND views with no partial
// valid region. Dtype and rank restrictions are checked by its lowering.
std::string ValidateView(const DistributedTensorTypePtr& type, const std::vector<ExprPtr>& strides,
                         const Span& span) {
  CHECK_SPAN(type && !type->shape_.empty(), span) << "CCU collective requires a nonempty static shape";
  std::string key;
  int64_t stride = 1;
  const auto& view = type->tensor_view_;
  CHECK_SPAN(!view || view->layout == TensorLayout::ND, span)
      << "CCU collective requires contiguous ND views";
  CHECK_SPAN(strides.empty() || strides.size() == type->shape_.size(), span)
      << "CCU collective requires full contiguous strides";
  CHECK_SPAN(!view || view->valid_shape.empty() || view->valid_shape.size() == type->shape_.size(), span)
      << "CCU collective requires a full valid view";
  for (size_t i = type->shape_.size(); i-- > 0;) {
    auto extent = As<ConstInt>(type->shape_[i]);
    CHECK_SPAN(extent && extent->value_ > 0, span) << "CCU collective requires static positive dimensions";
    if (!strides.empty() && extent->value_ > 1) {
      auto actual = As<ConstInt>(strides[i]);
      CHECK_SPAN(!actual || actual->value_ == stride, span)
          << "CCU collective requires contiguous ND strides";
    }
    if (view && !view->valid_shape.empty()) {
      auto valid = As<ConstInt>(view->valid_shape[i]);
      CHECK_SPAN(!valid || valid->value_ == extent->value_, span)
          << "CCU collective requires a full valid view";
    }
    CHECK_SPAN(extent->value_ <= std::numeric_limits<int64_t>::max() / stride, span)
        << "CCU collective element count exceeds INT64_MAX";
    stride *= extent->value_;
  }
  CHECK_SPAN(stride <= std::numeric_limits<int64_t>::max() / static_cast<int64_t>(type->dtype_.GetByte()),
             span)
      << "CCU collective byte size exceeds INT64_MAX";
  for (const auto& dim : type->shape_) key += "_" + std::to_string(As<ConstInt>(dim)->value_);
  return key;
}

class CcuLowerer : public lower_l2::CollectiveLowerer {
 public:
  CcuLowerer(lower_l2::CollectiveContext& context, std::map<std::string, FunctionPtr>* kernels)
      : CollectiveLowerer(context), kernels_(kernels) {}

  StmtPtr Lower(const FunctionPtr& func, const CallPtr& last_call) {
    for (const auto& param : func->params_) {
      if (auto type = As<DistributedTensorType>(param->GetType())) {
        strides_[param.get()] = tensor_view_semantics::BuildRowMajorStrides(type->shape_);
      }
    }
    // The order token is local to this CHIP invocation. Thread its writeback
    // through every request, even when successive calls use disjoint windows.
    const auto& span = last_call->span_;
    auto shape = std::make_shared<MakeTuple>(std::vector<ExprPtr>{Index(1, span)}, span);
    auto alloc = OpRegistry::GetInstance().Create(
        "tensor.create", {shape}, {{"dtype", DataType::UINT8}, {"layout", TensorLayout::ND}}, span);
    order_ = std::make_shared<Var>(context_.Fresh("_ccu_order_"), alloc->GetType(), span);
    context_.last_call[order_.get()] = last_call.get();
    auto init = std::make_shared<AssignStmt>(order_, alloc, span);
    return SeqStmts::Flatten({init, VisitStmt(func->body_)}, func->body_->span_);
  }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto stmt = CollectiveLowerer::VisitStmt_(op);
    if (IsA<DistributedTensorType>(op->var_->GetType())) {
      strides_[op->var_.get()] = KnownStrides(op->value_);
    }
    return stmt;
  }

  CallPtr LowerKernel(const CallPtr& call) override {
    if (!IsCcuCollective(call)) return nullptr;
    CHECK_SPAN(PassContext::CurrentBackend()->GetExtension<backend::CcuCollectiveSupport>() != nullptr,
               call->span_)
        << "CCU collective is unsupported by this backend; compiler lowering requires Ascend950";
    return IsOp(call, "pld.tensor.allreduce") ? LowerAllReduce(call) : LowerAllGather(call);
  }

 private:
  // A rank-preserving slice inherits the physical strides of its source even
  // when its deduced result type carries only the new shape. An opaque result
  // without stride metadata is the caller's layout contract.
  std::vector<ExprPtr> KnownStrides(const ExprPtr& value) const {
    auto type = As<DistributedTensorType>(value->GetType());
    if (!type) return {};
    if (type->tensor_view_ && !type->tensor_view_->stride.empty()) return type->tensor_view_->stride;
    auto call = As<Call>(value);
    if (auto var = AsVarLike(value)) {
      auto it = strides_.find(var.get());
      return it != strides_.end() ? it->second : std::vector<ExprPtr>{};
    }
    if (IsOp(call, "tensor.slice")) {
      auto parent = As<DistributedTensorType>(call->args_[0]->GetType());
      auto window = As<TupleType>(call->args_[1]->GetType());
      if (parent && window && window->types_.size() == parent->shape_.size() &&
          parent->shape_.size() == type->shape_.size()) {
        return KnownStrides(call->args_[0]);
      }
      return {};
    }
    if (IsCcuCollective(call)) return KnownStrides(CcuTargetWindow(call));
    if (!IsOp(call, "pld.tensor.window")) return {};
    return tensor_view_semantics::BuildRowMajorStrides(type->shape_);
  }

  CallPtr LowerAllGather(const CallPtr& call) {
    const auto& span = call->span_;
    auto input = As<DistributedTensorType>(call->args_[0]->GetType());
    auto target = As<DistributedTensorType>(call->args_[1]->GetType());
    auto signal = As<DistributedTensorType>(call->args_[2]->GetType());
    CHECK_SPAN(input, span) << "CCU allgather input must be a DistributedTensor window";
    ValidateView(input, KnownStrides(call->args_[0]), span);
    auto shape_key = ValidateView(target, KnownStrides(call->args_[1]), span);
    ValidateView(signal, KnownStrides(call->args_[2]), span);
    CHECK_SPAN(input->dtype_ == DataType::BF16, span) << "CCU allgather supports only BF16";
    const int64_t nranks = As<ConstInt>(target->shape_[0])->value_;
    CHECK_SPAN(nranks >= 2 && nranks <= kMaxCcuRanks, span)
        << "CCU allgather requires 2..64 ranks, matching the simpler registration ABI";
    CHECK_SPAN(signal->shape_.size() == 2 && As<ConstInt>(signal->shape_[0])->value_ == nranks &&
                   As<ConstInt>(signal->shape_[1])->value_ == 1,
               span)
        << "CCU allgather requires signal shape [NR, 1] matching target [NR, N]";
    const auto engine = static_cast<CommEngine>(call->GetKwarg<int>("engine"));
    const std::string mode = CcuModeName(engine);
    const std::string entry =
        "dtype_cpp=bfloat16_t,nranks_cpp=" + std::to_string(nranks) + ",ccu_mode=" + mode;
    const auto suffix = std::to_string(nranks) + shape_key + "_" + mode;
    return BuildRequest(call, "allgather", kCcuAllGatherTemplate, "bf16_p" + suffix, entry);
  }

  CallPtr LowerAllReduce(const CallPtr& call) {
    const auto& span = call->span_;
    CHECK_SPAN(call->args_.size() == 2, span) << "CCU allreduce requires an explicit INT32 signal [NR, 1]";
    CHECK_SPAN(call->GetKwarg<std::string>("mode", "mesh") == "mesh" && call->GetKwarg<int>("core_num") == 1,
               span)
        << "CCU allreduce requires mesh mode and core_num=1";
    auto target = As<DistributedTensorType>(call->args_[0]->GetType());
    auto signal = As<DistributedTensorType>(call->args_[1]->GetType());
    auto shape_key = ValidateView(target, KnownStrides(call->args_[0]), span);
    ValidateView(signal, KnownStrides(call->args_[1]), span);
    CHECK_SPAN(signal->shape_.size() == 2 && As<ConstInt>(signal->shape_[1])->value_ == 1, span)
        << "CCU allreduce requires signal shape [NR, 1]";
    const auto ranks = As<ConstInt>(signal->shape_[0])->value_;
    // One contiguous CCU buffer per rank feeds a single HCOMM LocalReduce.
    CHECK_SPAN(ranks >= 2 && ranks <= kMaxCcuReduceRanks, span)
        << "CCU allreduce requires 2..8 ranks, got " << ranks;
    const auto op = static_cast<ReduceOp>(call->GetKwarg<int>("op"));
    CHECK_SPAN(op == ReduceOp::kSum || op == ReduceOp::kMax || op == ReduceOp::kMin, span)
        << "CCU allreduce supports only Sum, Max and Min";
    const std::string reduction = op == ReduceOp::kSum ? "SUM" : op == ReduceOp::kMax ? "MAX" : "MIN";
    const std::string dtype = target->dtype_ == DataType::BF16 ? "BFP16" : DataTypeToString(target->dtype_);
    const auto nranks = std::to_string(ranks);
    const std::string mode = CcuModeName(static_cast<CommEngine>(call->GetKwarg<int>("engine")));
    return BuildRequest(
        call, "allreduce", kCcuAllReduceTemplate,
        target->dtype_.ToString() + "_" + reduction + "_p" + nranks + shape_key + "_" + mode,
        "nranks_cpp=" + nranks + ",element_bytes=" + std::to_string(target->dtype_.GetByte()) +
            ",dtype_cpp=HCCL_DATA_TYPE_" + dtype + ",op_cpp=HCCL_REDUCE_" + reduction + ",ccu_mode=" + mode);
  }

  // Both collectives end in (target, signal). Only allgather has a separate
  // read-only input. The native declaration takes the payload prefix, while
  // the wrapper retains the signal and ordering token and returns all three writebacks.
  CallPtr BuildRequest(const CallPtr& call, const std::string& op, const std::string& template_dir,
                       const std::string& key, const std::string& variables) {
    const auto& span = call->span_;
    const auto name = "__builtin_" + op + "_ccu__" + key;
    if (!kernels_->count(name)) {
      const auto definition_name = "__ccu_" + op + "_" + key;
      const size_t payloads = CcuPayloadCount(template_dir);
      INTERNAL_CHECK_SPAN(payloads > 0 && call->args_.size() == payloads + 1, span)
          << "CCU builtin requires its payload windows and one signal";
      const size_t target = payloads - 1;
      std::vector<VarPtr> params, native_params;
      std::vector<ParamDirection> directions;
      std::vector<ExprPtr> native_args;
      for (size_t i = 0; i < call->args_.size(); ++i) {
        auto type = As<DistributedTensorType>(call->args_[i]->GetType());
        auto window = std::make_shared<DistributedTensorType>(type->shape_, type->dtype_);
        const auto* label = i < target ? "input" : i == target ? "target" : "signal";
        params.push_back(std::make_shared<Var>(label, window, span));
        directions.push_back(i < target ? ParamDirection::In : ParamDirection::InOut);
        if (i < payloads) {
          native_params.push_back(std::make_shared<Var>(label, window, span));
          native_args.push_back(params.back());
        }
      }
      auto result_type = params[target]->GetType();
      // Shape-specific declarations can share one runtime-sized native module.
      auto native_body = std::make_shared<ReturnStmt>(std::vector<ExprPtr>{native_params[target]}, span);
      (*kernels_)[definition_name] = std::make_shared<Function>(
          definition_name, native_params,
          std::vector<ParamDirection>(directions.begin(), directions.end() - 1),
          std::vector<TypePtr>{result_type}, native_body, span, FunctionType::CCU, std::nullopt, std::nullopt,
          std::vector<std::pair<std::string, std::any>>{{kAttrBuiltinTemplateDir, template_dir},
                                                        {kAttrBuiltinTemplateVars, variables}});

      params.push_back(std::make_shared<Var>("order", OrderType(span), span));
      directions.push_back(ParamDirection::InOut);
      auto invoke =
          std::make_shared<Call>(std::make_shared<GlobalVar>(definition_name), native_args,
                                 std::vector<std::pair<std::string, std::any>>{},
                                 std::vector<std::pair<std::string, std::any>>{}, result_type, span);
      auto body = SeqStmts::Flatten(
          {std::make_shared<EvalStmt>(invoke, span),
           std::make_shared<ReturnStmt>(std::vector<ExprPtr>{params[target], params[payloads], params.back()},
                                        span)},
          span);
      (*kernels_)[name] = std::make_shared<Function>(
          name, params, directions,
          std::vector<TypePtr>{result_type, params[payloads]->GetType(), params.back()->GetType()}, body,
          span, FunctionType::AIV, std::nullopt, std::nullopt,
          std::vector<std::pair<std::string, std::any>>{{kAttrBuiltinTemplateDir, template_dir},
                                                        {kAttrBufferIrSelected, false}});
    }
    auto args = call->args_;
    args.push_back(order_);
    return std::make_shared<Call>(
        std::make_shared<GlobalVar>(name), std::move(args), std::vector<std::pair<std::string, std::any>>{},
        std::vector<std::pair<std::string, std::any>>{{kAttrCoreNum, Index(1, span)}},
        MakeCallResultType({call->GetType(), call->args_.back()->GetType(), order_->GetType()}), span);
  }

  // Each Lowerer instance owns one CHIP invocation's scheduling token.
  // A shared InOut tensor conservatively orders every CCU request in that CHIP.
  // No remote access, Host parameter, communication window or ctx is needed.
  VarPtr order_;
  std::unordered_map<const Var*, std::vector<ExprPtr>> strides_;
  std::map<std::string, FunctionPtr>* kernels_;
};

}  // namespace

ProgramPtr LowerCcuCollectives(const ProgramPtr& program) {
  std::map<std::string, CallPtr> last_calls;
  lower_l2::CollectiveContext context;
  context.VisitProgram(program);
  for (const auto& [gvar, func] : program->functions_) {
    CcuFinder finder(func);
    finder.VisitStmt(func->body_);
    if (!finder.last_call) continue;
    // Re-running after ctx materialization would require remapping the suffix;
    // normal reruns are a no-op because public CCU ops have already disappeared.
    CHECK_SPAN(std::none_of(func->params_.begin(), func->params_.end(),
                            [](const auto& param) { return As<CommCtxType>(param->GetType()) != nullptr; }),
               func->span_)
        << "LowerL2TensorCollectives must run before MaterializeDistTensorCtx for CCU collectives";
    last_calls.emplace(func->name_, finder.last_call);
  }
  if (last_calls.empty()) return program;

  std::map<std::string, FunctionPtr> kernels;
  auto result = MutableCopy(program);
  for (const auto& [gvar, func] : program->functions_) {
    auto updated = MutableCopy(func);
    if (auto it = last_calls.find(func->name_); it != last_calls.end()) {
      CcuLowerer lowerer(context, &kernels);
      updated->body_ = lowerer.Lower(func, it->second);
    }
    result->functions_[gvar] = updated;
  }
  for (const auto& [name, kernel] : kernels) {
    auto gvar = std::make_shared<GlobalVar>(name);
    CHECK_SPAN(!result->functions_.count(gvar), kernel->span_)
        << "CCU builtin name collides with existing function: " << name;
    result->functions_.emplace(gvar, kernel);
  }
  return result;
}

}  // namespace pypto::ir
