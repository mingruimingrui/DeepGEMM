#pragma once

#include <torch/python.h>

#include "../../jit/compiler.hpp"
#include "../../jit/device_runtime.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "../heuristics/sm90.hpp"

#include "epilogue.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

// JIT runtime for the gather-M FP8 GEMM kernel.
// Mirrors SM90FP8Gemm1D2DRuntime but drops kSwizzleAMode / kIsTMAMulticastOnA /
// tensor_map_a / tensor_map_sfa, and adds raw gather-A pointers.
class SM90FP8Gemm1D2DGatherXRuntime final: public LaunchRuntime<SM90FP8Gemm1D2DGatherXRuntime> {
public:
    struct Args {
        cute::UMMA::Major major_sfb;
        int m, n, k;
        const std::string& compiled_dims;

        GemmConfig gemm_config;
        LaunchArgs launch_args;

        void *sfb;
        void *sorted_token_ids;
        uint32_t num_valid_tokens, topk;
        void *x_ptr;
        uint32_t x_stride_m;
        void *sfa_ptr;
        uint32_t sfa_stride_m;
        CUtensorMap tensor_map_b;
        CUtensorMap tensor_map_d;
    };

    static std::string generate_impl(const Args& args) {
        // Template params (15 total):
        //   kMajorSFB, SHAPE_M, SHAPE_N, SHAPE_K,
        //   BLOCK_M, BLOCK_N, BLOCK_K,
        //   kSwizzleBMode, kSwizzleDMode,
        //   kNumStages, kNumLastStages,
        //   kNumTMAThreads, kNumMathThreads,
        //   kNumSMs, epilogue_type_t
        return fmt::format(R"(
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d_gather_x.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_gather_x_impl<
        {},
        {}, {}, {},
        {}, {}, {},
        {}, {},
        {}, {},
        {}, {},
        {},
        {}
    >);
}};
)",
        to_string(args.major_sfb),
        get_compiled_dim(args.m, 'm', args.compiled_dims), get_compiled_dim(args.n, 'n', args.compiled_dims), get_compiled_dim(args.k, 'k', args.compiled_dims),
        args.gemm_config.block_m, args.gemm_config.block_n, args.gemm_config.block_k,
        args.gemm_config.smem_config.swizzle_b_mode, args.gemm_config.smem_config.swizzle_cd_mode,
        args.gemm_config.num_stages, args.gemm_config.num_last_stages,
        args.gemm_config.thread_config.num_tma_threads, args.gemm_config.thread_config.num_math_threads,
        args.gemm_config.num_sms,
        get_default_epilogue_type(std::nullopt));
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(kernel, config,
            args.sfb,
            args.sorted_token_ids, args.num_valid_tokens, args.topk,
            args.x_ptr, args.x_stride_m,
            args.sfa_ptr, args.sfa_stride_m,
            args.m, args.n, args.k,
            args.tensor_map_b,
            args.tensor_map_d));
    }
};

// Host wrapper for gather-M FP8 GEMM (NT layout: x @ w.T → d).
//
//   x:               [num_input_tokens, K] fp8 — raw activation rows
//   sfa:             [num_input_tokens, ceil(K/128)] float — per-row scale factors for x
//   b:               [num_groups, N, K] fp8 — weight matrix (one expert per group)
//   sfb:             B scale factors
//   d:               [shape_m_padded, N] bf16 — output (one row per sorted token slot)
//   sorted_token_ids:[shape_m_padded] int32 — flat_id = sorted_token_ids[i];
//                    actual x row = flat_id / topk; padding when flat_id >= num_valid_tokens
//   num_valid_tokens: sentinel for padding
//   topk:            number of experts each token is dispatched to
//   m:               shape_m_padded (number of output rows)
static void sm90_fp8_gemm_1d2d_gather_x(
    const torch::Tensor& x,
    const torch::Tensor& sfa,
    const torch::Tensor& b,
    const torch::Tensor& sfb,
    const torch::Tensor& d,
    const torch::Tensor& sorted_token_ids,
    const uint32_t num_valid_tokens,
    const uint32_t topk,
    const int& m, const int& n, const int& k,
    const cute::UMMA::Major& major_sfb,
    const std::string& compiled_dims) {

    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);
    // 16-byte alignment required for cp.async.cg 16-byte loads
    DG_HOST_ASSERT(x.stride(-2) % 16 == 0);

    const auto& config = get_best_config<SM90ArchSpec>(
        GemmType::Normal, KernelType::Kernel1D2D,
        m, n, k, 1,
        cute::UMMA::Major::K, cute::UMMA::Major::K,
        x.scalar_type(), b.scalar_type(),
        d.scalar_type(), false,
        device_runtime->get_num_sms());

    DG_HOST_ASSERT(config.smem_config.swizzle_b_mode == config.block_k);

    const auto& tensor_map_b = make_tma_b_desc(cute::UMMA::Major::K, b, n, k,
                                               SM90ArchSpec::get_ab_load_block_n(config.multicast_config, config.block_n),
                                               config.block_k,
                                               static_cast<int>(b.stride(-2)), 1,
                                               config.smem_config.swizzle_b_mode);
    const auto& tensor_map_d = make_tma_cd_desc(d, m, static_cast<int>(d.size(-1)),
                                                SM90ArchSpec::get_cd_store_block_m(config.block_m),
                                                SM90ArchSpec::get_cd_store_block_n(config.block_n),
                                                static_cast<int>(d.stride(-2)), 1,
                                                config.smem_config.swizzle_cd_mode);

    const SM90FP8Gemm1D2DGatherXRuntime::Args& args = {
        .major_sfb = major_sfb,
        .m = m, .n = n, .k = k,
        .compiled_dims = compiled_dims,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.num_sms, config.thread_config.num_threads,
                                  config.smem_config.smem_size, 1 /* no TMA multicast */),
        .sfb = sfb.data_ptr(),
        .sorted_token_ids = sorted_token_ids.data_ptr(),
        .num_valid_tokens = num_valid_tokens,
        .topk = topk,
        .x_ptr = x.data_ptr(),
        .x_stride_m = static_cast<uint32_t>(x.stride(-2)),
        .sfa_ptr = sfa.data_ptr(),
        .sfa_stride_m = static_cast<uint32_t>(sfa.stride(-2)),
        .tensor_map_b = tensor_map_b,
        .tensor_map_d = tensor_map_d,
    };
    const auto& code = SM90FP8Gemm1D2DGatherXRuntime::generate(args);
    const auto& runtime = compiler->build("sm90_fp8_gemm_1d2d_gather_x", code);
    SM90FP8Gemm1D2DGatherXRuntime::launch(runtime, args);
}

} // namespace deep_gemm
