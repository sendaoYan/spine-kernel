// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <benchmark/benchmark.h>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;
using Op = spe_reduce_op;

// Keep the 70 original Sum shapes, plus the row-parallel and strip boundaries.
void Shapes(benchmark::internal::Benchmark * b) {
    b->ArgNames({ "outputs", "length" });
    for (int rows : { 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048 }) {
        for (int width : { 16, 17, 32, 33, 64, 128, 1024 }) {
            b->Args({ rows, width });
        }
    }
    for (int width : { 3, 65, 129, 257 }) {
        b->Args({ 8, width });
    }
}

// Independent CN ReduceMax sweep: (c, n) = (rows, row width). This maps the old
// spe_reduce_max_nc [N, C] row max to spe_reduce_cn with c == N, n == C.
// Keep the N=64 and C=8 sample points and cover the scalar/RVV crossover.
void ReduceMaxCnShapes(benchmark::internal::Benchmark * b) {
    b->ArgNames({ "outputs", "length" });
    for (int64_t c : { 8, 16, 32, 64, 128, 256 }) {
        b->Args({ c, 64 });
    }
    for (int64_t n : { 1, 2, 4, 8, 16, 32, 64, 128 }) {
        b->Args({ 128, n });
    }
    b->Args({ 64, 8 });
}

template <auto fn, bool cn, Op op, class T = float, class O = T> void Run(benchmark::State & state) {
    int64_t           c = state.range(0), n = state.range(1);
    const int64_t     pitch = (cn ? n : c) * sizeof(T);
    constexpr int64_t step  = sizeof(O) * (op == Op::ReduceMinMax ? 2 : 1);
    std::vector<T>    input(c * n);
    std::vector<O>    output(2 * c);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = T(int(i % 31) - 15);
    }
    for (auto _ : state) {
        if constexpr (std::is_same_v<T, int8_t>) {
            fn(input.data(), 0, { pitch, 1 }, output.data(), 0, { step, 1 }, c, n, .125f, 2, .25f, -1);
        } else {
            fn(input.data(), 0, { pitch, sizeof(T) }, output.data(), 0, { step, sizeof(O) }, c, n);
        }
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * c * n);
}

#define REGISTER_REDUCE(ns, layout, cn)                                                                           \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_##layout<float, float, Op::ReduceSum>, cn, Op::ReduceSum)              \
        ->Name(#ns "/spe_reduce_" #layout "/sum")                                                                 \
        ->Apply(Shapes);                                                                                          \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_##layout<float, float, Op::ReduceMean>, cn, Op::ReduceMean)            \
        ->Name(#ns "/spe_reduce_" #layout "/mean")                                                                \
        ->Args({ 16, 131 });                                                                                      \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_##layout<float, float, Op::ReduceL2>, cn, Op::ReduceL2)                \
        ->Name(#ns "/spe_reduce_" #layout "/l2")                                                                  \
        ->Args({ 16, 257 });                                                                                      \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_##layout<float, float, Op::ReduceMinMax>, cn, Op::ReduceMinMax)        \
        ->Name(#ns "/spe_reduce_" #layout "/minmax")                                                              \
        ->Args({ 16, 131 });                                                                                      \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_##layout<float, int64_t, Op::ArgMax>, cn, Op::ArgMax, float, int64_t)  \
        ->Name(#ns "/spe_reduce_" #layout "/argmax")                                                              \
        ->Args({ 16, 131 });                                                                                      \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_##layout<float, int64_t, Op::ArgMin>, cn, Op::ArgMin, float, int64_t)  \
        ->Name(#ns "/spe_reduce_" #layout "/argmin")                                                              \
        ->Args({ 16, 131 });                                                                                      \
    BENCHMARK_TEMPLATE(Run, ns::spe_reduce_quantize_##layout<int8_t, int8_t, Op::ReduceMean>, cn, Op::ReduceMean, \
                       int8_t)                                                                                    \
        ->Name(#ns "/spe_reduce_quantize_" #layout "/mean")                                                       \
        ->Args({ 16, 131 })
#ifdef BENCH_REGISTER_SCALAR
REGISTER_REDUCE(scalar, nc, false);
REGISTER_REDUCE(scalar, cn, true);
#endif
#ifdef BENCH_REGISTER_RVV
REGISTER_REDUCE(rvv, nc, false);
REGISTER_REDUCE(rvv, cn, true);
#endif
#undef REGISTER_REDUCE

#ifdef BENCH_REGISTER_SCALAR
BENCHMARK_TEMPLATE(Run, scalar::spe_reduce_cn<float, float, Op::ReduceMax>, true, Op::ReduceMax)
    ->Name("scalar/spe_reduce_cn/max")
    ->Apply(ReduceMaxCnShapes);
#endif
#ifdef BENCH_REGISTER_RVV
BENCHMARK_TEMPLATE(Run, rvv::spe_reduce_cn<float, float, Op::ReduceMax>, true, Op::ReduceMax)
    ->Name("rvv/spe_reduce_cn/max")
    ->Apply(ReduceMaxCnShapes);
#endif
}  // namespace
