// Copyright © 2026 Apple Inc.
//
// Metal kernels of the Qwen4Exp prefill: the steps between the projections of a layer over many
// rows, each fused where mlx runs several kernels. Unlike the decode kernels, which repeat mlx's
// rounding step by step, these compute in float32 and round once, on the way out: within the
// last bit of what the mlx operations give, and closer to the exact value.

import Foundation
import MLX


/// Whether the prefill kernels run for `rows` rows of `dtype`: more than the decode kernels take.
private func runsPrefillKernels(_ dtype: DType, rows: Int) -> Bool {
    Device.defaultDevice().deviceType == .gpu && (dtype == .bfloat16 || dtype == .float16)
        && rows > qwen4ExpKernelRows
}

private final class Qwen4ExpPrefillKernels: Sendable {
    static let shared = Qwen4ExpPrefillKernels()

    let norm = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_hc_norm", inputNames: ["h", "w", "eps"], outputNames: ["normed"],
        source: hyperConnectionNormSource(injecting: false))
    let injectNorm = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_hc_inject_norm", inputNames: ["h", "w", "eps", "x", "inject"],
        outputNames: ["normed", "updated"], source: hyperConnectionNormSource(injecting: true))
    let mix = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_hc_mix", inputNames: ["up", "normed"], outputNames: ["mixed"],
        source: hyperConnectionMixSource)
    let deltaInputs = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_delta_inputs", inputNames: ["x", "past", "w"],
        outputNames: ["qkv"], source: deltaInputsSource)
    let delta = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_delta",
        inputNames: ["qkv", "g", "beta", "before", "counts"], outputNames: ["y", "after", "middle"],
        source: deltaSource())
    let deltaOutput = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_delta_output", inputNames: ["y", "z", "w", "eps"],
        outputNames: ["out"], source: deltaOutputSource)
    let selectBlocks = MLXFast.metalKernel(
        name: "qwen4_exp_prefill_select_blocks", inputNames: ["scores", "sizes"],
        outputNames: ["rows"], source: selectBlocksSource)
}

// MARK: - Hyper-connections

/// The RMSNorm of each stream times the norm weight: a threadgroup per (row, stream), of
/// D / 8 threads with eight values each. With `injecting`, of the streams after
/// `h + x * (2 * sigmoid(inject / G))`, which come out too.
private func hyperConnectionNormSource(injecting: Bool) -> String {
    """
        uint stream = threadgroup_position_in_grid.x;
        size_t row = threadgroup_position_in_grid.y;
        uint at = thread_index_in_threadgroup * 2;
        threadgroup float partial[D / 256];
        const device vec<T, 4>* hs = (const device vec<T, 4>*)(h + (row * G + stream) * D) + at;
        vec<T, 4> a = hs[0], b = hs[1];
        \(injecting ? """
        const device vec<T, 4>* xs = (const device vec<T, 4>*)(x + row * D) + at;
        float scale = 2.0f / (1.0f + metal::exp(-float(inject[row * G + stream]) / G));
        a = vec<T, 4>(float4(a) + float4(xs[0]) * scale);
        b = vec<T, 4>(float4(b) + float4(xs[1]) * scale);
        device vec<T, 4>* us = (device vec<T, 4>*)(updated + (row * G + stream) * D) + at;
        us[0] = a;
        us[1] = b;
        """ : "")
        float4 fa = float4(a), fb = float4(b);
        partial[simdgroup_index_in_threadgroup] = simd_sum(dot(fa, fa) + dot(fb, fb));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint i = 0; i < D / 256; i++) total += partial[i];
        float inverse = metal::rsqrt(total / D + eps[0]);
        const device vec<T, 4>* ws = (const device vec<T, 4>*)(w + stream * D) + at;
        device vec<T, 4>* ns = (device vec<T, 4>*)(normed + (row * G + stream) * D) + at;
        ns[0] = vec<T, 4>(fa * inverse * float4(ws[0]));
        ns[1] = vec<T, 4>(fb * inverse * float4(ws[1]));
    """
}

/// The mean over the streams of `sigmoid(up) * normed`, four values a thread.
private let hyperConnectionMixSource = """
        size_t row = thread_position_in_grid.y;
        uint c = thread_position_in_grid.x * 4;
        float4 sum = 0;
        for (uint s = 0; s < G; s++) {
            size_t at = (row * G + s) * D + c;
            float4 u = float4(*(const device vec<T, 4>*)(up + at));
            sum += float4(*(const device vec<T, 4>*)(normed + at)) / (1.0f + metal::exp(-u));
        }
        *(device vec<T, 4>*)(mixed + row * D + c) = vec<T, 4>(sum / G);
    """

/// Whether the kernels below run for the streams `hyper` with this norm weight.
func qwen4ExpSupportsHyperConnectionPrefill(
    _ hyper: MLXArray, normWeight: MLXArray, streams: Int
) -> Bool {
    let width = hyper.dim(-1)
    let d = width / max(streams, 1)
    return runsPrefillKernels(hyper.dtype, rows: hyper.size / max(width, 1))
        && normWeight.dtype == hyper.dtype && normWeight.size == width && d * streams == width
        && d % 256 == 0 && d <= 8192
}

/// The normed streams, shaped as `hyper`: after the inject of `x` when given, and then the
/// new streams too.
func qwen4ExpHyperConnectionPrefillNorm(
    _ hyper: MLXArray, injecting: (x: MLXArray, inject: MLXArray)? = nil, normWeight: MLXArray,
    eps: Float, streams: Int
) -> (normed: MLXArray, hyper: MLXArray) {
    let width = hyper.dim(-1)
    let d = width / streams
    let kernels = Qwen4ExpPrefillKernels.shared
    var inputs = [hyper, normWeight, MLXArray([eps])]
    if let injecting { inputs += [injecting.x, injecting.inject] }
    let outputs = (injecting == nil ? kernels.norm : kernels.injectNorm)(
        inputs, template: [("T", hyper.dtype), ("G", streams), ("D", d)],
        grid: (d / 8 * streams, hyper.size / width, 1), threadGroup: (d / 8, 1, 1),
        outputShapes: Array(repeating: hyper.shape, count: injecting == nil ? 1 : 2),
        outputDTypes: Array(repeating: hyper.dtype, count: injecting == nil ? 1 : 2))
    return (outputs[0], injecting == nil ? hyper : outputs[1])
}

/// The mean over the streams of `sigmoid(up) * normed`, both `[..., streams * d]`.
func qwen4ExpHyperConnectionPrefillMix(up: MLXArray, normed: MLXArray, streams: Int) -> MLXArray {
    let width = normed.dim(-1)
    let d = width / streams
    return Qwen4ExpPrefillKernels.shared.mix(
        [up, normed], template: [("T", normed.dtype), ("G", streams), ("D", d)],
        grid: (d / 4, normed.size / width, 1), threadGroup: (min(d / 4, 256), 1, 1),
        outputShapes: [Array(normed.shape.dropLast()) + [d]], outputDTypes: [normed.dtype])[0]
}

// MARK: - Gated DeltaNet

/// The depthwise conv over four rows and its silu, then the l2norm of the queries and keys, the
/// queries scaled by `D ^ -0.5` more: a simdgroup per (row, head), four channels a lane.
private let deltaInputsSource = """
        long row = threadgroup_position_in_grid.y;
        uint head = threadgroup_position_in_grid.x;
        constexpr uint C = (2 * HK + HV) * D;
        uint c = head * D + thread_position_in_threadgroup.x * 4;
        float4 sum = 0;
        for (int j = 0; j < 4; j++) {
            long from = row + j - 3;
            float4 v = from < 0
                ? float4(*(const device vec<T, 4>*)(past + (from + 3) * C + c))
                : float4(*(const device vec<T, 4>*)(x + from * C + c));
            sum += v * float4(w[c * 4 + j], w[c * 4 + 4 + j], w[c * 4 + 8 + j], w[c * 4 + 12 + j]);
        }
        sum = sum / (1.0f + metal::exp(-sum));
        if (head < 2 * HK) {
            float inverse = metal::rsqrt(simd_sum(dot(sum, sum)) + 1e-6f);
            sum *= head < HK ? inverse * metal::rsqrt(float(D)) : inverse;
        }
        *(device vec<T, 4>*)(qkv + row * C + c) = vec<T, 4>(sum);
    """

/// The recurrence S = S * g; S += k * (v - S.k) * beta; y = S.q, token by token.
///
/// It waits on itself: every step needs a sum over the whole key width before the next one
/// starts. So eight lanes hold a row of the state, 16 keys each, in registers; a threadgroup is
/// 16 rows. The tokens are staged in threadgroup memory eight at a time, the next eight on their
/// way while these run, and the steps are written out one after another so that the operands of
/// a step are read during the one before. The outputs need no waiting: those of four steps are
/// summed over the lanes together, during the step after them, each pair of lanes ending with one.
private func deltaSource() -> String {
    let block = 8
    func each(_ body: (Int) -> String) -> String { (0 ..< 4).map(body).joined(separator: "\n") }
    func load(_ t: Int) -> String {
        each { "next[\($0)] = float4(ks[\(t)][lane + \(8 * $0)]);" }
            + "gates = gs[\(t)]; value = float(((threadgroup T*)vs[\(t)])[row]);\n"
    }
    // The outputs of steps `t` to `t + 3`.
    func store(_ t: Int) -> String {
        """
        {
            float e = (high ? o[2] : o[0]) + simd_shuffle_xor(high ? o[0] : o[2], 4);
            float f = (high ? o[3] : o[1]) + simd_shuffle_xor(high ? o[1] : o[3], 4);
            float sum = (odd ? f : e) + simd_shuffle_xor(odd ? e : f, 2);
            sum += simd_shuffle_xor(sum, 1);
            if (!(lane & 1)) {
                ((threadgroup T*)ys[\(t) + (high ? 2 : 0) + (odd ? 1 : 0)])[row] = T(sum);
            }
        }

        """
    }
    func step(_ t: Int, whole: Bool) -> String {
        let more = t + 1 < block ? "\(whole ? "" : "if (\(t + 1) < steps)") { \(load(t + 1)) }" : ""
        return """
            {
                float4 k[4] = {next[0], next[1], next[2], next[3]};
                float2 gate = gates;
                float v = value;
                \(more)
                float2 a = 0;
                \(each { """
                s[\($0)] *= gate.x;
                a = fma(s[\($0)].xy, k[\($0)].xy, a);
                a = fma(s[\($0)].zw, k[\($0)].zw, a);
                """ })
                \(whole && t == 4 ? store(0) : "")
                float recalled = a.x + a.y;
                recalled += simd_shuffle_xor(recalled, 4);
                recalled += simd_shuffle_xor(recalled, 2);
                recalled += simd_shuffle_xor(recalled, 1);
                float4 q[4];
                \(each { "q[\($0)] = float4(qs[\(t)][lane + \(8 * $0)]);" })
                float delta = (v - recalled) * gate.y;
                float2 b = 0;
                \(each { """
                s[\($0)] = fma(k[\($0)], float4(delta), s[\($0)]);
                b = fma(s[\($0)].xy, q[\($0)].xy, b);
                b = fma(s[\($0)].zw, q[\($0)].zw, b);
                """ })
                o[\(t % 4)] = b.x + b.y;
            }

            """
    }
    let whole = (0 ..< block).map { step($0, whole: true) }.joined() + store(4)
    let part = (0 ..< block).map { t in
        "if (\(t) < steps) " + step(t, whole: false)
            + (t % 4 == 3 ? "if (\(t - 3) < steps) " + store(t - 3) : "")
    }.joined()
    return """
            constexpr uint BLOCK = \(block), ROWS = 16, C = (2 * HK + HV) * D;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid % 8, row = tid / 8;
            bool high = lane & 4, odd = lane & 2;
            uint head = threadgroup_position_in_grid.y;
            uint first = threadgroup_position_in_grid.x * ROWS;
            uint tokens = counts[0], split = counts[1];
            threadgroup vec<T, 4> ks[BLOCK][32], qs[BLOCK][32], vs[BLOCK][4], ys[BLOCK][4];
            threadgroup float2 gs[BLOCK];

            const size_t at = size_t(head * D + first + row) * D;
            float4 s[4];
            for (int i = 0; i < 4; i++) s[i] = ((const device float4*)(before + at))[lane + 8 * i];

            const device T* q0 = qkv + head / (HV / HK) * D;
            const device T* k0 = q0 + HK * D;
            const device T* v0 = qkv + (2 * HK + head) * D + first;
            vec<T, 4> k_read[2], q_read[2], v_read;
            float2 g_read;
            #define READ(start) { \\
                for (uint i = 0; i < 2; i++) { \\
                    size_t t = (start) + i * 4 + tid / 32; \\
                    if (t < tokens) { \\
                        k_read[i] = ((const device vec<T, 4>*)(k0 + t * C))[tid % 32]; \\
                        q_read[i] = ((const device vec<T, 4>*)(q0 + t * C))[tid % 32]; \\
                    } \\
                } \\
                size_t t = (start) + tid / 4; \\
                if (tid < BLOCK * 4 && t < tokens) { \\
                    v_read = ((const device vec<T, 4>*)(v0 + t * C))[tid % 4]; \\
                } \\
                t = (start) + tid; \\
                if (tid < BLOCK && t < tokens) { \\
                    g_read = float2(g[t * HV + head], beta[t * HV + head]); \\
                } \\
            }
            READ(0)
            uint start = 0;
            while (start < tokens) {
                for (uint i = 0; i < 2; i++) {
                    ks[i * 4 + tid / 32][tid % 32] = k_read[i];
                    qs[i * 4 + tid / 32][tid % 32] = q_read[i];
                }
                if (tid < BLOCK * 4) vs[tid / 4][tid % 4] = v_read;
                if (tid < BLOCK) gs[tid] = g_read;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // A block ends at the split, for the state there.
                uint steps = min(BLOCK, (start < split ? split : tokens) - start);
                READ(start + steps)
                float4 next[4];
                float2 gates;
                float value;
                float o[4] = {0, 0, 0, 0};
                \(load(0))
                if (steps == BLOCK) {
                    \(whole)
                } else {
                    \(part)
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < steps * 4) {
                    size_t to = (size_t(start + tid / 4) * HV + head) * D + first;
                    ((device vec<T, 4>*)(y + to))[tid % 4] = ys[tid / 4][tid % 4];
                }
                start += steps;
                if (start == split) {
                    for (int i = 0; i < 4; i++) {
                        ((device float4*)(middle + at))[lane + 8 * i] = s[i];
                    }
                }
            }
            #undef READ
            for (int i = 0; i < 4; i++) ((device float4*)(after + at))[lane + 8 * i] = s[i];
        """
}

/// The RMSNorm of each value head of `y`, times its gate: `sigmoid(z)` or `silu(z)`. A
/// simdgroup per (row, head), four values a lane.
private let deltaOutputSource = """
        uint c = thread_position_in_threadgroup.x;
        size_t at = (size_t(threadgroup_position_in_grid.y) * HV + threadgroup_position_in_grid.x) * D;
        float4 v = float4(((const device vec<T, 4>*)(y + at))[c]);
        float4 gate = float4(((const device vec<T, 4>*)(z + at))[c]);
        float inverse = metal::rsqrt(simd_sum(dot(v, v)) / D + eps[0]);
        v *= inverse * float4(((const device vec<T, 4>*)w)[c]);
        gate = (SIGMOID ? float4(1.0f) : gate) / (1.0f + metal::exp(-gate));
        ((device vec<T, 4>*)(out + at))[c] = vec<T, 4>(v * gate);
    """

/// Whether ``qwen4ExpGatedDeltaPrefill`` runs for a projection `qkv` of these heads.
func qwen4ExpSupportsGatedDeltaPrefill(
    qkv: MLXArray, convWeight: MLXArray, normWeight: MLXArray, keyHeads: Int, valueHeads: Int,
    keyHeadDim: Int, valueHeadDim: Int
) -> Bool {
    let width = 2 * keyHeads * keyHeadDim + valueHeads * valueHeadDim
    return runsPrefillKernels(qkv.dtype, rows: qkv.dim(1)) && qkv.dim(0) == 1
        && keyHeadDim == 128 && valueHeadDim == 128 && valueHeads % keyHeads == 0
        && qkv.dim(2) == width && convWeight.shape == [width, 4, 1]
        && convWeight.dtype == qkv.dtype && normWeight.dtype == qkv.dtype
}

/// A Gated DeltaNet between its projections, over the many rows of a prefill.
///
/// - Parameters:
///   - qkv: `[1, S, 2 * keyHeads * 128 + valueHeads * 128]`, before the conv.
///   - g: the decay and `beta` the update rate, float32 `[1, S, valueHeads]`.
///   - convState: the three rows before `qkv`.
///   - split: also give the state after this many rows, from 1 to S - 1.
/// - Returns: the output before its projection, `[1, S, valueHeads * 128]`, the state after
///   the rows and, with `split`, the one there.
func qwen4ExpGatedDeltaPrefill(
    qkv: MLXArray, z: MLXArray, g: MLXArray, beta: MLXArray, convState: MLXArray,
    convWeight: MLXArray, state: MLXArray, normWeight: MLXArray, normEps: Float,
    sigmoidGate: Bool, keyHeads: Int, valueHeads: Int, split: Int? = nil
) -> (y: MLXArray, state: MLXArray, middle: MLXArray?) {
    let kernels = Qwen4ExpPrefillKernels.shared
    let dtype = qkv.dtype
    let rows = qkv.dim(1)
    let shape: [(String, any KernelTemplateArg)] = [
        ("T", dtype), ("D", 128), ("HK", keyHeads), ("HV", valueHeads),
    ]
    let inputs = kernels.deltaInputs(
        [qkv, convState, convWeight], template: shape,
        grid: (32 * (2 * keyHeads + valueHeads), rows, 1), threadGroup: (32, 1, 1),
        outputShapes: [qkv.shape], outputDTypes: [dtype])[0]
    let steps = kernels.delta(
        [inputs, g, beta, state, MLXArray([UInt32(rows), UInt32(split ?? 0)])], template: shape,
        grid: (128 * 8, valueHeads, 1), threadGroup: (128, 1, 1),
        outputShapes: [
            [1, rows, valueHeads * 128], state.shape, split == nil ? [1] : state.shape,
        ],
        outputDTypes: [dtype, .float32, .float32])
    let y = kernels.deltaOutput(
        [steps[0], z, normWeight, MLXArray([normEps])],
        template: shape + [("SIGMOID", sigmoidGate)],
        grid: (32 * valueHeads, rows, 1), threadGroup: (32, 1, 1),
        outputShapes: [steps[0].shape], outputDTypes: [dtype])[0]
    return (y, steps[1], split == nil ? nil : steps[2])
}

// MARK: - Sparse attention

/// The rows the K best blocks of each query hold, in order, then those of the query's own block
/// up to it, then -1. A threadgroup per query.
///
/// A sort orders every score to find the K best. This finds the K-th best alone, eight bits at
/// a time from the counts of each digit, and then writes the blocks at or above it.
private let selectBlocksSource = """
        uint query = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint blocks = sizes[0], position = sizes[1] + query;
        // The blocks fully in the query's past.
        uint own = (position + 1) / R;
        uint n = min(own, blocks);
        const device float* s = scores + size_t(query) * blocks;
        device int* out = rows + size_t(query) * (K + 1) * R;
        threadgroup atomic_uint counts[256];
        threadgroup uint decided[2];
        threadgroup uint above[THREADS], equal[THREADS];
        uint from = tid * n / THREADS, to = (tid + 1) * n / THREADS;

        // The scores are not negative, so their bits order them.
        #define BITS(i) (as_type<uint>(s[i]) & 0x7fffffff)
        bool all = n <= K;
        uint pivot = 0, left = K;
        for (int shift = 24; shift >= 0 && !all; shift -= 8) {
            for (uint i = tid; i < 256; i += THREADS) {
                atomic_store_explicit(&counts[i], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = from; i < to; i++) {
                uint v = BITS(i);
                if (shift == 24 || (v >> (shift + 8)) == (pivot >> (shift + 8))) {
                    atomic_fetch_add_explicit(
                        &counts[(v >> shift) & 255], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint seen = 0;
                int digit = 255;
                for (; digit > 0; digit--) {
                    uint count = atomic_load_explicit(&counts[digit], memory_order_relaxed);
                    if (seen + count >= left) break;
                    seen += count;
                }
                decided[0] = digit;
                decided[1] = left - seen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pivot |= decided[0] << shift;
            left = decided[1];
        }

        uint more = 0, same = 0;
        for (uint i = from; i < to; i++) {
            more += all || BITS(i) > pivot;
            same += !all && BITS(i) == pivot;
        }
        above[tid] = more;
        equal[tid] = same;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        more = same = 0;
        for (uint i = 0; i < tid; i++) {
            more += above[i];
            same += equal[i];
        }
        // Of the blocks that score as the K-th does, the first ones.
        uint at = more + min(same, left);
        for (uint i = from; i < to; i++) {
            bool pick = all || BITS(i) > pivot;
            if (!pick && BITS(i) == pivot) pick = same++ < left;
            if (pick) {
                for (uint j = 0; j < R; j++) out[at * R + j] = i * R + j;
                at++;
            }
        }
        #undef BITS
        uint picked = min(n, uint(K)) * R;
        for (uint i = tid; picked + i < (K + 1) * R; i += THREADS) {
            uint row = own * R + i;
            out[picked + i] = row <= position ? int(row) : -1;
        }
    """

/// The key rows each query of a prefill reads, `[S, (budget + 1) * ratio]` int32: those of the
/// `budget` blocks of `ratio` rows that score best among the ones fully in its past, then its
/// own block's up to it, then -1.
///
/// - Parameters:
///   - scores: float32 `[S, blocks]`, none negative.
///   - first: the position of the first query.
func qwen4ExpSelectBlocks(scores: MLXArray, first: Int, budget: Int, ratio: Int) -> MLXArray {
    let (queries, blocks) = (scores.dim(0), scores.dim(1))
    let threads = 128
    return Qwen4ExpPrefillKernels.shared.selectBlocks(
        [scores, MLXArray([UInt32(blocks), UInt32(first)])],
        template: [("K", budget), ("R", ratio), ("THREADS", threads)],
        grid: (threads, queries, 1), threadGroup: (threads, 1, 1),
        outputShapes: [[queries, (budget + 1) * ratio]], outputDTypes: [.int32])[0]
}
