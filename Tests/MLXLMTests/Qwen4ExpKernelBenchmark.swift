// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// The decode kernels of a Qwen4 MoE layer one by one, each as a dependent chain over distinct
/// random 4-bit weights, so the time a call takes and the bandwidth it reaches come without a
/// profiler's command-buffer overhead. Off unless `QWEN4_KERNEL_BENCH` is set.
final class Qwen4ExpKernelBenchmark: XCTestCase {

    private static let hidden = 2048
    private static let dtype = DType.bfloat16

    private static func quantized(_ rows: Int, _ columns: Int) -> QuantizedLinear {
        let weight = (MLXRandom.normal([rows, columns]) * 0.02).asType(dtype)
        let layer = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        eval(layer)
        return layer
    }

    private static func bytes(_ layer: QuantizedLinear) -> Int {
        layer.weight.nbytes + layer.scales.nbytes + (layer.biases?.nbytes ?? 0)
    }

    /// The best of a few runs of `calls` chained calls, in microseconds per call.
    private static func time(calls: Int, runs: Int = 7, _ chain: () -> MLXArray) -> Double {
        var best = Double.infinity
        for _ in 0 ..< runs {
            let out = chain()
            let start = Date()
            eval(out)
            best = min(best, Date().timeIntervalSince(start))
        }
        return best * 1e6 / Double(calls)
    }

    private static func report(_ name: String, us: Double, bytes: Int) {
        print(
            String(
                format: "qwen4-kernel: %-28@ %8.1f us  %6.1f MB  %6.1f GB/s", name, us,
                Double(bytes) / 1e6, Double(bytes) / us / 1e3))
    }

    func testKernels() throws {
        guard ProcessInfo.processInfo.environment["QWEN4_KERNEL_BENCH"] != nil else {
            throw XCTSkip("set QWEN4_KERNEL_BENCH to time the Qwen4 decode kernels")
        }
        let layers = 30
        let d = Self.hidden

        // A dependent chain of tiny ops: the cost of one dispatch and its barrier.
        do {
            let x = MLXRandom.normal([d]).asType(Self.dtype)
            eval(x)
            let us = Self.time(calls: 1000) {
                var y = x
                for _ in 0 ..< 1000 { y = y + 1 }
                return y
            }
            Self.report("tiny dependent op", us: us, bytes: 0)
        }

        // The linear-attention projections: stock mlx qmv.
        let inProj = (0 ..< layers).map { _ in Self.quantized(12352, d) }
        let outProj = (0 ..< layers).map { _ in Self.quantized(d, 4096) }
        let x0 = MLXRandom.normal([1, 1, d]).asType(Self.dtype)
        eval(x0)
        let inUs = Self.time(calls: layers) {
            var x = x0
            for layer in inProj { x = layer(x)[.ellipsis, ..<d] }
            return x
        }
        Self.report("qmv in-proj 2048->12352", us: inUs, bytes: Self.bytes(inProj[0]))
        let pairUs = Self.time(calls: layers) {
            var x = x0
            for (a, b) in zip(inProj, outProj) { x = b(a(x)[.ellipsis, ..<4096]) }
            return x
        }
        Self.report("qmv out-proj 4096->2048", us: pairUs - inUs, bytes: Self.bytes(outProj[0]))

        // The fused Gated DeltaNet step.
        let convDim = 8192
        let states = (0 ..< layers).map { _ in
            MLXRandom.normal([1, 32, 128, 128]) * 0.01
        }
        let qkv = MLXRandom.normal([1, 1, convDim]).asType(Self.dtype)
        let z0 = MLXRandom.normal([1, 1, 4096]).asType(Self.dtype)
        let ba = MLXRandom.normal([1, 1, 32]).asType(Self.dtype)
        let convState = (MLXRandom.normal([1, 3, convDim]) * 0.1).asType(Self.dtype)
        let convWeight = (MLXRandom.normal([convDim, 4, 1]) * 0.1).asType(Self.dtype)
        let aLog = MLXRandom.normal([32]).asType(Self.dtype)
        let dtBias = MLXRandom.normal([32]).asType(Self.dtype)
        let normWeight = MLXArray.ones([128]).asType(Self.dtype)
        eval(states, qkv, z0, ba, convState, convWeight, aLog, dtBias, normWeight)
        let gdnUs = Self.time(calls: layers) {
            var z = z0
            for state in states {
                z =
                    qwen4ExpGatedDeltaNet(
                        qkv: qkv, z: z, b: ba, a: ba, convState: convState, convWeight: convWeight,
                        aLog: aLog, dtBias: dtBias, state: state, normWeight: normWeight,
                        keyHeads: 16, valueHeads: 32, keyHeadDim: 128, valueHeadDim: 128,
                        normEps: 1e-6
                    ).y
            }
            return z
        }
        Self.report("gated deltanet step", us: gdnUs, bytes: 2 * states[0].nbytes)

        // The MoE decode kernels: 8 of 16 experts per layer, so each call reads distinct
        // memory as 8 of 256 do; the shared expert and its gate too.
        let experts = 16
        let moe = try (0 ..< layers).map { _ -> Qwen4ExpMoEDecodeWeights in
            func switched(_ out: Int, _ input: Int) -> SwitchLinear {
                let weight = (MLXRandom.normal([experts, out, input]) * 0.02).asType(Self.dtype)
                let layer = QuantizedSwitchLinear(
                    SwitchLinear(
                        inputDims: input, outputDims: out, numExperts: experts, weight: weight),
                    groupSize: 64, bits: 4)
                eval(layer)
                return layer
            }
            return try XCTUnwrap(
                Qwen4ExpMoEDecodeWeights(
                    gate: switched(512, d), up: switched(512, d), down: switched(d, 512),
                    sharedGate: Self.quantized(512, d), sharedUp: Self.quantized(512, d),
                    sharedDown: Self.quantized(d, 512), sharedExpertGate: Self.quantized(1, d),
                    dtype: Self.dtype))
        }
        let indices = (0 ..< layers).map { i in
            MLXArray((0 ..< 8).map { UInt32(($0 * 2 + i) % experts) }).reshaped(1, 1, 8)
        }
        let topLogits = MLXRandom.normal([1, 1, 8])
        let hyper0 = MLXRandom.normal([1, 1, 4 * d]).asType(Self.dtype)
        let inject = MLXRandom.normal([1, 1, 4]).asType(Self.dtype)
        eval(indices, topLogits, hyper0, inject)
        let routedBytes =
            8 * 3 * (512 * d / 2 + 512 * d / 64 * 4) + 3 * (512 * d / 2 + 512 * d / 64 * 4)
        let moeUs = Self.time(calls: layers) {
            var hyper = hyper0
            for (weights, routes) in zip(moe, indices) {
                hyper = qwen4ExpMoEDecode(
                    hyper[.ellipsis, ..<d], indices: routes, logits: topLogits,
                    weights: weights, hyper: hyper, inject: inject, streams: 4)
            }
            return hyper
        }
        Self.report("moe experts up+down", us: moeUs, bytes: routedBytes)

        // The router logits kernel.
        let routers = (0 ..< layers).map { _ in
            (MLXRandom.normal([256, d]) * 0.02).asType(Self.dtype)
        }
        eval(routers)
        let routerUs = Self.time(calls: layers) {
            var x = x0
            for weight in routers {
                let logits = qwen4ExpRouterLogits(x, weight: weight)
                x = x + logits[.ellipsis, ..<1].asType(Self.dtype)
            }
            return x
        }
        Self.report("router logits (+1 add)", us: routerUs, bytes: routers[0].nbytes)

        // Router logits, then the fused top-8 of 256: two extra tiny ops close the chain.
        let routerTopKUs = Self.time(calls: layers) {
            var x = x0
            for weight in routers {
                let logits = qwen4ExpRouterLogits(x, weight: weight)
                let (_, scores) = fusedRouterTopK(
                    selection: logits, values: logits, k: 8, normalize: false,
                    order: .descending)
                x = x + scores[.ellipsis, ..<1].asType(Self.dtype)
            }
            return x
        }
        Self.report("router + top-k (+2 tiny)", us: routerTopKUs, bytes: routers[0].nbytes)

        // A hyper-connection step: inject the block output, then mix the four streams down.
        let mixDown = (0 ..< layers).map { _ in Self.quantized(256 + 4, 4 * d) }
        let mixUp = (0 ..< layers).map { _ in Self.quantized(4 * d, 256) }
        let hcNorm = MLXArray.ones([4 * d]).asType(Self.dtype)
        let y0 = MLXRandom.normal([1, 1, d]).asType(Self.dtype)
        eval(hcNorm, y0)
        XCTAssertTrue(
            qwen4ExpSupportsHyperConnectionStep(
                hyper0, injecting: y0, inject: inject, normWeight: hcNorm, down: mixDown[0],
                up: mixUp[0], streams: 4, lowrank: 256))
        let hcUs = Self.time(calls: layers) {
            var hyper = hyper0
            for (down, up) in zip(mixDown, mixUp) {
                let step = qwen4ExpHyperConnectionStep(
                    hyper, injecting: y0, inject: inject, normWeight: hcNorm, eps: 1e-6,
                    down: down, up: up, streams: 4, lowrank: 256)
                hyper = step.hyper
            }
            return hyper
        }
        Self.report(
            "hyper-connection step", us: hcUs, bytes: Self.bytes(mixDown[0]) + Self.bytes(mixUp[0]))

        // The lm_head.
        let head = Self.quantized(248_320, d)
        let headUs = Self.time(calls: 4, runs: 5) {
            var x = x0
            for _ in 0 ..< 4 { x = head(x)[.ellipsis, ..<d] }
            return x
        }
        Self.report("qmv lm_head 2048->248320", us: headUs, bytes: Self.bytes(head))
    }
}
