// Copyright © 2026 Apple Inc.
//
// The prefill kernels of Qwen4Exp against the mlx operations they replace.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

final class Qwen4ExpPrefillKernelTests: XCTestCase {

    private func random(_ shape: [Int], scale: Float = 1, dtype: DType = .bfloat16) -> MLXArray {
        (MLXRandom.normal(shape) * scale).asType(dtype)
    }

    /// The largest and the mean difference, relative to the largest and the mean value.
    private func assertClose(
        _ a: MLXArray, _ b: MLXArray, mean: Float, largest: Float,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        let (a, b) = (a.asType(.float32), b.asType(.float32))
        let gap = abs(a - b)
        // A NaN fails both.
        XCTAssertLessThan(
            (gap.mean() / abs(a).mean()).item(Float.self), mean, file: file, line: line)
        XCTAssertLessThan(
            (gap.max() / abs(a).max()).item(Float.self), largest, file: file, line: line)
    }

    func testHyperConnectionPrefillMatchesOperations() {
        MLXRandom.seed(1)
        let (rows, d) = (37, 512)
        for streams in [2, 4] {
            let hyper = random([1, rows, streams * d])
            let x = random([1, rows, d])
            let inject = random([1, rows, streams], scale: 4)
            let weight = random([streams * d])
            XCTAssertTrue(
                qwen4ExpSupportsHyperConnectionPrefill(
                    hyper, normWeight: weight, streams: streams))

            func norm(_ h: MLXArray) -> MLXArray {
                let grouped = h.asType(.float32).reshaped(1, rows, streams, d)
                return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: 1e-6)
                    .reshaped(h.shape) * weight
            }
            let plain = qwen4ExpHyperConnectionPrefillNorm(
                hyper, normWeight: weight, eps: 1e-6, streams: streams)
            assertClose(norm(hyper), plain.normed, mean: 3e-3, largest: 4e-3)

            let step = qwen4ExpHyperConnectionPrefillNorm(
                hyper, injecting: (x, inject), normWeight: weight, eps: 1e-6, streams: streams)
            let scale = 2 * sigmoid(inject.asType(.float32) / Float(streams))
            let updated =
                (hyper.reshaped(1, rows, streams, d).asType(.float32)
                + expandedDimensions(x, axis: 2) * expandedDimensions(scale, axis: 3))
                .reshaped(hyper.shape)
            assertClose(updated, step.hyper, mean: 3e-3, largest: 4e-3)
            assertClose(norm(updated), step.normed, mean: 5e-3, largest: 1e-2)

            let up = random(hyper.shape, scale: 3)
            let mixed = (sigmoid(up.asType(.float32)) * hyper).reshaped(1, rows, streams, d)
                .mean(axis: -2)
            assertClose(
                mixed, qwen4ExpHyperConnectionPrefillMix(up: up, normed: hyper, streams: streams),
                mean: 3e-3, largest: 4e-3)
        }
    }

    /// More blocks than the budget, fewer, and scores that are all equal.
    func testSelectBlocksPicksTheBest() {
        MLXRandom.seed(3)
        let (queries, budget, ratio) = (40, 16, 4)
        for (first, ties) in [(0, false), (30, false), (400, false), (5000, false), (400, true)] {
            let blocks = (first + queries) / ratio
            // Relu leaves many zeros.
            let scores =
                ties
                ? MLXArray.zeros([queries, blocks]) + 0.5
                : maximum(MLXRandom.normal([queries, blocks]) - (first == 5000 ? 2 : 0), 0)
            let rows = qwen4ExpSelectBlocks(
                scores: scores, first: first, budget: budget, ratio: ratio)
            XCTAssertEqual(rows.shape, [queries, (budget + 1) * ratio])
            for query in 0 ..< queries {
                let position = first + query
                let past = (position + 1) / ratio
                let row = scores[query].asArray(Float.self)
                let best = (0 ..< min(past, blocks))
                    .sorted { row[$0] == row[$1] ? $0 < $1 : row[$0] > row[$1] }
                    .prefix(budget).sorted()
                let expected =
                    best.flatMap { b in (0 ..< ratio).map { Int32(b * ratio + $0) } }
                    + (past * ratio ..< position + 1).map(Int32.init)
                let got = rows[query].asArray(Int32.self)
                XCTAssertEqual(Array(got.prefix(expected.count)), expected)
                XCTAssertTrue(got.dropFirst(expected.count).allSatisfy { $0 == -1 })
            }
        }
    }

    /// Whole blocks, a last part of one, and a split inside a block, at its end and at a row
    /// next to the ends.
    func testGatedDeltaPrefillMatchesOperations() {
        MLXRandom.seed(2)
        let (keyHeads, valueHeads) = (2, 4)
        let width = (2 * keyHeads + valueHeads) * 128
        for (rows, split) in [
            (9, nil), (16, nil), (61, nil), (61, 1), (61, 24), (61, 29), (61, 60), (64, 63),
        ] as [(Int, Int?)] {
            let qkv = random([1, rows, width])
            let past = random([1, 3, width])
            let weight = random([width, 4, 1])
            let z = random([1, rows, valueHeads * 128])
            let normWeight = random([128])
            let g = MLXRandom.uniform(low: Float(0.9), high: 1, [1, rows, valueHeads])
            let beta = MLXRandom.uniform(low: Float(0), high: 1, [1, rows, valueHeads])
            let state = random([1, valueHeads, 128, 128], dtype: .float32)
            XCTAssertTrue(
                qwen4ExpSupportsGatedDeltaPrefill(
                    qkv: qkv, convWeight: weight, normWeight: normWeight, keyHeads: keyHeads,
                    valueHeads: valueHeads, keyHeadDim: 128, valueHeadDim: 128))

            let conv = silu(
                conv1d(
                    concatenated([past, qkv], axis: 1).asType(.float32), weight.asType(.float32),
                    groups: width))
            let parts = MLX.split(
                conv, indices: [keyHeads * 128, 2 * keyHeads * 128], axis: -1)
            func unit(_ x: MLXArray) -> MLXArray {
                let x = x.reshaped(1, rows, keyHeads, 128)
                // The kernel's queries and keys are rounded once before the recurrence.
                return x / sqrt((x * x).sum(axis: -1, keepDims: true) + 1e-6)
            }
            let q = (unit(parts[0]) / sqrt(Float(128))).asType(.bfloat16).asType(.float32)
            let k = unit(parts[1]).asType(.bfloat16).asType(.float32)
            let v = parts[2].reshaped(1, rows, valueHeads, 128).asType(.bfloat16)
            func run(_ range: Range<Int>, from state: MLXArray) -> (MLXArray, MLXArray) {
                gatedDeltaOps(
                    q: q[0..., range], k: k[0..., range], v: v[0..., range], g: g[0..., range],
                    beta: beta[0..., range], state: state)
            }
            let (y, last) = run(0 ..< rows, from: state)

            for sigmoidGate in [false, true] {
                let step = qwen4ExpGatedDeltaPrefill(
                    qkv: qkv, z: z, g: g, beta: beta, convState: past, convWeight: weight,
                    state: state, normWeight: normWeight, normEps: 1e-6, sigmoidGate: sigmoidGate,
                    keyHeads: keyHeads, valueHeads: valueHeads, split: split)
                let gate = z.asType(.float32).reshaped(y.shape)
                let out =
                    MLXFast.rmsNorm(y, weight: normWeight.asType(.float32), eps: 1e-6)
                    * (sigmoidGate ? sigmoid(gate) : silu(gate))
                assertClose(
                    out.reshaped(1, rows, valueHeads * 128), step.y, mean: 6e-3, largest: 1e-2)
                assertClose(last, step.state, mean: 1e-3, largest: 2e-3)
                XCTAssertEqual(step.middle == nil, split == nil)
                if let split, let middle = step.middle {
                    assertClose(
                        run(0 ..< split, from: state).1, middle, mean: 1e-3, largest: 2e-3)
                }
            }
        }
    }
}
