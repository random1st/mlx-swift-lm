// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Metal
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Greedy decode steps of a Qwen4 MoE with random 4-bit weights and the first few layers of a
/// real configuration, timed the way `TokenIterator` pipelines them.
///
/// Off by default. `QWEN4_BENCH_CONFIG` names a model's `config.json`; `QWEN4_BENCH_LAYERS`
/// takes a comma list of layer counts (default `4,8`), so the slope gives the cost of four
/// layers and the intercept the embedding, head and sampling.
final class Qwen4ExpDecodeBenchmark: XCTestCase {

    func testDecodeStep() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["QWEN4_BENCH_CONFIG"] else {
            throw XCTSkip("set QWEN4_BENCH_CONFIG to a Qwen4 config.json")
        }
        let counts = (environment["QWEN4_BENCH_LAYERS"] ?? "4,8").split(separator: ",")
            .compactMap { Int($0) }
        let steps = Int(environment["QWEN4_BENCH_STEPS"] ?? "") ?? 200
        let context = Int(environment["QWEN4_BENCH_CONTEXT"] ?? "") ?? 512
        var results = [(Int, Double)]()
        var metal = [(Int, Double)]()
        let withMetal = environment["QWEN4_BENCH_METAL"] != nil
        for layers in counts {
            let model = try Self.model(config: URL(fileURLWithPath: path), layers: layers)
            // ABBA when the Metal decoder runs too: mlx, metal, metal, mlx.
            var mlxTimes = [try Self.decodeMilliseconds(model, context: context, steps: steps)]
            if withMetal {
                var metalTimes = [Double]()
                for _ in 0 ..< 2 {
                    let (pipelined, synced) = try Self.metalMilliseconds(
                        model, layers: layers, context: context, steps: steps)
                    metalTimes.append(pipelined)
                    print(
                        String(
                            format:
                                "qwen4-bench: metal %d layers, %.3f ms a step queued, %.3f waiting on each",
                            layers, pipelined, synced))
                }
                mlxTimes.append(try Self.decodeMilliseconds(model, context: context, steps: steps))
                metal.append((layers, metalTimes.min()!))
            }
            for ms in mlxTimes {
                print(String(format: "qwen4-bench: mlx %d layers, %.3f ms a step", layers, ms))
            }
            results.append((layers, mlxTimes.min()!))
        }
        Self.extrapolate(results, "mlx")
        Self.extrapolate(metal, "metal")
    }

    /// The cost of a layer from the slope between the first and last layer counts, and the
    /// 40-layer step it gives.
    static func extrapolate(_ results: [(Int, Double)], _ label: String) {
        guard results.count >= 2 else { return }
        let (l0, t0) = results[0]
        let (l1, t1) = results[results.count - 1]
        let perLayer = (t1 - t0) / Double(l1 - l0)
        let fixed = t0 - perLayer * Double(l0)
        print(
            String(
                format:
                    "qwen4-bench: %@ %.1f us a layer, %.3f ms fixed, 40 layers %.2f ms = %.1f tok/s",
                label, perLayer * 1000, fixed, fixed + 40 * perLayer, 1000 / (fixed + 40 * perLayer)
            ))
    }

    /// The Metal decoder's step on the same model after the same prompt: queued back to back,
    /// each token fed to the next step on the GPU, and waiting on every step.
    static func metalMilliseconds(_ model: Qwen4ExpModel, layers: Int, context: Int, steps: Int)
        throws -> (queued: Double, waiting: Double)
    {
        let inner = model.qwen4ExpModel
        let indices = Array(0 ..< layers)
        let weights = try indices.map { index -> Qwen4ExpMetalLayerWeights in
            if let linear = inner.metalLinearLayerWeights(index, dtype: .bfloat16) {
                return .linear(linear)
            }
            return .attention(
                try XCTUnwrap(
                    inner.metalAttentionLayerWeights(index, dtype: .bfloat16), "layer \(index)"))
        }
        let decoder = try Qwen4ExpMetalDecoder(
            dimensions: try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16)), layers: weights,
            head: try XCTUnwrap(
                inner.metalHeadWeights(lmHead: model.qwen4ExpLMHead, dtype: .bfloat16)),
            capacity: (context + 2 * steps + 64 + 3) / 4 * 4)
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray((0 ..< context).map { Int32($0 * 7919 % 50000) }).reshaped(1, -1)
        let logits = model(LMInput.Text(tokens: prompt), cache: cache, state: nil).logits
        let token = argMax(logits[0, -1], axis: -1).item(Int.self)
        eval(cache)
        XCTAssertTrue(inner.metalCopyState(into: decoder, cache: cache, layers: indices))
        decoder.setToken(token)
        for _ in 0 ..< 10 { try decoder.step() }

        var start = Date()
        var encodeCPU: UInt64 = 0
        var commands = Qwen4ExpMetalCommands()
        for _ in 0 ..< steps {
            let cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            try commands.enqueue(decoder.submit())
            encodeCPU += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu
        }
        try commands.wait()
        let queued = Date().timeIntervalSince(start) * 1000 / Double(steps)
        print(
            String(
                format: "qwen4-bench: metal encode %.1f us a step on the CPU",
                Double(encodeCPU) / 1e3 / Double(steps)))
        start = Date()
        for _ in 0 ..< steps { try decoder.step() }
        let waiting = Date().timeIntervalSince(start) * 1000 / Double(steps)
        if ProcessInfo.processInfo.environment["QWEN4_BENCH_PROFILE"] != nil {
            try profile(decoder)
        }
        return (queued, waiting)
    }

    /// Each dispatch's GPU time, in an encoder of its own, the median of 21 steps: the step
    /// in order, then the kernels by total time.
    static func profile(_ decoder: Qwen4ExpMetalDecoder) throws {
        var runs = [[(name: String, seconds: Double)]]()
        for _ in 0 ..< 21 { runs.append(try decoder.profileStep()) }
        let count = runs[0].count
        let median = (0 ..< count).map { index -> (String, Double) in
            let times = runs.map { $0[index].seconds }.sorted()
            return (runs[0][index].name, times[times.count / 2])
        }
        for (index, (name, seconds)) in median.enumerated() {
            print(String(format: "qwen4-profile: %4d %8.1f us %@", index, seconds * 1e6, name))
        }
        var totals = [String: (Double, Int)]()
        for (name, seconds) in median {
            let total = totals[name] ?? (0, 0)
            totals[name] = (total.0 + seconds, total.1 + 1)
        }
        let sum = median.reduce(0) { $0 + $1.1 }
        print(String(format: "qwen4-profile: %d dispatches, %.1f us in all", count, sum * 1e6))
        for (name, (seconds, n)) in totals.sorted(by: { $0.value.0 > $1.value.0 }) {
            print(
                String(
                    format: "qwen4-profile: total %8.1f us %5.1f%% x%d %@", seconds * 1e6,
                    100 * seconds / sum, n, name))
        }
    }

    static func model(config: URL, layers: Int) throws -> Qwen4ExpModel {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: config)) as? [String: Any])
        root["quantization"] = nil
        root["quantization_config"] = nil
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        text["num_hidden_layers"] = layers
        if let types = text["layer_types"] as? [String] {
            text["layer_types"] = Array(types.prefix(layers))
        }
        // One row of each n-gram table is read per token: small tables time the same, and
        // random ones at the released ~10M rows each take tens of GB.
        text["ngram_vocab_size_base"] = 10000
        root["text_config"] = text
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
        let model = Qwen4ExpModel(configuration)
        // Random weights in bfloat16, as a checkpoint stores them, then 4-bit like it.
        let parameters = model.parameters().flattened().map { name, value in
            (name, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        try model.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: parameters)),
            verify: [])
        // The router decodes unquantized, as the checkpoint's 8-bit router is dequantized on load.
        quantize(model: model, groupSize: 64, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        eval(model)
        try model.prepare()
        return model
    }

    static func decodeMilliseconds(_ model: Qwen4ExpModel, context: Int, steps: Int) throws
        -> Double
    {
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray((0 ..< context).map { Int32($0 * 7919 % 50000) }).reshaped(1, -1)
        func next(_ tokens: MLXArray) -> MLXArray {
            let logits = model(LMInput.Text(tokens: tokens), cache: cache, state: nil).logits
            return argMax(logits[0, -1], axis: -1).reshaped(1, 1)
        }
        var pending = next(prompt)
        eval(pending)
        for _ in 0 ..< 10 {
            pending = next(pending)
            eval(pending)
        }
        pending = next(pending)
        asyncEval(pending)
        if let marker = ProcessInfo.processInfo.environment["QWEN4_BENCH_MARKER"] {
            // A profiler attaches to this process once the file names it.
            try "\(getpid())".write(toFile: marker, atomically: true, encoding: .utf8)
        }
        let start = Date()
        var building: TimeInterval = 0
        var buildingCPU: UInt64 = 0
        for _ in 0 ..< steps {
            let built = Date()
            let cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            let following = next(pending)
            asyncEval(following)
            buildingCPU += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu
            building += Date().timeIntervalSince(built)
            _ = pending.item(Int32.self)
            pending = following
        }
        print(
            String(
                format:
                    "qwen4-bench: graph build + asyncEval %.3f ms a step, %.3f ms of it on the CPU",
                building * 1000 / Double(steps), Double(buildingCPU) / 1e6 / Double(steps)))
        _ = pending.item(Int32.self)
        return Date().timeIntervalSince(start) * 1000 / Double(steps)
    }
}
