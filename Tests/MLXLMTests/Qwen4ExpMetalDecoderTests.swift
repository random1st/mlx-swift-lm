// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Metal
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The Qwen4 Metal decoder against the mlx decode step it replaces, at the released sizes with
/// random weights: the same bits out, at a fraction of the CPU time to encode.
final class Qwen4ExpMetalDecoderTests: XCTestCase {

    /// The released Qwen4-35B-A3B text configuration, cut to four layers (three linear, the
    /// second with a PLE, then a full attention) and a small vocabulary that holds the EOS
    /// token: the n-gram hash multipliers keep `token * multiplier` in int64 only for tokens
    /// of the vocabulary. The n-gram tables are small too: at the released ~10M rows each,
    /// random weights for 16 tables take tens of GB, and the kernels read a row at
    /// `hash % rows` whatever the row count.
    static let configuration = """
        {
          "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 4,
          "layer_types": ["linear_attention", "linear_attention", "linear_attention",
            "full_attention"],
          "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
          "vocab_size": 4096, "rms_norm_eps": 1e-06, "eos_token_id": 4095,
          "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
          "partial_rotary_factor": 0.25, "full_attention_interval": 4,
          "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
          "shared_expert_intermediate_size": 512,
          "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
          "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
          "hc_count": 4, "hc_lowrank": 256,
          "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
          "indexer_compress_ratio": 4, "indexer_budget": 2048,
          "heads_per_ngram": 8, "ngram_size": 3, "ngram_vocab_size_base": 10000,
          "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
          "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2],
          "output_gate_type": "sigmoid", "hidden_act": "silu", "tie_word_embeddings": false
        }
        """

    /// Random bfloat16 weights, 4-bit like a checkpoint except the router, which decodes
    /// unquantized: mlx-lm ships it so, and a router at other bits than the experts is
    /// dequantized on load.
    static func model() throws -> Qwen4ExpModel {
        MLXRandom.seed(7)
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: Data(Self.configuration.utf8))
        let model = Qwen4ExpModel(configuration)
        let parameters = model.parameters().flattened().map { name, value in
            (name, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        try model.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: parameters)),
            verify: [])
        quantize(model: model, groupSize: 64, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        eval(model)
        try model.prepare()
        return model
    }

    /// Equal bit patterns, which `arrayEqual` does not check for zeros and NaNs.
    static func bitEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.dtype == b.dtype, a.size == b.size else { return false }
        let view: DType = a.dtype.size == 4 ? .uint32 : .uint16
        return all(a.view(dtype: view).reshaped(-1) .== b.view(dtype: view).reshaped(-1))
            .item(Bool.self)
    }

    static let linearLayers = [0, 2]
    static let attentionLayer = 3

    static func decoder(
        _ model: Qwen4ExpModel, layers: [Int] = linearLayers, head: Bool = false,
        capacity: Int = 4096
    ) throws -> Qwen4ExpMetalDecoder {
        let inner = model.qwen4ExpModel
        let dimensions = try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16))
        let weights = try layers.map { index -> Qwen4ExpMetalLayerWeights in
            if let linear = inner.metalLinearLayerWeights(index, dtype: .bfloat16) {
                return .linear(linear)
            }
            return .attention(
                try XCTUnwrap(
                    inner.metalAttentionLayerWeights(index, dtype: .bfloat16), "layer \(index)"))
        }
        let headWeights =
            head
            ? try XCTUnwrap(inner.metalHeadWeights(lmHead: model.qwen4ExpLMHead, dtype: .bfloat16))
            : nil
        return try Qwen4ExpMetalDecoder(
            dimensions: dimensions, layers: weights, head: headWeights, capacity: capacity)
    }

    /// Two tokens through linear layers 0 and 2: the streams and both layers' conv and
    /// recurrent states match mlx's bit for bit after each.
    func testLinearLayersMatchMLX_s5d_ac_uc_decode_matches_mlx_ac_layer_bit_exact() throws {
        let model = try Self.model()
        let inner = model.qwen4ExpModel
        let decoder = try Self.decoder(model)
        XCTAssertEqual(decoder.dispatchCount, 10 * Self.linearLayers.count)

        let cache = try model.newCache(parameters: nil)
        for (slot, index) in Self.linearLayers.enumerated() {
            let layerCache = try XCTUnwrap(cache[index] as? MambaCache)
            let conv = (MLXRandom.normal([1, 3, 8192]) * 0.5).asType(.bfloat16)
            let recurrent = MLXRandom.normal([1, 32, 128, 128]) * 0.05
            eval(conv, recurrent)
            layerCache[0] = conv
            layerCache[1] = recurrent
            decoder.setLinearState(slot, conv: conv, recurrent: recurrent)
        }

        for token in 0 ..< 2 {
            let streams = MLXRandom.normal([1, 1, 4 * 2048]).asType(.bfloat16)
            eval(streams)
            var expected = streams
            for index in Self.linearLayers {
                expected = inner.decodeLayer(index, expected, cache: cache[index])
            }
            eval(expected)

            decoder.setStreams(streams)
            try decoder.step()
            XCTAssertTrue(Self.bitEqual(decoder.streams(), expected), "streams, token \(token)")
            for (slot, index) in Self.linearLayers.enumerated() {
                let layerCache = try XCTUnwrap(cache[index] as? MambaCache)
                let state = decoder.linearState(slot)
                XCTAssertTrue(
                    Self.bitEqual(state.conv, try XCTUnwrap(layerCache[0])),
                    "conv state of layer \(index), token \(token)")
                XCTAssertTrue(
                    Self.bitEqual(state.recurrent, try XCTUnwrap(layerCache[1])),
                    "recurrent state of layer \(index), token \(token)")
            }
        }
    }

    static let pleLayer = 1

    /// The whole model, token in and token out: mlx reads a short prompt, the decoder takes
    /// its caches over and decodes greedily, and every step's logits match mlx's bit for
    /// bit, so the tokens do too.
    func testFullStepMatchesMLX_s5d_ac_uc_decode_matches_mlx_ac_step_bit_exact() throws {
        let model = try Self.model()
        let inner = model.qwen4ExpModel
        let layers = [0, 1, 2, 3]
        let decoder = try Self.decoder(model, layers: layers, head: true, capacity: 256)

        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray((0 ..< 12).map { Int32(($0 * 331 + 7) % 4096) }).reshaped(1, 12)
        let promptLogits = model(prompt, cache: cache)[0..., (-1)..., 0...]
        var token = argMax(promptLogits, axis: -1).item(Int.self)
        eval(cache)
        XCTAssertTrue(inner.metalCopyState(into: decoder, cache: cache, layers: layers))
        XCTAssertEqual(decoder.position, 12)

        decoder.setToken(token)
        for step in 0 ..< 6 {
            let logits = model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
            let expected = argMax(logits, axis: -1).item(Int.self)
            try decoder.step()
            XCTAssertTrue(Self.bitEqual(decoder.logits(), logits), "logits, step \(step)")
            XCTAssertEqual(decoder.nextToken(), expected, "token, step \(step)")
            token = expected
        }
    }

    /// The caches after `tokens`, prefilled as Feynt prefills a prompt before its last token.
    static func prefilled(_ model: Qwen4ExpModel, _ tokens: [Int]) throws -> [KVCache] {
        let cache = try model.newCache(parameters: nil)
        _ = try TokenIterator(
            input: LMInput(tokens: MLXArray(tokens.map { Int32($0) })), model: model,
            cache: cache, processor: nil, sampler: ArgMaxSampler(), maxTokens: 0)
        eval(cache.flatMap(\.state))
        return cache
    }

    /// Every array two caches hold, compared bit for bit.
    static func assertSameCaches(
        _ actual: [KVCache], _ expected: [KVCache], file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        for (index, (a, b)) in zip(actual, expected).enumerated() {
            let arrays: [(MLXArray?, MLXArray?)]
            if let a = a as? MambaCache, let b = b as? MambaCache {
                XCTAssertEqual(
                    a.state.count, b.state.count, "layer \(index)", file: file, line: line)
                arrays = zip(a.state, b.state).map { ($0, $1) }
            } else {
                let a = try XCTUnwrap(a as? CacheList, file: file, line: line)
                let b = try XCTUnwrap(b as? CacheList, file: file, line: line)
                XCTAssertEqual(a[0].offset, b[0].offset, "layer \(index)", file: file, line: line)
                XCTAssertEqual(a[1].offset, b[1].offset, "layer \(index)", file: file, line: line)
                let left = a[0].state + a[1].state
                let right = b[0].state + b[1].state
                XCTAssertEqual(left.count, right.count, "layer \(index)", file: file, line: line)
                arrays = zip(left, right).map { ($0, $1) }
            }
            for (slot, (x, y)) in arrays.enumerated() {
                guard let x, let y else {
                    XCTAssertTrue(
                        x == nil && y == nil, "layer \(index) slot \(slot)", file: file, line: line)
                    continue
                }
                XCTAssertEqual(
                    x.shape, y.shape, "layer \(index) slot \(slot)", file: file, line: line)
                XCTAssertTrue(bitEqual(x, y), "layer \(index) slot \(slot)", file: file, line: line)
            }
        }
    }

    /// Greedy generation on the Metal decoder against `TokenIterator` from the same prefilled
    /// caches: the same tokens, and caches that hold the same bits with the last token
    /// forwarded, whether it stops at `maxTokens` or when the caller stops, and when it
    /// outgrows its decoder halfway; mlx then continues from them to the same logits.
    func
        testGreedyGenerationMatchesTokenIterator_s5d_ac_uc_decode_matches_mlx_ac_generate_same_tokens()
        throws
    {
        let model = try Self.model()
        let prompt = (0 ..< 12).map { ($0 * 331 + 7) % 4096 }
        let replyLength = 9

        let reference = try Self.prefilled(model, Array(prompt.dropLast()))
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(prompt.last!)])), model: model,
            cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: replyLength)
        let expected = Array(iterator)
        eval(reference.flatMap(\.state))
        XCTAssertEqual(expected.count, replyLength)

        // Stopped at the limit, then stopped by the caller after outgrowing a 16-token decoder.
        let limited = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
        let growing = try XCTUnwrap(
            Qwen4ExpMetalGreedyDecoder(model: model, capacityBlock: 4, replyRoom: 2, spareRoom: 0))
        for (name, generator, limit) in [
            ("limit", limited, replyLength), ("caller", growing, nil),
        ] as [(String, Qwen4ExpMetalGreedyDecoder, Int?)] {
            let cache = try Self.prefilled(model, Array(prompt.dropLast()))
            var tokens = [Int]()
            XCTAssertTrue(
                try generator.generate(cache: cache, token: prompt.last!, maxTokens: limit) {
                    tokens.append($0)
                    // With a limit the generator stops itself; without one the caller does.
                    return limit != nil || tokens.count < replyLength
                }, name)
            XCTAssertEqual(tokens, expected, name)
            try Self.assertSameCaches(cache, reference)

            let next = MLXArray([Int32(77)]).reshaped(1, 1)
            XCTAssertTrue(
                Self.bitEqual(
                    model(next, cache: cache), model(next, cache: reference.map { $0.copy() })),
                "\(name): mlx continues")
        }
    }

    /// The decoder's depthwise conv against mlx's `conv1d` of the PLE's shape on random rows
    /// at several scales: the same bits on every channel.
    func testDepthwiseConvMatchesMLX() throws {
        let channels = 8192
        let taps = 4
        let dilation = 3
        let rows = (taps - 1) * dilation + 1
        let kernel = Qwen4ExpMetalKernelSpecs.depthwiseConv.mlxKernel()
        var mismatches = 0
        var total = 0
        for trial in 0 ..< 300 {
            let scale: Float = [1, 37, 0.01][trial % 3]
            let x = (MLXRandom.normal([1, rows, channels]) * scale).asType(.bfloat16)
            let w = (MLXRandom.normal([channels, taps, 1]) * 0.5).asType(.bfloat16)
            let expected = conv1d(x, w, stride: 1, padding: 0, dilation: dilation, groups: channels)
            let actual = kernel(
                [x, w],
                template: [("T", DType.bfloat16), ("K", taps), ("DIL", dilation), ("C", channels)],
                grid: (channels, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1, 1, channels]], outputDTypes: [.bfloat16])[0]
            let differ = (expected.view(dtype: .uint16) .!= actual.view(dtype: .uint16))
            mismatches += differ.asType(.int32).sum().item(Int.self)
            total += channels
        }
        XCTAssertEqual(mismatches, 0, "\(mismatches) of \(total) channels differ")
    }

    /// The fused query and key preparation against mlx's RMSNorm and RoPE over enough heads
    /// and positions that a one-ulp difference in the float arithmetic would round a bf16
    /// value differently: a few in 30 000 values do when the two compile it differently.
    /// The decoder's one-pass attention and output gate against mlx's `sdpa_vector` (which
    /// mlx picks for one query and fewer than 1024 keys) and ``outputGate``, over random key
    /// counts and score scales.
    func testAttentionMatchesMLX() throws {
        let trials = 2000
        let heads = 16
        let kvHeads = 2
        let headDim = 256
        let capacity = 1024
        let scale: Float = 1 / 16
        let kernel = Qwen4ExpMetalKernelSpecs.attention.mlxKernel()
        let gateKernel = Qwen4ExpMetalKernelSpecs.outputGate.mlxKernel()
        var mismatches = 0
        var total = 0
        for trial in 0 ..< trials {
            let spread: Float = [1, 3, 0.2][trial % 3]
            let n = trial < 4 ? [1, 31, 33, 1023][trial] : Int.random(in: 1 ..< capacity)
            let queries = (MLXRandom.normal([1, heads, 1, headDim]) * spread).asType(.bfloat16)
            let keys = (MLXRandom.normal([kvHeads, capacity, headDim]) * spread).asType(.bfloat16)
            let values = MLXRandom.normal([kvHeads, capacity, headDim]).asType(.bfloat16)
            let queryGate = (MLXRandom.normal([heads, 2, headDim]) * 3).asType(.bfloat16)
            let attended = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys[.newAxis, 0..., ..<n, 0...],
                values: values[.newAxis, 0..., ..<n, 0...], scale: scale, mask: .none
            ).reshaped(heads * headDim)
            let expected = gateKernel(
                [attended, queryGate], template: [("T", DType.bfloat16), ("D", headDim)],
                grid: (heads * headDim, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[heads * headDim]], outputDTypes: [.bfloat16])[0]
            let out = kernel(
                [
                    queries, keys, values, queryGate, MLXArray([scale]), MLXArray(Int32(n)),
                    MLXArray(Int32(capacity)),
                ],
                template: [
                    ("T", DType.bfloat16), ("D", headDim), ("GQA", heads / kvHeads),
                ],
                grid: (heads * 1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[heads * headDim]], outputDTypes: [.bfloat16])[0]
            mismatches += (out.view(dtype: .uint16) .!= expected.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            total += heads * headDim
        }
        XCTAssertEqual(mismatches, 0, "gated attention values that differ, of \(total)")
    }

    func testAttentionPrepareMatchesMLX() throws {
        let heads = 16
        let kvHeads = 2
        let headDim = 256
        let rotary = 64
        let indexerDim = 128
        let capacity = 4096
        let eps: Float = 1e-6
        let ropeBase: Float = 10_000_000
        let kernel = Qwen4ExpMetalKernelSpecs.attentionPrepare.mlxKernel()
        var mismatches = [0, 0, 0]
        var total = 0
        for trial in 0 ..< 1000 {
            let scale: Float = [1, 9, 0.05][trial % 3]
            let position = Int.random(in: 0 ..< capacity)
            let queryGate = (MLXRandom.normal([heads, 2, headDim]) * scale).asType(.bfloat16)
            let key = (MLXRandom.normal([kvHeads, headDim]) * scale).asType(.bfloat16)
            let value = MLXRandom.normal([kvHeads, headDim]).asType(.bfloat16)
            let indexerKey = MLXRandom.normal([indexerDim]).asType(.bfloat16)
            let queryWeight = (1 + MLXRandom.normal([headDim]) * 0.2).asType(.bfloat16)
            let keyWeight = (1 + MLXRandom.normal([headDim]) * 0.2).asType(.bfloat16)
            let params = MLXArray([eps, log2f(ropeBase)])

            func expected(_ x: MLXArray, _ weight: MLXArray, rows: Int) -> MLXArray {
                let normed = MLXFast.rmsNorm(x, weight: weight, eps: eps)
                return MLXFast.RoPE(
                    normed.reshaped(1, rows, 1, headDim), dimensions: rotary, traditional: false,
                    base: ropeBase, scale: 1, offset: position
                ).reshaped(rows, headDim)
            }
            let expectedQueries = expected(queryGate[0..., 0, 0...], queryWeight, rows: heads)
            let expectedKey = expected(key, keyWeight, rows: kvHeads)

            let outputs = kernel(
                [
                    queryGate, key, value, indexerKey, queryWeight, keyWeight, params,
                    MLXArray(Int32(position)), MLXArray(Int32(capacity)),
                ],
                template: [
                    ("T", DType.bfloat16), ("H", heads), ("KVH", kvHeads), ("D", headDim),
                    ("HALF", rotary / 2), ("IDK", indexerDim),
                ],
                grid: ((heads + kvHeads) * headDim / 4, 1, 1), threadGroup: (headDim / 4, 1, 1),
                outputShapes: [
                    [heads, headDim], [kvHeads, capacity, headDim], [kvHeads, capacity, headDim],
                    [capacity, indexerDim],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            func differ(_ a: MLXArray, _ b: MLXArray) -> Int {
                (a.view(dtype: .uint16) .!= b.view(dtype: .uint16)).asType(.int32).sum()
                    .item(Int.self)
            }
            mismatches[0] += differ(outputs[0], expectedQueries)
            mismatches[1] += differ(outputs[1][0..., position, 0...], expectedKey)
            mismatches[2] +=
                differ(outputs[2][0..., position, 0...], value)
                + differ(outputs[3][position, 0...], indexerKey)
            total += (heads + kvHeads) * headDim
        }
        XCTAssertEqual(
            mismatches, [0, 0, 0],
            "query, key and copied values that differ, of \(total) normed values")
    }

    /// A weight is wrapped without a copy only where the kernels can read it four elements
    /// at a time: a view one element into an allocation is not, one four elements in is.
    func testWrapRejectsAMisalignedView() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for dtype in [DType.bfloat16, .float32, .uint32] {
            let whole = MLXArray.zeros([64], dtype: dtype)
            let odd = whole[1...]
            let even = whole[4...]
            eval(whole, odd, even)
            XCTAssertNotNil(device.qwen4ExpWrap(whole), "\(dtype)")
            XCTAssertNil(device.qwen4ExpWrap(odd), "\(dtype)")
            XCTAssertNotNil(device.qwen4ExpWrap(even), "\(dtype)")
        }
    }

    /// The decoder's two-pass argmax against mlx's over the released vocabulary: random
    /// logits, the maximum repeated in two chunks (the first wins), and NaNs (the first NaN
    /// wins, as mlx ranks them).
    func testArgmaxMatchesMLX() throws {
        let n = 248_320
        let chunk = 1024
        let chunks = (n + chunk - 1) / chunk
        let partial = Qwen4ExpMetalKernelSpecs.argmaxPartial.mlxKernel()
        let final = Qwen4ExpMetalKernelSpecs.argmaxFinal.mlxKernel()
        func metalArgmax(_ logits: MLXArray) -> Int {
            let parts = partial(
                [logits], template: [("T", DType.bfloat16), ("N", n), ("CHUNK", chunk)],
                grid: (256 * chunks, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[chunks], [chunks]], outputDTypes: [.float32, .uint32])
            return final(
                [parts[0], parts[1]], template: [("G", chunks)], grid: (1024, 1, 1),
                threadGroup: (1024, 1, 1), outputShapes: [[1]], outputDTypes: [.int32])[0]
                .item(Int.self)
        }
        for trial in 0 ..< 40 {
            var values = (MLXRandom.normal([n]) * 4).asType(.bfloat16).asArray(Float.self)
            switch trial % 4 {
            case 1:
                // The same maximum in two chunks, the later one first in index order of chunks.
                let top = (values.max() ?? 0) + 8
                values[200_000 + trial] = top
                values[1_500 + trial] = top
            case 2:
                values[90_000 + trial] = .nan
                values[12_000 + trial] = .nan
            case 3:
                let top = (values.max() ?? 0) + 8
                values[5 + trial] = top
                values[6 + trial] = top
            default: break
            }
            let logits = MLXArray(values).asType(.bfloat16)
            XCTAssertEqual(
                metalArgmax(logits), argMax(logits, axis: -1).item(Int.self), "trial \(trial)")
        }
    }

    /// Three tokens through PLE layer 1, the second the EOS token: the streams, the deltanet
    /// states and the PLE's conv state and n-gram context match mlx's bit for bit after each.
    func testPLELayerMatchesMLX_s5d_ac_uc_decode_matches_mlx_ac_layer_bit_exact() throws {
        let model = try Self.model()
        let inner = model.qwen4ExpModel
        let decoder = try Self.decoder(model, layers: [Self.pleLayer])
        XCTAssertEqual(decoder.dispatchCount, 10 + 14)

        let eos: Int32 = 4095
        let cache = try model.newCache(parameters: nil)
        let layerCache = try XCTUnwrap(cache[Self.pleLayer] as? MambaCache)
        let conv = (MLXRandom.normal([1, 3, 8192]) * 0.5).asType(.bfloat16)
        let recurrent = MLXRandom.normal([1, 32, 128, 128]) * 0.05
        let pleConv = (MLXRandom.normal([1, 9, 8192]) * 0.5).asType(.bfloat16)
        let context = MLXArray([Int32(5) ^ eos, Int32(901) ^ eos]).reshaped(1, 2)
        eval(conv, recurrent, pleConv, context)
        layerCache[0] = conv
        layerCache[1] = recurrent
        layerCache[2] = pleConv
        layerCache[3] = context
        decoder.setLinearState(0, conv: conv, recurrent: recurrent)
        decoder.setPLEState(0, conv: pleConv, context: context)

        for (step, token) in [17, Int(eos), 3001].enumerated() {
            let streams = MLXRandom.normal([1, 1, 4 * 2048]).asType(.bfloat16)
            eval(streams)
            let expected = inner.decodeLayer(
                Self.pleLayer, streams, cache: layerCache, token: token)
            eval(expected)

            decoder.setStreams(streams)
            decoder.setToken(token)
            try decoder.step()
            XCTAssertTrue(Self.bitEqual(decoder.streams(), expected), "streams, token \(step)")
            let state = decoder.linearState(0)
            XCTAssertTrue(
                Self.bitEqual(state.conv, try XCTUnwrap(layerCache[0])), "conv, token \(step)")
            XCTAssertTrue(
                Self.bitEqual(state.recurrent, try XCTUnwrap(layerCache[1])),
                "recurrent, token \(step)")
            let ple = decoder.pleState(0)
            XCTAssertTrue(
                Self.bitEqual(ple.conv, try XCTUnwrap(layerCache[2])), "PLE conv, token \(step)")
            XCTAssertEqual(
                ple.context.asArray(Int32.self), try XCTUnwrap(layerCache[3]).asArray(Int32.self),
                "n-gram context, token \(step)")
        }
    }

    /// The GPU time of a layer in steady state: many steps back to back, the Metal decoder's
    /// against mlx's decode of the same layers, in ABBA order. Off unless `QWEN4_METAL_BENCH`.
    func testLinearLayerGPUTime() throws {
        guard ProcessInfo.processInfo.environment["QWEN4_METAL_BENCH"] != nil else {
            throw XCTSkip("set QWEN4_METAL_BENCH to time the Metal decoder against mlx")
        }
        let model = try Self.model()
        let inner = model.qwen4ExpModel
        let decoder = try Self.decoder(model)
        let cache = try model.newCache(parameters: nil)
        let streams = MLXRandom.normal([1, 1, 4 * 2048]).asType(.bfloat16)
        eval(streams)
        decoder.setStreams(streams)
        let steps = 200
        let layers = Double(Self.linearLayers.count)

        func metal() throws -> Double {
            let start = Date()
            var pending = Qwen4ExpMetalCommands()
            for _ in 0 ..< steps {
                let commands = try XCTUnwrap(decoder.queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(
                    commands.makeComputeCommandEncoder(dispatchType: .serial))
                decoder.encodeStep(encoder)
                encoder.endEncoding()
                commands.commit()
                try pending.enqueue(commands)
            }
            try pending.wait()
            return Date().timeIntervalSince(start) * 1e6 / Double(steps) / layers
        }
        func mlx() -> Double {
            var h = streams
            let start = Date()
            for step in 0 ..< steps {
                for index in Self.linearLayers {
                    h = inner.decodeLayer(index, h, cache: cache[index])
                }
                if step % 2 == 1 { asyncEval(h) }
            }
            eval(h)
            return Date().timeIntervalSince(start) * 1e6 / Double(steps) / layers
        }
        _ = try metal()
        _ = mlx()
        var results = [String]()
        for name in ["metal", "mlx", "mlx", "metal"] {
            let us = name == "metal" ? try metal() : mlx()
            results.append(String(format: "%@ %.1f", name, us))
        }
        print("qwen4-metal: us a layer, steady state: " + results.joined(separator: ", "))
    }

    /// Encoding a layer's dispatches costs the CPU under 30 us; mlx's graph build and encode
    /// of the same layer is about 190 us.
    func testLinearLayerEncodeTime_s5d_ac_uc_decode_faster_ac_cpu_encode() throws {
        let model = try Self.model()
        let decoder = try Self.decoder(model)
        var best = (cpu: Double.infinity, gpu: Double.infinity)
        for _ in 0 ..< 20 {
            let commands = try XCTUnwrap(decoder.queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commands.makeComputeCommandEncoder(dispatchType: .serial))
            let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            decoder.encodeStep(encoder)
            let cpu = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e3
            encoder.endEncoding()
            commands.commit()
            try Qwen4ExpMetalCommands.finish(commands)
            let gpu = (commands.gpuEndTime - commands.gpuStartTime) * 1e6
            best = (min(best.cpu, cpu), min(best.gpu, gpu))
        }
        let layers = Double(Self.linearLayers.count)
        print(
            String(
                format: "qwen4-metal: encode %.2f us a layer (CPU), GPU %.1f us a layer",
                best.cpu / layers, best.gpu / layers))
        XCTAssertLessThan(best.cpu / layers, 30)
    }

    // MARK: Attention

    /// The attention layer after `prefill` tokens, then `steps` tokens through it on mlx and
    /// on Metal: the streams match bit for bit after each, and the caches at the end.
    func attentionMatchesMLX(prefill: Int, steps: Int) throws {
        let model = try Self.model()
        let inner = model.qwen4ExpModel
        let decoder = try Self.decoder(model, layers: [Self.attentionLayer])
        let cache = try model.newCache(parameters: nil)
        let layerCache = cache[Self.attentionLayer]

        let prompt = (MLXRandom.normal([1, prefill, 4 * 2048]) * 0.5).asType(.bfloat16)
        eval(inner.decodeLayer(Self.attentionLayer, prompt, cache: layerCache))
        let state = try XCTUnwrap(inner.metalAttentionState(layerCache))
        decoder.setAttentionState(
            0, keys: state.keys, values: state.values, indexerKeys: state.indexerKeys,
            pooled: state.pooled)
        XCTAssertEqual(decoder.position, prefill)

        for step in 0 ..< steps {
            let streams = (MLXRandom.normal([1, 1, 4 * 2048]) * 0.5).asType(.bfloat16)
            eval(streams)
            let expected = inner.decodeLayer(Self.attentionLayer, streams, cache: layerCache)
            eval(expected)
            decoder.setStreams(streams)
            try decoder.step()
            XCTAssertTrue(
                Self.bitEqual(decoder.streams(), expected),
                "streams after \(prefill + step + 1) tokens")
        }

        let mlx = try XCTUnwrap(inner.metalAttentionState(layerCache))
        let metal = decoder.attentionState(0)
        XCTAssertTrue(Self.bitEqual(metal.keys, mlx.keys), "keys")
        XCTAssertTrue(Self.bitEqual(metal.values, mlx.values), "values")
        XCTAssertTrue(Self.bitEqual(metal.indexerKeys, mlx.indexerKeys), "indexer keys")
        XCTAssertEqual(metal.pooled?.shape, mlx.pooled?.shape, "pooled blocks")
        if let a = metal.pooled, let b = mlx.pooled {
            XCTAssertTrue(Self.bitEqual(a, b), "pooled blocks")
        }
    }

    /// Every key while they fit the budget: one pass up to 1023 keys, two passes of 64
    /// blocks at 1024 and of 128 after.
    func testAttentionLayerMatchesMLX_s5d_ac_uc_decode_matches_mlx_ac_layer_bit_exact() throws {
        try attentionMatchesMLX(prefill: 1020, steps: 6)
    }

    /// Across the indexer budget: two passes up to 2048 keys, then QSA, which pools the 512
    /// blocks of the past at 2049 and one more at 2052.
    func testAttentionLayerCrossesIntoQSA_s5d_ac_uc_decode_matches_mlx_ac_layer_bit_exact()
        throws
    {
        try attentionMatchesMLX(prefill: 2045, steps: 8)
    }

    /// QSA after a prompt over the budget: the blocks mlx pooled come in with the caches.
    func testAttentionLayerQSAMatchesMLX_s5d_ac_uc_decode_matches_mlx_ac_layer_bit_exact() throws {
        try attentionMatchesMLX(prefill: 2601, steps: 5)
    }

    /// The block top-k gives mlx's `argPartition` tail, in order, ties and zeros included.
    func testBlockTopKMatchesArgPartition() throws {
        MLXRandom.seed(3)
        for (blocks, levels) in [(512, 0), (600, 0), (2049, 7), (5000, 0), (16384, 3), (16384, 0)] {
            var scores = MLXRandom.uniform(0 ..< 1, [blocks]).asArray(Float.self)
            if levels > 0 {
                scores = scores.map { ($0 * Float(levels)).rounded(.down) }
            }
            scores[blocks / 3] = -0.0
            let expected = argPartition(
                MLXArray(scores).reshaped(1, -1), kth: blocks - 512, axis: -1)[
                    0, (blocks - 512)...
                ].asArray(UInt32.self)
            let got = try Qwen4ExpMetalDecoder.blockTopK(scores, picks: 512)
            XCTAssertEqual(got, expected, "\(blocks) blocks, \(levels) levels")
        }
    }
}
