import Foundation
import MLX
import MLXNN
import Metal
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// A PEFT LoRA on the full-attention projections, decoded on Metal against mlx: the adapter
/// changes the reply, and the Metal decoder, one position a step and in pairs, writes the
/// reply mlx writes. The LoRA's matmuls reduce in another order than mlx's, so the check is
/// the greedy tokens, not the bits.
final class Qwen4ExpMetalLoRATests: XCTestCase {

    static let rank = 8

    /// Random adapters of rank 8 on q, k, v and o of the attention layer, at scale 2 as
    /// the Qwen4 pi adapter (alpha 64, rank 32).
    static func install(on model: Qwen4ExpModel) throws {
        MLXRandom.seed(11)
        let layer = Qwen4ExpMetalDecoderTests.attentionLayer
        for (projection, input, output) in [
            ("q_proj", 2048, 8192), ("k_proj", 2048, 512), ("v_proj", 2048, 512),
            ("o_proj", 4096, 2048),
        ] {
            let a = (MLXRandom.normal([rank, input]) / Float(input).squareRoot())
                .asType(.bfloat16)
            let b = (MLXRandom.normal([output, rank]) * 0.1).asType(.bfloat16)
            eval(a, b)
            try model.installAttentionLoRA(
                layer: layer, projection: projection, a: a, b: b, scale: 2)
        }
    }

    static func reference(_ model: Qwen4ExpModel, prompt: [Int], length: Int) throws -> [Int] {
        let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(prompt.last!)])), model: model,
            cache: cache, processor: nil, sampler: ArgMaxSampler(), maxTokens: length)
        return Array(iterator)
    }

    func testLoRAGreedyGenerationMatchesTokenIterator() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        // A prompt that repeats, so the context proposer drafts and the decoder runs pairs.
        let prompt = (0 ..< 15).map { [17, 905, 2210, 3301, 41][$0 % 5] }
        let length = 12

        let base = try Self.reference(model, prompt: prompt, length: length)
        try Self.install(on: model)
        let expected = try Self.reference(model, prompt: prompt, length: length)
        XCTAssertEqual(expected.count, length)
        XCTAssertNotEqual(expected, base, "the adapter changes the reply")

        for (name, context) in [("single", nil), ("pairs", prompt)] as [(String, [Int]?)] {
            let generator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
            let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
            var tokens = [Int]()
            let rounds = try XCTUnwrap(
                try generator.generate(
                    cache: cache, token: prompt.last!, context: context, maxTokens: length
                ) {
                    tokens.append($0)
                    return true
                }, name)
            XCTAssertEqual(tokens, expected, name)
            if context != nil {
                XCTAssertGreaterThan(rounds.pairs, 0, "pairs ran")
            }
        }
    }

    /// A LoRA whose shape does not match its projection is refused.
    func testMismatchedLoRAIsRejected() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let a = MLXArray.zeros([Self.rank, 1000], dtype: .bfloat16)
        let b = MLXArray.zeros([8192, Self.rank], dtype: .bfloat16)
        XCTAssertThrowsError(
            try model.installAttentionLoRA(
                layer: Qwen4ExpMetalDecoderTests.attentionLayer, projection: "q_proj", a: a,
                b: b, scale: 2))
        XCTAssertThrowsError(
            try model.installAttentionLoRA(layer: 0, projection: "q_proj", a: a, b: b, scale: 2))
    }
}
