import Foundation
import MLX
import MLXNN
import Metal
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// A two-position Metal step and its rollback against the ordinary one-position decoder.
final class Qwen4ExpMetalRoundsTests: XCTestCase {

    static func decoder(_ model: Qwen4ExpModel, layers: [Int], pair: Bool) throws
        -> Qwen4ExpMetalDecoder
    {
        let inner = model.qwen4ExpModel
        let weights = try layers.map { index -> Qwen4ExpMetalLayerWeights in
            .linear(try XCTUnwrap(inner.metalLinearLayerWeights(index, dtype: .bfloat16)))
        }
        return try Qwen4ExpMetalDecoder(
            dimensions: try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16)), layers: weights,
            capacity: 32768, pair: pair)
    }

    static func seed(_ decoders: [Qwen4ExpMetalDecoder], layers: Int) {
        for slot in 0 ..< layers {
            let conv = (MLXRandom.normal([1, 3, 8192]) * 0.5).asType(.bfloat16)
            let recurrent = MLXRandom.normal([1, 32, 128, 128]) * 0.05
            eval(conv, recurrent)
            for decoder in decoders {
                decoder.setLinearState(slot, conv: conv, recurrent: recurrent)
            }
        }
    }

    func testPairMatchesTwoSteps() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let layers = Qwen4ExpMetalDecoderTests.linearLayers
        let single = try Self.decoder(model, layers: layers, pair: false)
        let pair = try Self.decoder(model, layers: layers, pair: true)
        XCTAssertFalse(single.weightBuffers.isEmpty)
        XCTAssertEqual(Set(single.weightBuffers.keys), Set(pair.weightBuffers.keys))
        // Count actual bindings. A second Metal buffer wrapping a weight's page
        // is charged again even when its address is identical.
        let weights = pair.weightBuffers.values.map { $0.buffer }
        let pages = Set(weights.map { $0.contents() })
        let expected = Set(weights.map { ObjectIdentifier($0) })
        var bound = Set<ObjectIdentifier>()
        pair.visitFixedBuffers { buffer in
            if let buffer, pages.contains(buffer.contents()) {
                bound.insert(ObjectIdentifier(buffer))
            }
        }
        XCTAssertFalse(bound.isEmpty)
        XCTAssertTrue(bound.isSubset(of: expected))
        Self.seed([single, pair], layers: layers.count)

        for round in 0 ..< 3 {
            let a = MLXRandom.normal([1, 1, 4 * 2048]).asType(.bfloat16)
            let b = MLXRandom.normal([1, 1, 4 * 2048]).asType(.bfloat16)
            eval(a, b)
            single.setStreams(a)
            try single.step()
            let expectedA = single.streams()
            eval(expectedA)
            single.setStreams(b)
            try single.step()
            let expectedB = single.streams()
            eval(expectedB)

            pair.setStreams(a, second: false)
            pair.setStreams(b, second: true)
            try pair.pairStep(proposal: 0)
            XCTAssertTrue(
                Qwen4ExpMetalDecoderTests.bitEqual(pair.streams(second: false), expectedA),
                "first position, round \(round)")
            XCTAssertTrue(
                Qwen4ExpMetalDecoderTests.bitEqual(pair.streams(second: true), expectedB),
                "second position, round \(round)")
            XCTAssertFalse(Qwen4ExpMetalDecoderTests.bitEqual(expectedA, expectedB))
            for slot in 0 ..< layers.count {
                let want = single.linearState(slot)
                let got = pair.linearState(slot)
                XCTAssertTrue(
                    Qwen4ExpMetalDecoderTests.bitEqual(got.conv, want.conv),
                    "conv state \(slot), round \(round)")
                XCTAssertTrue(
                    Qwen4ExpMetalDecoderTests.bitEqual(got.recurrent, want.recurrent),
                    "recurrent state \(slot), round \(round)")
            }
        }
    }

    /// One ordinary step vs. one pair in a saturated queue, including the head.
    /// Rewind to the same prefill before each arm so lengths do not drift into QSA.
    func testPairCost_s5d_ac_uc_rounds_faster_ac_pair_cost() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["QWEN4_PAIR_FULL"] else {
            throw XCTSkip("set QWEN4_PAIR_FULL to a Qwen4 config.json")
        }
        let context = Int(environment["QWEN4_PAIR_CONTEXT"] ?? "") ?? 512
        let steps = Int(environment["QWEN4_PAIR_STEPS"] ?? "") ?? 100
        guard context > 0, steps > 0 else {
            XCTFail("QWEN4_PAIR_CONTEXT and QWEN4_PAIR_STEPS must be positive")
            return
        }
        let count = 16
        let model = try Qwen4ExpDecodeBenchmark.model(
            config: URL(fileURLWithPath: path), layers: count)
        let inner = model.qwen4ExpModel
        let indices = Array(0 ..< count)
        let weights = try indices.map { index -> Qwen4ExpMetalLayerWeights in
            if let linear = inner.metalLinearLayerWeights(index, dtype: .bfloat16) {
                return .linear(linear)
            }
            return .attention(
                try XCTUnwrap(inner.metalAttentionLayerWeights(index, dtype: .bfloat16)))
        }
        let decoder = try Qwen4ExpMetalDecoder(
            dimensions: try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16)),
            layers: weights,
            head: try XCTUnwrap(
                inner.metalHeadWeights(lmHead: model.qwen4ExpLMHead, dtype: .bfloat16)),
            capacity: (context + 2 * (20 + steps) + 3) / 4 * 4, pair: true)

        let prompt = (0 ..< context).map { $0 * 7919 % 50000 }
        let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, prompt)
        let clock = ContinuousClock()
        func measure(pair: Bool) throws -> Double {
            XCTAssertTrue(inner.metalCopyState(into: decoder, cache: cache, layers: indices))
            decoder.setToken(17)
            func run(_ count: Int) throws {
                var commands = Qwen4ExpMetalCommands()
                for _ in 0 ..< count {
                    try commands.enqueue(pair ? decoder.submitPair(proposal: 17) : decoder.submit())
                }
                try commands.wait()
            }
            try run(20)
            let start = clock.now
            try run(steps)
            let elapsed = (clock.now - start).components
            return (Double(elapsed.seconds) * 1e3 + Double(elapsed.attoseconds) / 1e15)
                / Double(steps)
        }
        var single = [Double]()
        var pair = [Double]()
        for _ in 0 ..< 2 {
            single.append(try measure(pair: false))
            pair.append(try measure(pair: true))
            pair.append(try measure(pair: true))
            single.append(try measure(pair: false))
        }
        let ratio = pair.reduce(0, +) / single.reduce(0, +)
        print(
            "[PAIRFULL] context \(context), \(count) layers, ms single \(single), pair \(pair), ratio \(ratio)"
        )
        for samples in [single, pair] {
            XCTAssertLessThanOrEqual(
                samples.max()! / samples.min()!, 1.2, "Unstable timing, rerun on an idle device")
        }
        if context + 2 * (steps + 20) <= 2048 {
            XCTAssertLessThanOrEqual(ratio, 1.55)
        }
    }

    /// Decoders of the whole test model with its head, each after an MLX prefill of `prompt`
    /// tokens.
    static func fullDecoders() throws -> (Int, Bool) throws -> Qwen4ExpMetalDecoder {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let inner = model.qwen4ExpModel
        let indices = [0, 1, 2, 3]
        return { prompt, pair in
            let weights = try indices.map { index -> Qwen4ExpMetalLayerWeights in
                if let linear = inner.metalLinearLayerWeights(index, dtype: .bfloat16) {
                    return .linear(linear)
                }
                return .attention(
                    try XCTUnwrap(inner.metalAttentionLayerWeights(index, dtype: .bfloat16)))
            }
            let decoder = try Qwen4ExpMetalDecoder(
                dimensions: try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16)),
                layers: weights,
                head: try XCTUnwrap(
                    inner.metalHeadWeights(lmHead: model.qwen4ExpLMHead, dtype: .bfloat16)),
                capacity: 4096, pair: pair)
            let cache = try model.newCache(parameters: nil)
            let tokens = MLXArray((0 ..< prompt).map { Int32($0 * 13 % 97) }).reshaped(1, -1)
            let logits = model(LMInput.Text(tokens: tokens), cache: cache, state: nil).logits
            let token = argMax(logits[0, -1], axis: -1).item(Int.self)
            eval(cache)
            XCTAssertTrue(inner.metalCopyState(into: decoder, cache: cache, layers: indices))
            decoder.setToken(token)
            return decoder
        }
    }

    /// The whole model after an MLX prefill: a pair step against two single steps, the
    /// second fed the proposal, over every position of a pooling block.
    func testFullPairMatchesTwoSteps_s5d_ac_uc_rounds_match_plain_ac_pair_bit_exact() throws {
        let make = try Self.fullDecoders()
        // Past 2048 keys the attention goes through the QSA indexer.
        for prompt in [4, 5, 6, 7, 2060, 2061, 2062, 2063] {
            let single = try make(prompt, false)
            let pair = try make(prompt, true)
            for round in 0 ..< 6 {
                let position = single.position
                XCTAssertEqual(pair.position, position)
                let proposal = (round * 37 + 11) % 97
                try single.step()
                let a = single.producedToken(at: position)
                let logitsA = single.logits()
                eval(logitsA)
                single.setToken(proposal)
                try single.step()
                let b = single.producedToken(at: position + 1)
                let logitsB = single.logits()
                eval(logitsB)

                try pair.pairStep(proposal: proposal)
                let label = "prompt \(prompt), round \(round)"
                XCTAssertEqual(pair.producedToken(at: position), a, label)
                XCTAssertEqual(pair.producedToken(at: position + 1), b, label)
                XCTAssertEqual(pair.secondToken(), b, label)
                XCTAssertTrue(
                    Qwen4ExpMetalDecoderTests.bitEqual(pair.logits(), logitsA), "first, \(label)")
                XCTAssertTrue(
                    Qwen4ExpMetalDecoderTests.bitEqual(pair.secondLogits(), logitsB),
                    "second, \(label)")
                pair.setToken(b)
                Self.assertSameState(pair, single, label)
            }
        }
    }

    /// Every state a step leaves, the pair decoder's against the plain decoder's.
    static func assertSameState(
        _ pair: Qwen4ExpMetalDecoder, _ single: Qwen4ExpMetalDecoder, _ label: String
    ) {
        let equal = Qwen4ExpMetalDecoderTests.bitEqual
        XCTAssertEqual(pair.position, single.position, label)
        XCTAssertEqual(pair.nextToken(), single.nextToken(), "next token, \(label)")
        for slot in 0 ..< 3 {
            let want = single.linearState(slot)
            let got = pair.linearState(slot)
            XCTAssertTrue(equal(got.conv, want.conv), "conv \(slot), \(label)")
            XCTAssertTrue(equal(got.recurrent, want.recurrent), "recurrent \(slot), \(label)")
        }
        let wantPLE = single.pleState(Qwen4ExpMetalDecoderTests.pleLayer)
        let gotPLE = pair.pleState(Qwen4ExpMetalDecoderTests.pleLayer)
        XCTAssertTrue(equal(gotPLE.conv, wantPLE.conv), "PLE conv, \(label)")
        XCTAssertTrue(
            equal(gotPLE.context.asType(.int32), wantPLE.context.asType(.int32)),
            "PLE context, \(label)")
        let want = single.attentionState(0)
        let got = pair.attentionState(0)
        XCTAssertTrue(equal(got.keys, want.keys), "keys, \(label)")
        XCTAssertTrue(equal(got.values, want.values), "values, \(label)")
        XCTAssertTrue(equal(got.indexerKeys, want.indexerKeys), "indexer keys, \(label)")
        XCTAssertEqual(got.pooled?.shape, want.pooled?.shape, "pooled, \(label)")
        if let gotPooled = got.pooled, let wantPooled = want.pooled {
            XCTAssertTrue(equal(gotPooled, wantPooled), "pooled, \(label)")
        }
    }

    enum Round {
        /// A pair whose proposal is the token the first position produces: both kept.
        case keep
        /// A pair with another proposal, its second position dropped.
        case drop
        /// A pair with the right proposal, its second position dropped all the same.
        case dropRight
        /// A plain single step on the pair decoder.
        case plain
    }

    /// Rounds as a generator would run them against a plain decoder's single steps, every
    /// state compared after each: drops with the recurrent state in either buffer, plain
    /// steps after an odd and an even number of kept pairs, and the switch to QSA.
    func testRoundsMatchSingleSteps_s5d_ac_uc_rounds_match_plain_ac_second_dropped() throws {
        let make = try Self.fullDecoders()
        let equal = Qwen4ExpMetalDecoderTests.bitEqual
        let rounds: [Round] = [
            .keep, .drop, .plain, .keep, .keep, .drop, .dropRight, .plain, .keep, .dropRight,
            .drop, .plain, .keep, .plain, .drop, .keep,
        ]
        // 2040 crosses the 2048 keys of the indexer budget on the way.
        for prompt in [6, 7, 2040, 2061] {
            let single = try make(prompt, false)
            let pair = try make(prompt, true)
            for (index, round) in rounds.enumerated() {
                let label = "prompt \(prompt), round \(index) \(round)"
                let position = single.position
                try single.step()
                let a = single.producedToken(at: position)
                let logitsA = single.logits()
                eval(logitsA)
                switch round {
                case .plain:
                    try pair.step()
                    XCTAssertEqual(pair.producedToken(at: position), a, label)
                    XCTAssertTrue(equal(pair.logits(), logitsA), label)
                case .keep:
                    let prepared = try pair.preparePair(proposal: a)
                    XCTAssertEqual(pair.position, position)
                    try Qwen4ExpMetalCommands.finish(
                        pair.submitPair(proposal: a, prepared: prepared))
                    XCTAssertEqual(pair.producedToken(at: position), a, label)
                    XCTAssertTrue(equal(pair.logits(), logitsA), "first, \(label)")
                    try single.step()
                    XCTAssertEqual(
                        pair.producedToken(at: position + 1),
                        single.producedToken(at: position + 1), label)
                    XCTAssertTrue(equal(pair.secondLogits(), single.logits()), "second, \(label)")
                case .drop, .dropRight:
                    // A forecast can be wrong, even at a pooling boundary.
                    let prepared = try pair.preparePair(proposal: a)
                    try Qwen4ExpMetalCommands.finish(
                        pair.submitPair(
                            proposal: round == .drop ? (a + 1) % 97 : a, prepared: prepared))
                    XCTAssertEqual(pair.producedToken(at: position), a, label)
                    XCTAssertTrue(equal(pair.logits(), logitsA), "first, \(label)")
                    try Qwen4ExpMetalCommands.finish(pair.dropSecond())
                }
                Self.assertSameState(pair, single, label)
            }
        }
    }

    /// Pairs queued back to back without a wait, none dropped: the tokens of every position
    /// and the state at the end are those of single steps fed the same tokens.
    func testQueuedPairsMatchSingleSteps() throws {
        let make = try Self.fullDecoders()
        for prompt in [7, 2040] {
            let single = try make(prompt, false)
            let pair = try make(prompt, true)
            let start = single.position
            let proposals = (0 ..< 8).map { ($0 * 37 + 11) % 97 }
            var commands = Qwen4ExpMetalCommands()
            for proposal in proposals {
                try commands.enqueue(pair.submitPair(proposal: proposal))
            }
            try commands.wait()
            for (index, proposal) in proposals.enumerated() {
                let position = start + 2 * index
                let label = "prompt \(prompt), pair \(index)"
                try single.step()
                let a = single.producedToken(at: position)
                single.setToken(proposal)
                try single.step()
                let b = single.producedToken(at: position + 1)
                // The pair leaves the second position's token only for a right proposal.
                single.setToken(a == proposal ? b : a)
                XCTAssertEqual(pair.producedToken(at: position), a, label)
                XCTAssertEqual(pair.producedToken(at: position + 1), b, label)
            }
            XCTAssertTrue(
                Qwen4ExpMetalDecoderTests.bitEqual(pair.secondLogits(), single.logits()),
                "prompt \(prompt)")
            Self.assertSameState(pair, single, "prompt \(prompt)")
        }
    }

    /// Generation with rounds against `TokenIterator` from the same prefilled caches: the
    /// same tokens and the same caches at every length it can stop at, stopped by the limit
    /// or by the caller, and when it outgrows its decoder on the way. Random weights do not
    /// repeat their context, so the proposer is given one that holds the reply with some
    /// tokens wrong: every fifth with a tail of one token enough for a round, every ninth
    /// with the tail of four the app uses. Rounds are kept and dropped, and one generator
    /// decodes every length, its decoder left by the generation before.
    func
        testGenerationWithRoundsMatchesTokenIterator_s5d_ac_uc_rounds_match_plain_ac_rounds_equal_plain()
        throws
    {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let prompt = (0 ..< 12).map { ($0 * 331 + 7) % 4096 }
        let longest = 24

        func expected(_ count: Int) throws -> ([Int], [KVCache]) {
            let reference = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
            let iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray([Int32(prompt.last!)])), model: model,
                cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: count)
            let tokens = Array(iterator)
            eval(reference.flatMap(\.state))
            return (tokens, reference)
        }

        let reply = try expected(longest).0
        for (minimumMatch, wrong) in [(1, 5), (4, 9)] {
            // Repeat the full tail so the very first proposal is wrong on both capacity paths.
            let tail = Array(prompt.suffix(minimumMatch))
            let context =
                tail
                + reply.enumerated().map { index, token in
                    index % wrong == 0 ? (token + 1) % 4096 : token
                }
                + tail
            var pairs = 0
            var kept = 0
            let limited = try XCTUnwrap(
                Qwen4ExpMetalGreedyDecoder(model: model, minimumMatch: minimumMatch))
            for count in 1 ... longest {
                let (tokens, reference) = try expected(count)
                XCTAssertEqual(tokens.count, count)
                let growing = try XCTUnwrap(
                    Qwen4ExpMetalGreedyDecoder(
                        model: model, capacityBlock: 4, replyRoom: 2, spareRoom: 0,
                        minimumMatch: minimumMatch))
                for (name, generator, limit) in [
                    ("limit", limited, count), ("caller", growing, nil),
                ] as [(String, Qwen4ExpMetalGreedyDecoder, Int?)] {
                    let cache = try Qwen4ExpMetalDecoderTests.prefilled(
                        model, Array(prompt.dropLast()))
                    var got = [Int]()
                    let rounds = try XCTUnwrap(
                        generator.generate(
                            cache: cache, token: prompt.last!, context: context, maxTokens: limit
                        ) {
                            got.append($0)
                            return limit != nil || got.count < count
                        }, "\(name) \(count)")
                    XCTAssertEqual(got, tokens, "\(name) \(count)")
                    try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
                    pairs += rounds.pairs
                    kept += rounds.kept
                    if count == longest {
                        print("[ROUNDS] tail \(minimumMatch) \(name): \(rounds), tokens \(got)")
                        // A wrong token can also fall on a single step or a pair's second result.
                        XCTAssertGreaterThan(rounds.kept, 0)
                        XCTAssertGreaterThan(rounds.pairs, rounds.kept)
                    }
                }
            }
            // Rounds ran, some kept and some dropped.
            XCTAssertGreaterThan(kept, 0)
            XCTAssertGreaterThan(pairs, kept)
        }
    }

    /// Without a context, with one that does not end with the prompt's token, and with
    /// a context of tokens the embedding does not have, generation is a token a step.
    func testNoProposal_s5d_ac_uc_rounds_match_plain_ac_no_proposal_plain() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let prompt = (0 ..< 12).map { ($0 * 331 + 7) % 4096 }
        let reference = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(prompt.last!)])), model: model,
            cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: 12)
        let tokens = Array(iterator)
        eval(reference.flatMap(\.state))
        let outside = 1 << 20
        let contexts: [[Int]?] = [
            nil, [], [prompt.last! + 1],
            // Its tail of one token has occurred before, followed by a token of no vocabulary.
            [prompt.last!, outside, prompt.last!],
            [prompt.last!, Int(UInt32.max) + 1, prompt.last!],
        ]
        for context in contexts {
            let generator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, minimumMatch: 1))
            let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
            var got = [Int]()
            let rounds = try XCTUnwrap(
                generator.generate(
                    cache: cache, token: prompt.last!, context: context, maxTokens: 12
                ) {
                    got.append($0)
                    return true
                })
            XCTAssertEqual(got, tokens)
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
            XCTAssertEqual(rounds.pairs, 0, "\(String(describing: context))")
        }
    }

    /// Stop on either position of a kept pair or on the first input of the next
    /// pair. With only one row left the next input must run as a single instead.
    func testStopTokenAndLastRow_s5d_ac_uc_rounds_match_plain_ac_rounds_equal_plain() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        // Thirteen prefilled positions and the prompt pair leave one row at capacity 16.
        let prompt = (0 ..< 14).map { ($0 * 331 + 7) % 4096 }
        let prefill = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let token = try XCTUnwrap(prompt.last)
        let plain = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
        var reply = [Int]()
        XCTAssertTrue(
            try plain.generate(cache: prefill.map { $0.copy() }, token: token, maxTokens: 6) {
                reply.append($0)
                return true
            })
        let tail = Array(prompt.suffix(4))
        let context = tail + reply + tail
        for room in [2, 8] {
            let generator = try XCTUnwrap(
                Qwen4ExpMetalGreedyDecoder(
                    model: model, capacityBlock: 4, replyRoom: room, spareRoom: 0))
            for stop in reply.prefix(4) {
                let cache = prefill.map { $0.copy() }
                let reference = prefill.map { $0.copy() }
                var expected = [Int]()
                XCTAssertTrue(
                    try plain.generate(cache: reference, token: token, maxTokens: 6) {
                        expected.append($0)
                        return $0 != stop
                    })
                var got = [Int]()
                let rounds = try XCTUnwrap(
                    generator.generate(
                        cache: cache, token: token, context: context, maxTokens: 6
                    ) {
                        got.append($0)
                        return $0 != stop
                    })
                XCTAssertEqual(got, expected)
                XCTAssertEqual(got.last, stop)
                XCTAssertGreaterThan(rounds.kept, 0)
                if got.count == 2 {
                    XCTAssertEqual(rounds.pairs, room == 2 ? 1 : 2)
                    XCTAssertEqual(rounds.single, room == 2 ? 1 : 0)
                }
                try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
                // Continuing the caches on mlx must give the same next logits.
                let next = LMInput.Text(tokens: MLXArray([Int32(13)]).reshaped(1, -1))
                let a = model(next, cache: cache, state: nil).logits
                let b = model(next, cache: reference, state: nil).logits
                XCTAssertTrue(Qwen4ExpMetalDecoderTests.bitEqual(a, b))
            }
        }
    }

    /// Simulate an error at each kind of completion, including a nonzero arrival counter left
    /// behind by an aborted GPU command. The failed decoder is evicted after in-flight commands
    /// drain, and the next call builds a clean decoder reusing the static weight buffers.
    func testFailedCommandStopsGeneration() throws {
        typealias Generator = Qwen4ExpMetalGreedyDecoder
        let failure = NSError(domain: MTLCommandBufferErrorDomain, code: 8)
        XCTAssertNoThrow(try Qwen4ExpMetalCommands.check(.completed, nil))
        XCTAssertThrowsError(try Qwen4ExpMetalCommands.check(.error, nil))
        XCTAssertThrowsError(try Qwen4ExpMetalCommands.check(.completed, failure))
        let model = try Qwen4ExpMetalDecoderTests.model()
        let prompt = (0 ..< 12).map { ($0 * 331 + 7) % 4096 }
        let prefill = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let reference = prefill.map { $0.copy() }
        let generator = try XCTUnwrap(Generator(model: model))
        var reply = [Int]()
        XCTAssertTrue(
            try generator.generate(cache: reference, token: prompt.last!, maxTokens: 4) {
                reply.append($0)
                return true
            })
        XCTAssertEqual(reply.count, 4)
        let tail = Array(prompt.suffix(4))
        let match = tail + reply + tail
        let miss = tail + [(reply[0] + 1) % 4096] + tail
        // Fail the prompt, the last queued step, a pair, a rejection's rollback, or
        // the rollback after cancellation on a pair's first input.
        let cases: [(context: [Int]?, failAt: Int, limit: Int, delivered: Int, drained: Int)] = [
            (nil, 1, 1, 0, 2), (nil, 2, 1, 1, 2), (match, 1, 4, 0, 1),
            (miss, 2, 1, 1, 3), (match, 3, 4, 2, 3),
        ]
        generator.onDrainedFailureForTesting = {
            generator.poisonArrivalsForTesting(3)
        }
        defer { generator.onDrainedFailureForTesting = nil }
        for scenario in cases {
            let cache = prefill.map { $0.copy() }
            var completed = 0
            var got = [Int]()
            var buildsAtFailure: Int?
            XCTAssertThrowsError(
                try generator.generate(
                    cache: cache, token: prompt.last!, context: scenario.context,
                    maxTokens: scenario.limit,
                    checkCompletion: { status, error in
                        try Qwen4ExpMetalCommands.check(status, error)
                        completed += 1
                        if completed == scenario.failAt {
                            XCTAssertTrue(generator.hasDecoderForTesting)
                            buildsAtFailure = generator.decoderBuildsForTesting
                            try Qwen4ExpMetalCommands.check(.error, failure)
                        }
                    }
                ) {
                    got.append($0)
                    return got.count < 2
                }
            ) { error in
                XCTAssertEqual(error as NSError, failure)
            }
            let previousBuilds = try XCTUnwrap(buildsAtFailure)
            XCTAssertFalse(generator.hasDecoderForTesting)
            XCTAssertEqual(completed, scenario.drained)
            XCTAssertEqual(got, Array(reply.prefix(scenario.delivered)))
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, prefill)
            got.removeAll()
            XCTAssertNotNil(
                try generator.generate(
                    cache: cache, token: prompt.last!, context: match, maxTokens: 4
                ) {
                    got.append($0)
                    return true
                })
            XCTAssertTrue(generator.hasDecoderForTesting)
            XCTAssertEqual(generator.decoderBuildsForTesting, previousBuilds + 1)
            XCTAssertEqual(got, reply)
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
        }
        // A failed rollback and the already queued dependent step both surface.
        var checks = 0
        XCTAssertThrowsError(
            try generator.generate(
                cache: prefill.map { $0.copy() }, token: prompt.last!, context: miss, maxTokens: 1,
                checkCompletion: { status, error in
                    try Qwen4ExpMetalCommands.check(status, error)
                    checks += 1
                    if checks > 1 { throw NSError(domain: "test", code: checks) }
                }, onToken: { _ in true })
        ) { error in
            let failures = error as? Qwen4ExpMetalCommands.Failures
            XCTAssertEqual(failures?.errors.map { ($0 as NSError).code }, [2, 3])
        }
        // Even after mid-generation growth at capacity 16, failure of a command on the rebuilt
        // decoder leaves the caller's `cache` untouched, drains in-flight work, and evicts.
        let growing = try XCTUnwrap(
            Generator(model: model, capacityBlock: 4, replyRoom: 2, spareRoom: 0))
        let cache = prefill.map { $0.copy() }
        checks = 0
        var got = [Int]()
        XCTAssertThrowsError(
            try growing.generate(
                cache: cache, token: prompt.last!, context: nil, maxTokens: 8,
                checkCompletion: { status, error in
                    try Qwen4ExpMetalCommands.check(status, error)
                    checks += 1
                    if checks == 6 { throw failure }
                },
                onToken: {
                    got.append($0)
                    return true
                })
        ) { error in
            XCTAssertEqual(error as NSError, failure)
        }
        XCTAssertEqual(checks, 7)
        XCTAssertFalse(growing.hasDecoderForTesting)
        XCTAssertEqual(Array(got.prefix(4)), reply)
        try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, prefill)
        got.removeAll()
        XCTAssertTrue(
            try growing.generate(cache: cache, token: prompt.last!, maxTokens: 4) {
                got.append($0)
                return true
            })
        XCTAssertEqual(got, reply)
        try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
    }

    func testInvalidInputAndCallbackReentry() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let generator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
        let prefill = try Qwen4ExpMetalDecoderTests.prefilled(model, [3, 4, 5, 6])
        func unexpected(_ token: Int) -> Bool {
            XCTFail("unexpected token")
            return false
        }
        for token in [-1, 4096, Int.max] {
            XCTAssertThrowsError(
                try generator.generate(
                    cache: prefill, token: token, maxTokens: 1, onToken: unexpected))
        }
        var invalid = prefill
        invalid[3] = CacheList()
        XCTAssertFalse(
            try generator.generate(
                cache: invalid, token: 7, maxTokens: 1, onToken: unexpected))
        invalid = prefill
        invalid[0] = MambaCache(size: 1)
        XCTAssertFalse(
            try generator.generate(
                cache: invalid, token: 7, maxTokens: 1, onToken: unexpected))
        invalid = prefill.map { $0.copy() }
        let linear = try XCTUnwrap(invalid[0] as? MambaCache)
        linear[0] = MLXArray.zeros([2, 3, 8192], dtype: .bfloat16)
        XCTAssertFalse(
            try generator.generate(
                cache: invalid, token: 7, maxTokens: 1, onToken: unexpected))

        var output = [Int]()
        XCTAssertTrue(
            try generator.generate(cache: prefill.map { $0.copy() }, token: 7, maxTokens: 2) {
                output.append($0)
                generator.clear()
                do {
                    _ = try generator.generate(
                        cache: prefill, token: 7, maxTokens: 1, onToken: unexpected)
                    XCTFail("nested generation was accepted")
                } catch Qwen4ExpMetalDecoderError.concurrentGeneration {
                    // A nested call cannot use the in-flight decoder.
                } catch { XCTFail("unexpected error: \(error)") }
                return true
            })
        var again = [Int]()
        XCTAssertTrue(
            try generator.generate(cache: prefill, token: 7, maxTokens: 2) {
                again.append($0)
                return true
            })
        XCTAssertEqual(output.count, 2)
        XCTAssertEqual(output, again)
    }

    /// `maxTokens <= 0` still validates `cache` and forwards the prompt's final token just as
    /// `TokenIterator(..., maxTokens: 0)` does; unsupported MoE dimensions throw cleanly; and
    /// `routerTopK` / `routerTopKPair` handle `num_experts` not divisible by 4.
    func testZeroMaxTokensAndMoEDimensionValidation() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let generator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
        let prompt = [3, 4, 5, 6, 7]
        let prefill = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))

        var invalid = prefill.map { $0.copy() }
        invalid[0] = MambaCache(size: 1)
        XCTAssertFalse(
            try generator.generate(cache: invalid, token: 7, maxTokens: 0) { _ in
                XCTFail("invalid cache emitted a token")
                return false
            })
        // Invalid PLE context dtype (slot 3 must be `.int32`) and post-image caches reject
        // upfront without building a `Qwen4ExpMetalDecoder`.
        var badPLE = prefill.map { $0.copy() }
        let pleCache = try XCTUnwrap(badPLE[1] as? MambaCache)
        pleCache[3] = MLXArray.zeros([1, 2], dtype: .float32)
        XCTAssertFalse(
            try generator.generate(cache: badPLE, token: 7, maxTokens: 2) { _ in
                XCTFail("bad PLE cache emitted a token")
                return false
            })
        let shifted = try model.newCache(parameters: nil)
        eval(
            model.qwen4ExpModel(
                MLXArray([Int32(3), 4]).reshaped(1, 2), cache: shifted,
                positions: MLXArray.zeros([1, 2, 3], dtype: .int32)))
        eval(shifted.flatMap(\.state))
        XCTAssertFalse(
            try generator.generate(cache: shifted, token: 7, maxTokens: 2) { _ in
                XCTFail("shifted cache emitted a token")
                return false
            })
        XCTAssertEqual(generator.decoderBuildsForTesting, 0)

        let reference = prefill.map { $0.copy() }
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(7)])), model: model, cache: reference,
            processor: nil, sampler: ArgMaxSampler(), maxTokens: 0)
        XCTAssertTrue(Array(iterator).isEmpty)
        eval(reference.flatMap(\.state))

        for limit in [0, -1] {
            let cache = prefill.map { $0.copy() }
            let zeroRounds = try XCTUnwrap(
                generator.generate(cache: cache, token: 7, context: prompt, maxTokens: limit) { _ in
                    XCTFail("maxTokens \(limit) emitted a token")
                    return false
                })
            XCTAssertEqual(zeroRounds, .init(pairs: 0, kept: 0, single: 1))
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
        }

        let inner = model.qwen4ExpModel
        let base = try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16))
        let layer = Qwen4ExpMetalLayerWeights.linear(
            try XCTUnwrap(inner.metalLinearLayerWeights(0, dtype: .bfloat16)))
        for bad in [
            Qwen4ExpMetalDimensions(
                hidden: 256, streams: base.streams, lowrank: base.lowrank,
                keyHeads: base.keyHeads, valueHeads: base.valueHeads,
                keyHeadDim: base.keyHeadDim, valueHeadDim: base.valueHeadDim,
                convKernel: base.convKernel, experts: base.experts, topK: base.topK,
                intermediate: base.intermediate, groupSize: base.groupSize,
                heads: base.heads, kvHeads: base.kvHeads, headDim: base.headDim,
                rotaryDims: base.rotaryDims, ropeBase: base.ropeBase,
                indexerHeads: base.indexerHeads, indexerHeadDim: base.indexerHeadDim,
                indexerBudget: base.indexerBudget, compressRatio: base.compressRatio,
                dtype: base.dtype),
            Qwen4ExpMetalDimensions(
                hidden: base.hidden, streams: base.streams, lowrank: base.lowrank,
                keyHeads: base.keyHeads, valueHeads: base.valueHeads,
                keyHeadDim: base.keyHeadDim, valueHeadDim: base.valueHeadDim,
                convKernel: base.convKernel, experts: base.experts, topK: base.topK,
                intermediate: 256, groupSize: base.groupSize,
                heads: base.heads, kvHeads: base.kvHeads, headDim: base.headDim,
                rotaryDims: base.rotaryDims, ropeBase: base.ropeBase,
                indexerHeads: base.indexerHeads, indexerHeadDim: base.indexerHeadDim,
                indexerBudget: base.indexerBudget, compressRatio: base.compressRatio,
                dtype: base.dtype),
            Qwen4ExpMetalDimensions(
                hidden: base.hidden, streams: base.streams, lowrank: base.lowrank,
                keyHeads: base.keyHeads, valueHeads: base.valueHeads,
                keyHeadDim: base.keyHeadDim, valueHeadDim: base.valueHeadDim,
                convKernel: base.convKernel, experts: base.experts, topK: 6,
                intermediate: base.intermediate, groupSize: base.groupSize,
                heads: base.heads, kvHeads: base.kvHeads, headDim: base.headDim,
                rotaryDims: base.rotaryDims, ropeBase: base.ropeBase,
                indexerHeads: base.indexerHeads, indexerHeadDim: base.indexerHeadDim,
                indexerBudget: base.indexerBudget, compressRatio: base.compressRatio,
                dtype: base.dtype),
            // The router's threadgroup arrays pass 32 KB.
            Qwen4ExpMetalDimensions(
                hidden: base.hidden, streams: base.streams, lowrank: base.lowrank,
                keyHeads: base.keyHeads, valueHeads: base.valueHeads,
                keyHeadDim: base.keyHeadDim, valueHeadDim: base.valueHeadDim,
                convKernel: base.convKernel, experts: 4096, topK: base.topK,
                intermediate: base.intermediate, groupSize: base.groupSize,
                heads: base.heads, kvHeads: base.kvHeads, headDim: base.headDim,
                rotaryDims: base.rotaryDims, ropeBase: base.ropeBase,
                indexerHeads: base.indexerHeads, indexerHeadDim: base.indexerHeadDim,
                indexerBudget: base.indexerBudget, compressRatio: base.compressRatio,
                dtype: base.dtype),
        ] {
            for pair in [false, true] {
                XCTAssertThrowsError(
                    try Qwen4ExpMetalDecoder(
                        dimensions: bad, layers: [layer], capacity: 128, pair: pair))
            }
        }

        // `num_experts: 6` (not divisible by 4) with `num_experts_per_tok: 4`.
        let sixExpertSpec = """
            {
              "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 2,
              "layer_types": ["linear_attention", "full_attention"],
              "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
              "vocab_size": 512, "rms_norm_eps": 1e-06, "eos_token_id": 511,
              "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
              "partial_rotary_factor": 0.25, "full_attention_interval": 2,
              "num_experts": 6, "num_experts_per_tok": 4, "moe_intermediate_size": 512,
              "shared_expert_intermediate_size": 512,
              "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
              "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
              "hc_count": 4, "hc_lowrank": 256,
              "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
              "indexer_compress_ratio": 4, "indexer_budget": 2048,
              "heads_per_ngram": 4, "ngram_size": 3, "ngram_vocab_size_base": 512,
              "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": 16,
              "ple_conv_kernel_size": 4, "ple_embed_dim": 512, "ple_layer_ids": [],
              "output_gate_type": "sigmoid", "hidden_act": "silu", "tie_word_embeddings": false
            }
            """
        MLXRandom.seed(23)
        let sixConfig = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: Data(sixExpertSpec.utf8))
        let sixModel = Qwen4ExpModel(sixConfig)
        let sixParams = sixModel.parameters().flattened().map { name, value in
            (name, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        try sixModel.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: sixParams)),
            verify: [])
        quantize(model: sixModel, groupSize: 64, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        eval(sixModel)
        try sixModel.prepare()

        let sixPrompt = [1, 2, 3, 4, 1, 2, 3, 4]
        let sixRef = try Qwen4ExpMetalDecoderTests.prefilled(sixModel, Array(sixPrompt.dropLast()))
        let sixIter = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(4)])), model: sixModel, cache: sixRef,
            processor: nil, sampler: ArgMaxSampler(), maxTokens: 6)
        let sixExpected = Array(sixIter)
        eval(sixRef.flatMap(\.state))

        let sixGen = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: sixModel))
        let sixCache = try Qwen4ExpMetalDecoderTests.prefilled(
            sixModel, Array(sixPrompt.dropLast()))
        let sixContext = Array(sixPrompt.suffix(4)) + sixExpected + sixPrompt
        var sixGot = [Int]()
        let sixRounds = try XCTUnwrap(
            sixGen.generate(
                cache: sixCache, token: 4, context: sixContext, maxTokens: 6
            ) {
                sixGot.append($0)
                return true
            })
        XCTAssertGreaterThan(sixRounds.pairs, 0)
        XCTAssertGreaterThan(sixRounds.kept, 0)
        XCTAssertEqual(sixGot, sixExpected)
        try Qwen4ExpMetalDecoderTests.assertSameCaches(sixCache, sixRef)
    }

    /// Rounds that lose rest, a probation that fails rests twice as long, and rounds that
    /// win again make the rest short. Past the QSA indexer budget the threshold is higher.
    func testRoundPolicyRestsLongerAfterAFailedProbation() {
        typealias Policy = Qwen4ExpMetalGreedyDecoder.RoundPolicy
        var policy = Policy()
        var emitted = 0
        func lose(_ count: Int, position: Int = 0, budget: Int = 2048) {
            for _ in 0 ..< count {
                XCTAssertTrue(policy.allows(emitted: emitted))
                policy.record(
                    kept: false, emitted: emitted, position: position, indexerBudget: budget)
                emitted += 1
            }
        }
        // 0.85 * 0.9^5 is the first share under the short-context threshold (0.55).
        lose(4)
        XCTAssertTrue(policy.allows(emitted: emitted))
        lose(1)
        XCTAssertFalse(policy.allows(emitted: emitted))
        XCTAssertEqual(policy.restUntil, emitted - 1 + Policy.shortestRest)
        // Probation at short context: three lost rounds, and the rest is twice as long.
        emitted = policy.restUntil
        lose(3)
        XCTAssertEqual(policy.restUntil, emitted - 1 + 2 * Policy.shortestRest)
        // The rest never passes the longest one.
        for _ in 0 ..< 8 {
            emitted = policy.restUntil
            lose(3)
        }
        XCTAssertEqual(policy.restUntil, emitted - 1 + Policy.longestRest)
        // Kept rounds bring the short rest back.
        emitted = policy.restUntil
        for _ in 0 ..< 12 {
            policy.record(kept: true, emitted: emitted)
            emitted += 1
        }
        XCTAssertTrue(policy.allows(emitted: emitted))
        XCTAssertEqual(policy.rest, Policy.shortestRest)

        // Past the QSA indexer budget (0.60), initial misses rest after four and probation after one;
        // a kept probation round keeps rounds active.
        var qsa = Policy()
        emitted = 0
        for _ in 0 ..< 3 {
            XCTAssertTrue(qsa.allows(emitted: emitted))
            qsa.record(kept: false, emitted: emitted, position: 4096, indexerBudget: 2048)
            emitted += 1
        }
        XCTAssertTrue(qsa.allows(emitted: emitted))
        qsa.record(kept: false, emitted: emitted, position: 4096, indexerBudget: 2048)
        XCTAssertFalse(qsa.allows(emitted: emitted))
        emitted = qsa.restUntil
        qsa.record(kept: false, emitted: emitted, position: 4096, indexerBudget: 2048)
        XCTAssertFalse(qsa.allows(emitted: emitted))
        XCTAssertEqual(qsa.restUntil, emitted + 2 * Policy.shortestRest)
        emitted = qsa.restUntil
        qsa.record(kept: true, emitted: emitted, position: 4096, indexerBudget: 2048)
        emitted += 1
        XCTAssertTrue(qsa.allows(emitted: emitted))
    }

    /// Multiple PLE layers (both the side-dispatched first PLE and inline later PLE) and
    /// multiple full-attention layers across kept pairs, rollbacks, single-to-pair entry
    /// preparation and capacity growth.
    func testMultiPLEAndMultiAttentionRoundsMatchTokenIterator() throws {
        let spec = """
            {
              "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 6,
              "layer_types": ["linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "full_attention"],
              "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
              "vocab_size": 4096, "rms_norm_eps": 1e-06, "eos_token_id": 4095,
              "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
              "partial_rotary_factor": 0.25, "full_attention_interval": 3,
              "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
              "shared_expert_intermediate_size": 512,
              "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
              "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
              "hc_count": 4, "hc_lowrank": 256,
              "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
              "indexer_compress_ratio": 4, "indexer_budget": 2048,
              "heads_per_ngram": 8, "ngram_size": 3, "ngram_vocab_size_base": 10000,
              "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
              "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [1, 4],
              "output_gate_type": "sigmoid", "hidden_act": "silu", "tie_word_embeddings": false
            }
            """
        MLXRandom.seed(11)
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: Data(spec.utf8))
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

        let prompt = (0 ..< 14).map { ($0 * 257 + 19) % 4096 }
        let count = 20
        let reference = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(prompt.last!)])), model: model,
            cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: count)
        let expected = Array(iterator)
        eval(reference.flatMap(\.state))

        let tail = Array(prompt.suffix(4))
        // Keep a stretch, miss once so single-step mode resumes, then match again to exercise
        // entry preparation during readForRound, across capacity growth.
        let edited = expected.enumerated().map { index, token in
            (index == 5 || index == 13) ? (token + 1) % 4096 : token
        }
        let context = tail + edited + prompt
        let generator = try XCTUnwrap(
            Qwen4ExpMetalGreedyDecoder(
                model: model, capacityBlock: 8, replyRoom: 6, spareRoom: 0, minimumMatch: 4))
        let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        var got = [Int]()
        let rounds = try XCTUnwrap(
            generator.generate(
                cache: cache, token: prompt.last!, context: context, maxTokens: count
            ) {
                got.append($0)
                return true
            })
        XCTAssertEqual(got, expected)
        XCTAssertGreaterThan(rounds.kept, 0)
        XCTAssertGreaterThan(rounds.pairs, rounds.kept)
        XCTAssertGreaterThan(rounds.single, 0)
        try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)

        // A cache object two layers share would be advanced twice when the state is copied
        // back: a linear layer's, an attention layer's, or the key-value cache inside one.
        let base = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let first = try XCTUnwrap(base[2] as? CacheList)
        let second = try XCTUnwrap(base[5] as? CacheList)
        let shared: [(Int, KVCache)] = [
            (3, base[0]), (5, base[2]), (5, CacheList(first[0], second[1])),
        ]
        let builds = generator.decoderBuildsForTesting
        for (layer, object) in shared {
            var aliased = base
            aliased[layer] = object
            XCTAssertFalse(
                try generator.generate(cache: aliased, token: prompt.last!, maxTokens: 2) { _ in
                    XCTFail("a shared cache emitted a token")
                    return false
                })
        }
        XCTAssertEqual(generator.decoderBuildsForTesting, builds)
    }

    /// Past the QSA indexer budget with proposals that are always rejected, rounds switch off
    /// quickly and stay within 2% of plain decode with identical output tokens.
    func testNeverSlower_s5d_ac_uc_rounds_faster_ac_never_slower() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["QWEN4_PAIR_FULL"] else {
            throw XCTSkip("set QWEN4_PAIR_FULL to a Qwen4 config.json")
        }
        let depth = environment["QWEN4_NEVER_SLOWER_LAYERS"].flatMap(Int.init) ?? 16
        let model = try Qwen4ExpDecodeBenchmark.model(
            config: URL(fileURLWithPath: path), layers: depth)
        let prompt = (0 ..< 2560).map { ($0 * 7919 + 13) % 50000 }
        let prefill = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let token = prompt.last!
        let steps = 400
        let plainGenerator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
        let roundsGenerator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))

        var expected = [Int]()
        let warmPlain = prefill.map { $0.copy() }
        eval(warmPlain.flatMap(\.state))
        _ = try XCTUnwrap(
            plainGenerator.generate(
                cache: warmPlain, token: token, context: nil, maxTokens: steps
            ) {
                expected.append($0)
                return true
            })
        XCTAssertEqual(expected.count, steps)
        let warmRounds = prefill.map { $0.copy() }
        eval(warmRounds.flatMap(\.state))
        _ = try XCTUnwrap(
            roundsGenerator.generate(
                cache: warmRounds, token: token, context: prompt, maxTokens: 8
            ) { _ in true })

        // Every eighth 4-token suffix of the reply (and the prompt tail) appears in the context
        // followed by a wrong token, re-triggering probation after every rest window.
        var adversarial = [Int]()
        adversarial += Array(prompt.suffix(4)) + [(expected[0] + 1) % 50000]
        for start in stride(from: 0, to: expected.count - 5, by: 8) {
            adversarial += Array(expected[start ..< start + 4])
            adversarial.append((expected[start + 4] + 1) % 50000)
        }
        adversarial += prompt

        let clock = ContinuousClock()
        func seconds(_ d: Duration) -> Double {
            Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
        }
        var plainRates = [Double]()
        var roundRates = [Double]()
        for _ in 0 ..< 2 {
            for useRounds in [false, true, true, false] {
                let cache = prefill.map { $0.copy() }
                eval(cache.flatMap(\.state))
                var got = [Int]()
                let active = useRounds ? roundsGenerator : plainGenerator
                let start = clock.now
                let counts = try XCTUnwrap(
                    active.generate(
                        cache: cache, token: token,
                        context: useRounds ? adversarial : nil, maxTokens: steps
                    ) {
                        got.append($0)
                        return true
                    })
                let rate = Double(steps) / seconds(clock.now - start)
                XCTAssertEqual(got, expected)
                if useRounds {
                    XCTAssertGreaterThan(counts.pairs, 0)
                    XCTAssertEqual(counts.kept, 0)
                    XCTAssertLessThanOrEqual(counts.pairs, 12)
                    roundRates.append(rate)
                } else {
                    plainRates.append(rate)
                }
            }
        }
        for samples in [plainRates, roundRates] {
            XCTAssertLessThanOrEqual(
                samples.max()! / samples.min()!, 1.2, "Unstable timing, rerun on an idle device")
        }
        let plainMean = Double(plainRates.count) / plainRates.reduce(0) { $0 + 1 / $1 }
        let roundMean = Double(roundRates.count) / roundRates.reduce(0) { $0 + 1 / $1 }
        print(
            String(
                format: "[NEVERSLOWER] plain %.2f tok/s, rounds %.2f tok/s, ratio %.4f",
                plainMean, roundMean, roundMean / plainMean))
        XCTAssertGreaterThanOrEqual(roundMean / plainMean, 0.98)
    }

    /// Agent speedup gate: verifies a 4-arm app API ABBA run (`QWEN4_ABBA_PREFIX`) when
    /// provided, or runs a counter-ordered ABBA with the measured agent repeat profile
    /// (~75% tokens in rounds at ~90% proposal accuracy) when `QWEN4_PAIR_FULL` is set.
    func testAgentSpeedup_s5d_ac_uc_rounds_faster_ac_agent_speedup() throws {
        let environment = ProcessInfo.processInfo.environment
        if let prefix = environment["QWEN4_ABBA_PREFIX"] {
            struct Row: Decodable {
                let `case`: String
                let request: String
                let prompt: Int
                let output: String
                let text: String
                let reasoning: String
                let count: Int
                let calls: Int
                let end: String
                let tps: Double
            }
            let legs = try ["A1", "B1", "B2", "A2"].map { suffix -> [String: [Row]] in
                let text = try String(
                    contentsOfFile: prefix + suffix + ".jsonl", encoding: .utf8)
                var grouped = [String: [Row]]()
                for line in text.split(separator: "\n") {
                    let row = try JSONDecoder().decode(Row.self, from: Data(line.utf8))
                    if row.case != "warm" { grouped[row.case, default: []].append(row) }
                }
                return grouped
            }
            let cases = legs[0].keys.sorted()
            XCTAssertFalse(cases.isEmpty)
            var times = [0.0, 0.0, 0.0, 0.0]
            var transitions = 0
            for key in cases {
                let rows = try legs.map { try XCTUnwrap($0[key]?.last) }
                let first = rows[0]
                for row in rows.dropFirst() {
                    XCTAssertEqual(row.request, first.request, key)
                    XCTAssertEqual(row.prompt, first.prompt, key)
                    XCTAssertEqual(row.output, first.output, key)
                    XCTAssertEqual(row.text, first.text, key)
                    XCTAssertEqual(row.reasoning, first.reasoning, key)
                    XCTAssertEqual(row.count, first.count, key)
                    XCTAssertEqual(row.calls, first.calls, key)
                    XCTAssertEqual(row.end, first.end, key)
                }
                let step = Double(first.count - 1)
                XCTAssertGreaterThan(step, 0)
                let speeds = rows.map(\.tps)
                let spread = max(
                    speeds[0] / speeds[3], speeds[3] / speeds[0],
                    speeds[1] / speeds[2], speeds[2] / speeds[1])
                XCTAssertLessThanOrEqual(spread, 1.2, "Contaminated spread on case \(key)")
                for index in 0 ..< 4 { times[index] += step / speeds[index] }
                transitions += first.count - 1
            }
            let plain = 2 * Double(transitions) / (times[0] + times[3])
            let rounds = 2 * Double(transitions) / (times[1] + times[2])
            print(
                String(
                    format: "[AGENTSPEEDUP] app ABBA %d transitions: %.2f -> %.2f tok/s (%+.2f%%)",
                    transitions, plain, rounds, (rounds / plain - 1) * 100))
            XCTAssertGreaterThanOrEqual(rounds / plain, 1.08)
            return
        }
        guard let path = environment["QWEN4_PAIR_FULL"] else {
            throw XCTSkip("set QWEN4_ABBA_PREFIX or QWEN4_PAIR_FULL")
        }
        let model = try Qwen4ExpDecodeBenchmark.model(
            config: URL(fileURLWithPath: path), layers: 16)
        let prompt = (0 ..< 512).map { ($0 * 7919 + 29) % 50000 }
        let prefill = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let token = prompt.last!
        let steps = 320
        let generator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))

        var expected = [Int]()
        let warmCache = prefill.map { $0.copy() }
        eval(warmCache.flatMap(\.state))
        _ = try XCTUnwrap(
            generator.generate(
                cache: warmCache, token: token, context: prompt, maxTokens: steps
            ) {
                expected.append($0)
                return true
            })
        XCTAssertEqual(expected.count, steps)

        let repeated = expected.prefix(280).enumerated().map { index, value in
            index % 28 == 13 ? (value + 1) % 50000 : value
        }
        let agentContext = Array(prompt.suffix(4)) + repeated + prompt

        let clock = ContinuousClock()
        func seconds(_ d: Duration) -> Double {
            Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
        }
        var plainRates = [Double]()
        var roundRates = [Double]()
        for _ in 0 ..< 2 {
            for useRounds in [false, true, true, false] {
                let cache = prefill.map { $0.copy() }
                eval(cache.flatMap(\.state))
                var got = [Int]()
                let start = clock.now
                let counts = try XCTUnwrap(
                    generator.generate(
                        cache: cache, token: token,
                        context: useRounds ? agentContext : nil, maxTokens: steps
                    ) {
                        got.append($0)
                        return true
                    })
                let rate = Double(steps) / seconds(clock.now - start)
                XCTAssertEqual(got, expected)
                if useRounds {
                    XCTAssertGreaterThan(counts.kept, 90)
                    roundRates.append(rate)
                } else {
                    plainRates.append(rate)
                }
            }
        }
        for samples in [plainRates, roundRates] {
            XCTAssertLessThanOrEqual(
                samples.max()! / samples.min()!, 1.2, "Unstable timing, rerun on an idle device")
        }
        let plainMean = Double(plainRates.count) / plainRates.reduce(0) { $0 + 1 / $1 }
        let roundMean = Double(roundRates.count) / roundRates.reduce(0) { $0 + 1 / $1 }
        print(
            String(
                format: "[AGENTSPEEDUP] 16-layer ABBA: %.2f -> %.2f tok/s (%+.2f%%)",
                plainMean, roundMean, (roundMean / plainMean - 1) * 100))
        XCTAssertGreaterThanOrEqual(roundMean / plainMean, 1.08)
    }
}
