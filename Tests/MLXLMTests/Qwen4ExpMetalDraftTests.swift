import Foundation
import MLX
import MLXNN
import Metal
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The MTP head of Qwen4Exp on the Metal decoder against the head on mlx.
final class Qwen4ExpMetalDraftTests: XCTestCase {

    /// A head for ``Qwen4ExpMetalDecoderTests/model()`` with random weights, quantized as a
    /// released one is, its dense projections at 8 bits, then aligned for the Metal decoder.
    static func head() throws -> Qwen4ExpMTPPredictor {
        MLXRandom.seed(11)
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: Data(Qwen4ExpMetalDecoderTests.configuration.utf8))
        let drafter = Qwen4ExpMTPDraftModel(configuration)
        let parameters = drafter.parameters().flattened().map { name, value in
            (name, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        try drafter.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: parameters)),
            verify: [])
        quantize(model: drafter, groupSize: 64, bits: 8) { path, _ in !path.hasSuffix("mlp.gate") }
        eval(drafter)
        try drafter.mtp.alignForMetal()
        return drafter.mtp
    }

    /// The head's layer after `prefill` tokens, then `steps` tokens through it on mlx and on
    /// Metal: the streams match bit for bit after each, and the caches at the end.
    func headLayerMatchesMLX(prefill: Int, steps: Int) throws {
        let head = try Self.head()
        let inner = try Qwen4ExpMetalDecoderTests.model().qwen4ExpModel
        let decoder = try Qwen4ExpMetalDecoder(
            dimensions: try XCTUnwrap(inner.metalDimensions(dtype: .bfloat16)),
            layers: [.attention(try XCTUnwrap(head.metalLayerWeights(dtype: .bfloat16)))],
            capacity: 4096)
        let layerCache = head.newCache()[0]

        let prompt = (MLXRandom.normal([1, prefill, 4 * 2048]) * 0.5).asType(.bfloat16)
        eval(head.decodeLayer(prompt, cache: layerCache))
        let state = try XCTUnwrap(inner.metalAttentionState(layerCache))
        decoder.setAttentionState(
            0, keys: state.keys, values: state.values, indexerKeys: state.indexerKeys,
            pooled: state.pooled)

        for step in 0 ..< steps {
            let streams = (MLXRandom.normal([1, 1, 4 * 2048]) * 0.5).asType(.bfloat16)
            eval(streams)
            let expected = head.decodeLayer(streams, cache: layerCache)
            eval(expected)
            decoder.setStreams(streams)
            try decoder.step()
            XCTAssertTrue(
                Qwen4ExpMetalDecoderTests.bitEqual(decoder.streams(), expected),
                "streams after \(prefill + step + 1) tokens")
        }

        let mlx = try XCTUnwrap(inner.metalAttentionState(layerCache))
        let metal = decoder.attentionState(0)
        XCTAssertTrue(Qwen4ExpMetalDecoderTests.bitEqual(metal.keys, mlx.keys), "keys")
        XCTAssertTrue(Qwen4ExpMetalDecoderTests.bitEqual(metal.values, mlx.values), "values")
        XCTAssertTrue(
            Qwen4ExpMetalDecoderTests.bitEqual(metal.indexerKeys, mlx.indexerKeys), "indexer keys")
        XCTAssertEqual(metal.pooled?.shape, mlx.pooled?.shape, "pooled blocks")
        if let a = metal.pooled, let b = mlx.pooled {
            XCTAssertTrue(Qwen4ExpMetalDecoderTests.bitEqual(a, b), "pooled blocks")
        }
    }

    /// The head's layer, its block inject merged into the down projection, through the
    /// kernels of a target's attention layer while every key is read.
    func testHeadLayerMatchesMLX() throws {
        try headLayerMatchesMLX(prefill: 1020, steps: 6)
    }

    /// The same past the indexer budget, where the layer selects blocks.
    func testHeadLayerQSAMatchesMLX() throws {
        try headLayerMatchesMLX(prefill: 2601, steps: 5)
    }

    /// The whole model and its head on mlx after a prompt, and a decoder that took both
    /// over: each of its steps also runs the head's row.
    final class Drafting {
        let model: Qwen4ExpModel
        let head: Qwen4ExpMTPPredictor
        let decoder: Qwen4ExpMetalDecoder
        let cache: [KVCache]
        var state: MTPDrafterState
        /// The token the next step decodes.
        var token: Int

        init(prompt length: Int, pair: Bool, capacity: Int) throws {
            model = try Qwen4ExpMetalDecoderTests.model()
            let inner = model.qwen4ExpModel
            head = try Qwen4ExpMetalDraftTests.head()
            // Over a part of the vocabulary: the lowest ids, a few more out of order and
            // twice, and the end token.
            head.draftCommonTokens = 1024
            head.draftExtraTokens = [3000, 2000, 2001, 2000]
            let weights = try XCTUnwrap(inner.metalStepWeights(lmHead: model.qwen4ExpLMHead))
            let draft = try XCTUnwrap(
                head.metalDraftWeights(target: model, dtype: weights.dimensions.dtype))
            XCTAssertEqual(draft.rows.shape.0, 1024 + 3 + 1)
            XCTAssertEqual(
                draft.tokens.asArray(Int32.self).suffix(4).map { Int($0) }, [2000, 2001, 3000, 4095])
            decoder = try Qwen4ExpMetalDecoder(
                dimensions: weights.dimensions, layers: weights.layers, head: weights.head,
                draft: draft, capacity: capacity, pair: pair)

            cache = try model.newCache(parameters: nil)
            let prompt = MLXArray((0 ..< length).map { Int32(($0 * 331 + 7) % 4096) })
                .reshaped(1, length)
            let out = inner.forward(prompt, cache: cache)
            let lmHead = try XCTUnwrap(model.qwen4ExpLMHead)
            token = argMax(lmHead(out.mixed[0..., (-1)..., 0...]), axis: -1).item(Int.self)
            state = MTPDrafterState(cache: head.newCache())
            head.prepare(
                target: model, promptTokens: prompt, targetStreams: out.streams,
                firstBonus: MLXArray([Int32(token)]), state: &state, sampler: ArgMaxSampler())
            eval(cache.flatMap(\.state) + state.cache.flatMap(\.state))

            XCTAssertTrue(
                inner.metalCopyState(
                    into: decoder, cache: cache, layers: Array(weights.layers.indices)))
            let rows = try XCTUnwrap(inner.metalAttentionState(state.cache[0]))
            decoder.setAttentionState(
                try XCTUnwrap(decoder.draftSlot), keys: rows.keys, values: rows.values,
                indexerKeys: rows.indexerKeys, pooled: rows.pooled)
            XCTAssertEqual(decoder.position, length)
            decoder.setToken(token)
        }

        /// The target's step for the token on mlx, then the head's row for the token it
        /// produced: the logits and that token, and the head's streams, logits and draft.
        func reference() throws -> (
            logits: MLXArray, token: Int, streams: MLXArray,
            row: (streams: MLXArray, logits: MLXArray, token: Int)
        ) {
            let out = model.qwen4ExpModel.forward(
                MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
            let logits = try XCTUnwrap(model.qwen4ExpLMHead)(out.mixed)
            let next = argMax(logits, axis: -1).item(Int.self)
            let row = try XCTUnwrap(
                head.decodeRow(next, streams: out.streams, target: model, cache: state.cache))
            eval(logits, out.streams, row.streams, row.logits)
            token = next
            return (logits, next, out.streams, row)
        }

        /// The head's caches in the decoder against the head's on mlx.
        ///
        /// - Parameter pooled: false after steps that left the head's rows without its
        ///   attention, which pools the blocks: the next step that runs it catches them up.
        func assertSameHeadCaches(
            pooled: Bool = true, file: StaticString = #filePath, line: UInt = #line
        ) throws {
            let mlx = try XCTUnwrap(
                model.qwen4ExpModel.metalAttentionState(state.cache[0]), file: file, line: line)
            let metal = decoder.attentionState(try XCTUnwrap(decoder.draftSlot))
            let equal = Qwen4ExpMetalDecoderTests.bitEqual
            XCTAssertEqual(metal.keys.shape, mlx.keys.shape, "rows", file: file, line: line)
            XCTAssertTrue(equal(metal.keys, mlx.keys), "keys", file: file, line: line)
            XCTAssertTrue(equal(metal.values, mlx.values), "values", file: file, line: line)
            XCTAssertTrue(
                equal(metal.indexerKeys, mlx.indexerKeys), "indexer keys", file: file, line: line)
            guard pooled else { return }
            XCTAssertEqual(
                metal.pooled?.shape, mlx.pooled?.shape, "pooled blocks", file: file, line: line)
            if let a = metal.pooled, let b = mlx.pooled {
                XCTAssertTrue(equal(a, b), "pooled blocks", file: file, line: line)
            }
        }
    }

    /// Single steps of the whole model with the head: after each, the target's logits, the
    /// head's streams after its layer, its logits over its rows and the token it drafts
    /// match mlx's bit for bit, and the head's caches at the end.
    func draftsAfterStepsMatchMLX(prompt: Int, steps: Int, capacity: Int) throws {
        let drafting = try Drafting(prompt: prompt, pair: false, capacity: capacity)
        let decoder = drafting.decoder
        let equal = Qwen4ExpMetalDecoderTests.bitEqual
        for step in 0 ..< steps {
            let expected = try drafting.reference()
            let position = decoder.position
            try decoder.step()
            XCTAssertTrue(equal(decoder.logits(), expected.logits), "logits, step \(step)")
            XCTAssertEqual(decoder.nextToken(), expected.token, "token, step \(step)")
            XCTAssertTrue(
                equal(decoder.streams(), expected.row.streams), "head streams, step \(step)")
            XCTAssertTrue(
                equal(decoder.draftLogits(), expected.row.logits), "draft logits, step \(step)")
            XCTAssertEqual(
                decoder.draftedToken(at: position), expected.row.token, "draft, step \(step)")
            XCTAssertTrue(
                equal(decoder.draftSourceStreams(), expected.streams),
                "target streams, step \(step)")
        }
        try drafting.assertSameHeadCaches()

        // Rows without drafts: the caches go on, the last draft and its logits stay. The
        // steps cross a block of the indexer, which the head's attention has not pooled.
        decoder.draftMode = .rows
        let logits = decoder.draftLogits()
        for step in 0 ..< 5 {
            let expected = try drafting.reference()
            try decoder.step()
            XCTAssertTrue(equal(decoder.logits(), expected.logits), "logits, rows only \(step)")
            XCTAssertTrue(
                equal(decoder.draftSourceStreams(), expected.streams),
                "target streams, rows only \(step)")
        }
        XCTAssertTrue(equal(decoder.draftLogits(), logits), "draft logits, rows only")
        try drafting.assertSameHeadCaches(pooled: false)

        // And drafts again, from rows whose attention never ran.
        decoder.draftMode = .drafts
        let expected = try drafting.reference()
        let position = decoder.position
        try decoder.step()
        XCTAssertTrue(equal(decoder.logits(), expected.logits), "logits, drafts again")
        XCTAssertTrue(
            equal(decoder.streams(), expected.row.streams), "head streams, drafts again")
        XCTAssertTrue(
            equal(decoder.draftLogits(), expected.row.logits), "draft logits, drafts again")
        XCTAssertEqual(
            decoder.draftedToken(at: position), expected.row.token, "draft, drafts again")
        try drafting.assertSameHeadCaches()
    }

    func testDraftsAfterStepsMatchMLX_s5d_ac_uc_drafts_match_plain_ac_head_matches_mlx() throws {
        try draftsAfterStepsMatchMLX(prompt: 12, steps: 7, capacity: 256)
    }

    /// The same across the indexer budget, where the head's layer starts to select blocks.
    func testDraftsAcrossBudgetMatchMLX_s5d_ac_uc_drafts_match_plain_ac_head_matches_mlx() throws {
        try draftsAfterStepsMatchMLX(prompt: 2045, steps: 8, capacity: 4096)
    }

    /// Pair steps with the head, the second position kept in every other one and dropped in
    /// the rest, then a single step: the head's rows of the positions that stand match
    /// mlx's bit for bit, and its caches follow the target's through each drop.
    ///
    /// - Parameter modes: what the head does in each round, in turn. A round of its rows
    ///   alone leaves its drafts and the blocks its attention pools to the next that drafts.
    /// - Parameter prepared: each round but the first is encoded while the one before it
    ///   runs, as a generation encodes it: after the pair, or after its first position when
    ///   the second is to be dropped.
    func draftsAfterPairsMatchMLX(
        prompt: Int, rounds: Int, capacity: Int,
        modes: [Qwen4ExpMetalDecoder.DraftMode] = [.drafts], prepared: Bool = false
    ) throws {
        let drafting = try Drafting(prompt: prompt, pair: true, capacity: capacity)
        let decoder = drafting.decoder
        let equal = Qwen4ExpMetalDecoderTests.bitEqual
        var ahead: Qwen4ExpMetalDecoder.PreparedPair?
        for round in 0 ..< rounds {
            let keep = round % 2 == 0
            let mode = modes[round % modes.count]
            let first = try drafting.reference()
            let second = keep ? try drafting.reference() : nil
            let position = decoder.position
            decoder.draftMode = mode
            let commands = try decoder.submitPair(
                proposal: keep ? first.token : (first.token + 1) % 4096, prepared: ahead)
            ahead =
                prepared && round + 1 < rounds
                ? try decoder.preparePair(
                    draftMode: modes[(round + 1) % modes.count], afterDrop: !keep) : nil
            try Qwen4ExpMetalCommands.finish(commands)
            XCTAssertTrue(equal(decoder.logits(), first.logits), "logits, round \(round)")
            XCTAssertEqual(decoder.producedToken(at: position), first.token, "round \(round)")
            if mode == .drafts {
                XCTAssertTrue(
                    equal(decoder.streams(second: false), first.row.streams),
                    "head streams, round \(round)")
                XCTAssertTrue(
                    equal(decoder.draftLogits(), first.row.logits), "draft logits, round \(round)")
                XCTAssertEqual(
                    decoder.draftedToken(at: position), first.row.token, "draft, round \(round)")
            }
            if let second {
                XCTAssertTrue(
                    equal(decoder.secondLogits(), second.logits), "second logits, round \(round)")
                XCTAssertEqual(
                    decoder.producedToken(at: position + 1), second.token, "round \(round)")
                if mode == .drafts {
                    XCTAssertTrue(
                        equal(decoder.streams(second: true), second.row.streams),
                        "second head streams, round \(round)")
                    XCTAssertTrue(
                        equal(decoder.draftLogits(second: true), second.row.logits),
                        "second draft logits, round \(round)")
                    XCTAssertEqual(
                        decoder.draftedToken(at: position + 1), second.row.token,
                        "second draft, round \(round)")
                }
                XCTAssertEqual(decoder.position, position + 2)
            } else {
                try Qwen4ExpMetalCommands.finish(decoder.dropSecond())
                XCTAssertEqual(decoder.position, position + 1)
            }
            XCTAssertEqual(decoder.nextToken(), drafting.token, "next token, round \(round)")
            XCTAssertTrue(
                equal(decoder.draftSourceStreams(), (second ?? first).streams),
                "target streams, round \(round)")
            try drafting.assertSameHeadCaches(pooled: mode == .drafts)
        }
        if prepared { XCTAssertEqual(decoder.preparedPairs, rounds - 1) }
        decoder.draftMode = .drafts
        let expected = try drafting.reference()
        let position = decoder.position
        try decoder.step()
        XCTAssertTrue(equal(decoder.logits(), expected.logits), "logits, single step")
        XCTAssertTrue(equal(decoder.draftLogits(), expected.row.logits), "draft logits, single step")
        XCTAssertEqual(decoder.draftedToken(at: position), expected.row.token, "draft, single step")
        try drafting.assertSameHeadCaches()
    }

    func testDraftsAfterPairsMatchMLX_s5d_ac_uc_drafts_match_plain_ac_head_cache_follows() throws {
        try draftsAfterPairsMatchMLX(prompt: 12, rounds: 6, capacity: 256)
    }

    /// The same across the indexer budget: a dropped second position takes back the block
    /// the head's layer pooled with it.
    func testDraftsAfterPairsAcrossBudgetMatchMLX_s5d_ac_uc_drafts_match_plain_ac_head_cache_follows()
        throws
    {
        try draftsAfterPairsMatchMLX(prompt: 2043, rounds: 8, capacity: 4096)
    }

    /// Pairs encoded ahead, in turn with the head's drafts and with its rows alone, at a
    /// short context and where a pair's two positions lie on the two sides of the indexer
    /// budget: one that is kept, and one whose second position is dropped.
    func testPreparedPairsInEachModeMatchMLX_s5d_ac_uc_drafts_match_plain_ac_head_cache_follows()
        throws
    {
        let modes: [Qwen4ExpMetalDecoder.DraftMode] = [.drafts, .rows, .rows, .drafts]
        try draftsAfterPairsMatchMLX(
            prompt: 12, rounds: 9, capacity: 256, modes: modes, prepared: true)
        // Positions 2044+2045 kept, 2046+2047 dropped, 2047+2048 kept.
        try draftsAfterPairsMatchMLX(
            prompt: 2044, rounds: 9, capacity: 4096, modes: modes, prepared: true)
        // Positions 2042+2043 kept, 2044+2045 dropped, 2045+2046 kept, 2047+2048 dropped.
        try draftsAfterPairsMatchMLX(prompt: 2042, rounds: 8, capacity: 4096, prepared: true)
        // Positions 2047+2048 kept with the head's drafts, then a pair of its rows alone
        // whose second position is dropped: the blocks pooled before it stay.
        for prepared in [false, true] {
            try draftsAfterPairsMatchMLX(
                prompt: 2047, rounds: 6, capacity: 4096, modes: [.drafts, .rows],
                prepared: prepared)
        }
    }

    // MARK: - Rounds on the head's drafts

    static let prompt = (0 ..< 12).map { ($0 * 331 + 7) % 4096 }

    /// The reply `TokenIterator` decodes after ``prompt`` and its caches, the last token
    /// forwarded.
    static func plain(_ model: Qwen4ExpModel, count: Int) throws -> ([Int], [KVCache]) {
        let reference = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(prompt.last!)])), model: model,
            cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: count)
        let tokens = Array(iterator)
        eval(reference.flatMap(\.state))
        return (tokens, reference)
    }

    /// A head that drafts over the lowest tokens and the end token of ``model()``.
    static func draftingHead() throws -> Qwen4ExpMTPPredictor {
        let head = try Self.head()
        head.draftCommonTokens = 1024
        return head
    }

    /// The caches and the head's state after `tokens`, read through `generator`.
    static func prefilled(
        _ generator: Qwen4ExpMetalGreedyDecoder, _ model: Qwen4ExpModel, _ tokens: [Int],
        file: StaticString = #filePath, line: UInt = #line
    ) throws -> ([KVCache], Qwen4ExpDraftState) {
        let cache = try model.newCache(parameters: nil)
        let state = try XCTUnwrap(generator.makeDraftState(), file: file, line: line)
        XCTAssertTrue(
            try generator.prefill(tokens: tokens, cache: cache, draft: state), file: file,
            line: line)
        return (cache, state)
    }

    /// The head's drafts of a reply with every `wrong`th token off by one: a head with
    /// random weights drafts none of the tokens a model with random weights decodes.
    static func oracle(_ reply: [Int], wrong: Int) -> (Int, Int) -> Int {
        { drafted, index in
            guard index < reply.count else { return drafted }
            return index % wrong == 0 ? (reply[index] + 1) % 4096 : reply[index]
        }
    }

    /// The rows two states of the head hold and the streams they wait with, bit for bit.
    static func assertSameState(
        _ model: Qwen4ExpModel, _ actual: Qwen4ExpDraftState, rows: [KVCache],
        pending: MLXArray, _ message: String, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let equal = Qwen4ExpMetalDecoderTests.bitEqual
        let inner = model.qwen4ExpModel
        let a = try XCTUnwrap(inner.metalAttentionState(actual.cache[0]), file: file, line: line)
        let b = try XCTUnwrap(inner.metalAttentionState(rows[0]), file: file, line: line)
        XCTAssertEqual(a.keys.shape, b.keys.shape, "rows, \(message)", file: file, line: line)
        XCTAssertTrue(equal(a.keys, b.keys), "keys, \(message)", file: file, line: line)
        XCTAssertTrue(equal(a.values, b.values), "values, \(message)", file: file, line: line)
        XCTAssertTrue(
            equal(a.indexerKeys, b.indexerKeys), "indexer keys, \(message)", file: file,
            line: line)
        // The blocks the head's attention has pooled so far are the first of mlx's.
        let blocks = a.pooled?.dim(1) ?? 0
        XCTAssertLessThanOrEqual(
            blocks, b.pooled?.dim(1) ?? 0, "pooled blocks, \(message)", file: file, line: line)
        if let x = a.pooled, let y = b.pooled, blocks > 0, blocks <= y.dim(1) {
            XCTAssertTrue(
                equal(x, y[0..., ..<blocks]), "pooled blocks, \(message)", file: file, line: line)
        }
        let waiting = try XCTUnwrap(actual.pending, file: file, line: line)
        XCTAssertTrue(equal(waiting, pending), "streams, \(message)", file: file, line: line)
    }

    /// Generation with rounds on the head's drafts against `TokenIterator`: the same tokens
    /// and the same caches at every reply length, stopped by the limit or by the caller, and
    /// when it outgrows its decoder on the way; with a context that proposes too and without
    /// one; and with the head's own drafts, which miss until its rounds rest and come back.
    func
        testDraftRoundsMatchTokenIterator_s5d_ac_uc_drafts_match_plain_ac_draft_rounds_equal_plain()
        throws
    {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let head = try Self.draftingHead()
        let prompt = Self.prompt
        let longest = 24
        let reply = try Self.plain(model, count: longest).0
        // The reply with every ninth token wrong, between the prompt's tail.
        let tail = Array(prompt.suffix(4))
        let context =
            tail
            + reply.enumerated().map { index, token in
                index % 9 == 0 ? (token + 1) % 4096 : token
            } + tail

        let limited = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, head: head))
        XCTAssertTrue(limited.drafts)
        limited.draftForTesting = Self.oracle(reply, wrong: 5)
        var total = Qwen4ExpMetalGreedyDecoder.Rounds()
        for count in 1 ... longest {
            let (tokens, reference) = try Self.plain(model, count: count)
            XCTAssertEqual(tokens.count, count)
            let growing = try XCTUnwrap(
                Qwen4ExpMetalGreedyDecoder(
                    model: model, head: head, capacityBlock: 4, replyRoom: 2, spareRoom: 0))
            growing.draftForTesting = Self.oracle(reply, wrong: 5)
            for (name, generator, limit) in [
                ("limit", limited, count), ("caller", growing, nil),
            ] as [(String, Qwen4ExpMetalGreedyDecoder, Int?)] {
                for proposals in [nil, context] as [[Int]?] {
                    let message = "\(name) \(count) \(proposals == nil ? "drafts" : "both")"
                    let (cache, state) = try Self.prefilled(
                        generator, model, Array(prompt.dropLast()))
                    var got = [Int]()
                    let rounds = try XCTUnwrap(
                        generator.generate(
                            cache: cache, token: prompt.last!, context: proposals, draft: state,
                            maxTokens: limit
                        ) {
                            got.append($0)
                            return limit != nil || got.count < count
                        }, message)
                    XCTAssertEqual(got, tokens, message)
                    try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
                    XCTAssertEqual(state.rows, prompt.count + count - 1, message)
                    if proposals == nil {
                        XCTAssertEqual(rounds.pairs, rounds.drafts, message)
                    }
                    total.pairs += rounds.pairs
                    total.kept += rounds.kept
                    total.drafts += rounds.drafts
                    total.draftsKept += rounds.draftsKept
                    if count == longest {
                        print("[DRAFTS] \(message): \(rounds)")
                        XCTAssertGreaterThan(rounds.draftsKept, 0, message)
                        XCTAssertGreaterThan(rounds.drafts, rounds.draftsKept, message)
                        if proposals != nil {
                            XCTAssertGreaterThan(rounds.pairs, rounds.drafts, message)
                        } else if limit != nil {
                            // Each round was encoded while the step before it ran, after
                            // a round kept and after one dropped.
                            XCTAssertGreaterThan(rounds.pairs, rounds.kept, message)
                            XCTAssertEqual(rounds.prepared, rounds.pairs, message)
                        }
                    }
                }
            }
        }
        XCTAssertGreaterThan(total.draftsKept, 0)
        XCTAssertGreaterThan(total.drafts, total.draftsKept)
        XCTAssertGreaterThan(total.pairs, total.drafts)

        // The head's own drafts: its rounds miss, rest, and come back on probation.
        let long = 120
        let (tokens, reference) = try Self.plain(model, count: long)
        let generator = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, head: head))
        let (cache, state) = try Self.prefilled(generator, model, Array(prompt.dropLast()))
        var got = [Int]()
        let rounds = try XCTUnwrap(
            generator.generate(
                cache: cache, token: prompt.last!, context: nil, draft: state, maxTokens: long
            ) {
                got.append($0)
                return true
            })
        print("[DRAFTS] own drafts: \(rounds)")
        XCTAssertEqual(got, tokens)
        try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
        XCTAssertEqual(state.rows, prompt.count + long - 1)
        XCTAssertGreaterThan(rounds.drafts, 0)
        XCTAssertGreaterThan(rounds.single, rounds.pairs)
        // The state carries the rest to the next request.
        XCTAssertFalse(try XCTUnwrap(state.policy).allows(emitted: 0))
    }

    /// The head's policy: five drafts lost from the start rest its rounds, a probation
    /// that loses three rests twice as long, a head that keeps three drafts of four goes
    /// on, and what is left of a rest carries to the next request.
    func testHeadPolicyRestsAndCarries() {
        typealias Policy = Qwen4ExpMetalGreedyDecoder.RoundPolicy
        var policy = Policy(.head)
        var emitted = 0
        func lose(_ count: Int) {
            for _ in 0 ..< count {
                XCTAssertTrue(policy.allows(emitted: emitted))
                policy.record(kept: false, emitted: emitted)
                emitted += 1
            }
        }
        // 0.62 * 0.95^5 is the first share under 0.5.
        lose(4)
        XCTAssertTrue(policy.allows(emitted: emitted))
        lose(1)
        XCTAssertFalse(policy.allows(emitted: emitted))
        XCTAssertEqual(policy.restUntil, emitted - 1 + Policy.shortestRest)
        // 0.57 * 0.95^3 is.
        emitted = policy.restUntil
        lose(3)
        XCTAssertEqual(policy.restUntil, emitted - 1 + 2 * Policy.shortestRest)
        XCTAssertEqual(policy.carried(after: emitted).restUntil, 2 * Policy.shortestRest - 1)
        XCTAssertEqual(policy.carried(after: emitted + 1000).restUntil, 0)

        var steady = Policy(.head)
        for round in 0 ..< 400 {
            steady.record(kept: round % 4 != 0, emitted: round)
            XCTAssertTrue(steady.allows(emitted: round + 1), "round \(round)")
        }
    }

    /// The generator reads a prompt as `TokenIterator` does, in the same chunks, whole or in
    /// the segments the app stops at: the same caches bit for bit, and the head's state a row
    /// behind them.
    func
        testPrefillMatchesTokenIterator_s5d_ac_uc_drafts_match_plain_ac_draft_rounds_equal_plain()
        throws
    {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let generator = try XCTUnwrap(
            Qwen4ExpMetalGreedyDecoder(model: model, head: try Self.draftingHead()))
        let tokens = (0 ..< 23).map { ($0 * 577 + 11) % 4096 }
        for chunking in [PrefillParameters.Chunking.balanced, .remainder] {
            for segments in [[23], [9, 14], [1, 5, 17]] {
                let prefill = PrefillParameters(stepSize: 5, chunking: chunking)
                let message = "\(chunking) \(segments)"
                let reference = try model.newCache(parameters: nil)
                let cache = try model.newCache(parameters: nil)
                let state = try XCTUnwrap(generator.makeDraftState())
                var start = 0
                for length in segments {
                    let segment = Array(tokens[start ..< start + length])
                    _ = try TokenIterator(
                        input: LMInput(tokens: MLXArray(segment.map { Int32($0) })), model: model,
                        cache: reference, processor: nil, sampler: ArgMaxSampler(),
                        prefill: prefill, maxTokens: 0)
                    XCTAssertTrue(
                        try generator.prefill(
                            tokens: segment, cache: cache, draft: state, prefill: prefill),
                        message)
                    start += length
                    XCTAssertEqual(state.rows, start - 1, message)
                    XCTAssertNotNil(state.pending, message)
                }
                eval(reference.flatMap(\.state))
                try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
            }
        }
    }

    func testPrefillChunksKeepOneBoundaryEach() {
        func chunks(_ total: Int, _ step: Int, _ checkpoints: [Int]) -> [String] {
            Qwen4ExpMetalGreedyDecoder.chunks(
                total: total, stepSize: step, checkpoints: checkpoints
            ).map { "\($0.range)\($0.checkpoint.map { "@\($0)" } ?? "")" }
        }
        XCTAssertEqual(chunks(0, 8, [1]), [])
        XCTAssertEqual(chunks(5, 8, []), ["0..<5"])
        XCTAssertEqual(chunks(20, 8, []), ["0..<7", "7..<14", "14..<20"])
        XCTAssertEqual(chunks(20, 8, [17, 3]), ["0..<7@3", "7..<14", "14..<20@17"])
        // Two in one chunk split it; one at its end needs no split; none outside counts.
        XCTAssertEqual(chunks(20, 40, [6, 17, 17]), ["0..<6@6", "6..<20@17"])
        XCTAssertEqual(chunks(20, 40, [-1, 0, 20, 21]), ["0..<20@20"])
        XCTAssertEqual(chunks(20, 10, [4, 10, 12]), ["0..<4@4", "4..<10@10", "10..<20@12"])
    }

    /// The caches a prefill hands over at a boundary are those of a prefill that stopped
    /// there, up to the rounding of other batch sizes, and the head's state with them: both
    /// are read on and decoded from.
    func testPrefillCheckpointsMatchStoppingThere() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let generator = try XCTUnwrap(
            Qwen4ExpMetalGreedyDecoder(model: model, head: try Self.draftingHead()))
        let tokens = (0 ..< 40).map { ($0 * 577 + 11) % 4096 }

        // The states up to the second layer hold what rounding does to a product. After that a
        // rounded router logit can pick another of these random experts: two prefills that
        // stop at different tokens differ by up to 0.16 there.
        func assertClose(_ a: [MLXArray], _ b: [MLXArray], _ name: String) {
            XCTAssertEqual(a.map(\.shape), b.map(\.shape), name)
            XCTAssertEqual(a.map(\.dtype), b.map(\.dtype), name)
            guard a.map(\.shape) == b.map(\.shape) else { return }
            for (index, (x, y)) in zip(a, b).enumerated() {
                let (x, y) = (x.asType(.float32), y.asType(.float32))
                let scale = max(abs(y).max().item(Float.self), 1e-6)
                XCTAssertLessThan(
                    abs(x - y).max().item(Float.self) / scale, index < 6 ? 2e-2 : 0.25, "\(name), array \(index)")
            }
        }
        func reply(_ cache: [KVCache], _ state: Qwen4ExpDraftState, from count: Int) throws
            -> [Int]
        {
            var got = [Int]()
            let last = tokens.count - 1
            if count < last {
                XCTAssertTrue(
                    try generator.prefill(
                        tokens: Array(tokens[count ..< last]), cache: cache, draft: state))
            }
            _ = try XCTUnwrap(
                generator.generate(
                    cache: cache, token: tokens[last], context: nil, draft: state, maxTokens: 12
                ) {
                    got.append($0)
                    return true
                })
            return got
        }

        for (step, boundaries) in [
            (64, [36]), (64, [1]), (64, [12, 36]), (16, [15, 30, 36]), (6, [3, 20, 36]),
            (64, [39]),
        ] {
            let name = "step \(step) at \(boundaries)"
            let cache = try model.newCache(parameters: nil)
            let state = try XCTUnwrap(generator.makeDraftState())
            var kept = [Qwen4ExpMetalGreedyDecoder.PrefillCheckpoint]()
            XCTAssertTrue(
                try generator.prefill(
                    tokens: Array(tokens.dropLast()), cache: cache, draft: state,
                    checkpoints: boundaries, stepSize: step
                ) { kept.append($0) }, name)
            XCTAssertEqual(kept.map(\.count), boundaries, name)
            XCTAssertEqual(state.rows, tokens.count - 2, name)

            // The same chunks without boundaries.
            let plain = try model.newCache(parameters: nil)
            var start = 0
            for chunk in Qwen4ExpMetalGreedyDecoder.chunks(
                total: tokens.count - 1, stepSize: step, checkpoints: boundaries)
            {
                try generator.prefill(
                    tokens: Array(tokens[chunk.range]), cache: plain, draft: nil,
                    prefill: PrefillParameters(stepSize: 1 << 20))
                start = chunk.range.upperBound
            }
            XCTAssertEqual(start, tokens.count - 1, name)
            assertClose(cache.flatMap(\.state), plain.flatMap(\.state), name)

            for checkpoint in kept {
                let stopped = try model.newCache(parameters: nil)
                let stoppedState = try XCTUnwrap(generator.makeDraftState())
                XCTAssertTrue(
                    try generator.prefill(
                        tokens: Array(tokens[..<checkpoint.count]), cache: stopped,
                        draft: stoppedState), name)
                let draft = try XCTUnwrap(checkpoint.draft, name)
                XCTAssertEqual(draft.rows, checkpoint.count - 1, name)
                assertClose(
                    checkpoint.cache.flatMap(\.state) + draft.cache.flatMap(\.state)
                        + [try XCTUnwrap(draft.pending)],
                    stopped.flatMap(\.state) + stoppedState.cache.flatMap(\.state)
                        + [try XCTUnwrap(stoppedState.pending)], "\(name), \(checkpoint.count)")
                // The first tokens only: with random weights the rounding decides the rest,
                // and prefills that stopped at 15, 30 and 36 part from the fourth token on.
                let replies = (
                    try reply(checkpoint.cache, draft, from: checkpoint.count),
                    try reply(stopped, stoppedState, from: checkpoint.count)
                )
                XCTAssertEqual(replies.0.count, 12, "\(name), \(checkpoint.count)")
                XCTAssertEqual(
                    replies.0.prefix(3), replies.1.prefix(3), "\(name), \(checkpoint.count)")
            }
        }

        // Cancelled between chunks: what was read stays, and the state follows it.
        let cache = try model.newCache(parameters: nil)
        let state = try XCTUnwrap(generator.makeDraftState())
        var asked = 0
        XCTAssertThrowsError(
            try generator.prefill(
                tokens: tokens, cache: cache, draft: state, checkpoints: [], stepSize: 10,
                isCancelled: {
                    asked += 1
                    return asked > 2
                }) { _ in }
        ) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(state.rows, 19)
    }

    /// The head's state after a generation whose rounds kept some second tokens and dropped
    /// others, from drafts and from the context, ended by the limit or by the caller, with
    /// a decoder that grows or not: a row for each token of the target's caches but the
    /// last, the rows the head writes on mlx reading the same tokens one at a time, and the
    /// streams of the last. The state then continues: the next turn's prompt is read on it
    /// and decoded with its drafts.
    func testHeadStateFollowsRounds_s5d_ac_uc_drafts_match_plain_ac_head_cache_follows() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let inner = model.qwen4ExpModel
        let head = try Self.draftingHead()
        let prompt = Self.prompt
        let longest = try Self.plain(model, count: 21).0
        let tail = Array(prompt.suffix(4))

        // The last of them with every draft right and no context: a single step, then pairs
        // that are all kept, the last of which reads the reply's last token and ends it.
        for (name, limit, block, wrong) in [
            ("limit", 21, 1024, 4), ("caller", nil, 4, 4), ("kept", 20, 1024, 1 << 30),
        ] as [(String, Int?, Int, Int)] {
            let mixed = wrong == 4
            let count = limit ?? 21
            let reply = Array(longest.prefix(count))
            let context =
                tail
                + reply.enumerated().map { index, token in
                    index % 7 == 3 ? (token + 1) % 4096 : token
                } + tail
            let generator = try XCTUnwrap(
                block == 1024
                    ? Qwen4ExpMetalGreedyDecoder(model: model, head: head)
                    : Qwen4ExpMetalGreedyDecoder(
                        model: model, head: head, capacityBlock: block, replyRoom: 2,
                        spareRoom: 0))
            generator.draftForTesting = Self.oracle(reply, wrong: wrong)
            let (cache, state) = try Self.prefilled(generator, model, Array(prompt.dropLast()))

            // The same on mlx, a token at a time.
            let (target, start) = try Self.prefilled(generator, model, Array(prompt.dropLast()))
            let rows = start.cache
            var pending = try XCTUnwrap(start.pending)
            for token in [prompt.last!] + reply {
                let ids = MLXArray([Int32(token)]).reshaped(1, 1)
                head.appendRows(ids, streams: pending, target: model, cache: rows)
                pending = inner.forward(ids, cache: target).streams
                eval(pending)
                eval(rows.flatMap(\.state))
            }

            var got = [Int]()
            let rounds = try XCTUnwrap(
                generator.generate(
                    cache: cache, token: prompt.last!, context: mixed ? context : nil,
                    draft: state, maxTokens: limit
                ) {
                    got.append($0)
                    return limit != nil || got.count < count
                })
            print("[DRAFTS] head state, \(name): \(rounds)")
            XCTAssertEqual(got, reply, name)
            XCTAssertGreaterThan(rounds.draftsKept, 0, name)
            if mixed {
                XCTAssertGreaterThan(rounds.drafts, rounds.draftsKept, name)
                XCTAssertGreaterThan(rounds.kept, rounds.draftsKept, name)
                XCTAssertGreaterThan(
                    rounds.pairs - rounds.drafts, rounds.kept - rounds.draftsKept, name)
            } else {
                // A position for the token before the reply and for each of its tokens.
                XCTAssertEqual(rounds.single, 1, name)
                XCTAssertEqual(rounds.draftsKept, rounds.pairs, name)
                XCTAssertEqual(1 + 2 * rounds.pairs, count + 1, name)
            }
            XCTAssertEqual(state.rows, prompt.count + count - 1, name)
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, target)
            try Self.assertSameState(model, state, rows: rows, pending: pending, name)

            // What a keeper holds of the turn: copies of the caches and of the state's
            // snapshot, with what the rounds learnt.
            let keptCache = cache.map { $0.copy() }
            let snapshot = try XCTUnwrap(state.snapshot)
            let kept = try XCTUnwrap(
                generator.makeDraftState(
                    caches: snapshot.caches.map { $0.copy() }, streams: snapshot.streams), name)
            kept.rounds = state.rounds
            XCTAssertNotNil(kept.rounds, name)
            XCTAssertEqual(kept.rows, state.rows, name)
            XCTAssertNil(generator.makeDraftState(caches: [], streams: snapshot.streams), name)
            XCTAssertNil(generator.makeDraftState(caches: keptCache, streams: snapshot.streams), name)
            XCTAssertNil(
                generator.makeDraftState(
                    caches: snapshot.caches, streams: snapshot.streams[0..., 0..., 1...]), name)
            // Caches that are not made as the head's, and streams of another dtype.
            XCTAssertNil(
                generator.makeDraftState(caches: [CacheList()], streams: snapshot.streams), name)
            XCTAssertNil(
                generator.makeDraftState(caches: [KVCacheSimple()], streams: snapshot.streams),
                name)
            XCTAssertNil(
                generator.makeDraftState(
                    caches: [CacheList(KVCacheSimple(), KVCacheSimple())],
                    streams: snapshot.streams), name)
            // No rows beside the keys of a turn's worth of them.
            let indexed = try XCTUnwrap(snapshot.caches[0].copy() as? CacheList)[1]
            XCTAssertGreaterThan(indexed.offset, 0, name)
            XCTAssertNil(
                generator.makeDraftState(
                    caches: [CacheList(KVCacheSimple(), indexed)], streams: snapshot.streams),
                name)
            XCTAssertNil(
                generator.makeDraftState(
                    caches: snapshot.caches,
                    streams: snapshot.streams.asType(
                        snapshot.streams.dtype == .float32 ? .float16 : .float32)), name)

            // The next turn: three tokens more, then a reply.
            let turn = [77, 1500, 3021, 9]
            let reference = cache.map { $0.copy() }
            _ = try TokenIterator(
                input: LMInput(tokens: MLXArray(turn.dropLast().map { Int32($0) })), model: model,
                cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: 0)
            let iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray([Int32(turn.last!)])), model: model,
                cache: reference, processor: nil, sampler: ArgMaxSampler(), maxTokens: 12)
            let next = Array(iterator)
            eval(reference.flatMap(\.state))
            XCTAssertTrue(
                try generator.prefill(tokens: Array(turn.dropLast()), cache: cache, draft: state),
                name)
            XCTAssertEqual(state.rows, prompt.count + count + 2, name)
            generator.draftForTesting = Self.oracle(next, wrong: 4)
            got = []
            let again = try XCTUnwrap(
                generator.generate(
                    cache: cache, token: turn.last!, context: nil, draft: state, maxTokens: 12
                ) {
                    got.append($0)
                    return true
                })
            XCTAssertEqual(got, next, name)
            XCTAssertGreaterThan(again.draftsKept, 0, name)
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
            XCTAssertEqual(state.rows, prompt.count + count + 3 + 12, name)

            // The kept turn continues the same way.
            XCTAssertTrue(
                try generator.prefill(
                    tokens: Array(turn.dropLast()), cache: keptCache, draft: kept), name)
            got = []
            let restored = try XCTUnwrap(
                generator.generate(
                    cache: keptCache, token: turn.last!, context: nil, draft: kept, maxTokens: 12
                ) {
                    got.append($0)
                    return true
                })
            XCTAssertEqual(got, next, name)
            // But for the pairs encoded ahead, which the timing of the steps decides.
            var same = (restored, again)
            (same.0.prepared, same.1.prepared) = (0, 0)
            if block == 1024 {
                XCTAssertEqual(same.0, same.1, name)
            } else {
                // A decoder that grew in the first of the two runs does not in the second.
                XCTAssertGreaterThan(restored.draftsKept, 0, name)
            }
            try Qwen4ExpMetalDecoderTests.assertSameCaches(keptCache, reference)
            XCTAssertEqual(kept.rows, state.rows, name)
        }
    }

    /// The tokens a decoder drafts over besides the lowest are its own: the head keeps
    /// none of them, and another decoder made of it drafts over its own.
    func testExtraDraftTokensAreTheDecodersOwn() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let head = try Self.draftingHead()
        let wide = try XCTUnwrap(
            Qwen4ExpMetalGreedyDecoder(
                model: model, head: head, draftExtraTokens: [3000, 2000, 2000]))
        XCTAssertEqual(wide.draftRowsForTesting, 1024 + 2 + 1)
        XCTAssertEqual(head.draftExtraTokens, [])
        let narrow = try XCTUnwrap(
            Qwen4ExpMetalGreedyDecoder(model: model, head: head, draftExtraTokens: []))
        XCTAssertEqual(narrow.draftRowsForTesting, 1024 + 1)
        XCTAssertEqual(wide.draftRowsForTesting, 1024 + 2 + 1)
        head.draftExtraTokens = [2000]
        XCTAssertEqual(
            try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, head: head))
                .draftRowsForTesting, 1024 + 1 + 1)
    }

    /// Without a head, with one the decoder has nothing to draft from, with no state and
    /// with a state that does not continue the caches, a generation runs the context's
    /// rounds and single steps as before: the same tokens, caches and steps, no draft, and
    /// the state as it was.
    func testWithoutUsableHeadAsBefore_s5d_ac_uc_drafts_match_plain_ac_no_head_as_before() throws {
        let model = try Qwen4ExpMetalDecoderTests.model()
        let head = try Self.draftingHead()
        let prompt = Self.prompt
        let count = 16
        let (reply, reference) = try Self.plain(model, count: count)
        let tail = Array(prompt.suffix(4))
        let context =
            tail
            + reply.enumerated().map { index, token in
                index % 6 == 2 ? (token + 1) % 4096 : token
            } + tail

        let drafting = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, head: head))
        drafting.draftForTesting = Self.oracle(reply, wrong: 5)
        let plain = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model))
        XCTAssertFalse(plain.drafts)
        XCTAssertNil(plain.makeDraftState())
        let rowless = try Self.head()
        rowless.draftCommonTokens = 0
        let undrafted = try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, head: rowless))
        XCTAssertFalse(undrafted.drafts)
        XCTAssertNil(
            try XCTUnwrap(Qwen4ExpMetalGreedyDecoder(model: model, drafter: nil)).makeDraftState())

        func run(
            _ generator: Qwen4ExpMetalGreedyDecoder, _ state: Qwen4ExpDraftState?,
            _ message: String
        ) throws -> Qwen4ExpMetalGreedyDecoder.Rounds {
            let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
            let held = state.map { ($0.cache, $0.rows, $0.pending) }
            var got = [Int]()
            let rounds = try XCTUnwrap(
                generator.generate(
                    cache: cache, token: prompt.last!, context: context, draft: state,
                    maxTokens: count
                ) {
                    got.append($0)
                    return true
                }, message)
            XCTAssertEqual(got, reply, message)
            try Qwen4ExpMetalDecoderTests.assertSameCaches(cache, reference)
            XCTAssertEqual(rounds.drafts, 0, message)
            if let state, let held {
                XCTAssertTrue(
                    (state.cache[0] as AnyObject) === (held.0[0] as AnyObject), message)
                XCTAssertEqual(state.rows, held.1, message)
                XCTAssertTrue(state.pending === held.2, message)
            }
            return rounds
        }

        let before = try run(plain, nil, "no head")
        XCTAssertGreaterThan(before.kept, 0)
        XCTAssertGreaterThan(before.pairs, before.kept)
        // A state that continues these caches, and ones that do not: of a shorter prompt, of a
        // longer one, and one that has read nothing.
        let continuing = try Self.prefilled(drafting, model, Array(prompt.dropLast())).1
        let shorter = try Self.prefilled(drafting, model, Array(prompt.dropLast(2))).1
        let longer = try Self.prefilled(drafting, model, prompt).1
        let empty = try XCTUnwrap(drafting.makeDraftState())
        XCTAssertEqual(try run(plain, continuing, "no head, a state"), before)
        XCTAssertEqual(try run(undrafted, continuing, "a head without rows"), before)
        XCTAssertEqual(try run(drafting, nil, "no state"), before)
        XCTAssertEqual(try run(drafting, shorter, "a shorter state"), before)
        XCTAssertEqual(try run(drafting, longer, "a longer state"), before)
        XCTAssertEqual(try run(drafting, empty, "an empty state"), before)

        // Reading a prompt leaves such a state alone too, and the caches are as without it.
        let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast(4)))
        let rest = Array(prompt.dropLast().suffix(3))
        XCTAssertFalse(try drafting.prefill(tokens: rest, cache: cache, draft: shorter))
        XCTAssertEqual(shorter.rows, prompt.count - 3)
        XCTAssertFalse(try plain.prefill(tokens: [], cache: cache, draft: nil))
        // A token the model does not have, and a generation under way, throw with nothing
        // read.
        for token in [-1, .max, 1 << 40] {
            XCTAssertThrowsError(
                try drafting.prefill(tokens: [rest[0], token], cache: cache, draft: shorter))
        }
        XCTAssertEqual(shorter.rows, prompt.count - 3)
        let reading = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.dropLast()))
        var thrown = 0
        _ = try drafting.generate(
            cache: reading, token: prompt.last!, context: nil, draft: nil, maxTokens: 3
        ) { _ in
            do { try drafting.prefill(tokens: rest, cache: cache, draft: nil) } catch { thrown += 1 }
            return true
        }
        XCTAssertEqual(thrown, 3)
        try Qwen4ExpMetalDecoderTests.assertSameCaches(
            cache, try Self.prefilledInTwo(model, prompt.count - 4, rest))
    }

    /// The caches after the first `first` tokens of ``prompt`` and then `rest`, each read
    /// as `TokenIterator` reads a prompt.
    static func prefilledInTwo(_ model: Qwen4ExpModel, _ first: Int, _ rest: [Int]) throws
        -> [KVCache]
    {
        let cache = try Qwen4ExpMetalDecoderTests.prefilled(model, Array(prompt.prefix(first)))
        _ = try TokenIterator(
            input: LMInput(tokens: MLXArray(rest.map { Int32($0) })), model: model, cache: cache,
            processor: nil, sampler: ArgMaxSampler(), maxTokens: 0)
        eval(cache.flatMap(\.state))
        return cache
    }
}
