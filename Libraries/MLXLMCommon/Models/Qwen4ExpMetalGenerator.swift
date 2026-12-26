import Foundation
import MLX
import Metal

/// Greedy decoding of a Qwen4Exp model on ``Qwen4ExpMetalDecoder``, one sequence and one
/// token a step, with the same tokens and the same caches as `TokenIterator` with
/// `ArgMaxSampler`.
///
/// The decoder copies the caches in, runs the steps back to back with one step queued ahead
/// of the token being read, and copies the caches back: the linear states whole, the keys
/// of the decoded tokens appended. Like `TokenIterator`, every token handed over has been
/// forwarded into the caches, the last one included.
///
/// Given the prompt's tokens it also runs rounds: where the context has an earlier
/// occurrence of its last tokens (``Qwen4ExpContextProposer``), a step decodes the known
/// token and the proposed next one together, and the second position is kept when the
/// first produced the proposal. The tokens and the caches are the same with rounds or
/// without.
///
/// With the model's MTP head and its state (``Qwen4ExpDraftState``) a step also runs the
/// head's row of its position and leaves the token the head drafts after the one the step
/// produced, and where the context proposes nothing the next step is a round of those
/// two. The head only proposes: the target decides every token as without it.
///
/// The weights are those the model has when this is made, wrapped without a copy and kept:
/// a decoder already built is not checked against the model again. Updating the model's
/// weights or changing its layers afterwards is not supported; make a new one instead.
public final class Qwen4ExpMetalGreedyDecoder: @unchecked Sendable {
    private let model: Qwen4ExpModelInner
    private let dimensions: Qwen4ExpMetalDimensions
    private let layers: [Qwen4ExpMetalLayerWeights]
    private let head: Qwen4ExpMetalHeadWeights
    private let target: any Qwen4ExpMTPTarget
    /// The MTP head and its weights as the decoder reads them, when it has one it can run.
    private let drafter: Qwen4ExpMTPPredictor?
    private let draftWeights: Qwen4ExpMetalDraftWeights?
    /// Replaces the head's draft of the reply's token at an index, the first being zero.
    var draftForTesting: ((_ drafted: Int, _ index: Int) -> Int)?
    private var decoder: Qwen4ExpMetalDecoder?
    private var weightBuffers = [ObjectIdentifier: Qwen4ExpMetalSlice]()
    private var weightResidency: Qwen4ExpMetalResidency?
    private(set) var decoderBuildsForTesting = 0
    var onDrainedFailureForTesting: (() -> Void)?
    private let lock = NSRecursiveLock()
    private var generating = false
    private var clearOnExit = false
    /// A decoder's capacity is a multiple of this.
    private let capacityBlock: Int
    /// The tokens a decoder holds room for beyond the prompt when the request sets no limit;
    /// a longer reply builds a decoder with twice the room.
    private let replyRoom: Int
    /// The most room a decoder is given beyond what was asked for.
    private let spareRoom: Int
    /// The shortest tail of the context whose earlier occurrence starts a round.
    private let minimumMatch: Int

    /// What the rounds of a generation came to.
    public struct Rounds: Sendable, Equatable {
        /// Steps of two positions, and those whose second position was kept.
        public var pairs = 0
        public var kept = 0
        /// Steps of one position.
        public var single = 0
        /// Of the steps of two positions, those whose second token the MTP head drafted,
        /// and those of them whose second position was kept.
        public var drafts = 0
        public var draftsKept = 0
        /// Of the steps of two positions, those encoded while the step before them ran.
        public var prepared = 0
    }

    /// Whether rounds pay: on 40 layers a prepared round costs 1.43 single steps at short
    /// context and 1.41 past the QSA indexer budget (2048 tokens), while a rejected pair
    /// costs 1.51 single steps, so rounds stay well above break-even at 0.55 of proposals kept
    /// at short context and 0.60 on QSA. The share is a moving average over about ten rounds,
    /// starting at 0.85 so an unrepetitive reply rests after four misses on QSA (five at short
    /// context); under the threshold rounds rest for `rest` tokens (starting at 32 so a brief
    /// reasoning block does not sleep through the tool call after it) and come back on
    /// probation (three misses allowed at short context, one on QSA). A probation that fails
    /// doubles the rest, up to `longestRest`, while a share back over `recovered` makes it
    /// short again.
    struct RoundPolicy {
        static let shortThreshold = 0.55
        static let longThreshold = 0.60
        static let initialShare = 0.85
        static let shortProbation = 0.72
        static let longProbation = 0.66
        static let recovered = 0.9
        static let shortestRest = 32
        static let longestRest = 2048

        /// The shares a policy turns on, and the weight of a round in the average.
        struct Tuning: Equatable {
            var rate = 0.1
            var shortThreshold = RoundPolicy.shortThreshold
            var longThreshold = RoundPolicy.longThreshold
            var initialShare = RoundPolicy.initialShare
            var shortProbation = RoundPolicy.shortProbation
            var longProbation = RoundPolicy.longProbation
            var recovered = RoundPolicy.recovered

            /// For rounds on the MTP head's drafts. The head keeps a steady share of its
            /// drafts rather than runs of them, so the average is over about twenty rounds:
            /// over ten, a head that keeps 0.7 dipped under the threshold every fifty
            /// rounds and slept through a third of a reply. A resting step still writes
            /// the head's cache entries, so rounds beat resting from about half the drafts
            /// kept, lower than they beat steps without a head. A head never comes near
            /// 0.9, so the rest is short again from 0.65.
            ///
            /// A reply the head drafts nothing of pays a rejected round for each draft
            /// lost before a rest, so the average starts and comes back from a rest close
            /// over the threshold: five drafts lost from the start rest the rounds, and
            /// three on probation.
            static let head = Tuning(
                rate: 0.05, shortThreshold: 0.5, longThreshold: 0.52, initialShare: 0.62,
                shortProbation: 0.57, longProbation: 0.57, recovered: 0.65)
        }

        let tuning: Tuning
        var share: Double
        var rest = RoundPolicy.shortestRest
        var restUntil = 0

        init(_ tuning: Tuning = Tuning()) {
            self.tuning = tuning
            share = tuning.initialShare
        }

        func allows(emitted: Int) -> Bool { emitted >= restUntil }

        mutating func record(
            kept: Bool, emitted: Int, position: Int = 0, indexerBudget: Int = Int.max
        ) {
            let long = position + 2 > indexerBudget
            share = (1 - tuning.rate) * share + (kept ? tuning.rate : 0)
            if share < (long ? tuning.longThreshold : tuning.shortThreshold) {
                restUntil = emitted + rest
                rest = min(2 * rest, Self.longestRest)
                share = long ? tuning.longProbation : tuning.shortProbation
            } else if share > tuning.recovered {
                rest = Self.shortestRest
            }
        }

        /// The policy for the request after one that handed over `emitted` tokens: what is
        /// left of a rest carries over.
        func carried(after emitted: Int) -> RoundPolicy {
            var next = self
            next.restUntil = max(restUntil - emitted, 0)
            return next
        }
    }

    /// The context's rounds kept in a row from which a round on the context's proposal
    /// leaves the head's draft out: in a copy that long the next round is the context's
    /// too, and the draft is never read.
    static let copyStreak = 4

    /// Nil when `model` is not a Qwen4Exp model, or a layer, the embedding or the head does
    /// not decode through the Metal decoder's kernels.
    public convenience init?(model: any LanguageModel) {
        self.init(model: model, minimumMatch: 4)
    }

    /// With `drafter`, the model's MTP head, generations given its state also run rounds
    /// on its drafts. The head's projections are quantized again in place at the width the
    /// decoder's kernels read (``Qwen4ExpMTPPredictor/alignForMetal(bits:groupSize:)``); a
    /// drafter that is not the model's head, or one the decoder cannot run, is left out,
    /// and ``drafts`` is false.
    ///
    /// - Parameter draftExtraTokens: tokens the head drafts over besides the lowest ids,
    ///   which hold the commonest: those of a script the lowest ids leave out. Each costs a
    ///   row of the head's product a draft. They are this decoder's: another made of the
    ///   same drafter has its own.
    public convenience init?(
        model: any LanguageModel, drafter: (any MTPDrafterModel)?, draftExtraTokens: [Int] = []
    ) {
        self.init(
            model: model, head: (drafter as? any Qwen4ExpMTPHeadProviding)?.qwen4ExpMTPHead,
            draftExtraTokens: draftExtraTokens, minimumMatch: 4)
    }

    /// - Parameter draftExtraTokens: nil for the head's own.
    init?(
        model: any LanguageModel, head drafter: Qwen4ExpMTPPredictor? = nil,
        draftExtraTokens: [Int]? = nil,
        capacityBlock: Int = 1024, replyRoom: Int = 4096, spareRoom: Int = 8192,
        minimumMatch: Int = 4
    ) {
        guard let target = model as? any Qwen4ExpMTPTarget,
            let weights = target.qwen4ExpModel.metalStepWeights(lmHead: target.qwen4ExpLMHead)
        else { return nil }
        self.model = target.qwen4ExpModel
        self.target = target
        dimensions = weights.dimensions
        layers = weights.layers
        head = weights.head
        if let drafter,
            (try? qwen4ExpValidateMTPTarget(target, configuration: drafter.configuration)) != nil,
            (try? drafter.alignForMetal()) != nil,
            let draft = drafter.metalDraftWeights(
                target: target, dtype: weights.dimensions.dtype, extraTokens: draftExtraTokens)
        {
            self.drafter = drafter
            draftWeights = draft
        } else {
            self.drafter = nil
            draftWeights = nil
        }
        self.capacityBlock = capacityBlock
        self.replyRoom = replyRoom
        self.spareRoom = spareRoom
        self.minimumMatch = minimumMatch
    }

    /// Release the decoder's buffers; the next generation builds it again.
    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        if generating {
            // Called by onToken. Keep the unretained resources alive through the drain.
            clearOnExit = true
        } else {
            decoder = nil
            weightBuffers.removeAll()
            weightResidency = nil
        }
    }

    /// Build the decoder for contexts of up to `tokens` tokens now, so the first request does
    /// not wait for it. A failure is left to that request.
    public func prepare(tokens: Int = 8192) {
        lock.lock()
        defer { lock.unlock() }
        guard !generating, decoder == nil else { return }
        _ = try? decoder(capacity: tokens, pair: true)
    }

    /// Whether the generator has an MTP head it drafts with.
    public var drafts: Bool { draftWeights != nil }

    var draftRowsForTesting: Int? { draftWeights?.rows.shape.0 }

    /// Whether `caches` are the head's own, with no rows yet or with rows the decoder
    /// copies in: of its layer's shapes and the decoder's dtype.
    private func acceptsHeadCaches(_ caches: [KVCache]) -> Bool {
        guard let drafter, caches.count == 1, drafter.owns(caches),
            let list = caches[0] as? CacheList
        else { return false }
        // Before its first row a cache has nothing to tell by, in either part.
        guard list[0].offset > 0 else { return list[1].offset == 0 }
        let dtype = dimensions.dtype
        guard let attention = model.metalAttentionState(list) else { return false }
        return attention.keys.dtype == dtype && attention.values.dtype == dtype
            && attention.indexerKeys.dtype == dtype
            && (attention.pooled == nil || attention.pooled?.dtype == dtype)
    }

    /// The head's state beside caches that hold no tokens yet; nil without a head.
    public func makeDraftState() -> Qwen4ExpDraftState? {
        drafter.map { Qwen4ExpDraftState(cache: $0.newCache()) }
    }

    /// The head's state from what ``Qwen4ExpDraftState/snapshot`` gave, which the state
    /// takes as its own: nil without a head, or for caches that are not a head's. Whether
    /// it continues a target's caches is checked when it is used.
    public func makeDraftState(caches: [KVCache], streams: MLXArray) -> Qwen4ExpDraftState? {
        guard acceptsHeadCaches(caches), streams.shape == [1, 1, dimensions.width],
            streams.dtype == dimensions.dtype
        else { return nil }
        return Qwen4ExpDraftState(cache: caches, pending: streams)
    }

    /// Read `tokens` into `cache` as `TokenIterator` reads a prompt with no token to
    /// generate, in the same chunks, so the caches hold the same bits; and, when `draft`
    /// continues `cache`, the head's rows for them into `draft`.
    ///
    /// A state continues caches it was made beside and has followed since. What is checked
    /// is the count of its rows against the count of the caches' tokens: that the rows are
    /// of the same tokens is the caller's to keep, as that `cache` holds the prompt is.
    ///
    /// - Returns: whether `draft` continues `cache` after the call: its rows followed, or
    ///   there was nothing to read into caches it continues. When it does not, it is
    ///   untouched.
    /// - Throws: for a token outside the vocabulary, and when a callback of a generation or
    ///   of another prefill calls it, which the caches are then in the hands of; `cache`
    ///   and `draft` are untouched. A call from another thread waits for that one to end,
    ///   as a generation does.
    @discardableResult
    public func prefill(
        tokens: [Int], cache: [KVCache], draft: Qwen4ExpDraftState?,
        prefill: PrefillParameters = .init()
    ) throws -> Bool {
        try reading(tokens: tokens, cache: cache, draft: draft) { ids, state, read in
            // As `LLMModel.prepareInChunks` and the iterator's step after it.
            let total = tokens.count
            let stepSize = prefill.resolvedStepSize()
            var processed = 0
            if total > stepSize {
                processed = try prefill.forEachChunk(
                    total: total, reserving: prefill.chunking == .remainder ? stepSize : 1
                ) { range in
                    read(range, nil)
                    asyncEval(cache, state?.cache ?? [], state?.pending.map { [$0] } ?? [])
                }
                if processed > 0 { eval(cache) }
            }
            read(processed ..< total, nil)
            eval(cache, state?.cache ?? [], state?.pending.map { [$0] } ?? [])
            prefill.progress?(total, total)
        }
    }

    /// The caches as they stood after some of the tokens a prefill read: the target's and,
    /// when the draft state followed them there, the head's.
    public struct PrefillCheckpoint {
        /// How many of the tokens given to the prefill the caches hold.
        public let count: Int
        public let cache: [KVCache]
        public let draft: Qwen4ExpDraftState?
    }

    /// Read `tokens` into `cache` and `draft` as ``prefill(tokens:cache:draft:prefill:)``
    /// does, handing `onCheckpoint` the caches as they stood after each of `checkpoints`
    /// tokens.
    ///
    /// The linear layers' state cannot be rewound, so the caches at a boundary used to cost
    /// a prefill that stopped there, and the few tokens past it a forward of their own: 25
    /// ms for 3 tokens on Qwen4-35B-A3B, where 500 take 400. Here the forward that crosses a
    /// boundary keeps the state there, and the attention caches are trimmed back to it.
    /// The recurrence runs in two parts there, which rounds as two chunks do.
    /// Chunks are evened out over all the tokens, and only a chunk with two boundaries
    /// inside is split between them.
    ///
    /// - Parameter checkpoints: token counts from 1 to `tokens.count`; others are ignored.
    /// - Parameter onCheckpoint: called in the order of the counts, each as soon as its
    ///   chunk is evaluated. The caches it gets are its own to keep.
    /// - Parameter isCancelled: asked before each chunk; a cancelled prefill throws
    ///   `CancellationError` with the chunks read so far in `cache` and `draft`.
    /// - Returns: as ``prefill(tokens:cache:draft:prefill:)``.
    @discardableResult
    public func prefill(
        tokens: [Int], cache: [KVCache], draft: Qwen4ExpDraftState?, checkpoints: [Int],
        stepSize: Int, isCancelled: () -> Bool = { false },
        onCheckpoint: (PrefillCheckpoint) -> Void
    ) throws -> Bool {
        try reading(tokens: tokens, cache: cache, draft: draft) { ids, state, read in
            for chunk in Self.chunks(
                total: tokens.count, stepSize: stepSize, checkpoints: checkpoints)
            {
                if isCancelled() { throw CancellationError() }
                autoreleasepool {
                    let after = chunk.checkpoint.map { $0 - chunk.range.lowerBound }
                    let streams = read(chunk.range, after)
                    eval(cache, state?.cache ?? [], state?.pending.map { [$0] } ?? [])
                    if let after, let count = chunk.checkpoint {
                        let past = chunk.range.count - after
                        onCheckpoint(
                            PrefillCheckpoint(
                                count: count, cache: Self.caches(cache, before: past),
                                draft: state.map {
                                    Qwen4ExpDraftState(
                                        // No rows are a new cache, not rows of no tokens.
                                        cache: $0.rows > past
                                            ? Self.caches($0.cache, before: past)
                                            : drafter!.newCache(),
                                        pending: contiguous(
                                            streams[0..., (after - 1) ..< after, 0...]),
                                        policy: $0.policy)
                                }))
                        for case let layer as MambaCache in cache {
                            layer.discardSpeculativeCheckpoint()
                        }
                    }
                    // Between chunks, as `PrefillParameters.forEachChunk`: the caches outgrow the
                    // buffers. After the last one the reply reuses them.
                    if chunk.range.upperBound < tokens.count { Memory.clearCache() }
                }
            }
        }
    }

    /// The chunks of a prefill of `total` tokens, at most `stepSize` long and evened out,
    /// each with the one boundary of `checkpoints` it keeps the caches at. A chunk with
    /// more of them inside ends at each but the last.
    static func chunks(total: Int, stepSize: Int, checkpoints: [Int])
        -> [(range: Range<Int>, checkpoint: Int?)]
    {
        guard total > 0 else { return [] }
        let count = (total + max(stepSize, 1) - 1) / max(stepSize, 1)
        let length = (total + count - 1) / count
        let boundaries = Set(checkpoints).sorted()
        var chunks = [(range: Range<Int>, checkpoint: Int?)]()
        var start = 0
        while start < total {
            let end = min((start / length + 1) * length, total)
            let inside = boundaries.filter { $0 > start && $0 <= end }
            for boundary in inside.dropLast() {
                chunks.append((start ..< boundary, boundary))
                start = boundary
            }
            chunks.append((start ..< end, inside.last))
            start = end
        }
        return chunks
    }

    /// Copies of `caches` without their last `count` tokens: the recurrent ones as they
    /// stood at their checkpoint.
    private static func caches(_ caches: [KVCache], before count: Int) -> [KVCache] {
        caches.map { cache in
            if let recurrent = cache as? MambaCache {
                guard count > 0 else { return recurrent.copy() }
                guard let copy = recurrent.copyAtSpeculativeCheckpoint() else {
                    preconditionFailure("qwen4_exp prefill: a linear layer kept no checkpoint")
                }
                return copy
            }
            let copy = cache.copy()
            if count > 0 { trimPromptCache([copy], numTokens: count) }
            return copy
        }
    }

    /// Run `body` with the tokens, the draft state if it continues `cache`, and what reads
    /// a range of them into both, keeping the linear layers' state after some of its tokens,
    /// and returns the range's streams.
    private func reading(
        tokens: [Int], cache: [KVCache], draft: Qwen4ExpDraftState?,
        _ body: (
            _ ids: MLXArray, _ state: Qwen4ExpDraftState?,
            _ read: (Range<Int>, _ checkpointAfter: Int?) -> MLXArray
        ) throws -> Void
    ) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !generating else { throw Qwen4ExpMetalDecoderError.concurrentGeneration }
        let vocabulary = head.vocabulary
        guard tokens.allSatisfy({ $0 >= 0 && $0 < vocabulary }) else {
            throw Qwen4ExpMetalDecoderError.invalidToken
        }
        // The caches are this call's until it returns: a callback that generates, reads a
        // prompt or clears is told so.
        generating = true
        defer {
            generating = false
            if clearOnExit {
                decoder = nil
                weightBuffers.removeAll()
                weightResidency = nil
                clearOnExit = false
            }
        }
        let total = tokens.count
        var state: Qwen4ExpDraftState?
        if let draft, acceptsHeadCaches(draft.cache),
            cache.indices.contains(model.firstAttention),
            let first = cache[model.firstAttention] as? CacheList, !first.children.isEmpty
        {
            let held = first[0].offset
            if let pending = draft.pending {
                if draft.rows == held - 1, pending.shape == [1, 1, dimensions.width],
                    pending.dtype == dimensions.dtype
                {
                    state = draft
                }
            } else if held == 0, draft.rows == 0 {
                state = draft
            }
        }
        guard total > 0 else { return state != nil }
        let ids = MLXArray(tokens.map { Int32($0) }).reshaped(1, total)
        @discardableResult
        func read(_ range: Range<Int>, _ checkpointAfter: Int?) -> MLXArray {
            let chunk = ids[0..., range]
            let streams = model.forward(chunk, cache: cache, checkpointAfter: checkpointAfter)
                .streams
            guard let state, let drafter else { return streams }
            // A row for each token but the chunk's last, whose row waits for the next one.
            let last = range.count - 1
            if let pending = state.pending {
                drafter.appendRows(
                    chunk,
                    streams: last > 0
                        ? concatenated([pending, streams[0..., ..<last, 0...]], axis: 1) : pending,
                    target: target, cache: state.cache)
            } else if last > 0 {
                drafter.appendRows(
                    chunk[0..., 1...], streams: streams[0..., ..<last, 0...], target: target,
                    cache: state.cache)
            }
            state.pending = streams[0..., last..., 0...]
            return streams
        }
        try body(ids, state, read)
        return state != nil
    }

    /// A copy of the head's caches with a row for each of the target's `held` tokens, the
    /// last one read with `token`, which the target reads next: nil without a head, or for
    /// a state that does not continue the target's caches.
    private func continuedHeadRows(_ state: Qwen4ExpDraftState, held: Int, token: Int)
        -> [KVCache]?
    {
        let dtype = dimensions.dtype
        guard let drafter, draftWeights != nil, acceptsHeadCaches(state.cache),
            let pending = state.pending, state.rows == held - 1,
            pending.shape == [1, 1, dimensions.width], pending.dtype == dtype
        else { return nil }
        let rows = state.cache.map { $0.copy() }
        drafter.appendRows(
            MLXArray([Int32(token)]).reshaped(1, 1), streams: pending, target: target,
            cache: rows)
        guard let attention = model.metalAttentionState(rows[0]), attention.keys.dim(2) == held,
            attention.keys.dtype == dtype, attention.values.dtype == dtype,
            attention.indexerKeys.dtype == dtype,
            attention.pooled == nil || attention.pooled?.dtype == dtype
        else { return nil }
        return rows
    }

    /// Copy the head's rows into the decoder's slot for them.
    private func setHeadRows(_ rows: [KVCache], in decoder: Qwen4ExpMetalDecoder) {
        guard let slot = decoder.draftSlot, let state = model.metalAttentionState(rows[0]) else {
            preconditionFailure("qwen4_exp metal decoder: the head's rows do not copy in")
        }
        decoder.setAttentionState(
            slot, keys: state.keys, values: state.values, indexerKeys: state.indexerKeys,
            pooled: state.pooled)
    }

    /// Hand the head's rows back in `draft`: `rows`, which hold `start` of them, with the
    /// ones the decoder wrote since. The last is taken off again: it read the token the last
    /// step produced, which the target has not read, so the streams it read are kept for
    /// the token that comes.
    private func keepHeadRows(
        _ rows: [KVCache], from decoder: Qwen4ExpMetalDecoder, start: Int,
        in draft: Qwen4ExpDraftState, policy: RoundPolicy?
    ) {
        guard let slot = decoder.draftSlot else { return }
        model.metalAppendAttentionState(from: decoder, slot: slot, cache: rows[0], start: start)
        trimPromptCache(rows, numTokens: 1)
        draft.cache = rows
        draft.pending = decoder.draftSourceStreams()
        draft.policy = policy
    }

    var hasDecoderForTesting: Bool {
        lock.lock()
        defer { lock.unlock() }
        return decoder != nil
    }

    func poisonArrivalsForTesting(_ value: UInt32 = 1) {
        lock.lock()
        defer { lock.unlock() }
        decoder?.setArrivalsForTesting(value)
    }

    /// Greedy decode, one token per step. Returns false if the cache cannot be continued.
    public func generate(
        cache: [KVCache], token: Int, maxTokens: Int?, onToken: (Int) -> Bool
    ) throws -> Bool {
        try generate(
            cache: cache, token: token, context: nil, maxTokens: maxTokens, onToken: onToken
        ) != nil
    }

    /// Decode from `token`, the last token of a prompt whose tokens before it `cache` holds,
    /// handing each token to `onToken` until it returns false or `maxTokens` are handed over.
    ///
    /// - Parameter context: the prompt's tokens, `token` last, for rounds; nil, or tokens
    ///   that do not end with `token`, decodes a token a step.
    /// - Parameter draft: the MTP head's state beside `cache`, for rounds on its drafts
    ///   (what continuing means, and what of it is checked, is with
    ///   ``prefill(tokens:cache:draft:prefill:)``).
    ///   A state that does not continue `cache` is left untouched, and so is every state
    ///   when the generation throws or returns nil; a generation that succeeds leaves it
    ///   continuing `cache`.
    /// - Returns: The step counts for this call, or nil with `cache` untouched and nothing handed over, when the decoder
    ///   cannot continue `cache` (after an image, or with no tokens in it); decode on mlx
    ///   then.
    public func generate(
        cache: [KVCache], token: Int, context: [Int]?, draft: Qwen4ExpDraftState? = nil,
        maxTokens: Int?, onToken: (Int) -> Bool
    ) throws -> Rounds? {
        try generate(
            cache: cache, token: token, context: context, draft: draft, maxTokens: maxTokens,
            checkCompletion: Qwen4ExpMetalCommands.check, onToken: onToken)
    }

    func generate(
        cache: [KVCache], token: Int, context: [Int]?, draft: Qwen4ExpDraftState? = nil,
        maxTokens: Int?,
        checkCompletion: @escaping (MTLCommandBufferStatus, Error?) throws -> Void,
        onToken: (Int) -> Bool
    ) throws -> Rounds? {
        lock.lock()
        defer { lock.unlock() }
        guard !generating else { throw Qwen4ExpMetalDecoderError.concurrentGeneration }
        generating = true
        var failed = false
        defer {
            generating = false
            if clearOnExit {
                decoder = nil
                weightBuffers.removeAll()
                weightResidency = nil
                clearOnExit = false
            } else if failed {
                // In-flight commands have drained; evict so a nonzero arrival counter cannot survive.
                onDrainedFailureForTesting?()
                decoder = nil
            }
        }
        guard token >= 0, token < head.vocabulary else {
            throw Qwen4ExpMetalDecoderError.invalidToken
        }
        let indices = Array(layers.indices)
        guard
            let held = model.metalAcceptsState(
                cache: cache, dimensions: dimensions, layers: layers, indices: indices)
        else {
            return nil
        }
        let zeroLimit = maxTokens.map { $0 <= 0 } ?? false
        var proposer =
            zeroLimit
            ? nil
            : context.flatMap {
                $0.last == token
                    ? Qwen4ExpContextProposer(context: $0, minimumMatch: minimumMatch) : nil
            }
        // The head's rows in a copy: `draft` changes only when the generation succeeds.
        let headRows = draft.flatMap { continuedHeadRows($0, held: held, token: token) }
        let drafting = headRows != nil
        // Room for a reply of `replyRoom` tokens, not for the request's whole limit: an agent
        // asks for 8192 and writes a hundred, and a longer reply grows the decoder below.
        var decoder = try decoder(
            capacity: held + 1 + min(max(maxTokens ?? replyRoom, 0), replyRoom),
            pair: proposer != nil)
        guard model.metalCopyState(into: decoder, cache: cache, layers: indices) else {
            return nil
        }
        if let headRows { setHeadRows(headRows, in: decoder) }
        decoder.setToken(token)
        failed = true
        var commands = Qwen4ExpMetalCommands(checkCompletion: checkCompletion)
        var rounds = Rounds()
        if zeroLimit {
            // Match TokenIterator(..., maxTokens: 0): validate and forward the prompt's last token
            // into `cache` without emitting a reply token.
            decoder.draftMode = drafting ? .rows : .off
            try commands.enqueue(decoder.submit())
            rounds.single += 1
            try commands.wait()
            failed = false
            model.metalCopyState(from: decoder, cache: cache, layers: indices, start: held)
            if let draft, let headRows {
                keepHeadRows(
                    headRows, from: decoder, start: held, in: draft, policy: draft.policy)
            }
            return rounds
        }

        // A token is handed over once the step that forwards it is queued, so a token handed
        // over is in the caches however the generation stops.
        //
        // `known` is a token read from the decoder that no step has forwarded and, but for
        // the prompt's, that has not been handed over: with it nothing is in flight, and the
        // next step is a round when the context proposes its successor. Without it the queued step
        // forwards the last token handed over, and the step after is queued behind it
        // before its token is read.
        var known: Int? = token
        var promptToken = true
        // The round after the one in flight, encoded during the wait for each way it can
        // go: the second position kept, and dropped. A round takes its proposal when it is
        // submitted, so one encoded ahead serves the context's proposal and the head's
        // draft, which is not known before the step it follows has run.
        var prepared: Qwen4ExpMetalDecoder.PreparedPair?
        var preparedDropped: Qwen4ExpMetalDecoder.PreparedPair?
        var readForRound = false
        var emitted = 0
        var policy = RoundPolicy()
        // The head drafts the token after the one a step produces, so a step that drafts is
        // read before the next is queued, and the next is a round of the token it produced
        // and the draft. `drafted` is the draft of the token after `known`; `flightDrafts`,
        // whether the step in flight leaves one. While the head's policy rests, steps run
        // its rows only and are queued ahead as without it.
        var headPolicy = draft?.policy ?? RoundPolicy(.head)
        var drafted: Int?
        var flightDrafts = false
        // The context's rounds kept in a row.
        var streak = 0
        /// What a round does with the head: its draft is for the round after, which a
        /// long copy takes from the context.
        func pairMode(context: Bool, streak: Int, drafts: Bool) -> Qwen4ExpMetalDecoder.DraftMode {
            guard drafting else { return .off }
            return drafts && !(context && streak >= Self.copyStreak) ? .drafts : .rows
        }
        // The context is the caller's: a token the embedding does not have is no proposal.
        let vocabulary = head.vocabulary
        func proposal(ahead: Int = 0) -> Int? {
            guard policy.allows(emitted: emitted), let proposal = proposer?.proposal(ahead: ahead),
                proposal >= 0, proposal < vocabulary
            else { return nil }
            return proposal
        }
        // The draft after the step at `position`, which produced the token `known` becomes:
        // the reply's token at `emitted + 1`.
        func draftedToken(after position: Int, in decoder: Qwen4ExpMetalDecoder) -> Int {
            let token = decoder.draftedToken(at: position)
            return draftForTesting?(token, emitted + 1) ?? token
        }
        var working: [KVCache]?
        var workingStart = held
        while true {
            if let current = known, decoder.position >= decoder.capacity {
                // A rollback frees a row, so growth cannot follow a pending rollback.
                // Stage intermediate state in a private copy so the caller's `cache` stays
                // untouched if rebuilding the decoder or a later command fails.
                precondition(commands.isEmpty && prepared == nil)
                let staged = working ?? cache.map { $0.copy() }
                model.metalCopyState(
                    from: decoder, cache: staged, layers: indices, start: workingStart)
                working = staged
                if let headRows, let slot = decoder.draftSlot {
                    model.metalAppendAttentionState(
                        from: decoder, slot: slot, cache: headRows[0], start: workingStart)
                }
                let room =
                    maxTokens.map { min($0 - emitted, replyRoom) }
                    ?? max(decoder.capacity - held, replyRoom)
                let needed = decoder.position + 2 + room
                // Release the local reference as well as the generator's before building.
                _ = consume decoder
                decoder = try self.decoder(capacity: needed, pair: proposer != nil)
                guard model.metalCopyState(into: decoder, cache: staged, layers: indices) else {
                    preconditionFailure(
                        "qwen4_exp metal decoder: its own caches do not copy in")
                }
                if let headRows { setHeadRows(headRows, in: decoder) }
                workingStart = decoder.position
                decoder.setToken(current)
            }
            // The caller's thread may drain its own pool only when it exits. A pool a step
            // keeps a command buffer left autoreleased from holding one of the queue's 64
            // for the whole reply.
            let more = try autoreleasepool { () throws -> Bool in
                // What the steps encoded now do with the head.
                let drafts = drafting && headPolicy.allows(emitted: emitted)
                decoder.draftMode = drafting ? (drafts ? .drafts : .rows) : .off
                if let current = known {
                    // A round hands over `current` and, kept, the token after it, and takes two
                    // positions: without room for both the step is a single one, and the decoder
                    // grows after it.
                    let handed = emitted + (promptToken ? 1 : 2)
                    // The context's proposal first: its round is encoded ahead.
                    let fromContext = proposal()
                    let proposed = fromContext ?? (drafts ? drafted : nil)
                    if let candidate = proposed, decoder.position + 1 < decoder.capacity,
                        maxTokens.map({ handed <= $0 }) ?? true
                    {
                        let position = decoder.position
                        let byHead = fromContext == nil
                        let mode = pairMode(context: !byHead, streak: streak, drafts: drafts)
                        decoder.draftMode = mode
                        let before = decoder.preparedPairs
                        try commands.enqueue(
                            decoder.submitPair(proposal: candidate, prepared: prepared))
                        if decoder.preparedPairs > before { rounds.prepared += 1 }
                        prepared = nil
                        preparedDropped = nil
                        readForRound = false
                        drafted = nil
                        rounds.pairs += 1
                        if byHead { rounds.drafts += 1 }
                        if !promptToken {
                            emitted += 1
                            if !onToken(current) {
                                // Only `current` is in the caches.
                                try commands.wait()
                                try commands.enqueue(decoder.dropSecond())
                                return false
                            }
                        }
                        promptToken = false
                        // Encode the next round during the wait. Kept, it is the context's
                        // when the copy goes on, else the head's on the draft this round
                        // leaves; dropped, the head's on the draft after the first position.
                        // A round that does not come as forecast discards the unsubmitted
                        // buffer, and one that could not be prepared is encoded when due.
                        let copies = proposal(ahead: 2) != nil
                        let draftsNext = drafting && headPolicy.allows(emitted: emitted + 1)
                        if decoder.position + 1 < decoder.capacity,
                            maxTokens.map({ emitted + 3 <= $0 }) ?? true,
                            copies || (mode == .drafts && draftsNext)
                        {
                            prepared = try? decoder.preparePair(
                                draftMode: pairMode(
                                    context: copies, streak: byHead ? 0 : streak + 1,
                                    drafts: draftsNext))
                        }
                        if mode == .drafts, decoder.position < decoder.capacity,
                            maxTokens.map({ emitted + 2 <= $0 }) ?? true
                        {
                            preparedDropped = try? decoder.preparePair(
                                draftMode: pairMode(context: false, streak: 0, drafts: true),
                                afterDrop: true)
                        }
                        try commands.wait()
                        let first = decoder.producedToken(at: position)
                        proposer?.append(first)
                        if byHead {
                            headPolicy.record(
                                kept: first == candidate, emitted: emitted, position: position,
                                indexerBudget: dimensions.indexerBudget)
                        } else {
                            policy.record(
                                kept: first == candidate, emitted: emitted, position: position,
                                indexerBudget: dimensions.indexerBudget)
                        }
                        if first == candidate {
                            rounds.kept += 1
                            if byHead { rounds.draftsKept += 1 }
                            streak = byHead ? 0 : streak + 1
                            preparedDropped = nil
                            emitted += 1
                            if !onToken(first) || emitted == maxTokens { return false }
                            let second = decoder.producedToken(at: position + 1)
                            proposer?.append(second)
                            known = second
                            if mode == .drafts {
                                drafted = draftedToken(after: position + 1, in: decoder)
                            }
                        } else {
                            streak = 0
                            prepared = preparedDropped
                            preparedDropped = nil
                            try commands.enqueue(decoder.dropSecond())
                            known = first
                            if mode == .drafts {
                                drafted = draftedToken(after: position, in: decoder)
                            }
                        }
                    } else {
                        // Read early for a round that the token then did not allow: the wait
                        // was for nothing, and counts against rounds.
                        if readForRound, proposed == nil {
                            policy.record(
                                kept: false, emitted: emitted, position: decoder.position,
                                indexerBudget: dimensions.indexerBudget)
                        }
                        readForRound = false
                        prepared = nil
                        streak = 0
                        try commands.enqueue(decoder.submit())
                        flightDrafts = drafts
                        drafted = nil
                        rounds.single += 1
                        known = nil
                        if !promptToken {
                            emitted += 1
                            if !onToken(current) || emitted == maxTokens { return false }
                        }
                        promptToken = false
                    }
                } else if !commands.isEmpty {
                    let position = decoder.position - 1
                    // Out of room, or the context proposes a token or the step in flight
                    // drafts one, and the limit leaves room for a round's two: read the token
                    // in flight before anything forwards it.
                    let round =
                        decoder.position + 1 < decoder.capacity
                        && (maxTokens.map { emitted + 2 <= $0 } ?? true)
                        && (proposal() != nil || (flightDrafts && drafts))
                    if decoder.position >= decoder.capacity || round {
                        readForRound = round
                        if round, decoder.pair {
                            prepared = try? decoder.preparePair(
                                draftMode: pairMode(
                                    context: proposal(ahead: 1) != nil, streak: streak,
                                    drafts: drafts))
                        }
                        try commands.wait()
                        let next = decoder.producedToken(at: position)
                        proposer?.append(next)
                        known = next
                        drafted = flightDrafts ? draftedToken(after: position, in: decoder) : nil
                        return true
                    }
                    try commands.enqueue(decoder.submit())
                    flightDrafts = drafts
                    rounds.single += 1
                    try commands.wait(keepingLast: true)
                    let next = decoder.producedToken(at: position)
                    proposer?.append(next)
                    emitted += 1
                    if !onToken(next) || emitted == maxTokens { return false }
                } else {
                    preconditionFailure(
                        "qwen4_exp metal decoder: nothing known and nothing in flight")
                }
                return true
            }
            if !more { break }
        }
        try commands.wait()
        failed = false
        model.metalCopyState(from: decoder, cache: cache, layers: indices, start: held)
        if let draft, let headRows {
            keepHeadRows(
                headRows, from: decoder, start: workingStart, in: draft,
                policy: headPolicy.carried(after: emitted))
        }
        return rounds
    }

    /// The decoder, built again when it has room for fewer than `capacity` tokens.
    ///
    /// A decoder is built with twice the room asked for, up to `spareRoom` tokens more. An
    /// agent's context grows by a tool result each request, so sizing to the need alone
    /// built a new decoder every `capacityBlock` tokens of context: three times in an
    /// eleven-request task, 4.7 s each on an M3 Max while the room was compiled into the
    /// kernels. It is a runtime argument now and the kernels are kept, but a build still
    /// allocates and copies the state. A spare block only moved the builds. Room is memory, about 110 MB a thousand tokens on Qwen4-35B-A3B, so the
    /// spare is bounded: doubling without a bound asked for 14 GB at a 60k-token context,
    /// and a buffer that cannot be allocated fails the request.
    ///
    /// With an MTP head every decoder has the head's slot and runs pairs: its drafts make
    /// rounds without a context.
    private func decoder(capacity needed: Int, pair: Bool) throws -> Qwen4ExpMetalDecoder {
        let pair = pair || draftWeights != nil
        if let decoder, decoder.capacity >= needed, decoder.pair || !pair { return decoder }
        let ratio = max(dimensions.compressRatio, 1)
        let step = max(capacityBlock, 1)
        let block = step % ratio == 0 ? step : step * ratio
        let capacity = needed + min(needed, spareRoom)
        decoder = nil
        let built = try Qwen4ExpMetalDecoder(
            dimensions: dimensions, layers: layers, head: head, draft: draftWeights,
            capacity: (capacity + block - 1) / block * block, pair: pair,
            weightBuffers: weightBuffers, weightResidency: weightResidency)
        decoderBuildsForTesting += 1
        weightBuffers = built.weightBuffers
        weightResidency = built.weightResidency
        decoder = built
        return built
    }
}
