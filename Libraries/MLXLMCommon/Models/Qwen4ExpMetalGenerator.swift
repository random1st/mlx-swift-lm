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
/// The weights are those the model has when this is made, wrapped without a copy and kept:
/// a decoder already built is not checked against the model again. Updating the model's
/// weights or changing its layers afterwards is not supported; make a new one instead.
public final class Qwen4ExpMetalGreedyDecoder: @unchecked Sendable {
    private let model: Qwen4ExpModelInner
    private let dimensions: Qwen4ExpMetalDimensions
    private let layers: [Qwen4ExpMetalLayerWeights]
    private let head: Qwen4ExpMetalHeadWeights
    private var decoder: Qwen4ExpMetalDecoder?
    private var weightBuffers = [ObjectIdentifier: Qwen4ExpMetalSlice]()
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
        var share = RoundPolicy.initialShare
        var rest = RoundPolicy.shortestRest
        var restUntil = 0

        static func threshold(position: Int, indexerBudget: Int) -> Double {
            position + 2 > indexerBudget ? longThreshold : shortThreshold
        }

        static func probation(position: Int, indexerBudget: Int) -> Double {
            position + 2 > indexerBudget ? longProbation : shortProbation
        }

        func allows(emitted: Int) -> Bool { emitted >= restUntil }

        mutating func record(
            kept: Bool, emitted: Int, position: Int = 0, indexerBudget: Int = Int.max
        ) {
            share = 0.9 * share + (kept ? 0.1 : 0)
            if share < Self.threshold(position: position, indexerBudget: indexerBudget) {
                restUntil = emitted + rest
                rest = min(2 * rest, Self.longestRest)
                share = Self.probation(position: position, indexerBudget: indexerBudget)
            } else if share > Self.recovered {
                rest = Self.shortestRest
            }
        }
    }

    /// Nil when `model` is not a Qwen4Exp model, or a layer, the embedding or the head does
    /// not decode through the Metal decoder's kernels.
    public convenience init?(model: any LanguageModel) {
        self.init(model: model, minimumMatch: 4)
    }

    init?(
        model: any LanguageModel, capacityBlock: Int = 1024, replyRoom: Int = 4096,
        spareRoom: Int = 8192, minimumMatch: Int = 4
    ) {
        guard let target = model as? any Qwen4ExpMTPTarget,
            let weights = target.qwen4ExpModel.metalStepWeights(lmHead: target.qwen4ExpLMHead)
        else { return nil }
        self.model = target.qwen4ExpModel
        dimensions = weights.dimensions
        layers = weights.layers
        head = weights.head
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
        }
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
    /// - Returns: The step counts for this call, or nil with `cache` untouched and nothing handed over, when the decoder
    ///   cannot continue `cache` (after an image, or with no tokens in it); decode on mlx
    ///   then.
    public func generate(
        cache: [KVCache], token: Int, context: [Int]?, maxTokens: Int?,
        onToken: (Int) -> Bool
    ) throws -> Rounds? {
        try generate(
            cache: cache, token: token, context: context, maxTokens: maxTokens,
            checkCompletion: Qwen4ExpMetalCommands.check, onToken: onToken)
    }

    func generate(
        cache: [KVCache], token: Int, context: [Int]?, maxTokens: Int?,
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
        // Room for a reply of `replyRoom` tokens, not for the request's whole limit: an agent
        // asks for 8192 and writes a hundred, and a longer reply grows the decoder below.
        var decoder = try decoder(
            capacity: held + 1 + min(max(maxTokens ?? replyRoom, 0), replyRoom),
            pair: proposer != nil)
        guard model.metalCopyState(into: decoder, cache: cache, layers: indices) else {
            return nil
        }
        decoder.setToken(token)
        failed = true
        var commands = Qwen4ExpMetalCommands(checkCompletion: checkCompletion)
        var rounds = Rounds()
        if zeroLimit {
            // Match TokenIterator(..., maxTokens: 0): validate and forward the prompt's last token
            // into `cache` without emitting a reply token.
            try commands.enqueue(decoder.submit())
            rounds.single += 1
            try commands.wait()
            failed = false
            model.metalCopyState(from: decoder, cache: cache, layers: indices, start: held)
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
        var prepared: Qwen4ExpMetalDecoder.PreparedPair?
        var readForRound = false
        var emitted = 0
        var policy = RoundPolicy()
        // The context is the caller's: a token the embedding does not have is no proposal.
        let vocabulary = head.vocabulary
        func proposal(ahead: Int = 0) -> Int? {
            guard policy.allows(emitted: emitted), let proposal = proposer?.proposal(ahead: ahead),
                proposal >= 0, proposal < vocabulary
            else { return nil }
            return proposal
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
                workingStart = decoder.position
                decoder.setToken(current)
            }
            // The caller's thread may drain its own pool only when it exits. A pool a step
            // keeps a command buffer left autoreleased from holding one of the queue's 64
            // for the whole reply.
            let more = try autoreleasepool { () throws -> Bool in
                if let current = known {
                    // A round hands over `current` and, kept, the token after it, and takes two
                    // positions: without room for both the step is a single one, and the decoder
                    // grows after it.
                    let handed = emitted + (promptToken ? 1 : 2)
                    let proposed = proposal()
                    if let candidate = proposed, decoder.position + 1 < decoder.capacity,
                        maxTokens.map({ handed <= $0 }) ?? true
                    {
                        let position = decoder.position
                        try commands.enqueue(
                            decoder.submitPair(proposal: candidate, prepared: prepared))
                        prepared = nil
                        readForRound = false
                        rounds.pairs += 1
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
                        // A long copy usually continues. Prepare its next pair during the wait.
                        // A miss or a different proposal discards the unsubmitted buffer,
                        // and a pair that could not be prepared is encoded when it is due.
                        if decoder.position + 1 < decoder.capacity,
                            maxTokens.map({ emitted + 3 <= $0 }) ?? true,
                            let forecast = proposal(ahead: 2)
                        {
                            prepared = try? decoder.preparePair(proposal: forecast)
                        }
                        try commands.wait()
                        let first = decoder.producedToken(at: position)
                        proposer?.append(first)
                        policy.record(
                            kept: first == candidate, emitted: emitted, position: position,
                            indexerBudget: dimensions.indexerBudget)
                        if first == candidate {
                            rounds.kept += 1
                            emitted += 1
                            if !onToken(first) || emitted == maxTokens { return false }
                            let second = decoder.producedToken(at: position + 1)
                            proposer?.append(second)
                            known = second
                        } else {
                            prepared = nil
                            try commands.enqueue(decoder.dropSecond())
                            known = first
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
                        try commands.enqueue(decoder.submit())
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
                    // Out of room, or the context proposes a token and the limit leaves room
                    // for a round's two: read the token in flight before anything forwards it.
                    let round =
                        decoder.position + 1 < decoder.capacity
                        && (maxTokens.map { emitted + 2 <= $0 } ?? true) && proposal() != nil
                    if decoder.position >= decoder.capacity || round {
                        readForRound = round
                        if round, decoder.pair, let forecast = proposal(ahead: 1) {
                            prepared = try? decoder.preparePair(proposal: forecast)
                        }
                        try commands.wait()
                        let next = decoder.producedToken(at: position)
                        proposer?.append(next)
                        known = next
                        return true
                    }
                    try commands.enqueue(decoder.submit())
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
        return rounds
    }

    /// The decoder, built again when it has room for fewer than `capacity` tokens.
    ///
    /// A decoder is built with twice the room asked for, up to `spareRoom` tokens more. An
    /// agent's context grows by a tool result each request, so sizing to the need alone
    /// built a new decoder every `capacityBlock` tokens of context, and a build is seconds:
    /// 4.7 s on an M3 Max, three times in an eleven-request task. A spare block only moved
    /// the builds. Room is memory, about 110 MB a thousand tokens on Qwen4-35B-A3B, so the
    /// spare is bounded: doubling without a bound asked for 14 GB at a 60k-token context,
    /// and a buffer that cannot be allocated fails the request.
    private func decoder(capacity needed: Int, pair: Bool) throws -> Qwen4ExpMetalDecoder {
        if let decoder, decoder.capacity >= needed, decoder.pair || !pair { return decoder }
        let ratio = max(dimensions.compressRatio, 1)
        let step = max(capacityBlock, 1)
        let block = step % ratio == 0 ? step : step * ratio
        let capacity = needed + min(needed, spareRoom)
        decoder = nil
        let built = try Qwen4ExpMetalDecoder(
            dimensions: dimensions, layers: layers, head: head,
            capacity: (capacity + block - 1) / block * block, pair: pair,
            weightBuffers: weightBuffers)
        decoderBuildsForTesting += 1
        weightBuffers = built.weightBuffers
        decoder = built
        return built
    }
}
