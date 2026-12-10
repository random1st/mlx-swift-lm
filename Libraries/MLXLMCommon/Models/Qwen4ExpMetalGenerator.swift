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
public final class Qwen4ExpMetalGreedyDecoder: @unchecked Sendable {
    private let model: Qwen4ExpModelInner
    private let dimensions: Qwen4ExpMetalDimensions
    private let layers: [Qwen4ExpMetalLayerWeights]
    private let head: Qwen4ExpMetalHeadWeights
    private var decoder: Qwen4ExpMetalDecoder?
    private let lock = NSLock()
    /// A decoder's capacity is a multiple of this.
    private let capacityBlock: Int
    /// The tokens a decoder holds room for beyond the prompt when the request sets no limit;
    /// a longer reply builds a decoder with twice the room.
    private let replyRoom: Int
    /// The most room a decoder is given beyond what was asked for.
    private let spareRoom: Int

    /// Nil when `model` is not a Qwen4Exp model, or a layer, the embedding or the head does
    /// not decode through the Metal decoder's kernels.
    public convenience init?(model: any LanguageModel) {
        self.init(model: model, capacityBlock: 1024, replyRoom: 4096, spareRoom: 8192)
    }

    init?(model: any LanguageModel, capacityBlock: Int, replyRoom: Int, spareRoom: Int) {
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
    }

    /// Release the decoder's buffers; the next generation builds it again.
    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        decoder = nil
    }

    /// Decode from `token`, the last token of a prompt whose tokens before it `cache` holds,
    /// handing each token to `onToken` until it returns false or `maxTokens` are handed over.
    ///
    /// - Returns: false, with `cache` untouched and nothing handed over, when the decoder
    ///   cannot continue `cache` (after an image, or with no tokens in it); decode on mlx
    ///   then.
    public func generate(
        cache: [KVCache], token: Int, maxTokens: Int?, onToken: (Int) -> Bool
    ) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard cache.count == layers.count, let held = Self.heldTokens(cache), held > 0 else {
            return false
        }
        let indices = Array(layers.indices)
        if let maxTokens, maxTokens <= 0 { return true }
        // Room for a reply of `replyRoom` tokens, not for the request's whole limit: an agent
        // asks for 8192 and writes a hundred, and a longer reply grows the decoder below.
        var decoder = try decoder(capacity: held + 1 + min(maxTokens ?? replyRoom, replyRoom))
        guard model.metalCopyState(into: decoder, cache: cache, layers: indices) else {
            return false
        }
        var start = held
        decoder.setToken(token)

        // Step p forwards the token at p and leaves the next one in `producedToken(at: p)`.
        // The step that forwards a token is queued before the token is handed over, so a
        // token handed over is in the caches however the generation stops.
        var inFlight = decoder.submit()
        var position = held
        var emitted = 0
        var known: Int?
        while true {
            if position + 1 >= decoder.capacity {
                inFlight.waitUntilCompleted()
                let next = decoder.producedToken(at: position)
                model.metalCopyState(from: decoder, cache: cache, layers: indices, start: start)
                let room = maxTokens.map { min($0 - emitted, replyRoom) } ?? 2 * (decoder.capacity - held)
                decoder = try self.decoder(capacity: position + 2 + room)
                guard model.metalCopyState(into: decoder, cache: cache, layers: indices) else {
                    preconditionFailure("qwen4_exp metal decoder: its own caches do not copy in")
                }
                start = position + 1
                decoder.setToken(next)
                known = next
            }
            let previous = inFlight
            inFlight = decoder.submit()
            let next: Int
            if let token = known {
                next = token
                known = nil
            } else {
                previous.waitUntilCompleted()
                next = decoder.producedToken(at: position)
            }
            emitted += 1
            if !onToken(next) || emitted == maxTokens { break }
            position += 1
        }
        inFlight.waitUntilCompleted()
        model.metalCopyState(from: decoder, cache: cache, layers: indices, start: start)
        return true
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
    private func decoder(capacity needed: Int) throws -> Qwen4ExpMetalDecoder {
        if let decoder, decoder.capacity >= needed { return decoder }
        let block = capacityBlock
        let capacity = needed + min(needed, spareRoom)
        decoder = nil
        let built = try Qwen4ExpMetalDecoder(
            dimensions: dimensions, layers: layers, head: head,
            capacity: (capacity + block - 1) / block * block)
        decoder = built
        return built
    }

    /// The tokens in the attention caches, nil when they disagree or none is one.
    private static func heldTokens(_ cache: [KVCache]) -> Int? {
        var held: Int?
        for layer in cache {
            guard let list = layer as? CacheList else { continue }
            guard held == nil || held == list[0].offset else { return nil }
            held = list[0].offset
        }
        return held
    }
}
