// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/models/qwen4_exp.py
// The (t, h, w) positions of image prompts, the FP8 checkpoints and the shared n-gram weight
// scale follow ml-explore/mlx-lm#2141 (9e1accb7).
//
// Qwen3.8-Flash-Next and Qwen4 MoE: qwen3_next with QSA sparse attention,
// hyper-connections and an n-gram embedding (PLE).
//
// The configuration and backbone live here so that MLXLLM's `Qwen4ExpModel` and
// MLXVLM's `Qwen4MoE` share one implementation.

import Foundation
import MLX
import MLXNN

// MARK: - Configuration

public struct Qwen4ExpConfiguration: Codable, Sendable {
    package var modelType: String
    package var text: Qwen4ExpTextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case text = "text_config"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        // transformers saves a text-only model (`qwen4_moe_text`) without `text_config`.
        self.text =
            try container.decodeIfPresent(Qwen4ExpTextConfiguration.self, forKey: .text)
            ?? Qwen4ExpTextConfiguration(from: decoder)
    }
}

package struct Qwen4ExpTextConfiguration: Codable, Sendable {
    package var hiddenSize: Int
    package var hiddenLayers: Int
    package var attentionHeads: Int
    package var kvHeads: Int
    package var headDim: Int
    package var vocabularySize: Int
    package var rmsNormEps: Float
    package var ropeParameters: [String: StringOrNumber]
    package var eosTokenIds: StringOrNumber
    package var numExperts: Int
    package var numExpertsPerTok: Int
    package var moeIntermediateSize: Int
    package var sharedExpertIntermediateSize: Int
    package var linearNumKeyHeads: Int
    package var linearNumValueHeads: Int
    package var linearKeyHeadDim: Int
    package var linearValueHeadDim: Int
    package var linearConvKernelDim: Int
    package var hcCount: Int
    package var hcLowrank: Int
    package var indexerHeads: Int
    package var indexerKVHeads: Int
    package var indexerHeadDim: Int
    package var indexerBudget: Int
    package var indexerCompressRatio: Int
    package var ngramSize: Int
    package var headsPerNgram: Int
    package var ngramVocabSizeBase: Int
    package var pleEmbedDim: Int
    package var pleLayerIds: [Int]
    // config.json has no `seed`, which the n-gram hash uses.
    package var pleConvKernelSize: Int
    package var seed: Int
    package var layerTypes: [String]
    package var fullAttentionInterval: Int
    package var outputGateType: String
    package var hiddenAct: String
    package var tieWordEmbeddings: Bool
    package var mtpNumHiddenLayers: Int = 0

    // Derived from `rope_parameters` and `eos_token_id`.
    package var ropeTheta: Float = 0
    package var partialRotaryFactor: Float = 1
    // The rotary frequencies of the h and w axes in image prompts; t takes the rest.
    package var mropeSection: [Int] = [11, 11, 10]
    package var eosTokenId: Int = 0

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case eosTokenIds = "eos_token_id"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case pleEmbedDim = "ple_embed_dim"
        case pleLayerIds = "ple_layer_ids"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case seed
        case layerTypes = "layer_types"
        case fullAttentionInterval = "full_attention_interval"
        case outputGateType = "output_gate_type"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
    }

    package init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeParameters = try c.decode([String: StringOrNumber].self, forKey: .ropeParameters)
        eosTokenIds = try c.decode(StringOrNumber.self, forKey: .eosTokenIds)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decode(
            Int.self, forKey: .sharedExpertIntermediateSize)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        hcCount = try c.decode(Int.self, forKey: .hcCount)
        hcLowrank = try c.decode(Int.self, forKey: .hcLowrank)
        indexerHeads = try c.decode(Int.self, forKey: .indexerHeads)
        indexerKVHeads = try c.decode(Int.self, forKey: .indexerKVHeads)
        indexerHeadDim = try c.decode(Int.self, forKey: .indexerHeadDim)
        indexerBudget = try c.decode(Int.self, forKey: .indexerBudget)
        indexerCompressRatio = try c.decode(Int.self, forKey: .indexerCompressRatio)
        ngramSize = try c.decode(Int.self, forKey: .ngramSize)
        headsPerNgram = try c.decode(Int.self, forKey: .headsPerNgram)
        ngramVocabSizeBase = try c.decode(Int.self, forKey: .ngramVocabSizeBase)
        pleEmbedDim = try c.decode(Int.self, forKey: .pleEmbedDim)
        pleLayerIds = try c.decode([Int].self, forKey: .pleLayerIds)
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        fullAttentionInterval =
            try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? hiddenAct
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        mtpNumHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0

        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
        if layerTypes.isEmpty {
            let interval = fullAttentionInterval
            layerTypes = (0 ..< hiddenLayers).map {
                ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
            }
        }
        // transformers saves the QSA layers as "indexed_attention".
        layerTypes = layerTypes.map { $0 == "indexed_attention" ? "full_attention" : $0 }

        guard let theta = ropeParameters["rope_theta"]?.asFloat() else {
            throw DecodingError.dataCorruptedError(
                forKey: .ropeParameters, in: c,
                debugDescription: "rope_parameters needs a numeric rope_theta")
        }
        ropeTheta = theta
        partialRotaryFactor = ropeParameters["partial_rotary_factor"]?.asFloat() ?? 1
        if case .ints(let sections) = ropeParameters["mrope_section"] {
            mropeSection = sections
        }

        switch eosTokenIds {
        case .int(let id):
            eosTokenId = id
        case .ints(let ids) where !ids.isEmpty:
            eosTokenId = ids[0]
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .eosTokenIds, in: c,
                debugDescription: "eos_token_id must be an integer or a nonempty integer list")
        }
    }
}

extension Qwen4ExpConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        let args = text
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("qwen4_exp: \(message)")
        }
        guard args.layerTypes.count == args.hiddenLayers else {
            throw invalid(
                "layer_types has \(args.layerTypes.count) entries for \(args.hiddenLayers) layers")
        }
        let kinds = Set(args.layerTypes)
        guard kinds == ["linear_attention", "full_attention"] else {
            throw invalid(
                "layer_types must mix linear_attention and full_attention layers, got \(kinds.sorted())"
            )
        }
        // The PLE state lives in the linear-attention layer cache.
        for id in args.pleLayerIds {
            guard (1 ... args.hiddenLayers).contains(id),
                args.layerTypes[id - 1] == "linear_attention"
            else {
                throw invalid("ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
            }
        }
        guard args.numExpertsPerTok >= 1, args.numExpertsPerTok <= args.numExperts else {
            throw invalid(
                "num_experts_per_tok must be between 1 and num_experts (\(args.numExperts)), "
                    + "got \(args.numExpertsPerTok)")
        }
        guard args.indexerKVHeads == 1 else {
            throw invalid("indexer_kv_heads must be 1, got \(args.indexerKVHeads)")
        }
        guard args.indexerCompressRatio > 0, args.indexerBudget >= args.indexerCompressRatio else {
            throw invalid("indexer_budget must hold at least one indexer_compress_ratio block")
        }
        guard args.ngramSize >= 2, args.headsPerNgram > 0 else {
            throw invalid("ngram_size must be at least 2 and heads_per_ngram positive")
        }
        let ngramHeads = (args.ngramSize - 1) * args.headsPerNgram
        guard args.pleEmbedDim % ngramHeads == 0 else {
            throw invalid("ple_embed_dim must divide into \(ngramHeads) n-gram heads")
        }
        guard args.mropeSection.count == 3 else {
            throw invalid("rope_parameters.mrope_section must have 3 entries")
        }
    }
}

// MARK: - Norms

/// RMSNorm, optionally per `groupSize` slice; `weight` holds the folded `1 + w`.
private final class Qwen4ExpRMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    let groupSize: Int?

    init(dimensions: Int, groupSize: Int? = nil, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.groupSize = groupSize
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let groupSize else {
            return MLXFast.rmsNorm(x, weight: weight, eps: eps)
        }
        let shape = x.shape
        let grouped = x.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: eps).reshaped(shape) * weight
    }
}

/// Gated RMSNorm; the checkpoint stores `weight` as is.
private final class Qwen4ExpRMSNormGated: Module {
    let weight: MLXArray
    let eps: Float
    let sigmoidGate: Bool

    init(dimensions: Int, activation: String, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.sigmoidGate = activation == "sigmoid"
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let out = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        return (sigmoidGate ? sigmoidGated : siluGated)(out, gate)
    }
}

private let sigmoidGated = compile(shapeless: true) { (out: MLXArray, gate: MLXArray) in
    (out * sigmoid(gate.asType(.float32))).asType(out.dtype)
}

private let siluGated = compile(shapeless: true) { (out: MLXArray, gate: MLXArray) in
    (out * silu(gate.asType(.float32))).asType(out.dtype)
}

// MARK: - Rotary positions

/// RoPE at (t, h, w) positions, the axes interleaved (MRoPE).
private final class Qwen4ExpMRoPE {
    let dimensions: Int
    // The position axis of each frequency.
    let axis: MLXArray
    let inverseFrequencies: MLXArray

    init(dimensions: Int, base: Float, sections: [Int]) {
        self.dimensions = dimensions
        var axis = [Int32](repeating: 0, count: dimensions / 2)
        for a in 1 ... 2 {
            for i in stride(from: a, to: Swift.min(3 * sections[a], dimensions / 2), by: 3) {
                axis[i] = Int32(a)
            }
        }
        self.axis = MLXArray(axis)
        let exponents = MLXArray(stride(from: 0, to: dimensions, by: 2)).asType(.float32)
        inverseFrequencies = 1 / pow(MLXArray(base), exponents / Float(dimensions))
    }

    /// `x` is `[B, H, S, D]`, `positions` `[B, S, 3]`.
    func callAsFunction(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let angles = take(positions, axis, axis: -1).asType(.float32) * inverseFrequencies
        let cosine = expandedDimensions(cos(angles), axis: 1).asType(x.dtype)
        let sine = expandedDimensions(sin(angles), axis: 1).asType(x.dtype)
        let half = dimensions / 2
        let x1 = x[.ellipsis, ..<half]
        let x2 = x[.ellipsis, half ..< dimensions]
        return concatenated(
            [x1 * cosine - x2 * sine, x2 * cosine + x1 * sine, x[.ellipsis, dimensions...]],
            axis: -1)
    }
}

/// The positions the attention layers rotate the new tokens to.
private enum Qwen4ExpRotary {
    /// Text only so far: the cache offset.
    case cacheOffset
    /// Text after an image: 1D RoPE at the cache offset plus each row's shift `[B]`.
    case shifted(MLXArray, positions: MLXArray)
    /// An image prompt: `[B, S, 3]` (t, h, w) positions.
    case positions(MLXArray)

    /// The (t, h, w) positions `[B, S, 3]` the indexer keeps, `nil` for text only.
    var positions: MLXArray? {
        switch self {
        case .cacheOffset: nil
        case .shifted(_, let positions), .positions(let positions): positions
        }
    }
}

private final class Qwen4ExpRotaryEmbedding {
    let rope: RoPE
    let mrope: Qwen4ExpMRoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        let dimensions = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: dimensions, base: args.ropeTheta)
        mrope = Qwen4ExpMRoPE(
            dimensions: dimensions, base: args.ropeTheta, sections: args.mropeSection)
    }

    func callAsFunction(_ x: MLXArray, _ rotary: Qwen4ExpRotary, offset: RoPEOffset?) -> MLXArray {
        switch rotary {
        case .cacheOffset: applyRotaryPosition(rope, to: x, offset: offset)
        case .shifted(let shift, _):
            switch offset {
            case .batch(let offsets): rope(x, offset: offsets + shift)
            case .scalar(let offset): rope(x, offset: MLXArray(Int32(offset)) + shift)
            case nil: rope(x, offset: shift)
            }
        case .positions(let positions): mrope(x, positions: positions)
        }
    }
}

// MARK: - Fused projections

/// Several quantized projections of one input as one matmul.
///
/// The source modules become views of the fused storage, so the checkpoint topology and the
/// memory stay the same. A replaced source module, such as a LoRA adapter, turns the fusion
/// off until the model is prepared again; owners call ``invalidate()`` when their weights
/// are updated in place.
private final class Qwen4ExpFusedProjection {
    private var fused: QuantizedLinear?
    private var views: [QuantizedLinear] = []
    private var sizes: [Int] = []

    /// Fuse `linears` and install the views with `install`.
    func prepare(_ linears: [Linear], install: ([Linear]) throws -> Void) throws {
        if isReady(linears) { return }
        invalidate()
        guard let projection = fuseQuantizedLinearProjections(linears) else { return }
        try install(projection.sourceViews)
        views = projection.sourceViews
        sizes = views.map { $0.weight.dim(0) }
        fused = projection.fused
    }

    func invalidate() {
        fused = nil
        views = []
    }

    /// Whether the fusion is prepared and `linears` are still its views.
    func isReady(_ linears: [Linear]) -> Bool {
        fused != nil && linears.count == views.count
            && zip(linears, views).allSatisfy { $0 === $1 }
    }

    /// The fused module, for the state of a compiled trace.
    var modules: [Module] { fused.map { [$0] } ?? [] }

    /// The fused projection while `linears` are still its views.
    func linear(for linears: [Linear]) -> QuantizedLinear? {
        isReady(linears) ? fused : nil
    }

    /// The outputs of `linears` for `x`, or `nil` when the fusion does not apply.
    ///
    /// Only for fewer than 6 rows, as in decoding: mlx then runs every projection through
    /// the same matrix-vector kernel, so the outputs match the separate projections bit for
    /// bit. Its matrix kernels pick their tiling by output size, which changes the rounding.
    func callAsFunction(_ x: MLXArray, _ linears: [Linear]) -> [MLXArray]? {
        guard let fused, x.size / x.dim(-1) < 6, isReady(linears) else { return nil }
        let projected = fused(x)
        var start = 0
        return sizes.map { size in
            defer { start += size }
            return projected[.ellipsis, start ..< (start + size)]
        }
    }
}

// MARK: - QSA sparse attention

/// The raw indexer keys of one attention layer, and the pooled keys of their complete blocks.
///
/// Cache policy skips it: KV quantization and capacity would break the block indices,
/// and the Python model never quantizes these layers' caches. The pooled blocks are not
/// saved: they are rebuilt from the raw keys. After an image, the cache also keeps the
/// (t, h, w) position of every token, which the blocks rotate to and text continues from.
private final class Qwen4ExpIndexerKeyCache: BaseKVCache, AuxiliaryKVCache {
    override class var serializedClassName: String? { "MLXLLM.Qwen4ExpIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(Qwen4ExpIndexerKeyCache.self)
    }()

    static func register() {
        _ = registration
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard metaState == [""], state.count <= 2,
            state.count < 2 || state[1].ndim == 3 && state[1].dim(1) == state[0].dim(1)
        else {
            throw CorruptState()
        }
        let cache = Qwen4ExpIndexerKeyCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Corrupt prompt cache: Qwen4ExpIndexerKeyCache holds keys and optional positions."
        }
    }

    private var keys: MLXArray?
    // `[B, T, 3]` int32 (t, h, w) positions, from the first image on.
    private var positions: MLXArray?
    private var pooled: MLXArray?
    private var pooledCount = 0
    private var pooledRatio = 1
    private let step = 256

    override init() {
        Self.register()
        super.init()
    }

    /// Whether the cache keeps token positions: an image has been seen.
    var hasPositions: Bool { positions != nil && offset > 0 }

    /// The (t, h, w) position `[B, 3]` of the last token.
    var lastPosition: MLXArray? {
        guard let positions, offset > 0 else { return nil }
        return positions[0..., offset - 1, 0...]
    }

    /// `buffer` with room for `new` after its first `used` rows.
    private func reserve(_ buffer: MLXArray?, used: Int, for new: MLXArray) -> MLXArray {
        if let buffer, used + new.dim(1) <= buffer.dim(1) {
            return buffer
        }
        let steps = (step + new.dim(1) - 1) / step
        let grown = MLXArray.zeros([new.dim(0), steps * step, new.dim(2)], dtype: new.dtype)
        guard var current = buffer else {
            return grown
        }
        if used % step != 0 {
            current = current[0..., ..<used, 0...]
        }
        return concatenated([current, grown], axis: 1)
    }

    /// Append `newKeys` `[B, S, D]` and return every key so far. `newPositions` `[B, S, 3]`
    /// are the new tokens' (t, h, w) positions, required once the cache keeps positions.
    func append(_ newKeys: MLXArray, positions newPositions: MLXArray?) -> MLXArray {
        let previous = offset
        keys = reserve(keys, used: previous, for: newKeys)
        offset += newKeys.dim(1)
        keys![0..., previous ..< offset, 0...] = newKeys
        if let newPositions {
            if positions == nil, previous > 0 {
                // Text before the first image sits at its index on every axis.
                let index = broadcast(
                    MLXArray.arange(0, previous, dtype: .int32).reshaped(1, previous, 1),
                    to: [newKeys.dim(0), previous, 3])
                positions = reserve(nil, used: 0, for: index)
                positions![0..., ..<previous, 0...] = index
            }
            positions = reserve(positions, used: previous, for: newPositions)
            positions![0..., previous ..< offset, 0...] = newPositions.asType(.int32)
        } else {
            precondition(positions == nil, "Qwen4ExpIndexerKeyCache needs the token positions")
        }
        return keys![0..., ..<offset, 0...]
    }

    /// The pooled keys `[B, offset / ratio, D]` of every complete block.
    ///
    /// `pool(keys, first, starts)` pools the raw keys of the blocks from `first` on;
    /// `starts` holds the (t, h, w) positions of their first tokens when the cache keeps
    /// positions. It runs only on blocks completed since the last call.
    func pooledBlocks(ratio: Int, pool: (MLXArray, Int, MLXArray?) -> MLXArray) -> MLXArray {
        if ratio != pooledRatio {
            pooledRatio = ratio
            pooledCount = 0
        }
        let blockCount = offset / ratio
        if blockCount > pooledCount, let keys {
            let first = pooledCount
            let rows = (first * ratio) ..< (blockCount * ratio)
            let starts = positions.map { $0[0..., rows, 0...][0..., .stride(by: ratio), 0...] }
            let new = pool(keys[0..., rows, 0...], first, starts)
            pooled = reserve(pooled, used: first, for: new)
            pooled![0..., first ..< blockCount, 0...] = new
            pooledCount = blockCount
        }
        guard let pooled else {
            preconditionFailure("Qwen4ExpIndexerKeyCache has no complete block")
        }
        return pooled[0..., ..<blockCount, 0...]
    }

    /// The pooled keys `[B, blocks, D]` of the blocks pooled so far, the first `ratio` tokens
    /// each, or nil before the first pooling.
    func pooledKeys(ratio: Int) -> MLXArray? {
        guard let pooled, pooledCount > 0, pooledRatio == ratio else { return nil }
        return pooled[0..., ..<pooledCount, 0...]
    }

    /// Take `pooled` `[B, blocks, D]` as every block pooled so far with `ratio`, as the
    /// Metal decoder pooled them.
    func setPooled(_ pooled: MLXArray, ratio: Int) {
        self.pooled = pooled
        pooledCount = pooled.dim(1)
        pooledRatio = ratio
    }

    override func innerState() -> [MLXArray] {
        [keys, positions, pooled].compactMap { $0 }
    }

    override var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            return [keys, positions].compactMap { buffer in
                buffer.map { offset == $0.dim(1) ? $0 : $0[0..., ..<offset, 0...] }
            }
        }
        set {
            precondition(newValue.count <= 2, "Qwen4ExpIndexerKeyCache state holds two arrays")
            keys = newValue.first
            positions = newValue.count > 1 ? newValue[1] : nil
            offset = keys?.dim(1) ?? 0
            pooled = nil
            pooledCount = 0
        }
    }

    override var isTrimmable: Bool { true }

    // A block that loses a token is pooled again once it is complete.
    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        pooledCount = Swift.min(pooledCount, offset / pooledRatio)
        if offset == 0 {
            positions = nil
        }
        return trimmed
    }

    override func copy() -> any KVCache {
        let new = Qwen4ExpIndexerKeyCache()
        let s = state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        if let pooled, pooledCount > 0 {
            new.pooled = pooled[0..., ..<pooledCount, 0...]
            new.pooledCount = pooledCount
            new.pooledRatio = pooledRatio
        }
        return new
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("Qwen4ExpIndexerKeyCache stores indexer keys; use append(_:)")
    }
}

/// Select, per query, a budget of compressed key blocks.
private final class Qwen4ExpQSAIndexer: Module {
    let heads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4ExpRMSNorm
    let rotary: Qwen4ExpRotaryEmbedding
    // Block n starts at position n * compress_ratio.
    let blockRope: RoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        heads = args.indexerHeads
        headDim = args.indexerHeadDim
        tokenBudget = args.indexerBudget
        compressRatio = args.indexerCompressRatio
        blockTopK = tokenBudget / compressRatio
        _indexQKProj.wrappedValue = Linear(
            args.hiddenSize, (heads + args.indexerKVHeads) * headDim, bias: false)
        _qLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        rotary = Qwen4ExpRotaryEmbedding(args)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        blockRope = RoPE(dimensions: rotaryDim, base: args.ropeTheta, scale: Float(compressRatio))
        super.init()
    }

    /// Pool raw keys `[B, n * ratio, D]` into `[B, n, D]` blocks, the first being block `first`.
    /// Each block rotates to its first token: `starts` `[B, n, 3]` after an image.
    private func pool(_ keys: MLXArray, first: Int, starts: MLXArray?) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = kLayerNorm(blocks.asType(.float32).mean(axis: 2).asType(keys.dtype))
        guard let starts else {
            return blockRope(pooled, offset: first)
        }
        return rotary.mrope(expandedDimensions(pooled, axis: 1), positions: starts)[0..., 0]
    }

    /// The queries and pooled block keys the selection scores, after the new keys are cached,
    /// or `nil` when every visible token fits in the budget.
    private func prepare(
        _ x: MLXArray, projected: MLXArray?, cache: Qwen4ExpIndexerKeyCache?,
        rotary position: Qwen4ExpRotary
    ) -> (queries: MLXArray, pooled: MLXArray, offset: Int, kvLength: Int)? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        let qk = projected ?? indexQKProj(x)
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(B, S, heads, headDim)
        // One key head (`indexer_kv_heads` is 1).
        var rawK = qk[.ellipsis, split...].reshaped(B, S, headDim)

        let offset = cache?.offset ?? 0
        if let cache {
            rawK = cache.append(rawK, positions: position.positions)
        }
        let kvLength = rawK.dim(1)

        // Every visible token fits in the budget: the causal mask is enough.
        if kvLength <= tokenBudget {
            return nil
        }

        // Left padding is not supported, so each row's blocks start at position 0.
        let blockCount = kvLength / r
        let pooled =
            cache?.pooledBlocks(ratio: r) { pool($0, first: $1, starts: $2) }
            ?? pool(
                rawK[0..., ..<(blockCount * r), 0...], first: 0,
                starts: position.positions.map {
                    $0[0..., ..<(blockCount * r), 0...][0..., .stride(by: r), 0...]
                })

        let queries = rotary(
            qLayerNorm(q).transposed(0, 2, 1, 3), position, offset: .scalar(offset))
        return (queries, pooled, offset, kvLength)
    }

    /// The blocks a few decoded tokens of one row read, for ``qwen4ExpQSADecodeAttention``, or
    /// `nil` when the causal mask is enough.
    func decodeBlocks(
        _ x: MLXArray, projected: MLXArray?, cache: Qwen4ExpIndexerKeyCache,
        rotary position: Qwen4ExpRotary
    ) -> Qwen4ExpBlockSelection? {
        guard
            let (queries, pooled, offset, _) = prepare(
                x, projected: projected, cache: cache, rotary: position)
        else { return nil }
        let blockCount = pooled.dim(1)
        let scores = qwen4ExpQSABlockScores(
            queries: queries[0], keys: pooled[0], first: offset, ratio: compressRatio)
        let k = Swift.min(blockTopK, blockCount)
        let top = argPartition(scores, kth: blockCount - k, axis: -1)[0..., (blockCount - k)...]
        return Qwen4ExpBlockSelection(top: stopGradient(top), first: offset)
    }

    /// Per block: the sum over the heads of relu(q.k), float32 `[B, S, blocks]`.
    private func blockScores(queries: MLXArray, pooled: MLXArray) -> MLXArray {
        let keys = expandedDimensions(pooled.asType(.float32), axis: 1).swappedAxes(-1, -2)
        return maximum(matmul(queries.asType(.float32), keys), 0).sum(axis: 1)
    }

    /// The key rows each query of a one-row prefill reads, for ``Qwen4ExpSparseAttention``, or
    /// `nil` when the causal mask is enough.
    func prefillRows(
        _ x: MLXArray, projected: MLXArray?, cache: Qwen4ExpIndexerKeyCache?,
        rotary position: Qwen4ExpRotary
    ) -> MLXArray? {
        guard
            let (queries, pooled, offset, _) = prepare(
                x, projected: projected, cache: cache, rotary: position)
        else { return nil }
        return qwen4ExpSelectBlocks(
            scores: blockScores(queries: queries, pooled: pooled)[0], first: offset,
            budget: blockTopK, ratio: compressRatio)
    }

    /// The key positions each query reads, or `nil` when the causal mask is enough.
    func callAsFunction(
        _ x: MLXArray, projected: MLXArray? = nil, cache: Qwen4ExpIndexerKeyCache?,
        rotary position: Qwen4ExpRotary
    ) -> Qwen4ExpSelection? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        guard
            let (queries, pooled, offset, kvLength) = prepare(
                x, projected: projected, cache: cache, rotary: position)
        else { return nil }
        let blockCount = kvLength / r

        var scores = blockScores(queries: queries, pooled: pooled)

        // Only blocks fully in the query's past.
        let queryPositions = MLXArray(Int32(offset)) + MLXArray.arange(0, S, dtype: .int32)
        let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), r)
        let visible = broadcast(
            MLXArray.arange(0, blockCount, dtype: .int32)
                .< expandedDimensions(completeBlocks, axis: 1),
            to: [B, S, blockCount])
        scores = MLX.where(visible, scores, MLXArray(-Float.infinity))

        let k = Swift.min(blockTopK, blockCount)
        let top = stopGradient(argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        let picked = takeAlong(visible, top, axis: -1)

        // The picked blocks, then each query's own partial block (the reference's `tail`):
        // its positions up to the query.
        let blocks = concatenated(
            [
                top.asType(.int32),
                broadcast(expandedDimensions(completeBlocks, axis: 1), to: [B, S, 1]),
            ],
            axis: -1)
        let tokens =
            (expandedDimensions(blocks, axis: -1) * Int32(r) + MLXArray.arange(0, r, dtype: .int32))
            .reshaped(B, S, -1)
        let queryColumns = expandedDimensions(
            MLXArray.arange(kvLength - S, kvLength, dtype: .int32), axis: 1)
        let blockPicked = concatenated([picked, MLXArray.ones([B, S, 1], dtype: .bool)], axis: -1)
        let valid = repeated(blockPicked, count: r, axis: -1) .&& (tokens .<= queryColumns)
        // The own block can run past the keys: those positions are masked.
        return Qwen4ExpSelection(
            tokens: minimum(tokens, Int32(kvLength - 1)), valid: stopGradient(valid))
    }
}

/// The blocks a few decoded tokens at positions `first`, `first + 1`, ... read: each token's
/// row of picked blocks `top`, then its own block up to its position.
private struct Qwen4ExpBlockSelection {
    let top: MLXArray
    let first: Int
}

/// The key positions `[B, S, K]` each query reads, and which of them are valid.
private struct Qwen4ExpSelection {
    let tokens: MLXArray
    let valid: MLXArray

    /// The selection as a boolean mask `[B, 1, S, keys]`.
    func mask(keys: Int) -> MLXArray {
        let columns = MLX.where(valid, tokens, MLXArray(Int32(keys)))
        let keep = putAlong(
            MLXArray.zeros([tokens.dim(0), tokens.dim(1), keys + 1], dtype: .bool), columns,
            values: broadcast(MLXArray(true), to: columns.shape), axis: -1)
        return expandedDimensions(keep[.ellipsis, ..<keys], axis: 1)
    }
}

/// A LoRA on one projection in PEFT's layout: `a` `[rank, in]`, `b` `[out, rank]` with the
/// adapter's scale folded in, both in the activation dtype. Its delta is `(x·aᵀ)·bᵀ`, each
/// product rounded to that dtype as mlx rounds a matmul, which the Metal decoder repeats.
struct Qwen4ExpLoRA {
    let a: MLXArray
    let b: MLXArray

    func callAsFunction(_ x: MLXArray) -> MLXArray { matmul(matmul(x, a.T), b.T) }
}

/// The LoRAs on a full-attention layer's projections. A plain class rather than a Module:
/// loading and updating parameters never see it, and the projections stay the checkpoint's
/// own, so the fused input projection and the Metal decoder keep working with it.
final class Qwen4ExpAttentionLoRA {
    var q: Qwen4ExpLoRA?
    var k: Qwen4ExpLoRA?
    var v: Qwen4ExpLoRA?
    var o: Qwen4ExpLoRA?
    /// What the Metal decoder reads, built once so its wrapped buffers are reused.
    var metal: (input: Qwen4ExpMetalLoRAWeights?, output: Qwen4ExpMetalLoRAWeights?)?

    var isEmpty: Bool { q == nil && k == nil && v == nil && o == nil }
}

/// Why a LoRA could not be installed.
public struct Qwen4ExpLoRAError: LocalizedError {
    public let message: String
    public var errorDescription: String? { message }
}

private final class Qwen4ExpAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    // q_proj also carries the output gate.
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4ExpQSAIndexer
    let rotary: Qwen4ExpRotaryEmbedding
    let lora = Qwen4ExpAttentionLoRA()

    init(_ args: Qwen4ExpTextConfiguration) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        headDim = args.headDim
        scale = pow(Float(headDim), -0.5)
        let d = args.hiddenSize
        _qProj.wrappedValue = Linear(d, heads * headDim * 2, bias: false)
        _kProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, d, bias: false)
        _qNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpQSAIndexer(args)
        rotary = Qwen4ExpRotaryEmbedding(args)
        super.init()
    }

    private var projections: [Linear] { [qProj, kProj, vProj, indexer.indexQKProj] }
    private let inputProjection = Qwen4ExpFusedProjection()

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { inputProjection.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { inputProjection.isReady(projections) }
    var fusedModules: [Module] { inputProjection.modules }
    var fusedInputProjection: QuantizedLinear? { inputProjection.linear(for: projections) }

    func prepareFusedProjection() throws {
        try inputProjection.prepare(projections) { views in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(views[0]), "k_proj": .value(views[1]),
                    "v_proj": .value(views[2]),
                ]), verify: [])
            try indexer.update(
                modules: ModuleChildren(values: ["index_qk_proj": .value(views[3])]),
                verify: [])
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        rotary position: Qwen4ExpRotary
    ) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        // `cache` holds the attention keys and values, then the indexer keys.
        let kvCache = cache?[0]
        let indexerCache = cache.map { list -> Qwen4ExpIndexerKeyCache in
            guard let keys = list[1] as? Qwen4ExpIndexerKeyCache else {
                preconditionFailure(
                    "qwen4_exp attention cache must come from newCache(parameters:)")
            }
            return keys
        }

        let projected = inputProjection(x, projections)
        func adapted(_ y: MLXArray, _ lora: Qwen4ExpLoRA?) -> MLXArray {
            lora.map { y + $0(x) } ?? y
        }
        let qSplit = adapted(projected?[0] ?? qProj(x), lora.q).reshaped(B, S, heads, -1)
            .split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, S, -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        var keys = kNorm(adapted(projected?[1] ?? kProj(x), lora.k).reshaped(B, S, kvHeads, -1))
            .transposed(0, 2, 1, 3)
        let values = adapted(projected?[2] ?? vProj(x), lora.v).reshaped(B, S, kvHeads, -1)
            .transposed(0, 2, 1, 3)

        let offset = kvCache?.ropeOffset
        queries = rotary(queries, position, offset: offset)
        keys = rotary(keys, position, offset: offset)

        if S <= qwen4ExpKernelRows, B == 1, let indexerCache,
            let cache = kvCache as? KVCacheSimple,
            type(of: cache) == KVCacheSimple.self,
            qwen4ExpSupportsQSADecode(
                heads: heads, kvHeads: kvHeads, dims: headDim, indexerDims: indexer.headDim,
                dtype: queries.dtype)
        {
            let output: MLXArray
            if let blocks = indexer.decodeBlocks(
                x, projected: projected?[3], cache: indexerCache, rotary: position)
            {
                // A few decoded tokens read only their selected keys, by index, from the cache
                // buffers.
                _ = cache.update(keys: keys, values: values)
                output = qwen4ExpQSADecodeAttention(
                    queries: queries, keys: cache.keys!, values: cache.values!, top: blocks.top,
                    first: blocks.first, ratio: indexer.compressRatio, scale: scale)
            } else {
                output = attentionWithCacheUpdate(
                    queries: queries, keys: keys, values: values, cache: cache, scale: scale,
                    mask: mask)
            }
            return outputProjection(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
        }
        if B == 1, let cache = kvCache as? KVCacheSimple, type(of: cache) == KVCacheSimple.self,
            Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: headDim, dtype: queries.dtype)
        {
            let output: MLXArray
            if let rows = indexer.prefillRows(
                x, projected: projected?[3], cache: indexerCache, rotary: position)
            {
                // Prefill reads only the selected keys, in one kernel, from the cache buffers.
                _ = cache.update(keys: keys, values: values)
                output = expandedDimensions(
                    Qwen4ExpSparseAttention.attention(
                        queries: queries[0], keys: cache.keys![0], values: cache.values![0],
                        indices: rows, scale: scale),
                    axis: 0)
            } else {
                output = attentionWithCacheUpdate(
                    queries: queries, keys: keys, values: values, cache: cache, scale: scale,
                    mask: mask)
            }
            return outputProjection(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
        }
        let selection = indexer(
            x, projected: projected?[3], cache: indexerCache, rotary: position)
        let output: MLXArray
        if let selection, S == 1, let kvCache, type(of: kvCache) == KVCacheSimple.self {
            // Decode reads only the selected keys.
            let (cachedKeys, cachedValues) = kvCache.update(keys: keys, values: values)
            let rows = expandedDimensions(selection.tokens, axis: -1)
            output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: takeAlong(cachedKeys, rows, axis: 2),
                values: takeAlong(cachedValues, rows, axis: 2), scale: scale,
                mask: .array(expandedDimensions(selection.valid, axis: 1)))
        } else {
            // The selection is causal and has no padding: it replaces `mask`.
            let keyCount = (kvCache?.offset ?? 0) + S
            output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: kvCache, scale: scale,
                mask: selection.map { .array($0.mask(keys: keyCount)) } ?? mask)
        }
        return outputProjection(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
    }

    private func outputProjection(_ z: MLXArray) -> MLXArray {
        let y = oProj(z)
        return lora.o.map { y + $0(z) } ?? y
    }

    /// Installs a LoRA on `projection` (q_proj, k_proj, v_proj or o_proj) in PEFT's layout.
    func installLoRA(projection: String, a: MLXArray, b: MLXArray, scale: Float) throws {
        let linear: Linear
        switch projection {
        case "q_proj": linear = qProj
        case "k_proj": linear = kProj
        case "v_proj": linear = vProj
        case "o_proj": linear = oProj
        default: throw Qwen4ExpLoRAError(message: "no LoRA target \(projection) in attention")
        }
        let (outputs, inputs) = linear.shape
        guard a.ndim == 2, b.ndim == 2, a.dim(1) == inputs, b.dim(0) == outputs,
            a.dim(0) == b.dim(1)
        else {
            throw Qwen4ExpLoRAError(
                message: "\(projection): LoRA shapes \(a.shape) and \(b.shape) do not fit "
                    + "\(outputs)x\(inputs)")
        }
        let dtype = (linear as? QuantizedLinear)?.scales.dtype ?? linear.weight.dtype
        let adapter = Qwen4ExpLoRA(a: a.asType(dtype), b: (b * scale).asType(dtype))
        eval(adapter.a, adapter.b)
        switch projection {
        case "q_proj": lora.q = adapter
        case "k_proj": lora.k = adapter
        case "v_proj": lora.v = adapter
        default: lora.o = adapter
        }
        lora.metal = nil
    }

    /// The LoRAs as the Metal decoder adds them, or nil when it cannot: no LoRA gives
    /// `(nil, nil)`. The input projection's is q, k and v side by side over the fused rows,
    /// a zero LoRA standing in for one not installed; the indexer's rows get none.
    func metalLoRA() -> (input: Qwen4ExpMetalLoRAWeights?, output: Qwen4ExpMetalLoRAWeights?)? {
        if let built = lora.metal { return built }
        guard !lora.isEmpty else { return (nil, nil) }
        func pack(_ parts: [(Qwen4ExpLoRA?, Linear)]) -> Qwen4ExpMetalLoRAWeights?? {
            let present = parts.compactMap(\.0)
            guard let first = present.first else { return .some(nil) }
            let rank = first.a.dim(0)
            let inputs = parts[0].1.shape.1
            guard present.allSatisfy({ $0.a.dim(0) == rank && $0.a.dtype == first.a.dtype }),
                parts.allSatisfy({ $0.1.shape.1 == inputs })
            else { return nil }
            let dtype = first.a.dtype
            let a = concatenated(
                parts.map { $0.0?.a ?? MLXArray.zeros([rank, inputs], dtype: dtype) }, axis: 0)
            let b = concatenated(
                parts.map { $0.0?.b ?? MLXArray.zeros([$0.1.shape.0, rank], dtype: dtype) },
                axis: 0)
            eval(a, b)
            var ends = [Int]()
            for part in parts { ends.append((ends.last ?? 0) + part.1.shape.0) }
            return .some(Qwen4ExpMetalLoRAWeights(a: a, b: b, rank: rank, ends: ends))
        }
        guard let input = pack([(lora.q, qProj), (lora.k, kProj), (lora.v, vProj)]),
            let output = pack([(lora.o, oProj)])
        else { return nil }
        lora.metal = (input, output)
        return (input, output)
    }
}

// MARK: - Gated DeltaNet

/// The cache slots after the first `split` tokens of a speculative verify step, which the cache
/// restores when the step's drafts are rejected.
private final class Qwen4ExpRecurrentCheckpoint {
    let split: Int
    var slots: [Int: MLXArray] = [:]

    init(split: Int) {
        self.split = split
    }

    /// The last `n` steps of `x`, the cached steps then the new ones, after `split` new ones.
    func window(_ x: MLXArray, n: Int) -> MLXArray {
        contiguous(x[0..., split ..< (split + n)])
    }

    /// Save the slots on `cache`, before it advances over the step.
    func save(to cache: ArraysCache) {
        guard let cache = cache as? MambaCache else { return }
        cache.saveSpeculativeCheckpoint(
            states: slots.keys.sorted().map { slots[$0]! }, advancedBy: split)
    }
}

/// What one layer of a captured speculative round writes, for its rollback (see
/// ``rollbackGatedDeltaRound(cache:captures:width:keep:)``): the PLE adds the windows of its
/// slots, and the deltanet appends the whole capture to `sink`.
private final class Qwen4ExpRoundCapture {
    let sink: GatedDeltaRoundCaptureSink
    var windows: [GatedDeltaRoundWindow] = []

    init(sink: GatedDeltaRoundCaptureSink) {
        self.sink = sink
    }
}

/// The last `n` steps of `x`; a right-padded row ends at its length.
private func keepLast(_ x: MLXArray, n: Int, lengths: MLXArray?) -> MLXArray {
    guard let lengths else {
        // A copy: a slice would keep all of `x` alive in the cache.
        return contiguous(x[0..., (x.dim(1) - n)...])
    }
    var positions =
        clip(lengths, min: 0, max: x.dim(1) - n)[0..., .newAxis]
        + MLXArray.arange(0, n, dtype: .int32)
    if x.ndim == 3 {
        positions = positions[.ellipsis, .newAxis]
    }
    return takeAlong(x, positions, axis: 1)
}

private final class Qwen4ExpGatedDeltaNet: Module {
    let numValueHeads: Int
    let numKeyHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4ExpRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear
    private let inputProjection = Qwen4ExpFusedProjection()

    init(_ args: Qwen4ExpTextConfiguration) {
        numValueHeads = args.linearNumValueHeads
        numKeyHeads = args.linearNumKeyHeads
        keyHeadDim = args.linearKeyHeadDim
        valueHeadDim = args.linearValueHeadDim
        keyDim = keyHeadDim * numKeyHeads
        valueDim = valueHeadDim * numValueHeads
        convKernelSize = args.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        let d = args.hiddenSize

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            padding: 0, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(d, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(d, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(d, numValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(d, numValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([numValueHeads])
        _norm.wrappedValue = Qwen4ExpRMSNormGated(
            dimensions: valueHeadDim, activation: args.outputGateType, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, d, bias: false)
        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { inputProjection.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { inputProjection.isReady([inProjQKV, inProjZ, inProjB, inProjA]) }
    var fusedModules: [Module] { inputProjection.modules }
    var fusedInputProjection: QuantizedLinear? {
        inputProjection.linear(for: [inProjQKV, inProjZ, inProjB, inProjA])
    }

    func prepareFusedProjection() throws {
        try inputProjection.prepare([inProjQKV, inProjZ, inProjB, inProjA]) { views in
            try update(
                modules: ModuleChildren(values: [
                    "in_proj_qkv": .value(views[0]), "in_proj_z": .value(views[1]),
                    "in_proj_b": .value(views[2]), "in_proj_a": .value(views[3]),
                ]), verify: [])
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: ArraysCache?,
        checkpoint: Qwen4ExpRecurrentCheckpoint? = nil, capture: Qwen4ExpRoundCapture? = nil
    ) -> MLXArray {
        let (out, convState, recurrentState) = forward(
            x, mask: mask, convState: cache?[0], recurrentState: cache?[1],
            lengths: cache?.currentLengths, checkpoint: checkpoint, capture: capture)
        if let cache {
            cache[0] = convState
            cache[1] = recurrentState
            checkpoint?.save(to: cache)
            cache.advance(x.dim(1))
        }
        return out
    }

    /// The queries, keys and values of the recurrence, from `[conv state ‖ qkv projection]`.
    private func recurrenceInputs(_ convInput: MLXArray, batch B: Int, length S: Int)
        -> (q: MLXArray, k: MLXArray, v: MLXArray)
    {
        let convOut = silu(conv1d(convInput))
        let qkv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = qkv[0].reshaped(B, S, numKeyHeads, keyHeadDim)
        let k = qkv[1].reshaped(B, S, numKeyHeads, keyHeadDim)
        let v = qkv[2].reshaped(B, S, numValueHeads, valueHeadDim)

        // normalize_qk: rmsNorm adds eps to mean(x^2), the reference l2norm to sum(x^2).
        let invScale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 * invScale * invScale
        return (
            MLXArray(invScale * invScale).asType(q.dtype)
                * MLXFast.rmsNorm(q, weight: .mlxNone, eps: qkEps),
            MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: .mlxNone, eps: qkEps),
            v
        )
    }

    /// The capture of a round the fused kernel ran, from its conv input, its gate inputs and
    /// the recurrent state before it. The queries, keys and values stay lazy: only a round
    /// that rolls back evaluates them.
    func roundCapture(
        convInput: MLXArray, a: MLXArray, b: MLXArray, state: MLXArray,
        windows: [GatedDeltaRoundWindow]
    ) -> GatedDeltaRoundCapture {
        let (q, k, v) = recurrenceInputs(
            convInput, batch: convInput.dim(0), length: convInput.dim(1) - (convKernelSize - 1))
        return GatedDeltaRoundCapture(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state, mask: nil,
            convInput: convInput, convWindow: convKernelSize - 1, windows: windows)
    }

    /// The states a sequence starts from.
    func initialStates(batch: Int, dtype: DType) -> (conv: MLXArray, recurrent: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numValueHeads, valueHeadDim, keyHeadDim], dtype: .float32)
        )
    }

    /// The output and the new conv and recurrent states, without a cache. With `checkpoint`,
    /// also the states after its first tokens.
    func forward(
        _ x: MLXArray, mask: MLXArray?, convState: MLXArray?, recurrentState: MLXArray?,
        lengths: MLXArray?, checkpoint: Qwen4ExpRecurrentCheckpoint? = nil,
        capture: Qwen4ExpRoundCapture? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        precondition(
            capture == nil || checkpoint == nil, "a captured round keeps no checkpoint")
        let B = x.dim(0)
        let S = x.dim(1)
        let projections = [inProjQKV, inProjZ, inProjB, inProjA]
        let projected = inputProjection(x, projections) ?? projections.map { $0(x) }
        // A few tokens run the rest of the step in one kernel. A captured round rebuilds
        // the recurrence inputs the kernel keeps to itself, lazily: only a round that rolls
        // back evaluates them.
        if mask == nil, lengths == nil, !training, let convState, let recurrentState,
            qwen4ExpSupportsGatedDeltaNet(
                qkv: projected[0], convState: convState, state: recurrentState,
                convWeight: conv1d.weight,
                parameters: [projected[1], projected[2], projected[3], aLog, dtBias, norm.weight],
                keyHeads: numKeyHeads, valueHeads: numValueHeads, keyHeadDim: keyHeadDim,
                valueHeadDim: valueHeadDim, sigmoidGate: norm.sigmoidGate)
        {
            let step = qwen4ExpGatedDeltaNet(
                qkv: projected[0], z: projected[1], b: projected[2], a: projected[3],
                convState: convState, convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias,
                state: recurrentState, normWeight: norm.weight, keyHeads: numKeyHeads,
                valueHeads: numValueHeads, keyHeadDim: keyHeadDim, valueHeadDim: valueHeadDim,
                normEps: norm.eps, checkpointAfter: checkpoint?.split)
            if let checkpoint, let (conv, recurrent) = step.checkpoint {
                checkpoint.slots[0] = conv
                checkpoint.slots[1] = recurrent
            }
            if let capture {
                capture.sink.append(
                    roundCapture(
                        convInput: concatenated([convState, projected[0]], axis: 1),
                        a: projected[3], b: projected[2], state: recurrentState,
                        windows: capture.windows))
            }
            return (outProj(step.y), step.convState, step.state)
        }

        var mixedQKV = projected[0]
        let z = projected[1].reshaped(B, S, numValueHeads, valueHeadDim)
        let b = projected[2]
        let a = projected[3]

        // A prefill, which nothing rolls back.
        if mask == nil, lengths == nil, !training, capture == nil,
            qwen4ExpSupportsGatedDeltaPrefill(
                qkv: mixedQKV, convWeight: conv1d.weight, normWeight: norm.weight,
                keyHeads: numKeyHeads, valueHeads: numValueHeads, keyHeadDim: keyHeadDim,
                valueHeadDim: valueHeadDim)
        {
            let initial = initialStates(batch: B, dtype: mixedQKV.dtype)
            let convState = (convState ?? initial.conv).asType(mixedQKV.dtype)
            let (g, beta) = gatedDeltaGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
            let step = qwen4ExpGatedDeltaPrefill(
                qkv: mixedQKV, z: projected[1], g: g, beta: beta, convState: convState,
                convWeight: conv1d.weight,
                state: (recurrentState ?? initial.recurrent).asType(.float32),
                normWeight: norm.weight, normEps: norm.eps, sigmoidGate: norm.sigmoidGate,
                keyHeads: numKeyHeads, valueHeads: numValueHeads, split: checkpoint?.split)
            if let checkpoint {
                checkpoint.slots[0] = checkpoint.window(
                    concatenated([convState, mixedQKV], axis: 1), n: convKernelSize - 1)
                checkpoint.slots[1] = step.middle
            }
            // More rows than the window, so it is the last of them.
            return (
                outProj(step.y), keepLast(mixedQKV, n: convKernelSize - 1, lengths: nil),
                step.state
            )
        }

        let convState = convState ?? initialStates(batch: B, dtype: x.dtype).conv
        if let mask {
            mixedQKV = MLX.where(
                mask[.ellipsis, .newAxis], mixedQKV, MLXArray(0, dtype: mixedQKV.dtype))
        }
        let convInput = concatenated([convState, mixedQKV], axis: 1)
        let newConvState = keepLast(convInput, n: convKernelSize - 1, lengths: lengths)
        let (q, k, v) = recurrenceInputs(convInput, batch: B, length: S)

        let out: MLXArray
        let state: MLXArray
        if let checkpoint {
            // Two steps of the recurrence, which runs token by token at verify widths.
            let s = checkpoint.split
            let (head, middle) = gatedDeltaUpdate(
                q: q[0..., ..<s], k: k[0..., ..<s], v: v[0..., ..<s], a: a[0..., ..<s],
                b: b[0..., ..<s], aLog: aLog, dtBias: dtBias, state: recurrentState,
                useKernel: !training)
            let (tail, last) = gatedDeltaUpdate(
                q: q[0..., s...], k: k[0..., s...], v: v[0..., s...], a: a[0..., s...],
                b: b[0..., s...], aLog: aLog, dtBias: dtBias, state: middle,
                useKernel: !training)
            checkpoint.slots[0] = checkpoint.window(convInput, n: convKernelSize - 1)
            checkpoint.slots[1] = middle
            out = concatenated([head, tail], axis: 1)
            state = last
        } else {
            (out, state) = gatedDeltaUpdate(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
                state: recurrentState, mask: mask, useKernel: !training)
        }
        capture?.sink.append(
            GatedDeltaRoundCapture(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
                state: recurrentState, mask: mask, convInput: convInput,
                convWindow: convKernelSize - 1, windows: capture?.windows ?? []))
        return (outProj(norm(out, gate: z).reshaped(B, S, -1)), newConvState, state)
    }
}

// MARK: - MoE

private final class Qwen4ExpMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

private final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4ExpMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4ExpTextConfiguration) {
        topK = args.numExpertsPerTok
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        let switchMLP = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts)
        // As mlx-lm: a few tokens, such as a speculative verify step, read their experts
        // unsorted, which is faster below 64 routes.
        switchMLP.minimumSortedRoutes = 64
        _switchMLP.wrappedValue = switchMLP
        _sharedExpert.wrappedValue = Qwen4ExpMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size == x.dim(-1) else { return forward(x) }
        // Decoding runs as one compiled trace, which merges the elementwise steps.
        let fused = fusionState
        if tracedWithFusion != fused {
            compiledForward.invalidate()
            tracedWithFusion = fused
        }
        return compiledForward(self, x)
    }

    private var tracedWithFusion: [Bool]?
    private let compiledForward = CompiledTrace<Qwen4ExpSparseMoeBlock>(
        state: { [$0] + $0.fusedModules }
    ) { block, arguments in
        [block.forward(arguments[0])]
    }

    func forward(_ x: MLXArray) -> MLXArray {
        forward(x, residual: nil)
    }

    /// With `residual`, the hyper-connection streams `hyper` with the output injected, as
    /// `connection.injectResidual(hyper, forward(x), inject)` gives them.
    func forward(
        _ x: MLXArray,
        residual: (hyper: MLXArray, inject: MLXArray, connection: Qwen4ExpGatedResidual)?
    ) -> MLXArray {
        let logits =
            type(of: gate) == Linear.self && gate.bias == nil
                && qwen4ExpSupportsRouterLogits(x, weight: gate.weight)
            ? qwen4ExpRouterLogits(x, weight: gate.weight)
            : (router.ready(for: gate) ?? gate)(x.asType(.float32))
        let indices: MLXArray
        let topLogits: MLXArray
        // A few tokens take the fused top-k row by row, as one token does.
        let experts = logits.dim(-1)
        if Device.defaultDevice().deviceType == .gpu, logits.size / experts <= qwen4ExpKernelRows,
            experts <= maxFusedRouterExperts, topK <= experts
        {
            (indices, topLogits) = fusedRouterTopK(
                selection: logits, values: logits, k: topK, normalize: false,
                order: .descending)
        } else {
            indices = stopGradient(
                argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
            topLogits = takeAlong(logits, indices, axis: -1)
        }
        if let residual,
            qwen4ExpSupportsMoEDecode(
                x, indices: indices, logits: topLogits, hyper: residual.hyper,
                inject: residual.inject, streams: residual.connection.hc),
            let weights = Qwen4ExpMoEDecodeWeights(
                gate: switchMLP.gateProj, up: switchMLP.upProj, down: switchMLP.downProj,
                sharedGate: sharedExpert.gateProj, sharedUp: sharedExpert.upProj,
                sharedDown: sharedExpert.downProj, sharedExpertGate: sharedExpertGate,
                dtype: x.dtype),
            type(of: switchMLP) == SwitchGLU.self, switchMLP.activationProduct != nil
        {
            return qwen4ExpMoEDecode(
                x, indices: indices, logits: topLogits, weights: weights, hyper: residual.hyper,
                inject: residual.inject, streams: residual.connection.hc)
        }
        let shared: MLXArray
        let sharedGate: MLXArray
        if let projected = sharedProjection(x, sharedProjections) {
            shared = sharedExpert.downProj(swiGLU(projected[0], projected[1]))
            sharedGate = projected[2]
        } else {
            shared = sharedExpert(x)
            sharedGate = sharedExpertGate(x)
        }

        // Prefill sorts the routes; unsorted routes, as in decoding, are their own order.
        let sorted =
            switchMLP.sortsRoutes(indices.size) ? switchMLP.sortedExpertOutputs(x, indices) : nil
        let routed = sorted?.output ?? switchMLP(x, indices)
        let order = sorted?.inverseOrder ?? qwen4ExpRouteIndices(indices.size)

        let y: MLXArray
        if qwen4ExpSupportsMoECombine(
            sorted: routed, inverseOrder: order, logits: topLogits, sharedGate: sharedGate,
            shared: shared)
        {
            if let residual,
                qwen4ExpSupportsMoECombineInject(
                    shared: shared, hyper: residual.hyper, inject: residual.inject,
                    streams: residual.connection.hc)
            {
                return qwen4ExpMoECombine(
                    sorted: routed, inverseOrder: order, logits: topLogits,
                    sharedGate: sharedGate, shared: shared,
                    residual: (residual.hyper, residual.inject, residual.connection.hc))
            }
            y = qwen4ExpMoECombine(
                sorted: routed, inverseOrder: order, logits: topLogits, sharedGate: sharedGate,
                shared: shared)
        } else {
            // The softmax of the top-k logits: the reference's renormalized top-k.
            let weights = softmax(topLogits, axis: -1)
            let unsorted =
                sorted.map {
                    scatterUnsort(x: $0.output, invOrder: $0.inverseOrder, shape: indices.shape)
                        .squeezed(axis: -2)
                } ?? routed
            y = combineExperts(unsorted, expandedDimensions(weights, axis: -1), sharedGate, shared)
        }
        guard let residual else { return y }
        return residual.connection.injectResidual(residual.hyper, y, residual.inject)
    }

    private var sharedProjections: [Linear] {
        [sharedExpert.gateProj, sharedExpert.upProj, sharedExpertGate]
    }
    private let sharedProjection = Qwen4ExpFusedProjection()
    private let router = Qwen4ExpRouterProjection()

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer {
            sharedProjection.invalidate()
            router.invalidate()
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    /// Puts the router and the shared-expert gate in the layout the fast paths read.
    ///
    /// mlx-lm's conversion leaves the router unquantized and quantizes the shared-expert
    /// gate like the experts; mlx-vlm's - the one most community builds come from - keeps
    /// both at 8 bits. The router-logits kernel takes a plain weight, and the fused MoE
    /// decode and the fused shared projection take the gate at the experts' bits, so an
    /// 8-bit pair sent every MoE layer down the unfused path: an uncensored Qwen4 in that
    /// layout decoded 65 tok/s where the stock 4-bit ran 96 on the same machine.
    ///
    /// A router quantized differently from the experts is dequantized, which keeps its 8-bit
    /// values; one quantized like them stays as it is, so a model quantized whole decodes
    /// exactly as before. The gate is re-quantized to the experts' bits from its dequantized
    /// weight - the precision mlx-lm ships it at - for a 1 x hidden row per layer.
    private func alignGates() throws {
        guard let experts = switchMLP.gateProj as? QuantizedSwitchLinear else { return }
        func differs(_ layer: QuantizedLinear) -> Bool {
            layer.bits != experts.bits || layer.groupSize != experts.groupSize
                || layer.mode != experts.mode
        }
        if let router = gate as? QuantizedLinear, differs(router) {
            let weight = dequantized(
                router.weight, scales: router.scales, biases: router.biases,
                groupSize: router.groupSize, bits: router.bits, mode: router.mode)
            try update(
                modules: ModuleChildren(values: ["gate": .value(Linear(weight: weight))]),
                verify: [])
        }
        guard let shared = sharedExpertGate as? QuantizedLinear, differs(shared) else { return }
        let weight = dequantized(
            shared.weight, scales: shared.scales, biases: shared.biases,
            groupSize: shared.groupSize, bits: shared.bits, mode: shared.mode)
        let aligned = QuantizedLinear(
            weight: weight, bias: nil, groupSize: experts.groupSize, bits: experts.bits,
            mode: experts.mode)
        try update(
            modules: ModuleChildren(values: ["shared_expert_gate": .value(aligned)]), verify: [])
    }

    var isFused: Bool { sharedProjection.isReady(sharedProjections) }
    var fusionState: [Bool] { [isFused, router.ready(for: gate) != nil] }
    var fusedModules: [Module] { sharedProjection.modules + router.modules }

    func prepareFusedProjection() throws {
        try alignGates()
        router.prepare(gate)
        try sharedProjection.prepare(sharedProjections) { views in
            try sharedExpert.update(
                modules: ModuleChildren(values: [
                    "gate_proj": .value(views[0]), "up_proj": .value(views[1]),
                ]), verify: [])
            try update(
                modules: ModuleChildren(values: ["shared_expert_gate": .value(views[2])]),
                verify: [])
        }
    }
}

/// The router weight in float32, as the float32 router input promotes it on every call.
///
/// The promotion keeps the layout of the transposed weight, so a float32 copy of the weight
/// gives the matmul the same operands and the same logits.
private final class Qwen4ExpRouterProjection {
    private var linear: Linear?
    private var source: MLXArray?

    func prepare(_ gate: Linear) {
        guard ready(for: gate) == nil else { return }
        invalidate()
        guard type(of: gate) == Linear.self, gate.bias == nil, gate.weight.dtype != .float32
        else { return }
        let weight = gate.weight.asType(.float32)
        eval(weight)
        linear = Linear(weight: weight)
        source = gate.weight
    }

    func invalidate() {
        linear = nil
        source = nil
    }

    /// The float32 router while `gate` still holds the weight it was made from.
    func ready(for gate: Linear) -> Linear? {
        guard let linear, let source, gate.weight === source else { return nil }
        return linear
    }

    var modules: [Module] { linear.map { [$0] } ?? [] }
}

/// `arange(count)` as uint32, made once per count: in a decode step it would be a kernel.
private func qwen4ExpRouteIndices(_ count: Int) -> MLXArray {
    routeIndicesLock.withLock {
        if let indices = routeIndices[count] { return indices }
        let indices = MLXArray.arange(0, count, dtype: .uint32)
        eval(indices)
        routeIndices[count] = indices
        return indices
    }
}

private let routeIndicesLock = NSLock()
nonisolated(unsafe) private var routeIndices = [Int: MLXArray]()

/// The routed experts weighted and summed, plus the gated shared expert.
private let combineExperts = compile(shapeless: true) {
    (routed: MLXArray, weights: MLXArray, sharedGate: MLXArray, shared: MLXArray) in
    (routed * weights).sum(axis: -2).asType(shared.dtype) + sigmoid(sharedGate) * shared
}

// MARK: - Hyper-connections

private final class Qwen4ExpGatedResidual: Module {
    let hc: Int
    let d: Int
    let lowrank: Int
    let useCombine: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpRMSNorm
    // The last hc rows are the checkpoint's block inject: one matmul for both.
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    // An MTP head keeps its block inject apart, unquantized.
    @ModuleInfo(key: "block_inject_weight") var blockInjectWeight: Linear?
    let fusions: Qwen4ExpHyperConnectionFusions
    private let mergedDown = Qwen4ExpMergedRows()

    init(_ args: Qwen4ExpTextConfiguration, useCombine: Bool = true, separateInject: Bool = false) {
        fusions = .forStreams(args.hcCount)
        hc = args.hcCount
        d = args.hiddenSize
        lowrank = args.hcLowrank
        self.useCombine = useCombine
        let hcDim = hc * d
        _hcNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        let mergedInject = useCombine && !separateInject
        _inputMixWeightDown.wrappedValue = Linear(
            hcDim, lowrank + (mergedInject ? hc : 0), bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowrank, hcDim, bias: false)
        if useCombine && separateInject {
            _blockInjectWeight.wrappedValue = Linear(hcDim, hc, bias: false)
        }
        super.init()
    }

    /// The mixed streams `[..., d]` and, with `useCombine`, the checkpoint's block inject
    /// `[..., hc]` for ``injectResidual(_:_:_:)``.
    func callAsFunction(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray?) {
        let prefix = Array(hyper.shape.dropLast())
        if blockInjectWeight == nil,
            qwen4ExpSupportsHyperConnection(
                hyper, normWeight: hcNorm.weight, down: inputMixWeightDown, up: inputMixWeightUp,
                streams: hc, lowrank: lowrank)
        {
            let (mixed, down) = qwen4ExpHyperConnection(
                hyper, normWeight: hcNorm.weight, eps: hcNorm.eps, down: inputMixWeightDown,
                up: inputMixWeightUp, streams: hc, lowrank: lowrank)
            return (
                mixed.reshaped(prefix + [d]),
                useCombine ? down[0..., lowrank...].reshaped(prefix + [hc]) : nil
            )
        }
        if qwen4ExpSupportsHyperConnectionPrefill(
            hyper, normWeight: hcNorm.weight, streams: hc)
        {
            return mixed(
                qwen4ExpHyperConnectionPrefillNorm(
                    hyper, normWeight: hcNorm.weight, eps: hcNorm.eps, streams: hc
                ).normed)
        }
        return mixed(hcNorm(hyper))
    }

    /// The mixer after its norm.
    private func mixed(_ normed: MLXArray) -> (mixed: MLXArray, inject: MLXArray?) {
        let prefix = Array(normed.shape.dropLast())
        let down = inputMixWeightDown(normed)
        let up = inputMixWeightUp(fusions.lowrankGate(down[.ellipsis, ..<lowrank]))
        let mixed =
            qwen4ExpSupportsHyperConnectionPrefill(normed, normWeight: hcNorm.weight, streams: hc)
                && up.dtype == normed.dtype
            ? qwen4ExpHyperConnectionPrefillMix(up: up, normed: normed, streams: hc)
            : fusions.mix(up.reshaped(prefix + [hc, d]), normed.reshaped(prefix + [hc, d]))
        guard useCombine else { return (mixed, nil) }
        return (mixed, blockInjectWeight.map { $0(normed) } ?? down[.ellipsis, lowrank...])
    }

    /// ``injectResidual(_:_:_:)``, then ``callAsFunction(_:)`` on the new streams, which
    /// come back too.
    func injectAndMix(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> (
        hyper: MLXArray, mixed: MLXArray, inject: MLXArray?
    ) {
        if useCombine, blockInjectWeight == nil,
            qwen4ExpSupportsHyperConnectionStep(
                hyper, injecting: x, inject: inject, normWeight: hcNorm.weight,
                down: inputMixWeightDown, up: inputMixWeightUp, streams: hc, lowrank: lowrank)
        {
            let prefix = Array(hyper.shape.dropLast())
            let step = qwen4ExpHyperConnectionStep(
                hyper, injecting: x, inject: inject, normWeight: hcNorm.weight, eps: hcNorm.eps,
                down: inputMixWeightDown, up: inputMixWeightUp, streams: hc, lowrank: lowrank)
            return (
                step.hyper, step.mixed.reshaped(prefix + [d]),
                step.down[0..., lowrank...].reshaped(prefix + [hc])
            )
        }
        if x.dtype == hyper.dtype, inject.dtype == hyper.dtype,
            qwen4ExpSupportsHyperConnectionPrefill(
                hyper, normWeight: hcNorm.weight, streams: hc)
        {
            let step = qwen4ExpHyperConnectionPrefillNorm(
                hyper, injecting: (x, inject), normWeight: hcNorm.weight, eps: hcNorm.eps,
                streams: hc)
            let (mixed, newInject) = mixed(step.normed)
            return (step.hyper, mixed, newInject)
        }
        let updated = injectResidual(hyper, x, inject)
        let (mixed, newInject) = self(updated)
        return (updated, mixed, newInject)
    }

    /// Keep the checkpoint's block inject as its own layer, for a checkpoint that quantizes it
    /// apart from the mix down projection.
    func keepInjectApart() throws {
        guard useCombine, blockInjectWeight == nil else { return }
        try update(
            modules: ModuleChildren(values: [
                "input_mix_weight_down": .value(Linear(hc * d, lowrank, bias: false)),
                "block_inject_weight": .value(Linear(hc * d, hc, bias: false)),
            ]), verify: [])
    }

    /// Add `x` to every stream of `hyper`, scaled per stream by `2 * sigmoid(inject / hc)`.
    func injectResidual(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> MLXArray {
        let prefix = Array(x.shape.dropLast())
        return fusions.inject(
            hyper.reshaped(prefix + [hc, d]), expandedDimensions(x, axis: -2),
            expandedDimensions(inject, axis: -1)
        ).reshaped(prefix + [hc * d])
    }
}

/// The elementwise steps of the hyper-connections, each compiled into one kernel.
private struct Qwen4ExpHyperConnectionFusions {
    let lowrankGate: @Sendable (MLXArray) -> MLXArray
    let mix: @Sendable (MLXArray, MLXArray) -> MLXArray
    let inject: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache = [Int: Qwen4ExpHyperConnectionFusions]()

    /// The fusions for `hc` streams, shared by the layers of every model.
    static func forStreams(_ hc: Int) -> Self {
        lock.withLock {
            if let fusions = cache[hc] { return fusions }
            let streams = Float(hc)
            let fusions = Self(
                lowrankGate: compile(shapeless: true) { silu($0 / streams) },
                mix: compile(shapeless: true) { up, normed in
                    (sigmoid(up) * normed).mean(axis: -2)
                },
                inject: compile(shapeless: true) { hyper, x, inject in
                    hyper + x * (2 * sigmoid(inject / streams))
                })
            cache[hc] = fusions
            return fusions
        }
    }
}

// MARK: - N-gram embedding (PLE)

/// splitmix64 and the n-gram hash constants, with Python's arbitrary-precision math as
/// wrapping `UInt64` arithmetic.
private enum Qwen4ExpNGramHash {
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let m1: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let m2: UInt64 = 0x94D0_49BB_1331_11EB
    static let layerSeedPrime = 10007

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ gamma
        v = (v ^ (v >> 30)) &* m1
        v = (v ^ (v >> 27)) &* m2
        return v ^ (v >> 31)
    }

    /// Odd hash multipliers, small enough that `token * multiplier` fits in int64.
    static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(Swift.max(1, Int.max / Swift.max(vocabularySize, 1) / 2))
        let seed = UInt64(bitPattern: Int64(seed))
        return (0 ..< ngramSize).map { i in
            Int64(2 * (splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1)
        }
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }

    /// The primes from `start` on, skipping the first `skip` of them.
    static func primes(from start: Int, skipping skip: Int, count: Int) -> [Int] {
        var result: [Int] = []
        var seen = 0
        var candidate = start
        while result.count < count {
            if isPrime(candidate) {
                if seen >= skip { result.append(candidate) }
                seen += 1
            }
            candidate += 1
        }
        return result
    }
}

/// N-gram hash tables, one per head.
private final class Qwen4ExpNGramEmbedding: Module {
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    let headVocabSizes: [Int]
    let multipliers: [Int64]

    // One table per head keeps each checkpoint file small (~6 GB in bf16).
    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: [Embedding]

    // Not parameters: rebuilt from the config, checked in `prepareCheckpoint`.
    let _mults: MLXArray
    let _sizes: MLXArray
    let _offsets: MLXArray

    init(_ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        ngramSize = args.ngramSize
        headsPerNgram = args.headsPerNgram
        ngramHeads = (ngramSize - 1) * headsPerNgram
        eosTokenId = args.eosTokenId
        let headDim = args.pleEmbedDim / ngramHeads

        // Head g of all layers takes the (g+1)-th prime from ngram_vocab_size_base on.
        let sizes = Qwen4ExpNGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: pleLayerIndex * ngramHeads,
            count: ngramHeads)
        headVocabSizes = sizes
        _ngramEmbedding.wrappedValue = sizes.map {
            Embedding(embeddingCount: $0, dimensions: headDim)
        }

        let multipliers = Qwen4ExpNGramHash.multipliers(
            vocabularySize: args.vocabularySize, ngramSize: ngramSize,
            seed: args.seed + Qwen4ExpNGramHash.layerSeedPrime * pleLayerIndex)
        self.multipliers = multipliers
        _mults = MLXArray(multipliers)
        _sizes = MLXArray(sizes.map(Int64.init))
        _offsets = MLXArray(sizes.indices.map { Int64(sizes[..<$0].reduce(0, +)) })
        super.init()
    }

    /// x[t], x[t-1], ... for the new tokens; `history` starts with the n-1 tokens
    /// before them. Older tokens past an EOS read as EOS.
    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let n = ngramSize
        let new = history.dim(1) - (n - 1)
        // HF's `_shift_right_ignore_eos`, at the new positions only.
        var tokens = [history[0..., (n - 1)...], history[0..., (n - 2) ..< (n - 2 + new)]]
        for s in 2 ..< n {
            let older = history[0..., (n - 1 - s) ..< (n - 1 - s + new)]
            tokens.append(
                MLX.where(tokens.last! .== eosTokenId, MLXArray(Int64(eosTokenId)), older))
        }
        return tokens
    }

    func callAsFunction(
        _ ids: MLXArray, cache: ArraysCache?, checkpoint: Qwen4ExpRecurrentCheckpoint? = nil,
        capture: Qwen4ExpRoundCapture? = nil
    ) -> MLXArray {
        let n = ngramSize
        // Slot 3 holds `token ^ eos`: XOR with eos again gives the token, and the
        // zeros that batching puts in a new row read as EOS (no tokens yet).
        // Sampled tokens can arrive as int64; the slot stays int32 so its state keeps one dtype.
        let ids = ids.asType(.int32)
        let previous =
            cache?[3].map { $0 ^ eosTokenId }
            ?? MLXArray.full(
                [ids.dim(0), n - 1], values: MLXArray(eosTokenId), dtype: ids.dtype)
        let history = concatenated([previous, ids], axis: 1)
        if let cache {
            cache[3] = keepLast(history, n: n - 1, lengths: cache.currentLengths) ^ eosTokenId
        }
        if let checkpoint {
            checkpoint.slots[3] = checkpoint.window(history, n: n - 1) ^ eosTokenId
        }
        capture?.windows.append(.init(slot: 3, input: history ^ eosTokenId, length: n - 1))

        if ngramSize >= 2,
            qwen4ExpSupportsNGramEmbedding(ngramEmbedding, headsPerNgram: headsPerNgram)
        {
            return qwen4ExpNGramEmbedding(
                history: history, tables: ngramEmbedding, multipliers: multipliers,
                sizes: headVocabSizes, ngramSize: n, headsPerNgram: headsPerNgram,
                eos: eosTokenId)
        }
        let tokens = ngramTokens(history.asType(.int64))

        // Step s gives the hash of the (s+1)-gram.
        var mixed = tokens[0] * _mults[0]
        var rows: [MLXArray] = []
        for s in 1 ..< n {
            mixed = mixed ^ (tokens[s] * _mults[s])
            let lo = (s - 1) * headsPerNgram
            rows.append(mixed[.ellipsis, .newAxis] % _sizes[lo ..< (lo + headsPerNgram)])
        }
        let hashed = concatenated(rows, axis: -1)

        return concatenated(
            ngramEmbedding.enumerated().map { h, table in table(hashed[.ellipsis, h]) },
            axis: -1)
    }

    /// The constant a checkpoint stores under `name`, rebuilt from the config.
    func rebuiltConstant(_ name: String) -> MLXArray? {
        switch name {
        case "layer_multipliers": _mults
        case "ngram_heads_vocab_sizes": _sizes
        case "ngram_heads_offsets": _offsets
        default: nil
        }
    }
}

private final class Qwen4ExpPLELayer: Module {
    let d: Int
    let hc: Int
    let shortConvStateLength: Int

    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4ExpNGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4ExpRMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    /// The rows a kernel's values weigh, then the values, to `silu` of the convolution. mlx has
    /// a depthwise kernel for a dilation of 1 only and runs this one as a product a channel:
    /// 7.8 ms for 2048 tokens on an M3 Max against 0.4 ms here, the same bits.
    private static let dilatedConv = compile(shapeless: true) { (arguments: [MLXArray]) in
        let half = arguments.count / 2
        let products = (0 ..< half).map {
            arguments[$0].asType(.float32) * arguments[half + $0].asType(.float32)
        }
        return [silu(products.dropFirst().reduce(products[0], +).asType(arguments[0].dtype))]
    }

    init(_ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        d = args.hiddenSize
        hc = args.hcCount
        let hcDim = d * hc
        let k = args.pleConvKernelSize
        let dilation = args.ngramSize
        shortConvStateLength = (k - 1) * dilation
        _pleEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(args, pleLayerIndex: pleLayerIndex)
        _keyProj.wrappedValue = Linear(args.pleEmbedDim, hcDim, bias: false)
        _valueProj.wrappedValue = Linear(args.pleEmbedDim, d, bias: false)
        _normKey.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normQuery.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normConv.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: hcDim, outputChannels: hcDim, kernelSize: k, dilation: dilation,
            groups: hcDim, bias: false)
        super.init()
    }

    private func shortConv(
        _ x: MLXArray, cache: ArraysCache?, checkpoint: Qwen4ExpRecurrentCheckpoint?,
        capture: Qwen4ExpRoundCapture?
    ) -> MLXArray {
        let n = shortConvStateLength
        let state = cache?[2] ?? MLXArray.zeros([x.dim(0), n, x.dim(-1)], dtype: x.dtype)
        let full = concatenated([state, x], axis: 1)
        if let cache {
            cache[2] = keepLast(full, n: n, lengths: cache.currentLengths)
        }
        if let checkpoint {
            checkpoint.slots[2] = checkpoint.window(full, n: n)
        }
        capture?.windows.append(.init(slot: 2, input: full, length: n))
        let kernel = conv1d.weight.dim(1)
        let dilation = conv1d.dilation
        guard conv1d.bias == nil, conv1d.stride == 1, conv1d.padding == 0,
            conv1d.weight.dim(2) == 1, n == (kernel - 1) * dilation
        else { return silu(conv1d(full)) }
        return Self.dilatedConv(
            (0 ..< kernel).map { full[0..., ($0 * dilation) ..< ($0 * dilation + x.dim(1)), 0...] }
                + (0 ..< kernel).map { conv1d.weight[0..., $0, 0] })[0]
    }

    func callAsFunction(
        _ hidden: MLXArray, ids: MLXArray, cache: ArraysCache?, mask: MLXArray?,
        checkpoint: Qwen4ExpRecurrentCheckpoint? = nil, capture: Qwen4ExpRoundCapture? = nil
    ) -> MLXArray {
        var ids = ids
        if let mask {
            // Padding reads as EOS, like the start of a prompt.
            ids = MLX.where(mask, ids, MLXArray(pleEmbedding.eosTokenId, dtype: ids.dtype))
        }
        let embedding = pleEmbedding(ids, cache: cache, checkpoint: checkpoint, capture: capture)

        let prefix = Array(hidden.shape.dropLast())
        let key = normKey(keyProj(embedding)).reshaped(prefix + [hc, d])
        let value = valueProj(embedding)
        let query = normQuery(hidden).reshaped(prefix + [hc, d])

        var gate = (key * query).sum(axis: -1, keepDims: true) / Float(d).squareRoot()
        gate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
        var gated = (sigmoid(gate) * value[.ellipsis, .newAxis, 0...]).reshaped(prefix + [-1])
        if let mask {
            gated = MLX.where(mask[.ellipsis, .newAxis], gated, MLXArray(0, dtype: gated.dtype))
        }

        return gated
            + shortConv(normConv(gated), cache: cache, checkpoint: checkpoint, capture: capture)
    }
}

// MARK: - Model

private final class Qwen4ExpDecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4ExpSparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration, layerIndex: Int, separateInject: Bool = false) {
        isLinear = args.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttn.wrappedValue = Qwen4ExpGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4ExpAttention(args)
        }
        _mlp.wrappedValue = Qwen4ExpSparseMoeBlock(args)
        // `ple_layer_ids` counts layers from 1.
        if let pleIndex = args.pleLayerIds.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4ExpPLELayer(args, pleLayerIndex: pleIndex)
        }
        _attnHyperConnection.wrappedValue = Qwen4ExpGatedResidual(
            args, separateInject: separateInject)
        _mlpHyperConnection.wrappedValue = Qwen4ExpGatedResidual(
            args, separateInject: separateInject)
        super.init()
    }

    func callAsFunction(
        _ h: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?,
        cache: KVCache?,
        ids: MLXArray,
        rotary: Qwen4ExpRotary,
        checkpointAfter: Int? = nil,
        captureSink: GatedDeltaRoundCaptureSink? = nil,
        tap: ((MLXArray) -> Void)? = nil
    ) -> MLXArray {
        // Decoding one token runs the layer as compiled traces, which merge the elementwise
        // steps. The attention and its caches stay outside: the caches grow every token.
        // A tapped layer, or a deltanet in a captured round, takes a trace that hands out
        // the tap and the capture too. An attention layer has nothing to capture: its
        // rollback is a trim.
        if h.dim(0) == 1, h.dim(1) <= qwen4ExpKernelRows, convMask == nil {
            let round = captureSink != nil || tap != nil
            let checkpointed =
                (checkpointAfter ?? h.dim(1)) < h.dim(1) && cache is MambaCache
            // The PLE keeps its own verify checkpoint, which the layer trace does not, and a
            // round keeps none at all.
            if isLinear, let cache = cache as? ArraysCache, cache.currentLengths == nil,
                !checkpointed || (ple == nil && !round)
            {
                let capture = captureSink.map { Qwen4ExpRoundCapture(sink: $0) }
                let h =
                    ple.map { h + $0(h, ids: ids, cache: cache, mask: nil, capture: capture) }
                    ?? h
                if round {
                    return decodeLinearRound(h, cache: cache, capture: capture, tap: tap)
                }
                if let out = decodeLinearLayer(h, cache: cache, checkpointAfter: checkpointAfter) {
                    return out
                }
                precondition(ple == nil, "a PLE layer decodes without a checkpoint")
            }
            if !isLinear, ple == nil, let cache = cache as? CacheList {
                return decodeAttentionLayer(h, mask: mask, cache: cache, rotary: rotary, tap: tap)
            }
        }
        var h = h
        let y: MLXArray
        let attnInject: MLXArray
        if isLinear {
            let cache = cache.map { cache -> ArraysCache in
                guard let arrays = cache as? ArraysCache else {
                    preconditionFailure(
                        "qwen4_exp linear cache must come from newCache(parameters:)")
                }
                return arrays
            }
            // A speculative verify step keeps the state after its committed tokens.
            let checkpoint: Qwen4ExpRecurrentCheckpoint? =
                if let checkpointAfter, checkpointAfter < h.dim(1), convMask == nil,
                    cache is MambaCache
                {
                    Qwen4ExpRecurrentCheckpoint(split: checkpointAfter)
                } else {
                    nil
                }
            let capture = captureSink.map { Qwen4ExpRoundCapture(sink: $0) }
            if let ple {
                h =
                    h
                    + ple(
                        h, ids: ids, cache: cache, mask: convMask, checkpoint: checkpoint,
                        capture: capture)
            }
            // A DFlash drafter reads this: the attention-stage input, after the PLE.
            let (x, inject) = attnHyperConnection(h)
            tap?(x)
            y = linearAttn!(
                x, mask: convMask, cache: cache, checkpoint: checkpoint, capture: capture)
            attnInject = inject!
        } else {
            let cache = cache.map { cache -> CacheList in
                guard let list = cache as? CacheList else {
                    preconditionFailure(
                        "qwen4_exp attention cache must come from newCache(parameters:)")
                }
                return list
            }
            let (x, inject) = attnHyperConnection(h)
            tap?(x)
            y = selfAttn!(x, mask: mask, cache: cache, rotary: rotary)
            attnInject = inject!
        }

        let x: MLXArray
        let inject: MLXArray?
        (h, x, inject) = mlpHyperConnection.injectAndMix(h, y, attnInject)
        // One row outside the layer traces takes the compiled MoE block.
        if x.size == x.dim(-1) {
            return mlpHyperConnection.injectResidual(h, mlp(x), inject!)
        }
        return mlp.forward(x, residual: (h, inject!, mlpHyperConnection))
    }

    // MARK: Compiled decoding

    private var fusionState: [Bool] {
        [linearAttn?.isFused ?? false, selfAttn?.isFused ?? false] + mlp.fusionState
    }
    private var fusedModules: [Module] {
        (linearAttn?.fusedModules ?? []) + (selfAttn?.fusedModules ?? []) + mlp.fusedModules
    }
    private var tracedFusionState: [Bool]?

    /// Drop the traces when a projection fusion changed since they were built.
    private func validateTraces() {
        let state = fusionState
        if tracedFusionState != state {
            for trace in [
                compiledLinearLayer, compiledLinearCheckpointLayer, compiledLinearRoundLayer,
                compiledAttentionInput, compiledAttentionOutput,
            ] {
                trace.invalidate()
            }
            tracedFusionState = state
        }
    }

    private let compiledLinearLayer = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        let (out, convState, recurrentState) = layer.linearAttn!.forward(
            x, mask: nil, convState: arguments[1], recurrentState: arguments[2], lengths: nil)
        return [layer.mlpBlock(arguments[0], injecting: out, inject!), convState, recurrentState]
    }

    /// A verify step: the states after its first token come back too.
    private let compiledLinearCheckpointLayer = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let checkpoint = Qwen4ExpRecurrentCheckpoint(split: 1)
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        let (out, convState, recurrentState) = layer.linearAttn!.forward(
            x, mask: nil, convState: arguments[1], recurrentState: arguments[2], lengths: nil,
            checkpoint: checkpoint)
        return [
            layer.mlpBlock(arguments[0], injecting: out, inject!), convState, recurrentState,
            checkpoint.slots[0]!,
            checkpoint.slots[1]!,
        ]
    }

    /// A step of a speculative round: the attention-stage input a drafter taps comes back
    /// too, and what a rollback replays the recurrence from - the conv input and the gate
    /// inputs. The queries, keys and values a capture also holds are left out, so the
    /// trace drops them.
    private let compiledLinearRoundLayer = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        let sink = GatedDeltaRoundCaptureSink()
        let (out, convState, recurrentState) = layer.linearAttn!.forward(
            x, mask: nil, convState: arguments[1], recurrentState: arguments[2], lengths: nil,
            capture: Qwen4ExpRoundCapture(sink: sink))
        let capture = sink.captures[0]
        return [
            layer.mlpBlock(arguments[0], injecting: out, inject!), convState, recurrentState, x,
            capture.convInput, capture.a, capture.b,
        ]
    }

    private let compiledAttentionInput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        return [x, inject!]
    }

    private let compiledAttentionOutput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        return [layer.mlpBlock(arguments[0], injecting: arguments[1], arguments[2])]
    }

    /// The MoE block with its hyper-connection, inside a layer trace, after the attention
    /// output `out` is injected into the streams `hyper`.
    private func mlpBlock(_ hyper: MLXArray, injecting out: MLXArray, _ inject: MLXArray)
        -> MLXArray
    {
        let (h, x, mlpInject) = mlpHyperConnection.injectAndMix(hyper, out, inject)
        return mlp.forward(x, residual: (h, mlpInject!, mlpHyperConnection))
    }

    /// A few tokens through the compiled linear layer, or `nil` for a checkpoint it does not
    /// keep: a verify step keeps the states after its first token.
    private func decodeLinearLayer(_ h: MLXArray, cache: ArraysCache, checkpointAfter: Int?)
        -> MLXArray?
    {
        let checkpointed = (checkpointAfter ?? h.dim(1)) < h.dim(1) && cache is MambaCache
        guard !checkpointed || checkpointAfter == 1 else { return nil }
        validateTraces()
        let initial = linearAttn!.initialStates(batch: h.dim(0), dtype: h.dtype)
        let arguments = [h, cache[0] ?? initial.conv, cache[1] ?? initial.recurrent]
        let out =
            checkpointed
            ? compiledLinearCheckpointLayer(self, arguments) : compiledLinearLayer(self, arguments)
        cache[0] = out[1]
        cache[1] = out[2]
        if checkpointed, let cache = cache as? MambaCache {
            cache.saveSpeculativeCheckpoint(states: [out[3], out[4]], advancedBy: 1)
        }
        cache.advance(h.dim(1))
        return out[0]
    }

    /// A few tokens of a speculative round through the compiled linear layer: hands `tap`
    /// the attention-stage input and appends the round's capture to `capture`.
    private func decodeLinearRound(
        _ h: MLXArray, cache: ArraysCache, capture: Qwen4ExpRoundCapture?,
        tap: ((MLXArray) -> Void)?
    ) -> MLXArray {
        validateTraces()
        let initial = linearAttn!.initialStates(batch: h.dim(0), dtype: h.dtype)
        let recurrentState = cache[1] ?? initial.recurrent
        let out = compiledLinearRoundLayer(
            self, [h, cache[0] ?? initial.conv, recurrentState])
        tap?(out[3])
        if let capture {
            capture.sink.append(
                linearAttn!.roundCapture(
                    convInput: out[4], a: out[5], b: out[6], state: recurrentState,
                    windows: capture.windows))
        }
        cache[0] = out[1]
        cache[1] = out[2]
        cache.advance(h.dim(1))
        return out[0]
    }

    private func decodeAttentionLayer(
        _ h: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList,
        rotary: Qwen4ExpRotary, tap: ((MLXArray) -> Void)? = nil
    ) -> MLXArray {
        validateTraces()
        let input = compiledAttentionInput(self, [h])
        tap?(input[0])
        let out = selfAttn!(input[0], mask: mask, cache: cache, rotary: rotary)
        return compiledAttentionOutput(self, [h, out, input[1]])[0]
    }
}

package final class Qwen4ExpModelInner: Module {
    let configuration: Qwen4ExpTextConfiguration
    let hc: Int
    let firstAttention: Int
    let firstLinear: Int

    @ModuleInfo(key: "embed_tokens") package var embedTokens: Embedding
    fileprivate let layers: [Qwen4ExpDecoderLayer]
    // No final norm: the mixer normalizes the streams before it merges them.
    @ModuleInfo(key: "hyper_connection_mixer") fileprivate var hyperConnectionMixer:
        Qwen4ExpGatedResidual

    package init(_ args: Qwen4ExpTextConfiguration) {
        configuration = args
        hc = args.hcCount
        firstAttention = args.layerTypes.firstIndex(of: "full_attention")!
        firstLinear = args.layerTypes.firstIndex(of: "linear_attention")!
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map { Qwen4ExpDecoderLayer(args, layerIndex: $0) }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        // Prompt cache files name the indexer key cache.
        Qwen4ExpIndexerKeyCache.register()
        super.init()
    }

    /// The LoRA targets.
    package var decoderLayers: [Module] { layers }

    /// The n-gram tables of the PLE layers. Only lookups read them.
    package var ngramTables: [Embedding] {
        layers.flatMap { $0.ple?.pleEmbedding.ngramEmbedding ?? [] }
    }

    /// The number of fused projections in use.
    package var fusedProjectionCount: Int {
        layers.reduce(0) { count, layer in
            count
                + [layer.linearAttn?.isFused, layer.selfAttn?.isFused, layer.mlp.isFused]
                .count { $0 == true }
        }
    }

    /// Fuse the quantized projections that read the same input; see `Qwen4ExpFusedProjection`.
    package func prepareFusedProjections() throws {
        for layer in layers {
            try layer.linearAttn?.prepareFusedProjection()
            try layer.selfAttn?.prepareFusedProjection()
            try layer.mlp.prepareFusedProjection()
        }
    }

    /// The final hidden states of `ids` `[B, S]`.
    ///
    /// - Parameters:
    ///   - embeddings: the input embeddings, when they hold image features. The n-gram
    ///     embedding still reads `ids`.
    ///   - positions: the (t, h, w) positions `[B, S, 3]` of a prompt with an image. Without
    ///     them, text continues one past the last position the cache keeps.
    package func callAsFunction(
        _ ids: MLXArray, embeddings: MLXArray? = nil, cache: [KVCache]?,
        positions: MLXArray? = nil
    ) -> MLXArray {
        forward(ids, embeddings: embeddings, cache: cache, positions: positions).mixed
    }

    /// The mixed hidden states and the hyper-connection streams `[B, L, hc * hidden]` they
    /// mix, which an MTP head reads.
    ///
    /// - Parameter checkpointAfter: in a speculative verify step, the tokens it commits; the
    ///   recurrent caches keep their state after them.
    package func forward(
        _ ids: MLXArray, embeddings: MLXArray? = nil, cache: [KVCache]?,
        positions: MLXArray? = nil, checkpointAfter: Int? = nil
    ) -> (mixed: MLXArray, streams: MLXArray) {
        let out = run(
            ids, embeddings: embeddings, cache: cache, positions: positions,
            checkpointAfter: checkpointAfter, layerTaps: [], captureSink: nil)
        return (out.mixed, out.streams)
    }

    /// The mixed hidden states and, for a DFlash drafter, the states it reads at
    /// `layerTaps`, in that order.
    ///
    /// Tap `i` is the output of layer `i` as the drafter was trained to read it: the
    /// attention-stage input of layer `i + 1`, the hyper-connection streams mixed down to
    /// one row and the PLE added. `captureSink` collects what a speculative round needs to
    /// roll back its rejected tail (see ``rollbackGatedDeltaRound(cache:captures:width:keep:)``).
    package func forward(
        _ ids: MLXArray, cache: [KVCache]?, layerTaps: [Int],
        captureSink: GatedDeltaRoundCaptureSink?
    ) -> (mixed: MLXArray, taps: [MLXArray]) {
        let out = run(
            ids, embeddings: nil, cache: cache, positions: nil, checkpointAfter: nil,
            layerTaps: layerTaps, captureSink: captureSink)
        return (out.mixed, out.taps)
    }

    private func run(
        _ ids: MLXArray, embeddings: MLXArray?, cache: [KVCache]?, positions: MLXArray?,
        checkpointAfter: Int?, layerTaps: [Int], captureSink: GatedDeltaRoundCaptureSink?
    ) -> (mixed: MLXArray, streams: MLXArray, taps: [MLXArray]) {
        var h = embeddings ?? embedTokens(ids)

        // Each kind of layer shares the mask of its first layer.
        let attentionCache = (cache?[firstAttention] as? CacheList)?[0]
        let mask = createAttentionMask(h: h, cache: attentionCache)
        // The deltanet and PLE must skip the padding.
        let convMask = (cache?[firstLinear] as? ArraysCache)?.makeMask(N: h.dim(1))
        let rotary = rotary(positions: positions, batch: h.dim(0), length: h.dim(1), cache: cache)

        // Layer `i + 1` reads what tap `i` asks for.
        var tapSlots: [Int: Int] = [:]
        for (slot, index) in layerTaps.enumerated() {
            precondition(
                layers.indices.contains(index + 1),
                "qwen4_exp: tap \(index) needs a layer after it; the model has \(layers.count)")
            tapSlots[index + 1] = slot
        }
        var taps = [MLXArray](repeating: MLXArray(), count: layerTaps.count)

        h = tiled(h, repetitions: [1, 1, hc])
        for (i, layer) in layers.enumerated() {
            let slot = tapSlots[i]
            h = layer(
                h, mask: mask, convMask: convMask, cache: cache?[i], ids: ids, rotary: rotary,
                checkpointAfter: checkpointAfter, captureSink: captureSink,
                tap: slot.map { slot in { taps[slot] = $0 } })
        }
        return (hyperConnectionMixer(h).mixed, h, taps)
    }

    /// The last mixed row of the prompt `ids` `[1, L]` and the streams of every row, which an
    /// MTP head reads, prefilled in the chunks of `prefill`.
    package func prefillStreams(_ ids: MLXArray, cache: [KVCache], prefill: PrefillParameters)
        throws -> (mixed: MLXArray, streams: MLXArray)
    {
        var streams = [MLXArray]()
        let total = ids.dim(1)
        let processed = try prefill.forEachChunk(total: total) { range in
            streams.append(forward(ids[0..., range], cache: cache).streams)
            asyncEval(cache, streams)
        }
        if processed > 0 { eval(cache) }
        let last = forward(ids[0..., processed...], cache: cache)
        streams.append(last.streams)
        prefill.progress?(total, total)
        return (last.mixed[0..., (-1)..., 0...], concatenated(streams, axis: 1))
    }

    private func rotary(positions: MLXArray?, batch: Int, length: Int, cache: [KVCache]?)
        -> Qwen4ExpRotary
    {
        if let positions {
            return .positions(positions)
        }
        guard let keys = (cache?[firstAttention] as? CacheList)?[1] as? Qwen4ExpIndexerKeyCache,
            let last = keys.lastPosition
        else {
            return .cacheOffset
        }
        // Text continues one past the largest position, on every axis.
        let shift = last.max(axis: -1) + 1 - Int32(keys.offset)
        let index = MLXArray.arange(keys.offset, keys.offset + length, dtype: .int32)
        let tokens = broadcast(
            expandedDimensions(index + expandedDimensions(shift, axis: 1), axis: 2),
            to: [batch, length, 3])
        return .shifted(shift, positions: tokens)
    }

    /// The position the next text token of a one-row `cache` takes: one past the largest
    /// position after an image, else the cache offset. Reads the position back from the GPU.
    package func nextPosition(cache: [KVCache]) -> Int {
        guard let keys = (cache[firstAttention] as? CacheList)?[1] as? Qwen4ExpIndexerKeyCache
        else {
            return 0
        }
        guard let last = keys.lastPosition else {
            return keys.offset
        }
        return last.max().item(Int.self) + 1
    }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys.
    /// Linear layers keep the deltanet conv and recurrent state; a PLE layer adds its conv
    /// state and n-gram context.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    package func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: layers.count { !$0.isLinear })
        }
        return layers.map { layer in
            if layer.isLinear {
                return MambaCache(size: layer.ple == nil ? 2 : 4)
            }
            return CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache())
        }
    }
}

// MARK: - Metal decoder

extension Qwen4ExpModelInner {
    /// The sizes the Metal decoder runs the layers at, for `dtype` activations.
    func metalDimensions(dtype: DType) -> Qwen4ExpMetalDimensions? {
        let args = configuration
        guard let experts = layers.first?.mlp.switchMLP.gateProj as? QuantizedSwitchLinear else {
            return nil
        }
        return Qwen4ExpMetalDimensions(
            hidden: args.hiddenSize, streams: hc, lowrank: args.hcLowrank,
            keyHeads: args.linearNumKeyHeads, valueHeads: args.linearNumValueHeads,
            keyHeadDim: args.linearKeyHeadDim, valueHeadDim: args.linearValueHeadDim,
            convKernel: args.linearConvKernelDim, experts: args.numExperts,
            topK: args.numExpertsPerTok, intermediate: args.moeIntermediateSize,
            groupSize: experts.groupSize, heads: args.attentionHeads, kvHeads: args.kvHeads,
            headDim: args.headDim,
            rotaryDims: Int(Float(args.headDim) * args.partialRotaryFactor),
            ropeBase: args.ropeTheta, indexerHeads: args.indexerHeads,
            indexerHeadDim: args.indexerHeadDim, indexerBudget: args.indexerBudget,
            compressRatio: args.indexerCompressRatio, dtype: dtype)
    }

    /// Layer `index`'s MoE block as the Metal decoder reads it, or nil when it does not
    /// decode through the kernels it replays.
    private func metalMoEBlockWeights(_ index: Int, dtype: DType) -> Qwen4ExpMetalMoEBlockWeights? {
        layers[index].metalMoEBlockWeights(dtype: dtype)
    }

    /// The weights of attention layer `index` as the Metal decoder reads them, or nil when
    /// the layer does not decode through the kernels it replays: an unfused input
    /// projection, grouped norms, or weights in other dtypes or layouts.
    func metalAttentionLayerWeights(_ index: Int, dtype: DType)
        -> Qwen4ExpMetalAttentionLayerWeights?
    {
        layers[index].metalAttentionWeights(configuration, dtype: dtype)
    }
}

extension Qwen4ExpDecoderLayer {
    fileprivate func metalMoEBlockWeights(dtype: DType) -> Qwen4ExpMetalMoEBlockWeights? {
        let layer = self
        guard type(of: layer.mlp.gate) == Linear.self, layer.mlp.gate.bias == nil,
            layer.mlp.gate.weight.dtype == dtype,
            type(of: layer.mlp.switchMLP) == SwitchGLU.self,
            layer.mlp.switchMLP.activationProduct != nil,
            let experts = Qwen4ExpMoEDecodeWeights(
                gate: layer.mlp.switchMLP.gateProj, up: layer.mlp.switchMLP.upProj,
                down: layer.mlp.switchMLP.downProj, sharedGate: layer.mlp.sharedExpert.gateProj,
                sharedUp: layer.mlp.sharedExpert.upProj,
                sharedDown: layer.mlp.sharedExpert.downProj,
                sharedExpertGate: layer.mlp.sharedExpertGate, dtype: dtype),
            let connection = layer.mlpHyperConnection.metalWeights(dtype: dtype)
        else { return nil }
        return Qwen4ExpMetalMoEBlockWeights(
            connection: connection, router: layer.mlp.gate.weight, experts: experts)
    }

    /// The layer's weights as the Metal decoder reads an attention layer's; see
    /// ``Qwen4ExpModelInner/metalAttentionLayerWeights(_:dtype:)``.
    fileprivate func metalAttentionWeights(_ configuration: Qwen4ExpTextConfiguration, dtype: DType)
        -> Qwen4ExpMetalAttentionLayerWeights?
    {
        let layer = self
        guard !layer.isLinear, layer.ple == nil, let attention = layer.selfAttn,
            let inProjection = attention.fusedInputProjection,
            let outProjection = attention.oProj as? QuantizedLinear,
            type(of: outProjection) == QuantizedLinear.self,
            configuration.indexerKVHeads == 1, configuration.outputGateType == "sigmoid",
            [
                attention.qNorm, attention.kNorm, attention.indexer.qLayerNorm,
                attention.indexer.kLayerNorm,
            ].allSatisfy({
                $0.groupSize == nil && $0.weight.dtype == dtype && $0.eps == attention.qNorm.eps
            }),
            let mlp = metalMoEBlockWeights(dtype: dtype),
            let attentionConnection = layer.attnHyperConnection.metalWeights(dtype: dtype),
            let lora = attention.metalLoRA(),
            [lora.input, lora.output].allSatisfy({ $0 == nil || $0!.a.dtype == dtype })
        else { return nil }
        var weights = Qwen4ExpMetalAttentionLayerWeights(
            attentionConnection: attentionConnection, inProjection: inProjection,
            queryNorm: attention.qNorm.weight, keyNorm: attention.kNorm.weight,
            indexerQueryNorm: attention.indexer.qLayerNorm.weight,
            indexerKeyNorm: attention.indexer.kLayerNorm.weight, normEps: attention.qNorm.eps,
            outProjection: outProjection, mlp: mlp)
        weights.inLoRA = lora.input
        weights.outLoRA = lora.output
        return weights
    }
}

extension Qwen4ExpModelInner {
    /// Installs a PEFT LoRA on `projection` (q_proj, k_proj, v_proj or o_proj) of the
    /// full-attention layer `index`: `a` `[rank, in]`, `b` `[out, rank]`, scaled by `scale`.
    package func installAttentionLoRA(
        layer index: Int, projection: String, a: MLXArray, b: MLXArray, scale: Float
    ) throws {
        guard layers.indices.contains(index), let attention = layers[index].selfAttn else {
            throw Qwen4ExpLoRAError(message: "layer \(index) is not a full-attention layer")
        }
        try attention.installLoRA(projection: projection, a: a, b: b, scale: scale)
    }
}

extension Qwen4ExpModelInner {
    /// The weights of linear layer `index` as the Metal decoder reads them, or nil when the
    /// layer does not decode through the kernels it replays: an unfused input projection, a
    /// quantized router, a PLE with other tables, or weights in other dtypes or layouts.
    func metalLinearLayerWeights(_ index: Int, dtype: DType) -> Qwen4ExpMetalLinearLayerWeights? {
        let layer = layers[index]
        let ple = layer.ple.flatMap { $0.metalWeights(dtype: dtype) }
        guard layer.isLinear, layer.ple == nil || ple != nil,
            let attention = layer.linearAttn,
            let inProjection = attention.fusedInputProjection,
            let outProjection = attention.outProj as? QuantizedLinear,
            type(of: outProjection) == QuantizedLinear.self,
            attention.norm.sigmoidGate,
            [attention.aLog, attention.dtBias, attention.norm.weight, attention.conv1d.weight]
                .allSatisfy({ $0.dtype == dtype }),
            let mlp = metalMoEBlockWeights(index, dtype: dtype),
            let attentionConnection = layer.attnHyperConnection.metalWeights(dtype: dtype)
        else { return nil }
        return Qwen4ExpMetalLinearLayerWeights(
            attentionConnection: attentionConnection, inProjection: inProjection,
            convWeight: attention.conv1d.weight, aLog: attention.aLog, dtBias: attention.dtBias,
            normWeight: attention.norm.weight, normEps: attention.norm.eps,
            outProjection: outProjection, mlp: mlp, ple: ple)
    }

    /// The caches of an attention layer as the Metal decoder copies them in: the keys and
    /// values `[1, kv heads, tokens, head dim]`, the indexer keys `[1, tokens, dim]` and the
    /// blocks pooled so far; nil for a cache it cannot continue, such as one after an image.
    func metalAttentionState(_ cache: KVCache) -> (
        keys: MLXArray, values: MLXArray, indexerKeys: MLXArray, pooled: MLXArray?
    )? {
        guard let list = cache as? CacheList, list.children.count == 2,
            let kv = list[0] as? KVCacheSimple, type(of: kv) == KVCacheSimple.self,
            let indexer = list[1] as? Qwen4ExpIndexerKeyCache, !indexer.hasPositions
        else { return nil }
        let state = kv.state
        let ratio = configuration.indexerCompressRatio
        guard ratio > 0, state.count == 2, let indexerKeys = indexer.state.first,
            state[0].shape == [1, configuration.kvHeads, kv.offset, configuration.headDim],
            state[1].shape == state[0].shape,
            indexerKeys.shape == [1, kv.offset, configuration.indexerHeadDim]
        else { return nil }
        let pooled = indexer.pooledKeys(ratio: ratio)
        if let pooled {
            guard pooled.ndim == 3, pooled.dim(0) == 1, pooled.dim(1) <= kv.offset / ratio,
                pooled.dim(2) == configuration.indexerHeadDim
            else { return nil }
        }
        return (state[0], state[1], indexerKeys, pooled)
    }

    /// The token embedding, the final mixer and `lmHead` as the Metal decoder reads them, or
    /// nil for a tied or unquantized head or embedding.
    func metalHeadWeights(lmHead: Linear?, dtype: DType) -> Qwen4ExpMetalHeadWeights? {
        guard let embedding = embedTokens as? QuantizedEmbedding,
            type(of: embedding) == QuantizedEmbedding.self,
            let lmHead = lmHead as? QuantizedLinear, type(of: lmHead) == QuantizedLinear.self,
            embedding.weight.dim(0) == lmHead.shape.0,
            lmHead.bias == nil, let mixer = hyperConnectionMixer.metalWeights(dtype: dtype)
        else { return nil }
        return Qwen4ExpMetalHeadWeights(embedding: embedding, mixer: mixer, lmHead: lmHead)
    }

    /// The weights of a whole decode step with `lmHead`, every layer in order, in the dtype
    /// of the token embedding's scales: nil when a layer, the embedding or the head does not
    /// decode through the Metal decoder's kernels.
    func metalStepWeights(lmHead: Linear?) -> (
        dimensions: Qwen4ExpMetalDimensions, layers: [Qwen4ExpMetalLayerWeights],
        head: Qwen4ExpMetalHeadWeights
    )? {
        guard let embedding = embedTokens as? QuantizedEmbedding else { return nil }
        let dtype = embedding.scales.dtype
        guard let dimensions = metalDimensions(dtype: dtype),
            let head = metalHeadWeights(lmHead: lmHead, dtype: dtype)
        else { return nil }
        var weights = [Qwen4ExpMetalLayerWeights]()
        for index in layers.indices {
            if layers[index].isLinear {
                guard let layer = metalLinearLayerWeights(index, dtype: dtype) else { return nil }
                weights.append(.linear(layer))
            } else {
                guard let layer = metalAttentionLayerWeights(index, dtype: dtype) else {
                    return nil
                }
                weights.append(.attention(layer))
            }
        }
        return (dimensions, weights, head)
    }

    /// Whether each of `indices` names a layer with a cache, and no cache object - a layer's,
    /// or the key-value or indexer cache inside an attention layer's - serves two of them.
    /// Copying the decoder's state back writes each cache once: a shared one would be
    /// advanced twice or overwritten.
    private func metalCachesAreDistinct(_ cache: [KVCache], indices: [Int]) -> Bool {
        var seen = Set<ObjectIdentifier>()
        for index in indices {
            guard layers.indices.contains(index), cache.indices.contains(index),
                seen.insert(ObjectIdentifier(cache[index] as AnyObject)).inserted
            else { return false }
            if let list = cache[index] as? CacheList {
                for child in list.children {
                    guard seen.insert(ObjectIdentifier(child as AnyObject)).inserted else {
                        return false
                    }
                }
            }
        }
        return true
    }

    /// The number of tokens held across the attention caches when `cache` can be continued on
    /// Metal for `layers` at `dimensions`, or nil when any linear, PLE or attention cache is
    /// empty, shifted (such as after an image), padded, shared with another layer, or in
    /// another shape or dtype.
    func metalAcceptsState(
        cache: [KVCache], dimensions d: Qwen4ExpMetalDimensions,
        layers weights: [Qwen4ExpMetalLayerWeights], indices: [Int]
    ) -> Int? {
        guard cache.count == indices.count, weights.count == indices.count,
            metalCachesAreDistinct(cache, indices: indices)
        else { return nil }
        var held: Int?
        for (slotIndex, index) in indices.enumerated() {
            if layers[index].isLinear {
                guard case .linear(let layerWeights) = weights[slotIndex] else { return nil }
                let slots = layers[index].ple == nil ? 2 : 4
                guard let arrays = cache[index] as? MambaCache, arrays.currentLengths == nil,
                    arrays.leftPadding == nil, arrays.slotCount == slots
                else { return nil }
                var state = [MLXArray]()
                for slot in 0 ..< slots {
                    guard let array = arrays[slot] else { return nil }
                    state.append(array)
                }
                guard
                    Qwen4ExpMetalDecoder.acceptsLinearState(
                        dimensions: d, ple: layerWeights.ple, state)
                else { return nil }
            } else {
                guard let state = metalAttentionState(cache[index]),
                    state.keys.dtype == d.dtype, state.values.dtype == d.dtype,
                    state.indexerKeys.dtype == d.dtype,
                    state.pooled == nil || state.pooled?.dtype == d.dtype
                else { return nil }
                let count = state.keys.dim(2)
                guard count > 0, held == nil || held == count else { return nil }
                held = count
            }
        }
        return held
    }

    /// Copy the caches of `layers`, the layers the decoder runs in that order, into it:
    /// false, with the decoder untouched, when a cache is one it cannot continue.
    func metalCopyState(
        into decoder: Qwen4ExpMetalDecoder, cache: [KVCache], layers indices: [Int]
    ) -> Bool {
        guard metalCachesAreDistinct(cache, indices: indices) else { return false }
        var linear = [(Int, [MLXArray])]()
        var attention = [(Int, (MLXArray, MLXArray, MLXArray, MLXArray?))]()
        for index in indices {
            if layers[index].isLinear {
                let slots = layers[index].ple == nil ? 2 : 4
                guard let arrays = cache[index] as? MambaCache, arrays.currentLengths == nil,
                    arrays.leftPadding == nil, arrays.slotCount == slots
                else { return false }
                var state = [MLXArray]()
                for slot in 0 ..< slots {
                    guard let array = arrays[slot] else { return false }
                    state.append(array)
                }
                guard decoder.acceptsLinearState(linear.count, state) else { return false }
                linear.append((linear.count, state))
            } else {
                let dtype = decoder.dimensions.dtype
                guard let state = metalAttentionState(cache[index]),
                    state.keys.dim(2) <= decoder.capacity,
                    state.keys.dtype == dtype, state.values.dtype == dtype,
                    state.indexerKeys.dtype == dtype,
                    state.pooled == nil || state.pooled?.dtype == dtype
                else { return false }
                attention.append((attention.count, state))
            }
        }
        for (slot, state) in linear {
            decoder.setLinearState(slot, conv: state[0], recurrent: state[1])
            if state.count == 4 {
                decoder.setPLEState(slot, conv: state[2], context: state[3])
            }
        }
        for (slot, state) in attention {
            decoder.setAttentionState(
                slot, keys: state.0, values: state.1, indexerKeys: state.2, pooled: state.3)
        }
        return true
    }

    /// Copy the decoder's state of `layers` back into `cache`, which held the first `start`
    /// tokens when ``metalCopyState(into:cache:layers:)`` copied it in: the linear layers'
    /// states, and the keys of the tokens decoded since appended to the attention caches.
    func metalCopyState(
        from decoder: Qwen4ExpMetalDecoder, cache: [KVCache], layers indices: [Int], start: Int
    ) {
        var linear = 0
        var attention = 0
        for index in indices {
            if layers[index].isLinear {
                let arrays = cache[index] as! MambaCache
                let state = decoder.linearState(linear)
                arrays[0] = state.conv
                arrays[1] = state.recurrent
                if layers[index].ple != nil {
                    let ple = decoder.pleState(linear)
                    arrays[2] = ple.conv
                    arrays[3] = ple.context
                }
                linear += 1
            } else {
                metalAppendAttentionState(
                    from: decoder, slot: attention, cache: cache[index], start: start)
                attention += 1
            }
        }
    }

    /// Append to an attention layer's `cache`, which holds `start` tokens, the rows the
    /// decoder's attention slot `slot` holds after them, and take the blocks it pooled.
    func metalAppendAttentionState(
        from decoder: Qwen4ExpMetalDecoder, slot: Int, cache: KVCache, start: Int
    ) {
        let list = cache as! CacheList
        let kv = list[0] as! KVCacheSimple
        let indexer = list[1] as! Qwen4ExpIndexerKeyCache
        precondition(kv.offset == start && indexer.offset == start)
        let state = decoder.attentionState(slot, from: start)
        if state.keys.dim(2) > 0 {
            _ = kv.update(keys: state.keys, values: state.values)
            _ = indexer.append(state.indexerKeys, positions: nil)
        }
        if let pooled = state.pooled {
            indexer.setPooled(pooled, ratio: configuration.indexerCompressRatio)
        }
    }

    /// Decoder layer `index` for the streams `[1, 1, hc * hidden]` of one token, as a decode
    /// step runs it: the reference the Metal decoder is checked against.
    func decodeLayer(_ index: Int, _ streams: MLXArray, cache: KVCache, token: Int = 0)
        -> MLXArray
    {
        layers[index](
            streams, mask: .none, convMask: nil, cache: cache,
            ids: MLXArray([Int32(token)]).reshaped(1, 1), rotary: .cacheOffset)
    }
}

extension Qwen4ExpPLELayer {
    /// The weights the Metal decoder reads, when the n-gram tables run the embedding kernels
    /// and the projections, norms and conv are the ones it replays.
    fileprivate func metalWeights(dtype: DType) -> Qwen4ExpMetalPLEWeights? {
        let embedding = pleEmbedding
        let norms = [normKey, normQuery, normConv]
        guard
            qwen4ExpSupportsNGramEmbedding(
                embedding.ngramEmbedding, headsPerNgram: embedding.headsPerNgram),
            let tables = embedding.ngramEmbedding as? [QuantizedEmbedding],
            tables[0].scales.dtype == dtype,
            let keyProjection = keyProj as? QuantizedLinear,
            let valueProjection = valueProj as? QuantizedLinear,
            type(of: keyProjection) == QuantizedLinear.self,
            type(of: valueProjection) == QuantizedLinear.self,
            norms.allSatisfy({
                $0.groupSize == d && $0.weight.dtype == dtype && $0.eps == normKey.eps
            }),
            conv1d.bias == nil, conv1d.stride == 1, conv1d.padding == 0,
            conv1d.groups == hc * d, conv1d.weight.dtype == dtype,
            conv1d.weight.shape == [hc * d, conv1d.weight.dim(1), 1],
            shortConvStateLength == (conv1d.weight.dim(1) - 1) * conv1d.dilation
        else { return nil }
        return Qwen4ExpMetalPLEWeights(
            tables: tables, tableSizes: embedding.headVocabSizes,
            multipliers: embedding.multipliers, ngramSize: embedding.ngramSize,
            headsPerNgram: embedding.headsPerNgram, eos: embedding.eosTokenId,
            keyProjection: keyProjection, valueProjection: valueProjection,
            keyNorm: normKey.weight, queryNorm: normQuery.weight, convNorm: normConv.weight,
            normEps: normKey.eps, convWeight: conv1d.weight, dilation: conv1d.dilation)
    }
}

extension Qwen4ExpGatedResidual {
    /// The weights the Metal decoder reads, when the hyper-connection decodes through the
    /// split kernels.
    fileprivate func metalWeights(dtype: DType) -> Qwen4ExpMetalHyperConnectionWeights? {
        guard hcNorm.weight.dtype == dtype, let down = metalDown,
            let up = inputMixWeightUp as? QuantizedLinear,
            type(of: up) == QuantizedLinear.self,
            down.shape == (lowrank + (useCombine ? hc : 0), hc * d), up.shape == (hc * d, lowrank)
        else { return nil }
        return Qwen4ExpMetalHyperConnectionWeights(
            normWeight: hcNorm.weight, eps: hcNorm.eps, down: down, up: up)
    }

    /// The down projection with the block inject's rows after it, as a target's checkpoint
    /// stores them. An MTP head keeps the inject apart: quantized alike, its rows go after
    /// the down projection's as they are, each row of a quantized matrix standing alone.
    private var metalDown: QuantizedLinear? {
        guard let down = inputMixWeightDown as? QuantizedLinear,
            type(of: down) == QuantizedLinear.self
        else { return nil }
        guard let separate = blockInjectWeight else { return down }
        guard let inject = separate as? QuantizedLinear, type(of: inject) == QuantizedLinear.self,
            inject.bits == down.bits, inject.groupSize == down.groupSize,
            inject.mode == down.mode, down.bias == nil, inject.bias == nil,
            let downBiases = down.biases, let injectBiases = inject.biases,
            inject.scales.dtype == down.scales.dtype
        else { return nil }
        return mergedDown.linear(for: [down, inject]) {
            let merged = QuantizedLinear(
                weight: concatenated([down.weight, inject.weight], axis: 0),
                scales: concatenated([down.scales, inject.scales], axis: 0),
                biases: concatenated([downBiases, injectBiases], axis: 0),
                groupSize: down.groupSize, bits: down.bits, mode: down.mode)
            eval(merged)
            return merged
        }
    }
}

/// A quantized matrix made of the rows of others, kept while they are the same modules.
private final class Qwen4ExpMergedRows {
    private var sources = [QuantizedLinear]()
    private var merged: QuantizedLinear?
    private let lock = NSLock()

    func linear(for linears: [QuantizedLinear], make: () -> QuantizedLinear) -> QuantizedLinear {
        lock.withLock {
            if let merged, sources.count == linears.count,
                zip(sources, linears).allSatisfy({ $0 === $1 })
            {
                return merged
            }
            let made = make()
            sources = linears
            merged = made
            return made
        }
    }
}

// MARK: - Checkpoint

extension Qwen4ExpModelInner {
    /// The components a Qwen4Exp checkpoint can carry.
    package static let components: [ModelComponent: [CheckpointComponent]] = [
        .vision: [
            CheckpointComponent(
                name: "vision_tower",
                namespaces: ["vision_tower", "model.vision_tower", "model.visual", "visual"],
                destination: "vision_tower")
        ]
    ]

    /// The checkpoint names and tensors of this model, under `model.` and `lm_head.`.
    ///
    /// With `vision`, the vision tower's tensors stay, under `vision_tower.`; without it,
    /// they are dropped. The MTP head is always dropped.
    package func prepareCheckpoint(_ checkpoint: ModelCheckpoint, vision: Bool) throws
        -> ModelCheckpoint
    {
        // HF and mlx-vlm (flat layout, `shards.{i}` n-gram names) store these norms as
        // `w` for a `1 + w` scale; other checkpoints already hold `1 + w`.
        let fold = checkpoint.weights.keys.contains { key in
            key.hasPrefix("model.language_model.")
                || (key.hasPrefix("language_model.") && key.contains(".ngram_embedding.shards."))
        }

        var checkpoint = try checkpoint.mapNames { Self.checkpointName($0, vision: vision) }
        var weights = try qwen4ExpSwitchExperts(
            qwen4ExpDecodingFP8(
                filterLMHeadWeights(
                    from: checkpoint.weights,
                    tiedWordEmbeddings: configuration.tieWordEmbeddings)),
            expertCount: configuration.numExperts)

        for key in weights.keys.sorted() {
            let value = weights[key]!

            // The n-gram hash constants: check them against the config, then drop.
            if Self.ngramConstants.contains(where: { key.hasSuffix($0) }) {
                try checkNGramConstant(key, value: value)
                weights[key] = nil
                continue
            }

            // torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
            if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
                weights[key] = value.transposed(0, 2, 1)
            }
            if fold, Self.foldOne.contains(where: { key.hasSuffix($0) }) {
                weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }

        // Merge the checkpoint's block inject into the mix down.
        for key in weights.keys.sorted() where key.hasSuffix("block_inject_weight.weight") {
            let prefix = key.dropLast("block_inject_weight.weight".count)
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)block_inject_weight"
            if Self.quantizedAlike(checkpoint, weights, [down, inject]) {
                try Self.moveQuantization(&checkpoint, from: [down, inject], to: [down])
                Self.mergeLinears(&weights, [down, inject], target: down)
            } else {
                // Quantized apart, as some conversions do: the inject stays its own layer.
                try hyperConnection(at: prefix).keepInjectApart()
            }
        }

        // The checkpoint has equal row shards; the model keeps one table per head.
        for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.shards.0.weight") {
            let prefix = String(key.dropLast("shards.0.weight".count))
            let count = weights.keys.count {
                $0.hasPrefix("\(prefix)shards.") && $0.hasSuffix(".weight")
            }
            let sizes = try ngramEmbedding(forKey: key).headVocabSizes
            try Self.moveQuantization(
                &checkpoint, from: (0 ..< count).map { "\(prefix)shards.\($0)" },
                to: sizes.indices.map { "\(prefix)\($0)" })
            // A quantized table splits its scales and biases by the same rows.
            for name in ["weight", "scales", "biases"]
            where weights["\(prefix)shards.0.\(name)"] != nil {
                let shards = try (0 ..< count).map { i in
                    guard let shard = weights.removeValue(forKey: "\(prefix)shards.\(i).\(name)")
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "qwen4_exp: missing \(prefix)shards.\(i).\(name)")
                    }
                    return shard
                }
                for (h, table) in try Self.splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(prefix)\(h).\(name)"] = table
                }
            }
        }

        checkpoint.weights = weights
        return checkpoint
    }

    // Norms stored as `w` for a `1 + w` scale; `linear_attn.norm` is not one.
    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    private static let ngramConstants = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    /// The model name of a checkpoint tensor or layer, or `nil` to drop it.
    private static func checkpointName(_ name: String, vision: Bool) -> String? {
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") {
            return nil
        }
        for prefix in ["model.visual.", "model.vision_tower.", "visual.", "vision_tower."]
        where name.hasPrefix(prefix) {
            return vision ? "vision_tower." + name.dropFirst(prefix.count) : nil
        }
        var name = name
        // Prefixes: HF `model.language_model.`, mlx-vlm `language_model.`.
        if name.hasPrefix("model.language_model.") {
            name = "model." + name.dropFirst("model.language_model.".count)
        } else if name.hasPrefix("language_model.") {
            name.removeFirst("language_model.".count)
        }
        // Rename the n-gram shards to `shards.{i}`, as mlx-vlm saves them.
        return name.replacing(/\.ngram_embedding\.shard_(\d+)\./) {
            ".ngram_embedding.shards.\($0.1)."
        }
    }

    private func ngramEmbedding(forKey key: String) throws -> Qwen4ExpNGramEmbedding {
        let index = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let index, layers.indices.contains(index),
            let ple = layers[index].ple
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key) is not in a ple_layer_ids layer")
        }
        return ple.pleEmbedding
    }

    private func checkNGramConstant(_ key: String, value: MLXArray) throws {
        let table = try ngramEmbedding(forKey: key)
        let rebuilt = table.rebuiltConstant(String(key.split(separator: ".").last!))!
        if !arrayEqual(rebuilt, value.asType(rebuilt.dtype)).item(Bool.self) {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key): the n-gram hash constants rebuilt from the config do not "
                    + "match the checkpoint (\(rebuilt.asArray(Int64.self)) vs "
                    + "\(value.asType(.int64).asArray(Int64.self))); check `seed` and the hash "
                    + "parameters")
        }
    }

    /// Give the layers `destinations` the one quantization the layers `sources` share,
    /// in place of the sources' own settings.
    private static func moveQuantization(
        _ checkpoint: inout ModelCheckpoint, from sources: [String], to destinations: [String]
    ) throws {
        guard var settings = checkpoint.perLayerQuantization, let first = sources.first else {
            return
        }
        let quantization = settings.quantization(layer: first)
        guard sources.allSatisfy({ settings.quantization(layer: $0) == quantization }) else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(sources.joined(separator: ", ")) are stored as one layer "
                    + "but quantized differently")
        }
        for source in sources {
            settings.perLayerQuantization[source] = nil
        }
        for destination in destinations {
            settings.perLayerQuantization[destination] = quantization.map { .quantize($0) } ?? .skip
        }
        checkpoint.perLayerQuantization = settings
    }

    /// Whether the layers `parts` are stored with the same quantization, so they can be merged.
    private static func quantizedAlike(
        _ checkpoint: ModelCheckpoint, _ weights: [String: MLXArray], _ parts: [String]
    ) -> Bool {
        let quantized = parts.map { weights["\($0).scales"] != nil }
        let settings = parts.map { checkpoint.perLayerQuantization?.quantization(layer: $0) }
        return Set(quantized).count == 1 && settings.allSatisfy { $0 == settings[0] }
    }

    /// The hyper-connection a checkpoint name prefix such as `model.layers.3.attn_hyper_connection.`
    /// names.
    private func hyperConnection(at prefix: Substring) throws -> Qwen4ExpGatedResidual {
        guard
            let match = prefix.wholeMatch(
                of: /model\.layers\.(\d+)\.(attn|mlp)_hyper_connection\./),
            let index = Int(match.1), layers.indices.contains(index)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(prefix)block_inject_weight is not in a decoder layer")
        }
        let layer = layers[index]
        return match.2 == "attn" ? layer.attnHyperConnection : layer.mlpHyperConnection
    }

    /// Concatenate the layers `parts` into `target` along the output axis, with their
    /// scales and biases when quantized.
    private static func mergeLinears(
        _ weights: inout [String: MLXArray], _ parts: [String], target: String
    ) {
        for name in ["weight", "scales", "biases"] {
            let keys = parts.map { "\($0).\(name)" }
            if keys.allSatisfy({ weights[$0] != nil }) {
                weights["\(target).\(name)"] = concatenated(
                    keys.map { weights.removeValue(forKey: $0)! }, axis: -2)
            }
        }
    }

    /// Split a table stored as equal row shards into tables of `sizes` rows.
    private static func splitRows(_ shards: [MLXArray], sizes: [Int]) throws -> [MLXArray] {
        let rows = shards[0].dim(0)
        guard sizes.reduce(0, +) <= rows * shards.count else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: n-gram shards hold \(rows * shards.count) rows, need \(sizes.reduce(0, +))"
            )
        }
        var tables: [MLXArray] = []
        var start = 0
        for size in sizes {
            let end = start + size
            let first = start / rows
            let last = (end - 1) / rows
            let pieces = (first ... last).map { i in
                shards[i][Swift.max(start - i * rows, 0) ..< Swift.min(end - i * rows, rows)]
            }
            tables.append(concatenated(pieces))
            start = end
        }
        return tables
    }
}

// MARK: - MTP

/// A target model whose hyper-connection streams feed a Qwen4Exp MTP head.
package protocol Qwen4ExpMTPTarget: LanguageModel {
    var qwen4ExpModel: Qwen4ExpModelInner { get }
    var qwen4ExpLMHead: Linear? { get }
}

/// Throws unless `target` has the streams and the vocabulary of the head's `configuration`.
/// `weights` with FP8 weights in bfloat16: the blocks scaled by `weight_scale_inv`, and the
/// n-gram tables by their shared `weight_scale`, which also scales quantized tables.
private func qwen4ExpDecodingFP8(_ weights: [String: MLXArray]) -> [String: MLXArray] {
    var weights = weights
    for key in weights.keys.sorted() where key.hasSuffix(".weight_scale_inv") {
        let name = String(key.dropLast("_scale_inv".count))
        let scaleInv = weights.removeValue(forKey: key)!
        if let weight = weights[name] {
            weights[name] = qwen4ExpDequantizedFP8(weight, scaleInv: scaleInv)
        }
    }
    for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.weight_scale") {
        let prefix = key.dropLast("weight_scale".count)
        let scale = weights.removeValue(forKey: key)!
        for name in weights.keys where name.hasPrefix(prefix) {
            var value = weights[name]!
            if value.dtype == .uint8, name.hasSuffix(".weight") {
                value = fromFP8(value, dtype: scale.dtype)
            }
            if value.dtype.isFloatingPoint {
                weights[name] = value * scale
            }
        }
    }
    return weights
}

/// An FP8 weight with one scale for each 128 x 128 block, in bfloat16.
private func qwen4ExpDequantizedFP8(_ weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
    let block = 128
    let (rows, columns) = (weight.dim(0), weight.dim(1))
    let padded = padded(
        fromFP8(weight, dtype: .bfloat16),
        widths: [
            .init((0, (block - rows % block) % block)),
            .init((0, (block - columns % block) % block)),
        ])
    let (paddedRows, paddedColumns) = (padded.dim(0), padded.dim(1))
    let scaled =
        padded.reshaped(paddedRows / block, block, paddedColumns / block, block)
        * scaleInv[0..., .newAxis, 0..., .newAxis]
    return scaled.reshaped(paddedRows, paddedColumns)[..<rows, ..<columns].asType(.bfloat16)
}

/// `weights` with the routed experts in the switch layout `(E, out, in)`: transformers' fused
/// `gate_up_proj` (gate, then up) and `down_proj`, and the experts FP8 checkpoints store one by one,
/// which must be exactly the `expertCount` the configuration names.
private func qwen4ExpSwitchExperts(_ weights: [String: MLXArray], expertCount: Int) throws
    -> [String: MLXArray]
{
    var weights = weights
    var experts = [String: [Int: MLXArray]]()
    for key in weights.keys.sorted() {
        let value = weights[key]!
        if key.hasSuffix("mlp.experts.gate_up_proj") {
            let base = key.dropLast("experts.gate_up_proj".count)
            let mid = value.dim(-2) / 2
            weights[key] = nil
            weights["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<mid, 0...]
            weights["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, mid..., 0...]
        } else if key.hasSuffix("mlp.experts.down_proj") {
            let base = key.dropLast("experts.down_proj".count)
            weights[key] = nil
            weights["\(base)switch_mlp.down_proj.weight"] = value
        } else if let match = key.wholeMatch(
            of: /(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight/)
        {
            weights[key] = nil
            experts["\(match.1).switch_mlp.\(match.3).weight", default: [:]][Int(match.2)!] = value
        }
    }
    for (key, parts) in experts {
        let missing = (0 ..< expertCount).filter { parts[$0] == nil }
        let extra = parts.keys.filter { $0 >= expertCount }.sorted()
        guard missing.isEmpty, extra.isEmpty else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key) has \(parts.count) experts for num_experts \(expertCount)"
                    + (missing.isEmpty ? "" : ", missing \(missing)")
                    + (extra.isEmpty ? "" : ", unexpected \(extra)"))
        }
        weights[key] = stacked((0 ..< expertCount).compactMap { parts[$0] })
    }
    return weights
}

package func qwen4ExpValidateMTPTarget(
    _ target: any Qwen4ExpMTPTarget, configuration: Qwen4ExpTextConfiguration
) throws {
    let model = target.qwen4ExpModel.configuration
    guard model.hiddenSize == configuration.hiddenSize, model.hcCount == configuration.hcCount,
        model.vocabularySize == configuration.vocabularySize
    else {
        throw MTPDrafterCompatibilityError.incompatibleTarget(
            drafter: "Qwen4Exp MTP",
            expected: "\(configuration.hcCount) streams of \(configuration.hiddenSize) and "
                + "\(configuration.vocabularySize) tokens",
            actual: "\(model.hcCount) streams of \(model.hiddenSize) and "
                + "\(model.vocabularySize) tokens")
    }
}

/// `state` with the target's `streams` for the head, which attends over its own caches only.
package func qwen4ExpMTPState(_ state: LMOutput.State?, streams: MLXArray) -> LMOutput.State {
    var state = state ?? LMOutput.State()
    state[mtpLastHiddenStatesKey] = streams
    state[mtpSharedKVSourceIndicesKey] = [:]
    return state
}

/// The target's tensors, which an MTP head checkpoint need not read.
package let qwen4ExpMTPExcludedNamespaces = [
    "model", "language_model.model", "language_model.lm_head", "lm_head", "vision_tower",
    "visual",
]

/// The metadata of a converted head, whose norms hold `1 + w`.
package let qwen4ExpMTPConversionMetadata = [Qwen35CheckpointPolicy.normMetadataKey: "scale"]

/// Whether a head checkpoint was converted with its norms as `1 + w`.
package func qwen4ExpMTPNormsConverted(_ checkpoint: ModelCheckpoint) -> Bool {
    checkpoint.metadata[Qwen35CheckpointPolicy.normMetadataKey] == "scale"
}

/// A drafter that holds a Qwen4Exp MTP head.
package protocol Qwen4ExpMTPHeadProviding {
    var qwen4ExpMTPHead: Qwen4ExpMTPPredictor { get }
}

/// What a conversation has learnt of the rounds on the MTP head's drafts
/// (``Qwen4ExpDraftState/rounds``).
public struct Qwen4ExpDraftRounds: Sendable {
    let policy: Qwen4ExpMetalGreedyDecoder.RoundPolicy
}

/// The MTP head's caches beside a target's, for ``Qwen4ExpMetalGreedyDecoder``.
///
/// The head's row of a position reads the token after it with the streams the target left
/// at the position. So when the target has read its tokens the head holds a row for each
/// but the last, and the last one's streams until the token after it is known.
public final class Qwen4ExpDraftState {
    var cache: [KVCache]
    /// The streams `[1, 1, hc * hidden]` the target left at its last token; nil before the
    /// target has read one.
    var pending: MLXArray?
    /// How rounds on the head's drafts have gone in the requests so far, so a conversation
    /// the head does not draft keeps its rounds resting; nil before the first reply.
    var policy: Qwen4ExpMetalGreedyDecoder.RoundPolicy?

    init(
        cache: [KVCache], pending: MLXArray? = nil,
        policy: Qwen4ExpMetalGreedyDecoder.RoundPolicy? = nil
    ) {
        self.cache = cache
        self.pending = pending
        self.policy = policy
    }

    /// The positions the head holds a row for.
    public var rows: Int { (cache.first as? CacheList)?[0].offset ?? 0 }

    /// The head's caches and the streams it waits with, to keep beside a snapshot of the
    /// target's caches and make a state from again
    /// (``Qwen4ExpMetalGreedyDecoder/makeDraftState(caches:streams:)``): the state's own,
    /// so a copy is the keeper's to take. Nil before the target has read a token.
    public var snapshot: (caches: [KVCache], streams: MLXArray)? {
        pending.map { (cache, $0) }
    }

    /// How the rounds on the head's drafts have gone, to hand to the state of the next
    /// request of the same conversation.
    public var rounds: Qwen4ExpDraftRounds? {
        get { policy.map(Qwen4ExpDraftRounds.init) }
        set { policy = newValue?.policy }
    }

    public func copy() -> Qwen4ExpDraftState {
        Qwen4ExpDraftState(cache: cache.map { $0.copy() }, pending: pending, policy: policy)
    }
}

/// The MTP head of Qwen4Exp: the embedding of the next token and the streams that predicted
/// it, through one QSA layer with its own caches, and the head's own mixer.
///
/// Each stream is `fc_embedding(norm(embedding)) + fc_hidden(norm(streams))`, the streams
/// normalized together. The head keeps its block inject apart from the mix down projection.
package final class Qwen4ExpMTPPredictor: Module {
    let configuration: Qwen4ExpTextConfiguration

    @ModuleInfo(key: "pre_fc_norm_embedding") private var preFCNormEmbedding: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") private var preFCNormHidden: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") private var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") private var fcHidden: Linear
    @ModuleInfo(key: "layers") private var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") private var hyperConnectionMixer:
        Qwen4ExpGatedResidual

    package init(_ args: Qwen4ExpTextConfiguration) {
        configuration = args
        var head = args
        head.hiddenLayers = max(args.mtpNumHiddenLayers, 1)
        head.layerTypes = Array(repeating: "full_attention", count: head.hiddenLayers)
        head.pleLayerIds = []
        let d = args.hiddenSize
        _preFCNormEmbedding.wrappedValue = Qwen4ExpRMSNorm(dimensions: d, eps: args.rmsNormEps)
        _preFCNormHidden.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: args.hcCount * d, eps: args.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(d, d, bias: false)
        _fcHidden.wrappedValue = Linear(d, d, bias: false)
        _layers.wrappedValue = (0 ..< head.hiddenLayers).map {
            Qwen4ExpDecoderLayer(head, layerIndex: $0, separateInject: true)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        super.init()
    }

    package func newCache() -> [KVCache] {
        layers.map { _ in CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache()) }
    }

    /// Whether `cache` is made as ``newCache()`` makes one, whatever it holds.
    func owns(_ cache: [KVCache]) -> Bool {
        cache.count == layers.count
            && cache.allSatisfy {
                guard let list = $0 as? CacheList, list.children.count == 2,
                    let rows = list[0] as? KVCacheSimple
                else { return false }
                return type(of: rows) == KVCacheSimple.self && list[1] is Qwen4ExpIndexerKeyCache
            }
    }

    /// The head's streams after its layers, for `tokens` `[B, L]` and the streams `[B, L, hc *
    /// hidden]` that predicted them.
    private func callAsFunction(
        _ tokens: MLXArray, streams: MLXArray, target: any Qwen4ExpMTPTarget, cache: [KVCache]
    ) -> MLXArray {
        let embedding = fcEmbedding(preFCNormEmbedding(target.qwen4ExpModel.embedTokens(tokens)))
        let prefix = Array(streams.shape.dropLast())
        let hidden = fcHidden(
            preFCNormHidden(streams).reshaped(prefix + [configuration.hcCount, -1]))
        var h = (expandedDimensions(embedding, axis: -2) + hidden).reshaped(prefix + [-1])
        let mask = createAttentionMask(h: h, cache: (cache.first as? CacheList)?[0])
        for (layer, layerCache) in zip(layers, cache) {
            h = layer(
                h, mask: mask, convMask: nil, cache: layerCache, ids: tokens,
                rotary: .cacheOffset)
        }
        return h
    }

    /// The token the head predicts after the last row of `streams`.
    private func sample(
        _ streams: MLXArray, target: any Qwen4ExpMTPTarget, sampler: any LogitSampler
    ) -> MLXArray {
        let hidden = hyperConnectionMixer(streams[0..., (-1)..., 0...]).mixed
        guard let head = draftHead(target) else {
            return sampleMTPSeed(
                hidden: hidden, targetEmbedTokens: target.qwen4ExpModel.embedTokens,
                lmHead: target.qwen4ExpLMHead, sampler: sampler)
        }
        let row = sampler.sample(logits: head.rows(hidden)[0..., -1, 0...])
        return normalizedMTPColumn(head.tokens[row])
    }

    /// The rows of the target's output projection the head drafts over, gathered in the
    /// order of their tokens, so the first of equal logits is the lowest token as over the
    /// whole vocabulary. The target verifies every draft over the whole vocabulary.
    private struct DraftHead {
        /// The target's head the rows are of: its weight, scales and biases together.
        let source: QuantizedLinear
        let common: Int
        let extra: [Int]
        let rows: QuantizedLinear
        /// The token of each row, `[rows]` int32.
        let tokens: MLXArray
    }

    /// The head drafts over the tokens below this id, which text mostly uses (all those
    /// before the first end token when there are fewer), the special tokens from the first
    /// end token on, and ``draftExtraTokens``.
    package var draftCommonTokens = 65536
    /// Tokens the head drafts over besides the lowest ids: those of a script the lowest ids
    /// leave out, such as Cyrillic. A decoder made with its own takes those and leaves
    /// these as they are.
    package var draftExtraTokens = [Int]()
    private let draftHeadLock = NSLock()
    private var draftHeadCache: DraftHead?

    private func draftHead(_ target: any Qwen4ExpMTPTarget, extra: [Int]? = nil) -> DraftHead? {
        guard let lmHead = target.qwen4ExpLMHead as? QuantizedLinear,
            type(of: lmHead) == QuantizedLinear.self, lmHead.bias == nil
        else { return nil }
        let special = configuration.eosTokenId
        let vocabulary = configuration.vocabularySize
        // A vocabulary with fewer tokens before the end token is drafted over whole.
        let common = min(draftCommonTokens, special)
        let extra = extra ?? draftExtraTokens
        // The rows are taken by token: a head of another vocabulary has none to take.
        guard common > 0, special < vocabulary, lmHead.shape.0 == vocabulary
        else { return nil }
        return draftHeadLock.withLock {
            if let cached = draftHeadCache, cached.source === lmHead,
                cached.common == common, cached.extra == extra
            {
                return cached
            }
            let between = Set(extra.filter { $0 >= common && $0 < special }).sorted()
            let tokens = MLXArray(
                (Array(0 ..< common) + between + Array(special ..< vocabulary)).map(Int32.init))
            let rows = QuantizedLinear(
                weight: take(lmHead.weight, tokens, axis: 0),
                scales: take(lmHead.scales, tokens, axis: 0),
                biases: lmHead.biases.map { take($0, tokens, axis: 0) },
                groupSize: lmHead.groupSize, bits: lmHead.bits, mode: lmHead.mode)
            eval(rows, tokens)
            let head = DraftHead(
                source: lmHead, common: common, extra: extra, rows: rows, tokens: tokens)
            draftHeadCache = head
            return head
        }
    }

    /// The head as the Metal decoder runs it after each step of `target`, after
    /// ``alignForMetal(bits:groupSize:)``: nil when a part of it does not decode through
    /// the decoder's kernels, or it has no rows of its own to draft over.
    ///
    /// - Parameter extraTokens: the tokens to draft over besides the lowest ids, in place of
    ///   ``draftExtraTokens``.
    func metalDraftWeights(
        target: any Qwen4ExpMTPTarget, dtype: DType, extraTokens: [Int]? = nil
    ) -> Qwen4ExpMetalDraftWeights? {
        guard let layer = metalLayerWeights(dtype: dtype),
            let mixer = hyperConnectionMixer.metalWeights(dtype: dtype),
            let embedding = fcEmbedding as? QuantizedLinear,
            type(of: embedding) == QuantizedLinear.self,
            let hidden = fcHidden as? QuantizedLinear, type(of: hidden) == QuantizedLinear.self,
            preFCNormEmbedding.groupSize == nil, preFCNormHidden.groupSize == nil,
            preFCNormEmbedding.weight.dtype == dtype, preFCNormHidden.weight.dtype == dtype,
            preFCNormEmbedding.eps == preFCNormHidden.eps,
            let head = draftHead(target, extra: extraTokens),
            // The decoder's kernels are built for the width of the target's weights, and
            // none of them adds a bias.
            [embedding, hidden].allSatisfy({
                $0.bias == nil && $0.bits == head.source.bits
                    && $0.groupSize == head.source.groupSize && $0.scales.dtype == dtype
                    && $0.shape == (configuration.hiddenSize, configuration.hiddenSize)
            }), head.source.scales.dtype == dtype
        else { return nil }
        return Qwen4ExpMetalDraftWeights(
            embeddingNorm: preFCNormEmbedding.weight, hiddenNorm: preFCNormHidden.weight,
            normEps: preFCNormEmbedding.eps, embeddingProjection: embedding,
            hiddenProjection: hidden, layer: layer, mixer: mixer, rows: head.rows,
            tokens: head.tokens)
    }

    /// The head's row for `token` and the streams `[1, 1, hc * hidden]` that produced it, as
    /// a decode step runs it: the head's streams after its layer, its logits over the rows
    /// it drafts from and the token it drafts. The reference the Metal decoder is checked
    /// against.
    func decodeRow(
        _ token: Int, streams: MLXArray, target: any Qwen4ExpMTPTarget, cache: [KVCache]
    ) -> (streams: MLXArray, logits: MLXArray, token: Int)? {
        guard let head = draftHead(target) else { return nil }
        let out = self(
            MLXArray([Int32(token)]).reshaped(1, 1), streams: streams, target: target,
            cache: cache)
        let logits = head.rows(hyperConnectionMixer(out).mixed)
        let row = argMax(logits[0, -1], axis: -1)
        return (out, logits, Int(head.tokens[row].item(Int32.self)))
    }

    /// Append to `cache` the head's rows for `tokens` `[1, L]`, each read with the streams
    /// `[1, L, hc * hidden]` the target left at the token before it. Nothing but the rows
    /// is evaluated: the layer's output is not read.
    func appendRows(
        _ tokens: MLXArray, streams: MLXArray, target: any Qwen4ExpMTPTarget, cache: [KVCache]
    ) {
        _ = self(tokens, streams: streams, target: target, cache: cache)
    }

    /// Quantize the head's projections again at `bits` in groups of `groupSize`, the width
    /// the Metal decoder's kernels read, and fuse the ones a decode step reads together.
    ///
    /// A released head keeps its dense projections at 8 bits and its experts at 4 and 5.
    /// The head is changed in place, so its drafts on mlx are those of the new weights: on
    /// Qwen4-35B-A3B the target accepted 613 of 775 drafts after it against 619 of 770.
    package func alignForMetal(bits: Int = 4, groupSize: Int = 64) throws {
        var replaced = [(String, Module)]()
        for (name, module) in namedModules() {
            if let linear = module as? QuantizedLinear, type(of: linear) == QuantizedLinear.self,
                linear.bits != bits || linear.groupSize != groupSize
            {
                let weight = dequantized(
                    linear.weight, scales: linear.scales, biases: linear.biases,
                    groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
                replaced.append(
                    (
                        name,
                        QuantizedLinear(
                            weight: weight, bias: linear.bias, groupSize: groupSize, bits: bits,
                            mode: linear.mode)
                    ))
            } else if let experts = module as? QuantizedSwitchLinear,
                type(of: experts) == QuantizedSwitchLinear.self,
                experts.bits != bits || experts.groupSize != groupSize
            {
                let weight = dequantized(
                    experts.weight, scales: experts.scales, biases: experts.biases,
                    groupSize: experts.groupSize, bits: experts.bits, mode: experts.mode)
                replaced.append(
                    (
                        name,
                        QuantizedSwitchLinear(
                            SwitchLinear(
                                inputDims: experts.inputDims, outputDims: experts.outputDims,
                                numExperts: experts.numExperts, weight: weight,
                                bias: experts.bias),
                            groupSize: groupSize, bits: bits, mode: experts.mode)
                    ))
            }
        }
        if !replaced.isEmpty {
            try update(modules: ModuleChildren.unflattened(replaced), verify: [])
            eval(self)
        }
        for layer in layers {
            try layer.selfAttn?.prepareFusedProjection()
            try layer.mlp.prepareFusedProjection()
        }
    }

    /// The head's layer as the Metal decoder reads an attention layer, after
    /// ``alignForMetal(bits:groupSize:)``: nil when it does not decode through its kernels.
    func metalLayerWeights(dtype: DType) -> Qwen4ExpMetalAttentionLayerWeights? {
        guard layers.count == 1 else { return nil }
        return layers[0].metalAttentionWeights(configuration, dtype: dtype)
    }

    /// The head's layer for the streams `[1, 1, hc * hidden]` of one token, as a decode step
    /// runs it: the reference the Metal decoder is checked against.
    func decodeLayer(_ streams: MLXArray, cache: KVCache, token: Int = 0) -> MLXArray {
        layers[0](
            streams, mask: .none, convMask: nil, cache: cache,
            ids: MLXArray([Int32(token)]).reshaped(1, 1), rotary: .cacheOffset)
    }

    /// Fill the head's caches over the prompt, each token with the streams of the one before,
    /// and draft the token after `firstBonus`.
    package func prepare(
        target: any Qwen4ExpMTPTarget, promptTokens: MLXArray, targetStreams: MLXArray,
        firstBonus: MLXArray, state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        let prompt = normalizedMTPTokenBatch(promptTokens)
        guard prompt.dim(-1) > 0 else { return }
        let shifted = concatenated([prompt[0..., 1...], normalizedMTPColumn(firstBonus)], axis: 1)
        // In prefill chunks, so a long prompt never builds its whole attention at once.
        let total = shifted.dim(1)
        let step = PrefillParameters.defaultStepSize
        var streams = MLXArray()
        for start in stride(from: 0, to: total, by: step) {
            let range = start ..< min(start + step, total)
            streams = self(
                shifted[0..., range], streams: targetStreams[0..., range, 0...], target: target,
                cache: state.cache)
            if range.upperBound < total { asyncEval(state.cache) }
        }
        state.nextPosition = total
        state.seedToken = sample(streams, target: target, sampler: sampler)
        state.proposalAppended = 0
    }

    /// The draft of the round: the token committed with the last round, or one step from
    /// `lastToken` and the target streams that predicted it.
    package func draft(
        target: any Qwen4ExpMTPTarget, lastToken: MLXArray, lastStreams: MLXArray,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        if let seed = state.seedToken {
            state.seedToken = nil
            state.proposalAppended = 0
            return seed
        }
        let streams = self(
            normalizedMTPColumn(lastToken), streams: lastStreams, target: target,
            cache: state.cache)
        state.proposalAppended = 1
        state.nextPosition += 1
        return sample(streams, target: target, sampler: sampler)
    }

    /// Keep the head's caches to the tokens the target accepted, add the ones it has not seen,
    /// and draft the next token.
    package func commit(
        target: any Qwen4ExpMTPTarget, targetStreams: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        let kept = min(acceptedCount, state.proposalAppended)
        let trim = state.proposalAppended - kept
        if trim > 0 {
            trimPromptCache(state.cache, numTokens: trim)
            state.nextPosition -= trim
        }
        var tokens = normalizedMTPColumn(finalToken)
        if acceptedCount > kept {
            tokens = concatenated([draftTokens[0..., kept ..< acceptedCount], tokens], axis: 1)
        }
        let streams = self(
            tokens, streams: targetStreams[0..., kept ... acceptedCount, 0...], target: target,
            cache: state.cache)
        state.nextPosition += tokens.dim(1)
        state.seedToken = sample(streams, target: target, sampler: sampler)
        state.proposalAppended = 0
    }

    /// The head's tensors of a checkpoint, under `mtp.`, with its zero-centred norms as `1 + w`
    /// unless `normsConverted`, and its routed experts checked against `expertCount`.
    package static func prepareCheckpoint(
        _ checkpoint: ModelCheckpoint, normsConverted: Bool, expertCount: Int
    )
        throws -> ModelCheckpoint
    {
        var checkpoint = try checkpoint.mapNames { name in
            for prefix in ["language_model.mtp.", "model.mtp.", "mtp."] where name.hasPrefix(prefix)
            {
                return "mtp." + name.dropFirst(prefix.count)
            }
            return nil
        }
        checkpoint.weights = try qwen4ExpSwitchExperts(
            qwen4ExpDecodingFP8(checkpoint.weights), expertCount: expertCount)
        if !normsConverted {
            for (key, value) in checkpoint.weights where foldedNorms.contains(where: key.hasSuffix)
            {
                checkpoint.weights[key] = value + 1
            }
        }
        return checkpoint
    }

    private static let foldedNorms = [
        "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "hc_norm.weight",
        "q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight",
    ]
}
