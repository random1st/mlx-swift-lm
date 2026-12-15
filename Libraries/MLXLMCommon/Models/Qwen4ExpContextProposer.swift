import Foundation

/// Proposes the next token from the context itself: the token that followed the longest
/// of the recent earlier occurrences of the context's tail.
///
/// An agent's answer repeats its context - a file it has just read, a tool call like the
/// last one, an edit that quotes the lines it replaces - so the token after an earlier
/// occurrence of the last few tokens is often the next one. On 15 recorded agent runs a
/// tail of 4 tokens had an earlier occurrence for 75% of the generated tokens, and 0.90 of
/// those proposals were the token greedy decode emitted. A proposal is a guess: the decoder
/// checks it (``Qwen4ExpMetalDecoder/encodePairStep(_:proposal:)``).
///
/// The cost is a hash lookup a token and a comparison of at most ``candidates`` earlier
/// occurrences over at most ``longestMatch`` tokens each.
struct Qwen4ExpContextProposer {
    /// The shortest tail whose earlier occurrence gives a proposal: shorter ones match by
    /// chance too often to pay for the second position.
    let minimumMatch: Int
    /// The most recent earlier occurrences compared, and the longest match told apart.
    static let candidates = 64
    static let longestMatch = 24

    private(set) var tokens = [Int]()
    /// For each run of `minimumMatch` tokens, by its hash, the latest 1-based end index, and
    /// at `earlier[end - 1]` the previous end index with the same hash (0 if none).
    private var latest = [UInt64: Int32]()
    private var earlier = [Int32]()

    init(context: [Int] = [], minimumMatch: Int = 4) {
        precondition(minimumMatch >= 1 && minimumMatch <= Self.longestMatch)
        self.minimumMatch = minimumMatch
        tokens.reserveCapacity(context.count + 1024)
        earlier.reserveCapacity(context.count + 1024)
        latest.reserveCapacity(min(context.count, 32768))
        for token in context { append(token) }
    }

    /// The context grows by `token`.
    mutating func append(_ token: Int) {
        tokens.append(token)
        let end = tokens.count
        guard end >= minimumMatch else {
            earlier.append(0)
            return
        }
        let key = hash(endingAt: end)
        earlier.append(latest[key] ?? 0)
        latest[key] = Int32(end)
    }

    /// The token after the longest of the last ``candidates`` occurrences of the tail (its
    /// own is one of them), the most recent of the longest ones, matches of
    /// ``longestMatch`` tokens and more counting as equal; nil when the last `minimumMatch`
    /// tokens have not occurred before.
    /// A positive offset is only a forecast for encoding ahead. A short repeat
    /// wraps into the tokens it would itself append.
    func proposal(ahead: Int = 0) -> Int? {
        let count = tokens.count
        guard count >= minimumMatch, let head = latest[hash(endingAt: count)] else {
            return nil
        }
        var best = -1
        var bestLength = 0
        var cursor = Int(head)
        var inspected = 0
        while cursor > 0, inspected < Self.candidates {
            let end = cursor
            cursor = Int(earlier[end - 1])
            inspected += 1
            // The tail's own occurrence proposes nothing.
            guard end < count else { continue }
            var length = 0
            while length < Self.longestMatch, end - length - 1 >= 0,
                tokens[end - length - 1] == tokens[count - length - 1]
            {
                length += 1
            }
            // Another run with the same hash is not an occurrence.
            if length >= minimumMatch && length > bestLength {
                best = end
                bestLength = length
                if length == Self.longestMatch { break }
            }
        }
        return best < 0 ? nil : tokens[best + ahead % (count - best)]
    }

    /// FNV-1a over the `minimumMatch` tokens before `end`.
    private func hash(endingAt end: Int) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for index in (end - minimumMatch) ..< end {
            hash = (hash ^ UInt64(truncatingIfNeeded: tokens[index])) &* 0x0000_0100_0000_01b3
        }
        return hash
    }
}
