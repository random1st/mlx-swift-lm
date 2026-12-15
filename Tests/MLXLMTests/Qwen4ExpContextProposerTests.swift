import Foundation
import XCTest

@testable import MLXLMCommon

final class Qwen4ExpContextProposerTests: XCTestCase {

    /// The proposer's rule without its index: every earlier occurrence compared.
    static func reference(_ tokens: [Int], minimumMatch: Int) -> Int? {
        let count = tokens.count
        guard count >= minimumMatch else { return nil }
        var best = -1
        var bestLength = 0
        var seen = 0
        for end in stride(from: count - 1, through: minimumMatch, by: -1) {
            var length = 0
            while length < Qwen4ExpContextProposer.longestMatch, end - length - 1 >= 0,
                tokens[end - length - 1] == tokens[count - length - 1]
            {
                length += 1
            }
            guard length >= minimumMatch else { continue }
            seen += 1
            // The tail's own occurrence takes one of the candidates.
            if seen > Qwen4ExpContextProposer.candidates - 1 { break }
            if length > bestLength {
                best = end
                bestLength = length
            }
        }
        return best < 0 ? nil : tokens[best]
    }

    func testNoEarlierOccurrenceNoProposal() {
        XCTAssertNil(Qwen4ExpContextProposer(context: []).proposal())
        XCTAssertNil(Qwen4ExpContextProposer(context: [1, 2, 3]).proposal())
        XCTAssertNil(Qwen4ExpContextProposer(context: [1, 2, 3, 4, 5, 6, 7, 8]).proposal())
        // Three tokens repeat, four do not.
        XCTAssertNil(Qwen4ExpContextProposer(context: [9, 1, 2, 3, 7, 8, 1, 2, 3]).proposal())
        // The tail's own occurrence is not an earlier one.
        XCTAssertNil(Qwen4ExpContextProposer(context: [1, 2, 3, 4]).proposal())
    }

    func testProposesTheTokenAfterTheEarlierOccurrence() {
        var proposer = Qwen4ExpContextProposer(context: [1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4])
        XCTAssertEqual(proposer.proposal(), 5)
        XCTAssertEqual(proposer.proposal(ahead: 2), 0)
        proposer.append(5)
        XCTAssertEqual(proposer.proposal(), 6)
        proposer.append(7)
        XCTAssertNil(proposer.proposal())
    }

    func testLongestOccurrenceWinsThenTheMostRecent() {
        // Five tokens match before 50, four before the more recent 60.
        let longest = [9, 1, 2, 3, 4, 50, 8, 1, 2, 3, 4, 60, 9, 1, 2, 3, 4]
        XCTAssertEqual(Qwen4ExpContextProposer(context: longest).proposal(), 50)
        // Four match before both: the more recent one.
        let recent = [7, 1, 2, 3, 4, 50, 8, 1, 2, 3, 4, 60, 9, 1, 2, 3, 4]
        XCTAssertEqual(Qwen4ExpContextProposer(context: recent).proposal(), 60)
    }

    func testARunOfOneToken() {
        let proposer = Qwen4ExpContextProposer(context: Array(repeating: 5, count: 40))
        XCTAssertEqual(proposer.proposal(), 5)
        XCTAssertEqual(proposer.proposal(ahead: 2), 5)
    }

    func testMatchesTheReferenceOnRepetitiveText() {
        var generator = SystemRandomNumberGenerator()
        for minimumMatch in [1, 3, 4] {
            var tokens = [Int]()
            var proposer = Qwen4ExpContextProposer(minimumMatch: minimumMatch)
            var proposals = 0
            // A few symbols, and copies of earlier stretches, as an agent's answer has.
            while tokens.count < 3000 {
                var next = [Int.random(in: 0 ..< 6, using: &generator)]
                if tokens.count > 50, Int.random(in: 0 ..< 10, using: &generator) == 0 {
                    let start = Int.random(in: 0 ..< tokens.count - 30, using: &generator)
                    next = Array(tokens[start ..< start + 30])
                }
                for token in next {
                    tokens.append(token)
                    proposer.append(token)
                    let expected = Self.reference(tokens, minimumMatch: minimumMatch)
                    XCTAssertEqual(proposer.proposal(), expected, "after \(tokens.count) tokens")
                    proposals += expected == nil ? 0 : 1
                }
            }
            XCTAssertGreaterThan(proposals, 1000)
        }
    }

    /// The recorded agent runs, as the offline simulation counted them: a file of turns
    /// `{"context": [...], "generated": [...]}` and the totals it expects.
    func testMatchesTheOfflineSimulation() throws {
        guard let path = ProcessInfo.processInfo.environment["QWEN4_PROPOSER_TRACES"] else {
            throw XCTSkip("set QWEN4_PROPOSER_TRACES to the simulation's turns")
        }
        struct Turn: Decodable {
            let context: [Int]
            let generated: [Int]
        }
        struct Traces: Decodable {
            let turns: [Turn]
            let rounds: Int
            let firstAccepted: Int
            let plain: Int
        }
        let traces = try JSONDecoder().decode(
            Traces.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        var rounds = 0
        var accepted = 0
        var plain = 0
        // The simulation's loop: propose for the next token; a right proposal emits two.
        for turn in traces.turns {
            var proposer = Qwen4ExpContextProposer(context: turn.context)
            var index = 0
            while index < turn.generated.count {
                guard let proposal = proposer.proposal() else {
                    proposer.append(turn.generated[index])
                    index += 1
                    plain += 1
                    continue
                }
                rounds += 1
                let right = proposal == turn.generated[index]
                accepted += right ? 1 : 0
                let emitted = min(right ? 2 : 1, turn.generated.count - index)
                for token in turn.generated[index ..< index + emitted] { proposer.append(token) }
                index += emitted
            }
        }
        print(
            "[PROPOSER] turns \(traces.turns.count), rounds \(rounds), first accepted "
                + "\(accepted), plain steps \(plain)")
        XCTAssertEqual(rounds, traces.rounds)
        XCTAssertEqual(accepted, traces.firstAccepted)
        XCTAssertEqual(plain, traces.plain)
    }
}
