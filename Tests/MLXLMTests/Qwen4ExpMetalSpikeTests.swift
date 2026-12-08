// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Metal
import XCTest

/// Spike for the Qwen4 Metal decode engine: can a 4-bit qmv encoded straight on Metal, over
/// MLX's own weight memory, give mlx's result bit for bit, and what does a dispatch cost on the
/// CPU and the GPU.
final class Qwen4ExpMetalSpikeTests: XCTestCase {

    /// mlx's affine qmv_fast for 4 bits, group size 64, bfloat16 (kernels/quantized.h): two
    /// simdgroups of four rows a threadgroup, 16 values a lane of every 512.
    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        template <bool PARTIAL>
        inline void qmv4(
            const device uint32_t* w, const device bfloat* scales, const device bfloat* biases,
            const device bfloat* x, device bfloat* y, int in_vec_size, int out_vec_size,
            uint3 tid, uint simd_gid, uint simd_lid) {
            constexpr int GS = 64;
            constexpr int V = 16;
            constexpr int BLOCK = V * 32;
            const device uint8_t* ws = (const device uint8_t*)w;
            thread float x_thread[V];
            thread float result[4] = {0};
            const int in_w = in_vec_size / 2;
            const int in_g = in_vec_size / GS;
            const int out_row = tid.y * 8 + simd_gid * 4;
            int last_row = 3;
            if (PARTIAL) {
                if (out_row >= out_vec_size) { return; }
                last_row = min(last_row, out_vec_size - 1 - out_row);
            }
            ws += out_row * in_w + simd_lid * 8;
            scales += out_row * in_g + simd_lid / (GS / V);
            biases += out_row * in_g + simd_lid / (GS / V);
            x += tid.x * in_vec_size + simd_lid * V;
            y += tid.x * out_vec_size + out_row;
            for (int k = 0; k < in_vec_size; k += BLOCK) {
                float sum = 0;
                for (int i = 0; i < V; i += 4) {
                    sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
                    x_thread[i] = x[i];
                    x_thread[i + 1] = x[i + 1] / 16.0f;
                    x_thread[i + 2] = x[i + 2] / 256.0f;
                    x_thread[i + 3] = x[i + 3] / 4096.0f;
                }
                for (int row = 0; row < 4; row++) {
                    int src = PARTIAL ? min(row, last_row) : row;
                    const device uint16_t* wl = (const device uint16_t*)(ws + src * in_w);
                    float s = scales[src * in_g];
                    float b = biases[src * in_g];
                    float accum = 0;
                    for (int i = 0; i < V / 4; i++) {
                        accum += (x_thread[4 * i] * (wl[i] & 0x000f)
                                  + x_thread[4 * i + 1] * (wl[i] & 0x00f0)
                                  + x_thread[4 * i + 2] * (wl[i] & 0x0f00)
                                  + x_thread[4 * i + 3] * (wl[i] & 0xf000));
                    }
                    result[row] += s * accum + sum * b;
                }
                ws += BLOCK / 2;
                scales += BLOCK / GS;
                biases += BLOCK / GS;
                x += BLOCK;
            }
            for (int row = 0; row < 4; row++) {
                result[row] = simd_sum(result[row]);
                if (simd_lid == 0 && row <= last_row) {
                    y[row] = static_cast<bfloat>(result[row]);
                }
            }
        }

        #define QMV_KERNEL(NAME, PARTIAL) \\
        [[kernel]] void NAME( \\
            const device uint32_t* w [[buffer(0)]], const device bfloat* scales [[buffer(1)]], \\
            const device bfloat* biases [[buffer(2)]], const device bfloat* x [[buffer(3)]], \\
            device bfloat* y [[buffer(4)]], const constant int& in_vec_size [[buffer(5)]], \\
            const constant int& out_vec_size [[buffer(6)]], \\
            uint3 tid [[threadgroup_position_in_grid]], \\
            uint simd_gid [[simdgroup_index_in_threadgroup]], \\
            uint simd_lid [[thread_index_in_simdgroup]]) { \\
            qmv4<PARTIAL>(w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid, \\
                simd_lid); \\
        }
        QMV_KERNEL(qmv4_full, false)
        QMV_KERNEL(qmv4_partial, true)
        """

    struct Engine {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let full: MTLComputePipelineState
        let partial: MTLComputePipelineState

        init() throws {
            device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            queue = try XCTUnwrap(device.makeCommandQueue())
            let options = MTLCompileOptions()
            if #available(macOS 15.0, *) { options.mathMode = .safe }
            options.languageVersion = try XCTUnwrap(MTLLanguageVersion(rawValue: (4 << 16) + 1))
            let library = try device.makeLibrary(
                source: Qwen4ExpMetalSpikeTests.source, options: options)
            full = try device.makeComputePipelineState(
                function: try XCTUnwrap(library.makeFunction(name: "qmv4_full")))
            partial = try device.makeComputePipelineState(
                function: try XCTUnwrap(library.makeFunction(name: "qmv4_partial")))
        }
    }

    /// A buffer over the array's own memory, and the offset of its first byte in it: the
    /// wrapper starts at the page the data starts in.
    static func wrap(_ array: MLXArray, _ device: MTLDevice) -> (MTLBuffer, Int)? {
        eval(array)
        guard array.strides == contiguousStrides(array.shape) else { return nil }
        let page = Int(getpagesize())
        let address = array.asData(access: .noCopy).data.withUnsafeBytes {
            Int(bitPattern: $0.baseAddress)
        }
        let start = address & ~(page - 1)
        let offset = address - start
        let length = (offset + array.nbytes + page - 1) & ~(page - 1)
        guard
            let buffer = device.makeBuffer(
                bytesNoCopy: UnsafeMutableRawPointer(bitPattern: start)!, length: length,
                options: .storageModeShared, deallocator: nil)
        else { return nil }
        return (buffer, offset)
    }

    static func contiguousStrides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        for i in stride(from: shape.count - 2, through: 0, by: -1) {
            strides[i] = strides[i + 1] * shape[i + 1]
        }
        return strides
    }

    struct Layer {
        let n: Int
        let k: Int
        let linear: QuantizedLinear
        let buffers: [(MTLBuffer, Int)]
    }

    static func layer(_ n: Int, _ k: Int, _ device: MTLDevice) throws -> Layer {
        let weight = (MLXRandom.normal([n, k]) * 0.02).asType(.bfloat16)
        let linear = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        eval(linear)
        let parts = [linear.weight, linear.scales, try XCTUnwrap(linear.biases)]
        return Layer(
            n: n, k: k, linear: linear, buffers: try parts.map { try XCTUnwrap(wrap($0, device)) })
    }

    static func encode(
        _ encoder: MTLComputeCommandEncoder, _ engine: Engine, _ layer: Layer,
        x: (MTLBuffer, Int), y: (MTLBuffer, Int)
    ) {
        let partial = layer.n % 8 != 0
        encoder.setComputePipelineState(partial ? engine.partial : engine.full)
        for (index, (buffer, offset)) in layer.buffers.enumerated() {
            encoder.setBuffer(buffer, offset: offset, index: index)
        }
        encoder.setBuffer(x.0, offset: x.1, index: 3)
        encoder.setBuffer(y.0, offset: y.1, index: 4)
        var k = Int32(layer.k)
        var n = Int32(layer.n)
        encoder.setBytes(&k, length: 4, index: 5)
        encoder.setBytes(&n, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: (layer.n + 7) / 8, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
    }

    func testQmvMatchesMLXBitForBit() throws {
        let engine = try Engine()
        for (n, k) in [(12352, 2048), (2048, 4096), (260, 8192), (256, 2048), (248_320, 2048)] {
            let layer = try Self.layer(n, k, engine.device)
            let x = MLXRandom.normal([1, 1, k]).asType(.bfloat16)
            let expected = layer.linear(x)
            let out = MLXArray.zeros([n], dtype: .bfloat16)
            eval(x, expected, out)
            let xb = try XCTUnwrap(Self.wrap(x, engine.device))
            let yb = try XCTUnwrap(Self.wrap(out, engine.device))
            let commands = try XCTUnwrap(engine.queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commands.makeComputeCommandEncoder())
            Self.encode(encoder, engine, layer, x: xb, y: yb)
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            let got = out.view(dtype: .uint16).asArray(UInt16.self)
            let want = expected.reshaped(n).view(dtype: .uint16).asArray(UInt16.self)
            let diff = zip(got, want).filter { $0 != $1 }.count
            print("qwen4-spike: qmv \(k)->\(n): \(diff) of \(n) differ")
            XCTAssertEqual(diff, 0, "qmv \(k)->\(n)")
        }
    }

    func testQmvChainTiming() throws {
        guard ProcessInfo.processInfo.environment["QWEN4_METAL_SPIKE"] != nil else {
            throw XCTSkip("set QWEN4_METAL_SPIKE to time the Metal qmv chain")
        }
        let engine = try Engine()
        let layers = 30
        let d = 2048
        let inProj = try (0 ..< layers).map { _ in try Self.layer(12352, d, engine.device) }
        let outProj = try (0 ..< layers).map { _ in try Self.layer(d, 4096, engine.device) }
        let x = MLXRandom.normal([1, 1, d]).asType(.bfloat16)
        let wide = MLXArray.zeros([12352], dtype: .bfloat16)
        eval(x, wide)
        let xb = try XCTUnwrap(Self.wrap(x, engine.device))
        let wb = try XCTUnwrap(Self.wrap(wide, engine.device))

        func run(_ pairs: Bool) throws -> (cpu: Double, gpu: Double) {
            var best = (cpu: Double.infinity, gpu: Double.infinity)
            for _ in 0 ..< 9 {
                let commands = try XCTUnwrap(engine.queue.makeCommandBuffer())
                let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let encoder = try XCTUnwrap(
                    commands.makeComputeCommandEncoder(dispatchType: .serial))
                for i in 0 ..< layers {
                    Self.encode(encoder, engine, inProj[i], x: xb, y: wb)
                    if pairs { Self.encode(encoder, engine, outProj[i], x: wb, y: xb) }
                }
                encoder.endEncoding()
                commands.commit()
                let cpu = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e3
                commands.waitUntilCompleted()
                let gpu = (commands.gpuEndTime - commands.gpuStartTime) * 1e6
                best = (min(best.cpu, cpu), min(best.gpu, gpu))
            }
            return best
        }
        let single = try run(false)
        let pair = try run(true)
        let inBytes = Double(12352 * d / 2 + 2 * 12352 * d / 64 * 2)
        let outBytes = Double(d * 4096 / 2 + 2 * d * 4096 / 64 * 2)
        let inUs = single.gpu / Double(layers)
        let outUs = (pair.gpu - single.gpu) / Double(layers)
        print(
            String(
                format:
                    "qwen4-spike: encode %.2f us a dispatch (CPU, incl. commit); in-proj %.1f us %.0f GB/s; out-proj %.1f us %.0f GB/s",
                pair.cpu / Double(2 * layers), inUs, inBytes / inUs / 1e3, outUs,
                outBytes / outUs / 1e3))
    }
}
