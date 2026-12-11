// Copyright © 2026 Apple Inc.
//
// The Qwen4Exp single-token decode step encoded on Metal directly. mlx builds and encodes a
// graph of about a dozen dispatches per layer every token, which costs the CPU about as long as
// the GPU takes to run them. Here every dispatch of a step is built once, over the model's own
// weight memory and buffers the decoder keeps, so a token only replays them. The kernels are
// the ones mlx runs, compiled as mlx compiles them, so a step gives mlx's bits.

import Foundation
import MLX
import MLXMetalPreamble
import MLXNN
import Metal

// MARK: - Kernels

/// A template argument of a custom kernel.
enum Qwen4ExpTemplateArgument {
    case int(Int)
    case dtype(DType)
}

/// The type name mlx writes for `dtype` in kernel sources (backend/common/compiled.cpp).
func qwen4ExpMetalTypeName(_ dtype: DType) -> String {
    switch dtype {
    case .float32: "float"
    case .float16: "float16_t"
    case .bfloat16: "bfloat16_t"
    case .uint32: "uint32_t"
    case .int32: "int32_t"
    case .int64: "int64_t"
    case .uint64: "uint64_t"
    case .uint8: "uint8_t"
    case .int8: "int8_t"
    case .uint16: "uint16_t"
    case .int16: "int16_t"
    case .bool: "bool"
    default: preconditionFailure("qwen4_exp metal decoder: no Metal type for \(dtype)")
    }
}

/// Whether a kernel's body names an identifier, remembered: the signature mlx writes depends
/// on it, so every dispatch of every layer asks, twice over for the two programs. Searching
/// the source each time was 97% of the 3.5 s a decoder took to build on Qwen4-35B-A3B.
private enum Qwen4ExpKernelMentions {
    static let lock = NSLock()
    nonisolated(unsafe) static var known = [String: Bool]()
}

extension Qwen4ExpKernelSpec {
    func mentions(_ identifier: String) -> Bool {
        let key = "\(name)\u{0}\(source.utf8.count)\u{0}\(identifier)"
        Qwen4ExpKernelMentions.lock.lock()
        defer { Qwen4ExpKernelMentions.lock.unlock() }
        if let known = Qwen4ExpKernelMentions.known[key] { return known }
        let found = source.contains(identifier)
        Qwen4ExpKernelMentions.known[key] = found
        return found
    }
}

/// An input of a custom kernel as mlx passes it: fewer than 8 elements go in the constant
/// address space, a scalar by reference.
struct Qwen4ExpKernelInput {
    let dtype: DType
    let count: Int
    var rank = 1
}

/// The Metal source mlx writes for a custom kernel (backend/common/metal_kernel.cpp): the
/// header, then a signature from the inputs, outputs, template arguments and the thread
/// attributes the body names, then the body; and the name of the function to run.
func qwen4ExpCustomKernelSource(
    _ spec: Qwen4ExpKernelSpec, template: [(String, Qwen4ExpTemplateArgument)],
    inputs: [Qwen4ExpKernelInput], outputs: [DType]
) -> (name: String, source: String) {
    precondition(inputs.count == spec.inputNames.count && outputs.count == spec.outputNames.count)
    func value(_ argument: Qwen4ExpTemplateArgument) -> String {
        switch argument {
        case .int(let value): String(value)
        case .dtype(let dtype): qwen4ExpMetalTypeName(dtype)
        }
    }
    var name = "custom_kernel_" + spec.name
    let templateDefinition = "<" + template.map { value($0.1) }.joined(separator: ", ") + ">"
    if !template.isEmpty {
        var hash = ""
        let characters = Array(templateDefinition)
        var i = 0
        while i < characters.count {
            let c = characters[i]
            if c == "<" || c == ">" || c == "-" {
                hash.append("_")
            } else if c == ",", i + 1 < characters.count, characters[i + 1] == " " {
                hash.append("_")
                i += 1
            } else {
                hash.append(c)
            }
            i += 1
        }
        hash.removeLast()
        name += "_" + hash
    }
    for input in inputs {
        name += "_" + qwen4ExpMetalTypeName(input.dtype)
        if input.rank == 0 {
            name += "s"
        } else if input.count < 8 {
            name += "c"
        }
    }
    for output in outputs {
        name += "_" + qwen4ExpMetalTypeName(output)
    }

    var parameters = [String]()
    var index = 0
    for (input, inputName) in zip(inputs, spec.inputNames) {
        let location = input.count < 8 ? "constant" : "device"
        let reference = input.rank == 0 ? "&" : "*"
        parameters.append(
            "  const \(location) \(qwen4ExpMetalTypeName(input.dtype))\(reference) \(inputName) [[buffer(\(index))]]"
        )
        index += 1
        if input.rank > 0 {
            if spec.mentions(inputName + "_shape") {
                parameters.append("  const constant int* \(inputName)_shape [[buffer(\(index))]]")
                index += 1
            }
            if spec.mentions(inputName + "_strides") {
                parameters.append(
                    "  const constant int64_t* \(inputName)_strides [[buffer(\(index))]]")
                index += 1
            }
            if spec.mentions(inputName + "_ndim") {
                parameters.append("  const constant int& \(inputName)_ndim [[buffer(\(index))]]")
                index += 1
            }
        }
    }
    for (output, outputName) in zip(outputs, spec.outputNames) {
        parameters.append(
            "  device \(qwen4ExpMetalTypeName(output))* \(outputName) [[buffer(\(index))]]")
        index += 1
    }
    for (attribute, type) in qwen4ExpMetalAttributes where spec.mentions(attribute) {
        parameters.append("  \(type) \(attribute) [[\(attribute)]]")
    }

    var source = spec.header
    if !template.isEmpty {
        let kinds = template.map { argument -> String in
            switch argument.1 {
            case .int: "int \(argument.0)"
            case .dtype: "typename \(argument.0)"
            }
        }
        source += "template <" + kinds.joined(separator: ", ") + ">\n"
    }
    source += "[[kernel]] void \(name)(\n" + parameters.joined(separator: ",\n") + ") {\n"
    source += spec.source + "\n}\n"
    if !template.isEmpty {
        let instance = name + templateDefinition
        source +=
            "\ntemplate [[host_name(\"\(name)\")]] [[kernel]] decltype(\(instance)) \(instance);\n"
    }
    return (name, source)
}

/// The thread attributes mlx adds to a custom kernel's signature when its body names them.
private let qwen4ExpMetalAttributes: [(String, String)] = [
    ("dispatch_quadgroups_per_threadgroup", "uint"),
    ("dispatch_simdgroups_per_threadgroup", "uint"),
    ("dispatch_threads_per_threadgroup", "uint3"),
    ("grid_origin", "uint3"),
    ("grid_size", "uint3"),
    ("quadgroup_index_in_threadgroup", "uint"),
    ("quadgroups_per_threadgroup", "uint"),
    ("simdgroup_index_in_threadgroup", "uint"),
    ("simdgroups_per_threadgroup", "uint"),
    ("thread_execution_width", "uint"),
    ("thread_index_in_quadgroup", "uint"),
    ("thread_index_in_simdgroup", "uint"),
    ("thread_index_in_threadgroup", "uint"),
    ("thread_position_in_grid", "uint3"),
    ("thread_position_in_threadgroup", "uint3"),
    ("threadgroup_position_in_grid", "uint3"),
    ("threadgroups_per_grid", "uint3"),
    ("threads_per_grid", "uint3"),
    ("threads_per_simdgroup", "uint"),
    ("threads_per_threadgroup", "uint3"),
]

enum Qwen4ExpMetalDecoderError: Error, CustomStringConvertible {
    case noDevice
    case compile(String, String)
    case unsupported(String)

    var description: String {
        switch self {
        case .noDevice: "qwen4_exp metal decoder: no Metal device"
        case .compile(let name, let message):
            "qwen4_exp metal decoder: kernel \(name) does not compile: \(message)"
        case .unsupported(let reason): "qwen4_exp metal decoder: unsupported model: \(reason)"
        }
    }
}

/// Compute pipelines of custom kernels, each compiled after mlx's preamble with mlx's
/// compile options (backend/metal/device.cpp), one library per kernel as mlx builds them.
final class Qwen4ExpMetalKernelCompiler: @unchecked Sendable {
    let device: MTLDevice
    private var pipelines = [String: MTLComputePipelineState]()
    private let lock = NSLock()
    private let options: MTLCompileOptions
    private static let preamble = String(cString: mlx_metal_utils_preamble())
    private static let sharedLock = NSLock()
    nonisolated(unsafe) private static var sharedCompilers = [
        ObjectIdentifier: Qwen4ExpMetalKernelCompiler
    ]()

    /// The compiler of `device` every decoder shares, so a decoder built again (for a larger
    /// capacity) finds its pipelines compiled.
    static func shared(device: MTLDevice) -> Qwen4ExpMetalKernelCompiler {
        sharedLock.lock()
        defer { sharedLock.unlock() }
        let key = ObjectIdentifier(device)
        if let compiler = sharedCompilers[key] { return compiler }
        let compiler = Qwen4ExpMetalKernelCompiler(device: device)
        sharedCompilers[key] = compiler
        return compiler
    }

    init(device: MTLDevice) {
        self.device = device
        options = MTLCompileOptions()
        if #available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *) {
            options.mathMode = .safe
        }
        options.languageVersion = Self.languageVersion
    }

    /// The Metal language version mlx compiles for on this OS.
    private static var languageVersion: MTLLanguageVersion {
        if #available(macOS 27.0, iOS 27.0, tvOS 27.0, visionOS 27.0, *) {
            return MTLLanguageVersion(rawValue: (4 << 16) + 1)!
        } else if #available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *) {
            return MTLLanguageVersion(rawValue: 4 << 16)!
        } else if #available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *) {
            return .version3_2
        }
        return .version3_1
    }

    func pipeline(
        _ spec: Qwen4ExpKernelSpec, template: [(String, Qwen4ExpTemplateArgument)],
        inputs: [Qwen4ExpKernelInput], outputs: [DType]
    ) throws -> MTLComputePipelineState {
        let (name, source) = qwen4ExpCustomKernelSource(
            spec, template: template, inputs: inputs, outputs: outputs)
        lock.lock()
        defer { lock.unlock() }
        if let pipeline = pipelines[name] { return pipeline }
        do {
            let library = try device.makeLibrary(source: Self.preamble + source, options: options)
            guard let function = library.makeFunction(name: name) else {
                throw Qwen4ExpMetalDecoderError.compile(name, "no function")
            }
            let pipeline = try device.makeComputePipelineState(function: function)
            pipelines[name] = pipeline
            return pipeline
        } catch let error as Qwen4ExpMetalDecoderError {
            throw error
        } catch {
            throw Qwen4ExpMetalDecoderError.compile(name, "\(error)")
        }
    }

    /// A kernel mlx builds from its own JIT sources (backend/metal/jit_kernels.cpp): the
    /// sources named `sources` in order, then `function<arguments>` instantiated as `name`
    /// (`get_template_definition`).
    func mlxPipeline(
        _ name: String, function: String, arguments: [String], sources: [String]
    ) throws -> MTLComputePipelineState {
        lock.lock()
        defer { lock.unlock() }
        if let pipeline = pipelines[name] { return pipeline }
        var source = ""
        for part in sources {
            guard let text = mlx_metal_source(part) else {
                throw Qwen4ExpMetalDecoderError.compile(name, "no mlx source \(part)")
            }
            source += String(cString: text)
        }
        let instance = function + "<" + arguments.joined(separator: ", ") + ">"
        source +=
            "\ntemplate [[host_name(\"\(name)\")]] [[kernel]] decltype(\(instance)) \(instance);\n"
        do {
            let library = try device.makeLibrary(source: source, options: options)
            guard let function = library.makeFunction(name: name) else {
                throw Qwen4ExpMetalDecoderError.compile(name, "no function")
            }
            let pipeline = try device.makeComputePipelineState(function: function)
            pipelines[name] = pipeline
            return pipeline
        } catch let error as Qwen4ExpMetalDecoderError {
            throw error
        } catch {
            throw Qwen4ExpMetalDecoderError.compile(name, "\(error)")
        }
    }
}

/// mlx's elementwise operations (kernels/unary_ops.h, binary_ops.h), for kernels that fuse
/// ops mlx runs one by one: the same ops in the same order on the same types give the same
/// bits.
let qwen4ExpMLXOperations =
    String(cString: mlx_metal_source("unary_ops")!)
    + String(cString: mlx_metal_source("binary_ops")!)

/// The little-endian bytes of a parameter struct, each field at its C offset.
struct Qwen4ExpMetalBytes {
    private(set) var bytes: [UInt8]

    init(size: Int) { bytes = [UInt8](repeating: 0, count: size) }

    mutating func set<T: FixedWidthInteger>(_ values: [T], at offset: Int) {
        for (i, value) in values.enumerated() {
            withUnsafeBytes(of: value.littleEndian) { raw in
                for (j, byte) in raw.enumerated() {
                    bytes[offset + i * MemoryLayout<T>.size + j] = byte
                }
            }
        }
    }
}

// MARK: - Buffers

/// A range of a Metal buffer a kernel reads or writes: the decoder's own memory, or an mlx
/// array's, which `owner` keeps alive.
struct Qwen4ExpMetalSlice {
    let buffer: MTLBuffer
    let offset: Int
    let dtype: DType
    let count: Int
    let owner: MLXArray?

    func input() -> Qwen4ExpKernelInput { Qwen4ExpKernelInput(dtype: dtype, count: count) }

    /// The elements from `start`, `count` of them.
    func slice(_ start: Int, _ count: Int) -> Qwen4ExpMetalSlice {
        precondition(start >= 0 && start + count <= self.count)
        return Qwen4ExpMetalSlice(
            buffer: buffer, offset: offset + start * dtype.size, dtype: dtype, count: count,
            owner: owner)
    }
}

extension MTLDevice {
    /// The memory of `array` without a copy: the buffer starts at the page the data starts in.
    /// Nil for an array that is not row contiguous.
    func qwen4ExpWrap(_ array: MLXArray) -> Qwen4ExpMetalSlice? {
        eval(array)
        var expected = 1
        for (size, stride) in zip(array.shape, array.strides).reversed() where size > 1 {
            guard stride == expected else { return nil }
            expected *= size
        }
        let address = array.asData(access: .noCopy).data.withUnsafeBytes {
            Int(bitPattern: $0.baseAddress)
        }
        guard address != 0 else { return nil }
        let page = Int(getpagesize())
        let start = address & ~(page - 1)
        let offset = address - start
        let length = (offset + array.nbytes + page - 1) & ~(page - 1)
        guard
            let buffer = makeBuffer(
                bytesNoCopy: UnsafeMutableRawPointer(bitPattern: start)!, length: length,
                options: .storageModeShared, deallocator: nil)
        else { return nil }
        return Qwen4ExpMetalSlice(
            buffer: buffer, offset: offset, dtype: array.dtype, count: array.size, owner: array)
    }

    /// A zeroed buffer of the decoder's own.
    func qwen4ExpBuffer(_ dtype: DType, _ count: Int) -> Qwen4ExpMetalSlice? {
        guard
            let buffer = makeBuffer(
                length: max(count * dtype.size, 16),
                options: .storageModeShared)
        else { return nil }
        memset(buffer.contents(), 0, buffer.length)
        return Qwen4ExpMetalSlice(buffer: buffer, offset: 0, dtype: dtype, count: count, owner: nil)
    }
}

extension Qwen4ExpMetalSlice {
    /// Copy `array`'s elements in.
    func store(_ array: MLXArray) {
        precondition(array.dtype == dtype && array.size == count, "qwen4_exp metal decoder: store")
        let data = array.asData(access: .noCopyIfContiguous).data
        data.withUnsafeBytes { bytes in
            (buffer.contents() + offset).copyMemory(
                from: bytes.baseAddress!, byteCount: bytes.count)
        }
    }

    /// The elements as an mlx array of `shape`.
    func load(_ shape: [Int]) -> MLXArray {
        let pointer = buffer.contents() + offset
        switch dtype.size {
        case 4:
            let values = Array(
                UnsafeBufferPointer(
                    start: pointer.assumingMemoryBound(to: UInt32.self), count: count))
            return MLXArray(values, shape).view(dtype: dtype)
        case 2:
            let values = Array(
                UnsafeBufferPointer(
                    start: pointer.assumingMemoryBound(to: UInt16.self), count: count))
            return MLXArray(values, shape).view(dtype: dtype)
        default:
            preconditionFailure("qwen4_exp metal decoder: load of \(dtype)")
        }
    }
}

// MARK: - mlx's kernels

/// A function constant of a kernel in mlx's library.
enum Qwen4ExpFunctionConstant {
    case bool(Bool)
    case int(Int32)
}

/// The kernels mlx ships precompiled (its default.metallib), found where mlx finds them
/// (backend/metal/device.cpp): next to the binary, in the xctest's resources, in the SwiftPM
/// bundle of the main bundle or of any loaded bundle.
final class Qwen4ExpMLXLibrary: @unchecked Sendable {
    let library: MTLLibrary
    /// The last letter of the GPU architecture, which picks mlx's attention tiling.
    let architecture: Character
    private var pipelines = [String: MTLComputePipelineState]()
    private let lock = NSLock()
    private static let sharedLock = NSLock()
    nonisolated(unsafe) private static var sharedLibraries = [
        ObjectIdentifier: Qwen4ExpMLXLibrary
    ]()

    /// The library of `device` every decoder shares, with its specialized pipelines.
    static func shared(device: MTLDevice) throws -> Qwen4ExpMLXLibrary {
        sharedLock.lock()
        defer { sharedLock.unlock() }
        let key = ObjectIdentifier(device)
        if let library = sharedLibraries[key] { return library }
        let library = try Qwen4ExpMLXLibrary(device: device)
        sharedLibraries[key] = library
        return library
    }

    init(device: MTLDevice) throws {
        guard let url = Self.locate() else {
            throw Qwen4ExpMetalDecoderError.unsupported("mlx's default.metallib is not found")
        }
        library = try device.makeLibrary(URL: url)
        if #available(macOS 14.0, iOS 17.0, tvOS 17.0, visionOS 1.0, *) {
            architecture = device.architecture.name.last ?? " "
        } else {
            architecture = " "
        }
    }

    static func locate() -> URL? {
        let bundleName = "mlx-swift_Cmlx.bundle"
        var candidates = [URL]()
        var binary: URL?
        var info = Dl_info()
        if dladdr(#dsohandle, &info) != 0, let name = info.dli_fname {
            binary = URL(fileURLWithPath: String(cString: name)).deletingLastPathComponent()
        }
        if let binary {
            candidates += [
                binary.appendingPathComponent("mlx.metallib"),
                binary.appendingPathComponent("Resources/mlx.metallib"),
                binary.appendingPathComponent(
                    "../Resources/\(bundleName)/Contents/Resources/default.metallib"),
            ]
        }
        for base in [Bundle.main.bundleURL] + Bundle.allBundles.compactMap(\.resourceURL) {
            if let bundle = Bundle(url: base.appendingPathComponent(bundleName)),
                let resources = bundle.resourceURL
            {
                candidates.append(resources.appendingPathComponent("default.metallib"))
            }
        }
        if let binary {
            candidates.append(binary.appendingPathComponent("Resources/default.metallib"))
        }
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// The pipeline of kernel `name` specialized with `constants` by index.
    func pipeline(_ name: String, constants: [(Int, Qwen4ExpFunctionConstant)] = [])
        throws -> MTLComputePipelineState
    {
        let key =
            name
            + constants.map { index, value in
                switch value {
                case .bool(let flag): "_\(index)=\(flag)"
                case .int(let number): "_\(index)=\(number)"
                }
            }.joined()
        lock.lock()
        defer { lock.unlock() }
        if let pipeline = pipelines[key] { return pipeline }
        do {
            let function: MTLFunction
            if constants.isEmpty {
                guard let plain = library.makeFunction(name: name) else {
                    throw Qwen4ExpMetalDecoderError.compile(name, "not in mlx's library")
                }
                function = plain
            } else {
                let values = MTLFunctionConstantValues()
                for (index, value) in constants {
                    switch value {
                    case .bool(var flag):
                        values.setConstantValue(&flag, type: .bool, index: index)
                    case .int(var number):
                        values.setConstantValue(&number, type: .int, index: index)
                    }
                }
                function = try library.makeFunction(name: name, constantValues: values)
            }
            let pipeline = try library.device.makeComputePipelineState(function: function)
            pipelines[key] = pipeline
            return pipeline
        } catch let error as Qwen4ExpMetalDecoderError {
            throw error
        } catch {
            throw Qwen4ExpMetalDecoderError.compile(name, "\(error)")
        }
    }
}

/// mlx's name for `dtype` in kernel names (`type_to_name`).
private func qwen4ExpMLXTypeName(_ dtype: DType) -> String {
    switch dtype {
    case .float32: "float32"
    case .float16: "float16"
    case .bfloat16: "bfloat16"
    default: preconditionFailure("qwen4_exp metal decoder: no mlx kernels for \(dtype)")
    }
}

// MARK: - Program

/// A small argument a dispatch sets with `setBytes`.
enum Qwen4ExpMetalValue {
    case int32(Int32)
    case uint32(UInt32)
    case int64(Int64)
    case uint64(UInt64)
    case float(Float)
    case int32s([Int32])
    case int64s([Int64])
    case floats([Float])
    /// A struct's bytes, as mlx's `set_bytes` of a parameter struct.
    case bytes([UInt8])

    func set(_ encoder: MTLComputeCommandEncoder, at index: Int) {
        switch self {
        case .bytes(let values):
            values.withUnsafeBytes {
                encoder.setBytes($0.baseAddress!, length: $0.count, index: index)
            }
        case .int32(var value): encoder.setBytes(&value, length: 4, index: index)
        case .uint32(var value): encoder.setBytes(&value, length: 4, index: index)
        case .int64(var value): encoder.setBytes(&value, length: 8, index: index)
        case .uint64(var value): encoder.setBytes(&value, length: 8, index: index)
        case .float(var value): encoder.setBytes(&value, length: 4, index: index)
        case .int32s(let values):
            values.withUnsafeBytes {
                encoder.setBytes($0.baseAddress!, length: $0.count, index: index)
            }
        case .int64s(let values):
            values.withUnsafeBytes {
                encoder.setBytes($0.baseAddress!, length: $0.count, index: index)
            }
        case .floats(let values):
            values.withUnsafeBytes {
                encoder.setBytes($0.baseAddress!, length: $0.count, index: index)
            }
        }
    }
}

/// An input of a custom kernel: a buffer range, or a value set with `setBytes` that mlx
/// would pass as an array of `count` elements (a scalar for rank 0).
enum Qwen4ExpMetalArgument {
    case buffer(Qwen4ExpMetalSlice)
    case value(Qwen4ExpMetalValue, DType, count: Int, rank: Int)
}

/// One kernel dispatch with its buffers and small arguments.
struct Qwen4ExpMetalDispatch {
    let pipeline: MTLComputePipelineState
    var buffers: [MTLBuffer?]
    var offsets: [Int]
    var values: [(Int, Qwen4ExpMetalValue)] = []
    var threads: MTLSize
    var group: MTLSize
    /// `threads` counts threadgroups, as mlx's `dispatch_threadgroups`.
    var threadgroups = false
    /// The kernel's name, for profiles.
    var name = ""
}

/// The dispatches of a decode step in order, each depending on the ones before, except a
/// side dispatch, which runs alongside the dispatch before it. A dynamic step builds its
/// dispatches from the position of the token when it is encoded.
final class Qwen4ExpMetalProgram {
    enum Step {
        case fixed(Qwen4ExpMetalDispatch)
        /// A dispatch that depends on none of the ones since the step before it.
        case side(Qwen4ExpMetalDispatch)
        case dynamic((Int) -> [Qwen4ExpMetalDispatch])
    }

    private(set) var steps = [Step]()
    /// Side dispatches still to go, in order: each goes alongside the next fixed dispatch.
    private var side = [Qwen4ExpMetalDispatch]()

    func append(_ dispatch: Qwen4ExpMetalDispatch) {
        steps.append(.fixed(dispatch))
        if !side.isEmpty { steps.append(.side(side.removeFirst())) }
    }

    func append(dynamic build: @escaping (Int) -> [Qwen4ExpMetalDispatch]) {
        steps.append(.dynamic(build))
    }

    /// Run `dispatches` in order alongside the fixed dispatches appended next, one each.
    func appendSide(_ dispatches: [Qwen4ExpMetalDispatch]) {
        side += dispatches
    }

    /// Append the side dispatches still to go as fixed ones: the dispatches after them may
    /// read what they write.
    func flushSide() {
        let rest = side
        side = []
        for dispatch in rest { steps.append(.fixed(dispatch)) }
    }

    /// The fixed dispatches, in order, for a program built only to collect them.
    var fixedDispatches: [Qwen4ExpMetalDispatch] {
        steps.compactMap { step in
            if case .fixed(let dispatch) = step { return dispatch }
            return nil
        }
    }

    /// Encode every dispatch of the token at `position` on a concurrent encoder: a barrier
    /// before each dispatch but the side ones.
    func encode(_ encoder: MTLComputeCommandEncoder, position: Int) {
        var current: MTLComputePipelineState?
        var first = true
        func run(_ dispatch: Qwen4ExpMetalDispatch, barrier: Bool) {
            if barrier && !first { encoder.memoryBarrier(scope: .buffers) }
            first = false
            Self.run(dispatch, on: encoder, current: &current)
        }
        for step in steps {
            switch step {
            case .fixed(let dispatch): run(dispatch, barrier: true)
            case .side(let dispatch): run(dispatch, barrier: false)
            case .dynamic(let build):
                for dispatch in build(position) { run(dispatch, barrier: true) }
            }
        }
    }

    /// Every dispatch of the token at `position`, in order.
    func dispatches(position: Int) -> [Qwen4ExpMetalDispatch] {
        steps.flatMap { step -> [Qwen4ExpMetalDispatch] in
            switch step {
            case .fixed(let dispatch), .side(let dispatch): [dispatch]
            case .dynamic(let build): build(position)
            }
        }
    }

    static func run(
        _ dispatch: Qwen4ExpMetalDispatch, on encoder: MTLComputeCommandEncoder,
        current: inout MTLComputePipelineState?
    ) {
        if current !== dispatch.pipeline {
            encoder.setComputePipelineState(dispatch.pipeline)
            current = dispatch.pipeline
        }
        encoder.setBuffers(
            dispatch.buffers, offsets: dispatch.offsets, range: 0 ..< dispatch.buffers.count)
        for (index, value) in dispatch.values {
            value.set(encoder, at: index)
        }
        if dispatch.threadgroups {
            encoder.dispatchThreadgroups(dispatch.threads, threadsPerThreadgroup: dispatch.group)
        } else {
            encoder.dispatchThreads(dispatch.threads, threadsPerThreadgroup: dispatch.group)
        }
    }
}

// MARK: - Weights

/// A hyper-connection's weights: its grouped RMSNorm and 4-bit mix projections, the down one
/// with the block inject rows after the `lowrank` gate rows.
struct Qwen4ExpMetalHyperConnectionWeights {
    let normWeight: MLXArray
    let eps: Float
    let down: QuantizedLinear
    let up: QuantizedLinear
}

/// A layer's MoE block: its hyper-connection, the router `[experts, hidden]` unquantized, and
/// the experts.
struct Qwen4ExpMetalMoEBlockWeights {
    let connection: Qwen4ExpMetalHyperConnectionWeights
    let router: MLXArray
    let experts: Qwen4ExpMoEDecodeWeights
}

/// A linear-attention (Gated DeltaNet) decoder layer without a PLE.
struct Qwen4ExpMetalLinearLayerWeights {
    let attentionConnection: Qwen4ExpMetalHyperConnectionWeights
    /// The fused input projections: qkv, z, b and a.
    let inProjection: QuantizedLinear
    /// `[conv channels, kernel, 1]`.
    let convWeight: MLXArray
    let aLog: MLXArray
    let dtBias: MLXArray
    let normWeight: MLXArray
    let normEps: Float
    let outProjection: QuantizedLinear
    let mlp: Qwen4ExpMetalMoEBlockWeights
    /// The PLE before the attention, in a PLE layer.
    let ple: Qwen4ExpMetalPLEWeights?
}

/// A full-attention decoder layer with its QSA indexer.
struct Qwen4ExpMetalAttentionLayerWeights {
    let attentionConnection: Qwen4ExpMetalHyperConnectionWeights
    /// The fused input projections: queries with the output gate, keys, values and the
    /// indexer's queries and key.
    let inProjection: QuantizedLinear
    let queryNorm: MLXArray
    let keyNorm: MLXArray
    let indexerQueryNorm: MLXArray
    let indexerKeyNorm: MLXArray
    let normEps: Float
    let outProjection: QuantizedLinear
    let mlp: Qwen4ExpMetalMoEBlockWeights
}

/// A PLE's weights: the n-gram embedding's 4-bit tables with their hashes, the key and value
/// projections, the grouped RMSNorms and the dilated depthwise conv.
struct Qwen4ExpMetalPLEWeights {
    /// The tables of the n-gram heads, `headsPerNgram` for each order from 1.
    let tables: [QuantizedEmbedding]
    let tableSizes: [Int]
    let multipliers: [Int64]
    let ngramSize: Int
    let headsPerNgram: Int
    let eos: Int
    let keyProjection: QuantizedLinear
    let valueProjection: QuantizedLinear
    let keyNorm: MLXArray
    let queryNorm: MLXArray
    let convNorm: MLXArray
    let normEps: Float
    /// `[channels, kernel, 1]`.
    let convWeight: MLXArray
    let dilation: Int

    var tableDim: Int { tables[0].weight.dim(1) * 8 }
    var embedDim: Int { tables.count * tableDim }
    var convKernel: Int { convWeight.dim(1) }
    /// The rows of the conv input: its state, then the new row.
    var convRows: Int { (convKernel - 1) * dilation + 1 }
}

/// What turns a token into the streams and the streams into the next token: the 4-bit token
/// embedding, the final mixer (a hyper-connection without inject rows) and the LM head.
struct Qwen4ExpMetalHeadWeights {
    let embedding: QuantizedEmbedding
    let mixer: Qwen4ExpMetalHyperConnectionWeights
    let lmHead: QuantizedLinear

    var vocabulary: Int { lmHead.shape.0 }
}

enum Qwen4ExpMetalLayerWeights {
    case linear(Qwen4ExpMetalLinearLayerWeights)
    case attention(Qwen4ExpMetalAttentionLayerWeights)
}

/// The sizes of the layers the decoder runs.
struct Qwen4ExpMetalDimensions {
    let hidden: Int
    let streams: Int
    let lowrank: Int
    let keyHeads: Int
    let valueHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let convKernel: Int
    let experts: Int
    let topK: Int
    let intermediate: Int
    let groupSize: Int
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let rotaryDims: Int
    let ropeBase: Float
    let indexerHeads: Int
    let indexerHeadDim: Int
    /// Up to this many visible tokens, attention reads every key.
    let indexerBudget: Int
    let compressRatio: Int
    let dtype: DType

    var width: Int { streams * hidden }
    var convChannels: Int { 2 * keyHeads * keyHeadDim + valueHeads * valueHeadDim }
    var valueDim: Int { valueHeads * valueHeadDim }
    var projected: Int { convChannels + valueDim + 2 * valueHeads }
    /// The rows of a hyper-connection's down projection: the gate rows, then the inject rows.
    var downRows: Int { lowrank + streams }
    var convStateCount: Int { (convKernel - 1) * convChannels }
    var recurrentStateCount: Int { valueHeads * valueHeadDim * keyHeadDim }
    var queryDim: Int { heads * headDim }
    var kvDim: Int { kvHeads * headDim }
    /// The attention input projection: queries with the gate, keys, values, the indexer's
    /// queries and its one key.
    var attentionProjected: Int { 2 * queryDim + 2 * kvDim + (indexerHeads + 1) * indexerHeadDim }
    /// The blocks QSA selects for a token.
    var blockTopK: Int { indexerBudget / compressRatio }
    var attentionScale: Float { pow(Float(headDim), -0.5) }
}

// MARK: - Decoder

/// The decode step of Qwen4Exp on Metal, for one sequence and one token at a time.
///
/// The hyper-connection streams of the token go in with ``setStreams(_:)`` and come out with
/// ``streams()``. Each linear layer keeps its conv and recurrent state, which
/// ``setLinearState(_:conv:recurrent:)`` and ``linearState(_:)`` copy in and out; each
/// attention layer its keys and values, the indexer keys and their pooled blocks, up to
/// `capacity` tokens, with ``setAttentionState(_:keys:values:indexerKeys:pooled:)`` and
/// ``attentionState(_:)``. The conv state alternates between two buffers, since the kernel
/// reads a key head's channels in several threadgroups while one of them writes them: a step
/// encodes the program of its parity.
final class Qwen4ExpMetalDecoder {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let dimensions: Qwen4ExpMetalDimensions
    let capacity: Int
    private let compiler: Qwen4ExpMetalKernelCompiler
    private let library: Qwen4ExpMLXLibrary
    private var programs = [Qwen4ExpMetalProgram]()
    private var parity = 0
    /// The tokens before the next one: its position, and the keys the attention layers hold.
    private(set) var position = 0

    /// The streams between layers, and the streams after a layer's attention.
    private let hyper: Qwen4ExpMetalSlice
    private let hyperMid: Qwen4ExpMetalSlice
    private var convStates = [[Qwen4ExpMetalSlice]]()
    private var recurrentStates = [Qwen4ExpMetalSlice]()
    private var keys = [Qwen4ExpMetalSlice]()
    private var values = [Qwen4ExpMetalSlice]()
    private var indexerKeys = [Qwen4ExpMetalSlice]()
    private var pooled = [Qwen4ExpMetalSlice]()
    /// The blocks each attention layer has pooled.
    private var pooledCounts = [Int]()
    /// The token the step decodes, which the embedding and the PLE layers read and, with a
    /// head, the step's argmax replaces.
    private let token: Qwen4ExpMetalSlice
    private let head: Qwen4ExpMetalHeadWeights?
    /// The LM head's logits, with a head.
    private let logitsBuffer: Qwen4ExpMetalSlice?
    /// With a head, the token each step produced, at the step's position: steps queued back
    /// to back each leave theirs here for the CPU to read once the step completes.
    private let produced: Qwen4ExpMetalSlice?
    /// Each PLE layer's n-gram history, the n-1 tokens before the token then the token, and
    /// its conv input, the state rows then the new row; by linear layer.
    private var pleHistories = [Int: Qwen4ExpMetalSlice]()
    private var pleConvs = [Int: Qwen4ExpMetalSlice]()
    private let layers: [Qwen4ExpMetalLayerWeights]
    /// Keeps the buffers the steps bind resident; see ``keepResident(_:)``.
    private var residency: AnyObject?
    private var residencyRefresh: DispatchSourceTimer?

    /// - Parameter head: when given, a step runs the whole model, from the token to the next
    ///   one; without it, the layers from the streams to the streams.
    init(
        dimensions: Qwen4ExpMetalDimensions, layers: [Qwen4ExpMetalLayerWeights],
        head: Qwen4ExpMetalHeadWeights? = nil, capacity: Int
    ) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
        else { throw Qwen4ExpMetalDecoderError.noDevice }
        self.device = device
        self.queue = queue
        self.dimensions = dimensions
        self.capacity = capacity
        self.layers = layers
        compiler = Qwen4ExpMetalKernelCompiler.shared(device: device)
        library = try Qwen4ExpMLXLibrary.shared(device: device)
        let d = dimensions
        var own = [MTLBuffer]()
        func buffer(_ dtype: DType, _ count: Int) throws -> Qwen4ExpMetalSlice {
            guard let slice = device.qwen4ExpBuffer(dtype, count) else {
                throw Qwen4ExpMetalDecoderError.noDevice
            }
            own.append(slice.buffer)
            return slice
        }
        hyper = try buffer(d.dtype, d.width)
        hyperMid = try buffer(d.dtype, d.width)
        token = try buffer(.int32, 1)
        self.head = head
        logitsBuffer = try head.map { try buffer(d.dtype, $0.vocabulary) }
        produced = head == nil ? nil : try buffer(.int32, capacity)
        var pleScratch: PLEScratch?
        for layer in layers {
            switch layer {
            case .linear(let weights):
                if let ple = weights.ple {
                    let history = try buffer(.int32, ple.ngramSize)
                    // No tokens yet read as EOS, a zero conv state as zeros.
                    history.store(
                        MLXArray.full(
                            [ple.ngramSize], values: MLXArray(Int32(ple.eos)), dtype: .int32))
                    pleHistories[convStates.count] = history
                    pleConvs[convStates.count] = try buffer(d.dtype, ple.convRows * d.width)
                    if pleScratch == nil {
                        pleScratch = try PLEScratch(dimensions: d, ple: ple, buffer: buffer)
                    }
                }
                convStates.append([
                    try buffer(d.dtype, d.convStateCount), try buffer(d.dtype, d.convStateCount),
                ])
                recurrentStates.append(try buffer(.float32, d.recurrentStateCount))
            case .attention:
                guard capacity % d.compressRatio == 0 else {
                    throw Qwen4ExpMetalDecoderError.unsupported(
                        "capacity \(capacity) is not a multiple of \(d.compressRatio)")
                }
                keys.append(try buffer(d.dtype, d.kvHeads * capacity * d.headDim))
                values.append(try buffer(d.dtype, d.kvHeads * capacity * d.headDim))
                indexerKeys.append(try buffer(d.dtype, capacity * d.indexerHeadDim))
                pooled.append(
                    try buffer(d.dtype, capacity / d.compressRatio * d.indexerHeadDim))
                pooledCounts.append(0)
            }
        }
        let scratch = try Scratch(dimensions: d, capacity: capacity, buffer: buffer)
        for parity in 0 ..< 2 {
            let program = Qwen4ExpMetalProgram()
            // The first PLE's token part reads only the tokens: it runs alongside the
            // dispatches before its layer.
            var linear = 0
            var sideLayer: Int?
            for layer in layers {
                guard case .linear(let weights) = layer else { continue }
                if let ple = weights.ple, let pleScratch, let history = pleHistories[linear] {
                    let tokens = Qwen4ExpMetalProgram()
                    try encodePLETokens(ple, into: tokens, scratch: pleScratch, history: history)
                    program.appendSide(tokens.fixedDispatches)
                    sideLayer = linear
                    break
                }
                linear += 1
            }
            if let head {
                try encodeEmbedding(head, into: program)
            }
            linear = 0
            var attention = 0
            for layer in layers {
                switch layer {
                case .linear(let weights):
                    if let ple = weights.ple, let pleScratch, let history = pleHistories[linear],
                        let conv = pleConvs[linear]
                    {
                        if sideLayer == linear {
                            program.flushSide()
                        } else {
                            try encodePLETokens(
                                ple, into: program, scratch: pleScratch, history: history)
                        }
                        try encodePLE(ple, into: program, scratch: pleScratch, conv: conv)
                    }
                    try encodeLinearLayer(
                        weights, into: program, scratch: scratch,
                        convIn: convStates[linear][parity],
                        convOut: convStates[linear][1 - parity],
                        recurrent: recurrentStates[linear])
                    linear += 1
                case .attention(let weights):
                    try encodeAttentionLayer(
                        weights, into: program, scratch: scratch, slot: attention)
                    attention += 1
                }
            }
            if let head, let logitsBuffer, let produced {
                try encodeHead(
                    head, into: program, scratch: scratch, logits: logitsBuffer,
                    produced: produced)
            }
            programs.append(program)
        }
        keepResident(own)
    }

    /// Ask the system to keep `own`, the decoder's buffers, and the weights its steps bind
    /// resident for as long as the decoder lives.
    ///
    /// Without it the first step after the queue has been idle for about a second waits for
    /// the system to make them resident again: 300 ms on Qwen4-35B-A3B, once for every
    /// request that follows a pause - a tool that ran for a second, a user who read the
    /// answer. mlx's wired limit does not cover it: these are other buffer objects over
    /// the same pages, and this is another queue.
    ///
    /// The request is repeated twice a second: macOS drops residency after the GPU has been
    /// idle for a few seconds despite a standing request (mlx says the same of its own
    /// sets), and a set that lost it costs more on the next step than no set at all -
    /// 780 ms against 430 after four idle seconds.
    private func keepResident(_ own: [MTLBuffer]) {
        guard #available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *) else { return }
        let descriptor = MTLResidencySetDescriptor()
        descriptor.label = "qwen4_exp decoder"
        guard let set = try? device.makeResidencySet(descriptor: descriptor) else { return }
        var seen = Set<ObjectIdentifier>()
        func add(_ buffer: MTLBuffer?) {
            guard let buffer, seen.insert(ObjectIdentifier(buffer)).inserted else { return }
            set.addAllocation(buffer)
        }
        own.forEach(add)
        for program in programs {
            for step in program.steps {
                switch step {
                case .fixed(let dispatch), .side(let dispatch): dispatch.buffers.forEach(add)
                case .dynamic: break
                }
            }
        }
        set.commit()
        set.requestResidency()
        queue.addResidencySet(set)
        residency = set
        let timer = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        timer.schedule(deadline: .now() + .milliseconds(500), repeating: .milliseconds(500))
        timer.setEventHandler { set.requestResidency() }
        timer.resume()
        residencyRefresh = timer
    }

    deinit {
        residencyRefresh?.cancel()
    }

    /// The dispatches of the next token's step.
    var dispatchCount: Int {
        programs[parity].steps.reduce(0) { count, step in
            switch step {
            case .fixed, .side: count + 1
            case .dynamic: count
            }
        }
    }

    func setStreams(_ streams: MLXArray) {
        hyper.store(streams.reshaped(-1))
    }

    func streams() -> MLXArray {
        hyper.load([1, 1, dimensions.width])
    }

    func setLinearState(_ layer: Int, conv: MLXArray, recurrent: MLXArray) {
        convStates[layer][parity].store(conv.reshaped(-1))
        recurrentStates[layer].store(recurrent.reshaped(-1))
    }

    func linearState(_ layer: Int) -> (conv: MLXArray, recurrent: MLXArray) {
        let d = dimensions
        return (
            convStates[layer][parity].load([1, d.convKernel - 1, d.convChannels]),
            recurrentStates[layer].load([1, d.valueHeads, d.valueHeadDim, d.keyHeadDim])
        )
    }

    /// The token the next step decodes.
    func setToken(_ token: Int) {
        self.token.buffer.contents().storeBytes(
            of: Int32(token), toByteOffset: self.token.offset, as: Int32.self)
    }

    /// The token the step at `position` produced, once that step has completed.
    func producedToken(at position: Int) -> Int {
        guard let produced else {
            preconditionFailure("qwen4_exp metal decoder: no head, no tokens")
        }
        precondition(position < capacity)
        return Int(
            produced.buffer.contents().load(
                fromByteOffset: produced.offset + 4 * position, as: Int32.self))
    }

    /// The token the next step decodes: with a head, the last step's argmax.
    func nextToken() -> Int {
        Int(token.load([1])[0].item(Int32.self))
    }

    /// The last step's logits `[1, 1, vocabulary]`, with a head.
    func logits() -> MLXArray {
        guard let head, let logitsBuffer else {
            preconditionFailure("qwen4_exp metal decoder: no head, no logits")
        }
        return logitsBuffer.load([1, 1, head.vocabulary])
    }

    /// Copy in the PLE state of linear layer `layer`: its conv state `[1, rows, width]` and its
    /// n-gram context `[1, n - 1]` as the cache keeps it, each token XOR the EOS token.
    func setPLEState(_ layer: Int, conv: MLXArray, context: MLXArray) {
        guard let history = pleHistories[layer], let convInput = pleConvs[layer],
            case .linear(let weights) = linearWeights(layer), let ple = weights.ple
        else { preconditionFailure("qwen4_exp metal decoder: linear layer \(layer) has no PLE") }
        convInput.slice(0, conv.size).store(conv.reshaped(-1))
        history.slice(1, ple.ngramSize - 1).store(
            (context.asType(.int32) ^ Int32(ple.eos)).reshaped(-1))
    }

    /// The PLE state of linear layer `layer`, as ``setPLEState(_:conv:context:)`` takes it.
    func pleState(_ layer: Int) -> (conv: MLXArray, context: MLXArray) {
        guard let history = pleHistories[layer], let convInput = pleConvs[layer],
            case .linear(let weights) = linearWeights(layer), let ple = weights.ple
        else { preconditionFailure("qwen4_exp metal decoder: linear layer \(layer) has no PLE") }
        let rows = ple.convRows - 1
        return (
            convInput.slice(0, rows * dimensions.width).load([1, rows, dimensions.width]),
            history.slice(1, ple.ngramSize - 1).load([1, ple.ngramSize - 1]) ^ Int32(ple.eos)
        )
    }

    /// The weights of linear layer `layer`, counting linear layers only.
    private func linearWeights(_ layer: Int) -> Qwen4ExpMetalLayerWeights {
        layers.filter {
            if case .linear = $0 { return true }
            return false
        }[layer]
    }

    /// Copy in attention layer `layer`'s caches: `keys` and `values` `[1, kv heads, tokens,
    /// head dim]`, the indexer keys `[1, tokens, indexer head dim]` and the blocks pooled so
    /// far `[1, blocks, indexer head dim]`. The tokens become the decoder's position.
    func setAttentionState(
        _ layer: Int, keys: MLXArray, values: MLXArray, indexerKeys: MLXArray, pooled: MLXArray?
    ) {
        let d = dimensions
        let tokens = keys.dim(2)
        precondition(tokens <= capacity, "qwen4_exp metal decoder: \(tokens) tokens over capacity")
        precondition(indexerKeys.dim(1) == tokens && values.dim(2) == tokens)
        for head in 0 ..< d.kvHeads {
            let start = head * capacity * d.headDim
            self.keys[layer].slice(start, tokens * d.headDim).store(keys[0, head].reshaped(-1))
            self.values[layer].slice(start, tokens * d.headDim).store(values[0, head].reshaped(-1))
        }
        self.indexerKeys[layer].slice(0, tokens * d.indexerHeadDim).store(indexerKeys.reshaped(-1))
        let blocks = pooled?.dim(1) ?? 0
        if let pooled, blocks > 0 {
            self.pooled[layer].slice(0, blocks * d.indexerHeadDim).store(pooled.reshaped(-1))
        }
        pooledCounts[layer] = blocks
        position = tokens
    }

    /// Attention layer `layer`'s caches, as ``setAttentionState(_:keys:values:indexerKeys:pooled:)``
    /// takes them: the keys, values and indexer keys of the tokens from `start` on, and every
    /// pooled block.
    func attentionState(_ layer: Int, from start: Int = 0) -> (
        keys: MLXArray, values: MLXArray, indexerKeys: MLXArray, pooled: MLXArray?
    ) {
        let d = dimensions
        let tokens = position - start
        precondition(tokens >= 0)
        func heads(_ buffer: Qwen4ExpMetalSlice) -> MLXArray {
            stacked(
                (0 ..< d.kvHeads).map { head in
                    buffer.slice((head * capacity + start) * d.headDim, tokens * d.headDim).load([
                        tokens, d.headDim,
                    ])
                }
            ).expandedDimensions(axis: 0)
        }
        let blocks = pooledCounts[layer]
        return (
            heads(keys[layer]), heads(values[layer]),
            indexerKeys[layer].slice(start * d.indexerHeadDim, tokens * d.indexerHeadDim).load([
                1, tokens, d.indexerHeadDim,
            ]),
            blocks == 0
                ? nil
                : pooled[layer].slice(0, blocks * d.indexerHeadDim).load([
                    1, blocks, d.indexerHeadDim,
                ])
        )
    }

    /// Encode one token's step: the states it writes are the ones the next step reads.
    func encodeStep(_ encoder: MTLComputeCommandEncoder) {
        precondition(position < capacity, "qwen4_exp metal decoder: the caches are full")
        programs[parity].encode(encoder, position: position)
        parity = 1 - parity
        position += 1
    }

    /// Queue one token's step after the ones before it, without waiting.
    @discardableResult
    func submit() -> MTLCommandBuffer {
        let commands = queue.makeCommandBufferWithUnretainedReferences()!
        let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)!
        encodeStep(encoder)
        encoder.endEncoding()
        commands.commit()
        return commands
    }

    /// Run one token's step and wait for it.
    func step() {
        submit().waitUntilCompleted()
    }

    /// Run one token's step with each dispatch in an encoder of its own and return the GPU
    /// time of each, in order: what each kernel costs, plus an encoder's start each.
    func profileStep() throws -> [(name: String, seconds: Double)] {
        precondition(position < capacity, "qwen4_exp metal decoder: the caches are full")
        guard device.supportsCounterSampling(.atStageBoundary),
            let timestamps = device.counterSets?.first(where: {
                $0.name == MTLCommonCounterSet.timestamp.rawValue
            })
        else { throw Qwen4ExpMetalDecoderError.unsupported("no GPU timestamps") }
        let dispatches = programs[parity].dispatches(position: position)
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = timestamps
        descriptor.sampleCount = 2 * dispatches.count
        descriptor.storageMode = .shared
        let samples = try device.makeCounterSampleBuffer(descriptor: descriptor)
        let (cpuStart, gpuStart) = device.sampleTimestamps()
        let commands = queue.makeCommandBuffer()!
        for (index, dispatch) in dispatches.enumerated() {
            let pass = MTLComputePassDescriptor()
            pass.dispatchType = .serial
            let attachment = pass.sampleBufferAttachments[0]!
            attachment.sampleBuffer = samples
            attachment.startOfEncoderSampleIndex = 2 * index
            attachment.endOfEncoderSampleIndex = 2 * index + 1
            let encoder = commands.makeComputeCommandEncoder(descriptor: pass)!
            var current: MTLComputePipelineState?
            Qwen4ExpMetalProgram.run(dispatch, on: encoder, current: &current)
            encoder.endEncoding()
        }
        commands.commit()
        commands.waitUntilCompleted()
        let (cpuEnd, gpuEnd) = device.sampleTimestamps()
        parity = 1 - parity
        position += 1
        let secondsPerTick =
            gpuEnd > gpuStart ? Double(cpuEnd - cpuStart) / Double(gpuEnd - gpuStart) / 1e9 : 1e-9
        let data = try samples.resolveCounterRange(0 ..< 2 * dispatches.count)!
        return data.withUnsafeBytes { raw in
            let ticks = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            return dispatches.enumerated().map { index, dispatch in
                let start = ticks[2 * index].timestamp
                let end = ticks[2 * index + 1].timestamp
                return (dispatch.name, end > start ? Double(end - start) * secondsPerTick : 0)
            }
        }
    }

    /// The buffers a layer's dispatches pass between them, shared by every layer.
    private struct Scratch {
        let normed: Qwen4ExpMetalSlice
        let attentionDown: Qwen4ExpMetalSlice
        let mlpDown: Qwen4ExpMetalSlice
        let mixed: Qwen4ExpMetalSlice
        let projected: Qwen4ExpMetalSlice
        let gated: Qwen4ExpMetalSlice
        let attended: Qwen4ExpMetalSlice
        let logits: Qwen4ExpMetalSlice
        let indices: Qwen4ExpMetalSlice
        let scores: Qwen4ExpMetalSlice
        let activations: Qwen4ExpMetalSlice
        let sharedGate: Qwen4ExpMetalSlice
        let unusedState: Qwen4ExpMetalSlice
        let unusedConv: Qwen4ExpMetalSlice
        // Attention.
        let attentionProjected: Qwen4ExpMetalSlice
        let queries: Qwen4ExpMetalSlice
        let key: Qwen4ExpMetalSlice
        let indexerQueries: Qwen4ExpMetalSlice
        let attentionOut: Qwen4ExpMetalSlice
        let attentionGated: Qwen4ExpMetalSlice
        let sdpaPartials: Qwen4ExpMetalSlice
        let sdpaSums: Qwen4ExpMetalSlice
        let sdpaMaxs: Qwen4ExpMetalSlice
        let blockScores: Qwen4ExpMetalSlice
        let top: Qwen4ExpMetalSlice
        let qsaMaxs: Qwen4ExpMetalSlice
        let qsaSums: Qwen4ExpMetalSlice
        let qsaPartials: Qwen4ExpMetalSlice
        /// The best logit of each chunk of the vocabulary and its index.
        let argmaxValues: Qwen4ExpMetalSlice
        let argmaxIndices: Qwen4ExpMetalSlice
        /// The threadgroups of a fused kernel that have finished, zero between dispatches.
        let arrivals: Qwen4ExpMetalSlice

        /// mlx's most blocks of a two-pass attention up to the indexer budget.
        static let sdpaBlocks = 1024
        static let qsaChunk = 32

        init(
            dimensions d: Qwen4ExpMetalDimensions, capacity: Int,
            buffer: (DType, Int) throws -> Qwen4ExpMetalSlice
        ) throws {
            normed = try buffer(d.dtype, d.width)
            attentionDown = try buffer(d.dtype, d.downRows)
            mlpDown = try buffer(d.dtype, d.downRows)
            mixed = try buffer(d.dtype, d.hidden)
            projected = try buffer(d.dtype, d.projected)
            gated = try buffer(d.dtype, d.valueDim)
            attended = try buffer(d.dtype, d.hidden)
            logits = try buffer(.float32, d.experts)
            indices = try buffer(.uint32, d.topK)
            scores = try buffer(.float32, d.topK)
            activations = try buffer(d.dtype, (d.topK + 1) * d.intermediate)
            sharedGate = try buffer(d.dtype, 1)
            unusedState = try buffer(.float32, 1)
            unusedConv = try buffer(d.dtype, 1)
            attentionProjected = try buffer(d.dtype, d.attentionProjected)
            queries = try buffer(d.dtype, d.queryDim)
            key = try buffer(d.dtype, d.kvDim)
            indexerQueries = try buffer(d.dtype, d.indexerHeads * d.indexerHeadDim)
            attentionOut = try buffer(d.dtype, d.queryDim)
            attentionGated = try buffer(d.dtype, d.queryDim)
            sdpaPartials = try buffer(d.dtype, Self.sdpaBlocks * d.queryDim)
            sdpaSums = try buffer(.float32, Self.sdpaBlocks * d.heads)
            sdpaMaxs = try buffer(.float32, Self.sdpaBlocks * d.heads)
            blockScores = try buffer(.float32, capacity / d.compressRatio)
            top = try buffer(.uint32, d.blockTopK)
            let chunks = ((d.blockTopK + 1) * d.compressRatio + Self.qsaChunk - 1) / Self.qsaChunk
            qsaMaxs = try buffer(.float32, d.heads * chunks)
            qsaSums = try buffer(.float32, d.heads * chunks)
            qsaPartials = try buffer(.float32, d.heads * chunks * d.headDim)
            argmaxValues = try buffer(.float32, 32 * 1024)
            argmaxIndices = try buffer(.uint32, 32 * 1024)
            arrivals = try buffer(.uint32, 1)
        }
    }

    /// The buffers between a PLE's dispatches, shared by every PLE layer, and its scalars.
    private struct PLEScratch {
        /// The heads of the n-gram orders before the last.
        let stages: [Qwen4ExpMetalSlice]
        let embedding: Qwen4ExpMetalSlice
        let key: Qwen4ExpMetalSlice
        let value: Qwen4ExpMetalSlice
        let keyNormed: Qwen4ExpMetalSlice
        let queryNormed: Qwen4ExpMetalSlice
        let product: Qwen4ExpMetalSlice
        let sums: Qwen4ExpMetalSlice
        let gated: Qwen4ExpMetalSlice
        let convNormed: Qwen4ExpMetalSlice
        let convOut: Qwen4ExpMetalSlice
        /// mlx's RMSNorm without a weight multiplies by a scalar one.
        let one: Qwen4ExpMetalSlice
        /// The scalars of the gate in the activation dtype: `sqrt(hidden)` and its floor.
        let scale: Qwen4ExpMetalSlice
        let floor: Qwen4ExpMetalSlice

        init(
            dimensions d: Qwen4ExpMetalDimensions, ple: Qwen4ExpMetalPLEWeights,
            buffer: (DType, Int) throws -> Qwen4ExpMetalSlice
        ) throws {
            stages = [try buffer(d.dtype, ple.embedDim), try buffer(d.dtype, ple.embedDim)]
            embedding = try buffer(d.dtype, ple.embedDim)
            key = try buffer(d.dtype, d.width)
            value = try buffer(d.dtype, d.hidden)
            keyNormed = try buffer(d.dtype, d.width)
            queryNormed = try buffer(d.dtype, d.width)
            product = try buffer(d.dtype, d.width)
            sums = try buffer(d.dtype, d.streams)
            gated = try buffer(d.dtype, d.width)
            convNormed = try buffer(d.dtype, d.width)
            convOut = try buffer(d.dtype, d.width)
            one = try buffer(d.dtype, 1)
            one.store(MLXArray(Float(1), dtype: d.dtype).reshaped(1))
            scale = try buffer(d.dtype, 1)
            scale.store(MLXArray(Float(d.hidden).squareRoot(), dtype: d.dtype).reshaped(1))
            floor = try buffer(d.dtype, 1)
            floor.store(MLXArray(Float(1e-6), dtype: d.dtype).reshaped(1))
        }
    }

    // MARK: Dispatch building

    private func wrap(_ array: MLXArray, _ what: String) throws -> Qwen4ExpMetalSlice {
        guard let slice = device.qwen4ExpWrap(array) else {
            throw Qwen4ExpMetalDecoderError.unsupported("\(what) is not row contiguous")
        }
        return slice
    }

    private func wrap(_ linear: QuantizedLinear, _ what: String) throws -> [Qwen4ExpMetalSlice] {
        guard linear.bits == 4, linear.mode == .affine, linear.groupSize == dimensions.groupSize,
            linear.bias == nil, let biases = linear.biases,
            linear.scales.dtype == dimensions.dtype
        else {
            throw Qwen4ExpMetalDecoderError.unsupported("\(what) is not 4-bit affine")
        }
        return [
            try wrap(linear.weight, what), try wrap(linear.scales, what), try wrap(biases, what),
        ]
    }

    private func wrap(_ linear: QuantizedSwitchLinear, _ what: String) throws
        -> [Qwen4ExpMetalSlice]
    {
        guard let biases = linear.biases else {
            throw Qwen4ExpMetalDecoderError.unsupported("\(what) has no biases")
        }
        return [
            try wrap(linear.weight, what), try wrap(linear.scales, what), try wrap(biases, what),
        ]
    }

    /// An int64 constant of the decoder's own.
    private func int64Constants(_ values: [Int64]) throws -> Qwen4ExpMetalSlice {
        guard let slice = device.qwen4ExpBuffer(.int64, values.count) else {
            throw Qwen4ExpMetalDecoderError.noDevice
        }
        slice.store(MLXArray(values))
        return slice
    }

    /// A float32 constant of the decoder's own.
    private func constants(_ values: [Float]) throws -> Qwen4ExpMetalSlice {
        guard let slice = device.qwen4ExpBuffer(.float32, values.count) else {
            throw Qwen4ExpMetalDecoderError.noDevice
        }
        slice.store(MLXArray(values))
        return slice
    }

    /// A custom kernel as mlx runs it: `grid` threads in threadgroups of `group`, each
    /// clamped to the grid. `shapes` holds the shape of each input whose `_shape` the
    /// kernel reads.
    private func custom(
        _ spec: Qwen4ExpKernelSpec, template: [(String, Qwen4ExpTemplateArgument)],
        inputs: [Qwen4ExpMetalArgument], outputs: [Qwen4ExpMetalSlice],
        grid: (Int, Int, Int), group: (Int, Int, Int), shapes: [String: [Int]] = [:]
    ) throws -> Qwen4ExpMetalDispatch {
        let kernelInputs = inputs.map { argument -> Qwen4ExpKernelInput in
            switch argument {
            case .buffer(let slice): slice.input()
            case .value(_, let dtype, let count, let rank):
                Qwen4ExpKernelInput(dtype: dtype, count: count, rank: rank)
            }
        }
        let pipeline = try compiler.pipeline(
            spec, template: template, inputs: kernelInputs, outputs: outputs.map(\.dtype))
        guard group.0 * group.1 * group.2 <= pipeline.maxTotalThreadsPerThreadgroup else {
            throw Qwen4ExpMetalDecoderError.unsupported(
                "\(spec.name) needs \(group.0 * group.1 * group.2) threads a threadgroup")
        }
        var buffers = [MTLBuffer?]()
        var offsets = [Int]()
        var values = [(Int, Qwen4ExpMetalValue)]()
        for ((argument, input), name) in zip(zip(inputs, kernelInputs), spec.inputNames) {
            switch argument {
            case .buffer(let slice):
                buffers.append(slice.buffer)
                offsets.append(slice.offset)
            case .value(let value, _, _, _):
                values.append((buffers.count, value))
                buffers.append(nil)
                offsets.append(0)
            }
            if input.rank > 0 {
                if spec.mentions(name + "_shape") {
                    guard let shape = shapes[name] else {
                        throw Qwen4ExpMetalDecoderError.unsupported(
                            "\(spec.name) needs \(name)'s shape")
                    }
                    values.append((buffers.count, .int32s(shape.map(Int32.init))))
                    buffers.append(nil)
                    offsets.append(0)
                }
                guard !spec.mentions(name + "_strides"),
                    !spec.mentions(name + "_ndim")
                else {
                    throw Qwen4ExpMetalDecoderError.unsupported(
                        "\(spec.name) reads \(name)'s strides")
                }
            }
        }
        for output in outputs {
            buffers.append(output.buffer)
            offsets.append(output.offset)
        }
        return Qwen4ExpMetalDispatch(
            pipeline: pipeline, buffers: buffers, offsets: offsets, values: values,
            threads: MTLSize(width: grid.0, height: grid.1, depth: grid.2),
            group: MTLSize(
                width: min(group.0, grid.0), height: min(group.1, grid.1),
                depth: min(group.2, grid.2)), name: spec.name)
    }

    /// A kernel of mlx's library with `buffers` from index 0 and `values` at their indices.
    private func mlx(
        _ name: String, constants: [(Int, Qwen4ExpFunctionConstant)] = [],
        buffers: [Qwen4ExpMetalSlice], values: [(Int, Qwen4ExpMetalValue)],
        grid: (Int, Int, Int), group: (Int, Int, Int), threadgroups: Bool = false
    ) throws -> Qwen4ExpMetalDispatch {
        try dispatch(
            try library.pipeline(name, constants: constants), name, buffers: buffers,
            values: values, grid: grid, group: group, threadgroups: threadgroups)
    }

    /// A kernel mlx compiles from its JIT sources (``Qwen4ExpMetalKernelCompiler/mlxPipeline(_:function:arguments:sources:)``),
    /// dispatched as ``mlx(_:constants:buffers:values:grid:group:threadgroups:)``.
    private func mlxJIT(
        _ name: String, function: String, arguments: [String], sources: [String],
        buffers: [Qwen4ExpMetalSlice], values: [(Int, Qwen4ExpMetalValue)],
        grid: (Int, Int, Int), group: (Int, Int, Int), threadgroups: Bool = false
    ) throws -> Qwen4ExpMetalDispatch {
        try dispatch(
            try compiler.mlxPipeline(
                name, function: function, arguments: arguments, sources: sources),
            name, buffers: buffers, values: values, grid: grid, group: group,
            threadgroups: threadgroups)
    }

    private func dispatch(
        _ pipeline: MTLComputePipelineState, _ name: String, buffers: [Qwen4ExpMetalSlice],
        values: [(Int, Qwen4ExpMetalValue)], grid: (Int, Int, Int), group: (Int, Int, Int),
        threadgroups: Bool
    ) throws -> Qwen4ExpMetalDispatch {
        guard group.0 * group.1 * group.2 <= pipeline.maxTotalThreadsPerThreadgroup else {
            throw Qwen4ExpMetalDecoderError.unsupported(
                "\(name) needs \(group.0 * group.1 * group.2) threads a threadgroup")
        }
        return Qwen4ExpMetalDispatch(
            pipeline: pipeline, buffers: buffers.map(\.buffer), offsets: buffers.map(\.offset),
            values: values, threads: MTLSize(width: grid.0, height: grid.1, depth: grid.2),
            group: MTLSize(width: group.0, height: group.1, depth: group.2),
            threadgroups: threadgroups, name: name)
    }

    /// The 4-bit qmv of `x` into `y` (stock mlx's for K % 512 == 0).
    private func appendQmv(
        _ program: Qwen4ExpMetalProgram, _ weights: [Qwen4ExpMetalSlice], rows: Int,
        x: Qwen4ExpMetalSlice, y: Qwen4ExpMetalSlice,
        inject: (
            streams: Qwen4ExpMetalSlice, logits: Qwen4ExpMetalSlice,
            updated: Qwen4ExpMetalSlice
        )? = nil
    ) throws {
        let k = x.count
        guard k % 512 == 0 else {
            throw Qwen4ExpMetalDecoderError.unsupported("qmv input of \(k) values")
        }
        // Up to 4096 rows, a row a simdgroup keeps more of them in flight: the output
        // projection goes from 18.4 to 17.0 us on an M3 Max.
        let (r, sgs) = rows <= 4096 ? (1, 4) : (4, 2)
        let groups = (rows + r * sgs - 1) / (r * sgs)
        var template: [(String, Qwen4ExpTemplateArgument)] = [
            ("T", .dtype(dimensions.dtype)), ("K", .int(k)), ("N", .int(rows)),
            ("GS", .int(dimensions.groupSize)), ("R", .int(r)), ("S", .int(sgs)),
        ]
        if inject != nil { template.append(("G", .int(dimensions.streams))) }
        program.append(
            try custom(
                inject == nil ? Qwen4ExpMetalKernelSpecs.qmv : Qwen4ExpMetalKernelSpecs.qmvInject,
                template: template,
                inputs: (weights + [x] + (inject.map { [$0.streams, $0.logits] } ?? []))
                    .map { .buffer($0) },
                outputs: [y] + (inject.map { [$0.updated] } ?? []),
                grid: (32 * sgs * groups, 1, 1), group: (32 * sgs, 1, 1)))
    }

    /// mlx's RMSNorm (`fast::rms_norm`) of `rows` rows of `axis` values from `x` into `out`,
    /// which may be `x`. Without a weight mlx passes a scalar one, `one`, at stride 0.
    private func rmsNorm(
        _ x: Qwen4ExpMetalSlice, into out: Qwen4ExpMetalSlice, rows: Int, axis: Int,
        weight: Qwen4ExpMetalSlice, eps: Float, scalar: Bool = false
    ) throws -> Qwen4ExpMetalDispatch {
        guard axis <= 4096 else {
            throw Qwen4ExpMetalDecoderError.unsupported("RMSNorm over \(axis) values")
        }
        let threads = 32 * (((axis + 3) / 4 + 31) / 32)
        return try mlx(
            "rms" + qwen4ExpMLXTypeName(dimensions.dtype), buffers: [x, weight, out],
            values: [(3, .float(eps)), (4, .uint32(UInt32(axis))), (5, .uint32(scalar ? 0 : 1))],
            grid: (rows * threads, 1, 1), group: (threads, 1, 1))
    }

    /// mlx's forward RoPE of the first `rotaryDims` of `rows` rows of `headDim` values in
    /// place: every row at position `offset`, or, with `sequence`, row `t` at `offset + t`
    /// (`fast::rope` of `[1, rows, headDim]`, which runs the general kernel).
    private func rope(
        _ x: Qwen4ExpMetalSlice, rows: Int, headDim: Int, offset: Int, scale: Float,
        sequence: Bool = false
    ) throws -> Qwen4ExpMetalDispatch {
        let d = dimensions
        let constants: [(Int, Qwen4ExpFunctionConstant)] = [
            (1, .bool(true)), (2, .bool(false)), (3, .bool(false)),
        ]
        let base = log2f(d.ropeBase)
        let half = d.rotaryDims / 2
        if sequence && rows > 1 {
            let matrix = Int64(rows * headDim)
            return try mlx(
                "rope_" + qwen4ExpMLXTypeName(d.dtype), constants: constants, buffers: [x, x],
                values: [
                    (2, .int32s([Int32(offset)])), (3, .float(scale)),
                    (4, .int64s([matrix, Int64(headDim), 1])),
                    (5, .int64s([matrix, Int64(headDim), 1])), (6, .int64(0)), (7, .int32(1)),
                    (10, .float(base)),
                ],
                grid: (half, rows, 1), group: (half, min(rows, 1024 / half), 1))
        }
        return try mlx(
            "rope_single_" + qwen4ExpMLXTypeName(d.dtype), constants: constants, buffers: [x, x],
            values: [
                (2, .int32(Int32(offset))), (3, .float(scale)), (4, .int64(Int64(headDim))),
                (10, .float(base)),
            ],
            grid: (half, rows, 1), group: (half, min(rows, 1024 / half), 1))
    }

    /// A hyper-connection's two kernels (``hyperConnection`` in Qwen4ExpKernels): the down
    /// projection of `streams`, then the up projection and the mix into `scratch.mixed`.
    private func appendHyperConnection(
        _ program: Qwen4ExpMetalProgram, _ connection: Qwen4ExpMetalHyperConnectionWeights,
        streams: Qwen4ExpMetalSlice, down: Qwen4ExpMetalSlice, scratch: Scratch
    ) throws {
        let d = dimensions
        let rows = connection.down.shape.0
        let rowsPerGroup = max(1, min(32, 128 / (d.width / 512)))
        var inputs = [
            streams, try wrap(connection.normWeight, "hyper-connection norm"),
        ]
        inputs += try wrap(connection.down, "hyper-connection down")
        inputs.append(try constants([connection.eps]))
        program.append(
            try custom(
                Qwen4ExpKernelSpecs.hyperConnectionDownSplit,
                template: [
                    ("T", .dtype(d.dtype)), ("G", .int(d.streams)), ("D", .int(d.hidden)),
                    ("N", .int(rows)), ("GS", .int(d.groupSize)),
                    ("RPT", .int(rowsPerGroup)),
                ],
                inputs: inputs.map { .buffer($0) }, outputs: [scratch.normed, down],
                grid: (1024 * ((rows + rowsPerGroup - 1) / rowsPerGroup), 1, 1),
                group: (1024, 1, 1)))
        // 32 columns: a simdgroup's G rows are one stream's.
        let columns = 32
        guard d.hidden % columns == 0, 32 % d.streams == 0 else {
            throw Qwen4ExpMetalDecoderError.unsupported("\(d.streams) hyper-connection streams")
        }
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.hyperConnectionUp,
                template: [
                    ("T", .dtype(d.dtype)), ("G", .int(d.streams)), ("D", .int(d.hidden)),
                    ("LR", .int(d.lowrank)), ("GS", .int(d.groupSize)), ("C", .int(columns)),
                ],
                inputs: ([down, scratch.normed] + (try wrap(connection.up, "hyper-connection up")))
                    .map { .buffer($0) },
                outputs: [scratch.mixed], grid: (1024 * (d.hidden / columns), 1, 1),
                group: (1024, 1, 1)))
    }

    // MARK: Layers

    /// A linear layer as the compiled decode trace runs it: the attention hyper-connection,
    /// the fused input projection, the Gated DeltaNet step, the output projection, then the
    /// MoE block. The streams go from `hyper` back to `hyper`.
    private func encodeLinearLayer(
        _ layer: Qwen4ExpMetalLinearLayerWeights, into program: Qwen4ExpMetalProgram,
        scratch: Scratch, convIn: Qwen4ExpMetalSlice, convOut: Qwen4ExpMetalSlice,
        recurrent: Qwen4ExpMetalSlice
    ) throws {
        let d = dimensions
        try appendHyperConnection(
            program, layer.attentionConnection, streams: hyper,
            down: scratch.attentionDown, scratch: scratch)
        try appendQmv(
            program, try wrap(layer.inProjection, "input projection"), rows: d.projected,
            x: scratch.mixed, y: scratch.projected)

        let invScale = pow(Float(d.keyHeadDim), -0.5)
        let qkv = scratch.projected.slice(0, d.convChannels)
        let z = scratch.projected.slice(d.convChannels, d.valueDim)
        let b = scratch.projected.slice(d.convChannels + d.valueDim, d.valueHeads)
        let a = scratch.projected.slice(d.convChannels + d.valueDim + d.valueHeads, d.valueHeads)
        program.append(
            try custom(
                Qwen4ExpKernelSpecs.gatedDeltaNet,
                template: [
                    ("T", .dtype(d.dtype)), ("HK", .int(d.keyHeads)), ("HV", .int(d.valueHeads)),
                    ("DK", .int(d.keyHeadDim)), ("DV", .int(d.valueHeadDim)),
                    ("KS", .int(d.convKernel)), ("S", .int(1)), ("SPLIT", .int(0)),
                ],
                inputs: [
                    qkv, z, b, a, convIn, try wrap(layer.convWeight, "conv weight"),
                    try wrap(layer.aLog, "A_log"), try wrap(layer.dtBias, "dt_bias"), recurrent,
                    try wrap(layer.normWeight, "gated norm"),
                    try constants([invScale * invScale, invScale]),
                    try constants([1e-6 * invScale * invScale, layer.normEps]),
                ].map { .buffer($0) },
                outputs: [
                    scratch.gated, convOut, recurrent, scratch.unusedConv, scratch.unusedState,
                ],
                grid: (1024 * d.valueHeads, 1, 1), group: (1024, 1, 1)))
        try appendQmv(
            program, try wrap(layer.outProjection, "output projection"), rows: d.hidden,
            x: scratch.gated, y: scratch.attended, inject: attentionInject(scratch))
        try appendMoEBlock(program, layer.mlp, scratch: scratch)
    }

    /// The token's row of the 4-bit embedding into every stream, as mlx's gather,
    /// `affine_dequantize` and `tiled` give it.
    private func encodeEmbedding(
        _ head: Qwen4ExpMetalHeadWeights, into program: Qwen4ExpMetalProgram
    )
        throws
    {
        let d = dimensions
        let embedding = head.embedding
        guard embedding.mode == .affine, embedding.bits == 4,
            embedding.weight.dim(1) * 8 == d.hidden, d.hidden % embedding.groupSize == 0,
            embedding.scales.dtype == d.dtype, let biases = embedding.biases
        else {
            throw Qwen4ExpMetalDecoderError.unsupported("the token embedding is not 4-bit affine")
        }
        let words = d.hidden / 8
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.embedToken,
                template: [
                    ("T", .dtype(d.dtype)), ("D", .int(d.hidden)), ("G", .int(d.streams)),
                    ("GS", .int(embedding.groupSize)),
                ],
                inputs: [
                    token, try wrap(embedding.weight, "token embedding"),
                    try wrap(embedding.scales, "token embedding scales"),
                    try wrap(biases, "token embedding biases"),
                ].map { .buffer($0) },
                outputs: [hyper], grid: (words, 1, 1), group: (min(words, 256), 1, 1)))
    }

    /// The final mixer of the streams, the LM head's qmv into `logits`, and mlx's argmax of
    /// them (`ArgReduce`) into the token the next step reads.
    private func encodeHead(
        _ head: Qwen4ExpMetalHeadWeights, into program: Qwen4ExpMetalProgram, scratch: Scratch,
        logits: Qwen4ExpMetalSlice, produced: Qwen4ExpMetalSlice
    ) throws {
        let d = dimensions
        guard head.mixer.down.shape.0 == d.lowrank else {
            throw Qwen4ExpMetalDecoderError.unsupported("the final mixer has inject rows")
        }
        try appendHyperConnection(
            program, head.mixer, streams: hyper,
            down: scratch.attentionDown, scratch: scratch)
        try appendQmv(
            program, try wrap(head.lmHead, "LM head"), rows: head.vocabulary, x: scratch.mixed,
            y: logits)
        // mlx's argmax runs one threadgroup over the vocabulary, 69 us; chunks then their
        // bests pick the same token in its order.
        let n = head.vocabulary
        let chunk = 1024
        let chunks = (n + chunk - 1) / chunk
        guard chunks <= 32 * 1024 else {
            throw Qwen4ExpMetalDecoderError.unsupported("a vocabulary of \(n)")
        }
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.argmaxPartial,
                template: [("T", .dtype(d.dtype)), ("N", .int(n)), ("CHUNK", .int(chunk))],
                inputs: [.buffer(logits)], outputs: [scratch.argmaxValues, scratch.argmaxIndices],
                grid: (256 * chunks, 1, 1), group: (256, 1, 1)))
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.argmaxFinal, template: [("G", .int(chunks))],
                inputs: [
                    .buffer(scratch.argmaxValues.slice(0, chunks)),
                    .buffer(scratch.argmaxIndices.slice(0, chunks)),
                ],
                outputs: [token], grid: (1024, 1, 1), group: (1024, 1, 1)))
        let record = try custom(
            Qwen4ExpMetalKernelSpecs.recordToken, template: [],
            inputs: [.buffer(token), .value(.int32(0), .int32, count: 1, rank: 0)],
            outputs: [produced], grid: (1, 1, 1), group: (1, 1, 1))
        let recordPosition = record.values.firstIndex { $0.0 == 1 }!
        program.append { position in
            var record = record
            record.values[recordPosition].1 = .int32(Int32(position))
            return [record]
        }
    }

    /// A PLE's part that reads only the tokens: the n-gram history and embedding, the key and
    /// value projections and the keys' grouped RMSNorm.
    private func encodePLETokens(
        _ ple: Qwen4ExpMetalPLEWeights, into program: Qwen4ExpMetalProgram, scratch: PLEScratch,
        history: Qwen4ExpMetalSlice
    ) throws {
        let d = dimensions
        let t = Qwen4ExpTemplateArgument.dtype(d.dtype)
        let n = ple.ngramSize
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.pleHistory, template: [("N", .int(n))],
                inputs: [.buffer(token)], outputs: [history], grid: (1, 1, 1), group: (1, 1, 1)))

        // One kernel per n-gram order, each copying the heads of the orders before
        // (qwen4ExpNGramEmbedding).
        let heads = ple.headsPerNgram
        var previous: Qwen4ExpMetalSlice?
        for order in 1 ..< n {
            let tables = Array(ple.tables[((order - 1) * heads)...].prefix(heads))
            let sizes = Array(ple.tableSizes[((order - 1) * heads)...].prefix(heads))
            var inputs = [history, try int64Constants(ple.multipliers + sizes.map(Int64.init))]
            for h in 0 ..< ngramKernelHeads {
                let table = tables[min(h, tables.count - 1)]
                guard let biases = table.biases else {
                    throw Qwen4ExpMetalDecoderError.unsupported("an n-gram table has no biases")
                }
                inputs += [
                    try wrap(table.weight, "n-gram table"), try wrap(table.scales, "n-gram scales"),
                    try wrap(biases, "n-gram biases"),
                ]
            }
            let first = (order - 1) * heads
            if let previous { inputs.append(previous) }
            let width = (first + tables.count) * ple.tableDim
            let out =
                order == n - 1
                ? scratch.embedding : scratch.stages[order % 2].slice(0, width)
            let words = max(tables.count, first) * ple.tableDim / 8
            program.append(
                try custom(
                    previous == nil
                        ? Qwen4ExpKernelSpecs.ngramEmbeddingFirst
                        : Qwen4ExpKernelSpecs.ngramEmbeddingNext,
                    template: [
                        ("T", t), ("N", .int(n)), ("ORDER", .int(order)),
                        ("HEADS", .int(tables.count)), ("FIRST", .int(first)),
                        ("DIM", .int(ple.tableDim)), ("GS", .int(tables[0].groupSize)),
                        ("EOS", .int(ple.eos)),
                    ],
                    inputs: inputs.map { .buffer($0) }, outputs: [out], grid: (words, 1, 1),
                    group: (min(words, 256), 1, 1)))
            previous = out
        }

        try appendQmv(
            program, try wrap(ple.keyProjection, "PLE key projection"), rows: d.width,
            x: scratch.embedding, y: scratch.key)
        try appendQmv(
            program, try wrap(ple.valueProjection, "PLE value projection"), rows: d.hidden,
            x: scratch.embedding, y: scratch.value)
        program.append(
            try rmsNorm(
                scratch.key, into: scratch.keyNormed, rows: d.streams, axis: d.hidden,
                weight: scratch.one, eps: ple.normEps, scalar: true))
    }

    /// A PLE as mlx runs it eagerly for one token, its output added to the streams `hyper`:
    /// the n-gram embedding of the token and the ones before it, the key and value
    /// projections, the gate from the grouped RMSNorms of the keys and the streams, then the
    /// dilated depthwise conv of the gated values and its SiLU. Each fused kernel runs mlx's
    /// ops in mlx's order on the activation dtype.
    private func encodePLE(
        _ ple: Qwen4ExpMetalPLEWeights, into program: Qwen4ExpMetalProgram, scratch: PLEScratch,
        conv: Qwen4ExpMetalSlice
    ) throws {
        let d = dimensions
        let t = Qwen4ExpTemplateArgument.dtype(d.dtype)
        program.append(
            try rmsNorm(
                hyper, into: scratch.queryNormed, rows: d.streams, axis: d.hidden,
                weight: scratch.one, eps: ple.normEps, scalar: true))
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.pleProduct, template: [("T", t)],
                inputs: [
                    scratch.keyNormed, try wrap(ple.keyNorm, "PLE key norm"), scratch.queryNormed,
                    try wrap(ple.queryNorm, "PLE query norm"),
                ].map { .buffer($0) },
                outputs: [scratch.product], grid: (d.width, 1, 1), group: (256, 1, 1)))
        program.append(try streamSums(scratch.product, into: scratch.sums))
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.pleGate, template: [("T", t), ("D", .int(d.hidden))],
                inputs: [scratch.sums, scratch.value, scratch.scale, scratch.floor].map {
                    .buffer($0)
                },
                outputs: [scratch.gated], grid: (d.width, 1, 1), group: (256, 1, 1)))
        program.append(
            try rmsNorm(
                scratch.gated, into: scratch.convNormed, rows: d.streams, axis: d.hidden,
                weight: scratch.one, eps: ple.normEps, scalar: true))
        // The new row of the conv input goes after the state rows.
        let rows = ple.convRows
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.pleScale, template: [("T", t)],
                inputs: [scratch.convNormed, try wrap(ple.convNorm, "PLE conv norm")].map {
                    .buffer($0)
                },
                outputs: [conv.slice((rows - 1) * d.width, d.width)], grid: (d.width, 1, 1),
                group: (256, 1, 1)))
        program.append(
            try depthwiseConv(
                conv, weight: try wrap(ple.convWeight, "PLE conv"), into: scratch.convOut,
                rows: rows, kernel: ple.convKernel, dilation: ple.dilation))
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.pleEpilogue,
                template: [("T", t), ("W", .int(d.width)), ("ROWS", .int(rows))],
                inputs: [scratch.convOut, scratch.gated].map { .buffer($0) },
                outputs: [hyper, conv], grid: (d.width, 1, 1), group: (256, 1, 1)))
    }

    /// mlx's sum over each stream's `hidden` values of `x` into `out`: `row_reduce_looped`,
    /// since a token's few rows are too few for `row_reduce_simple` (backend/metal/reduce.cpp).
    private func streamSums(_ x: Qwen4ExpMetalSlice, into out: Qwen4ExpMetalSlice) throws
        -> Qwen4ExpMetalDispatch
    {
        let d = dimensions
        let row = d.hidden
        guard row > 64, d.streams < 32 else {
            throw Qwen4ExpMetalDecoderError.unsupported("a sum over \(row) values")
        }
        // threadgroup_size_from_row_size
        let threads =
            row <= 512 ? 32 : row <= 1024 ? 128 : min(1024, ((row + 3) / 4 + 31) / 32 * 32)
        let type = qwen4ExpMetalTypeName(d.dtype)
        return try mlxJIT(
            "row_reduce_looped_1_reduce_sum" + qwen4ExpMLXTypeName(d.dtype),
            function: "row_reduce_looped",
            arguments: [type, type, "Sum<\(type)>", "int", "1"],
            sources: ["utils", "reduce_utils", "reduce"], buffers: [x, out],
            values: [
                (2, .uint64(UInt64(row))), (3, .uint64(1)), (4, .int32s([Int32(d.streams)])),
                (5, .int64s([Int64(row)])), (6, .int32(1)), (7, .int32s([0])),
                (8, .int64s([0])), (9, .int32(0)),
            ],
            grid: (threads, d.streams, 1), group: (threads, 1, 1))
    }

    /// mlx's dilated depthwise conv1d of the conv input `[rows, width]` into one row `[width]`,
    /// the sums conv_1D_gpu's implicit GEMM makes with one channel a group.
    private func depthwiseConv(
        _ input: Qwen4ExpMetalSlice, weight: Qwen4ExpMetalSlice, into out: Qwen4ExpMetalSlice,
        rows: Int, kernel: Int, dilation: Int
    ) throws -> Qwen4ExpMetalDispatch {
        let c = dimensions.width
        guard (rows - 1) == (kernel - 1) * dilation, kernel <= 16 else {
            throw Qwen4ExpMetalDecoderError.unsupported(
                "a conv of \(kernel) taps over \(rows) rows")
        }
        // mlx runs it as an implicit GEMM with one channel a threadgroup, 103 us on 8192
        // channels; a thread a channel sums the same products in the same order.
        return try custom(
            Qwen4ExpMetalKernelSpecs.depthwiseConv,
            template: [
                ("T", .dtype(dimensions.dtype)), ("K", .int(kernel)), ("DIL", .int(dilation)),
                ("C", .int(c)),
            ],
            inputs: [.buffer(input), .buffer(weight)], outputs: [out], grid: (c, 1, 1),
            group: (256, 1, 1))
    }

    /// The inject of the attention output into the streams, which the attention's output
    /// projection stores: from `hyper` into `hyperMid`, with the inject logits after the
    /// attention hyper-connection's low-rank values.
    private func attentionInject(_ scratch: Scratch) -> (
        streams: Qwen4ExpMetalSlice, logits: Qwen4ExpMetalSlice, updated: Qwen4ExpMetalSlice
    ) {
        let d = dimensions
        return (hyper, scratch.attentionDown.slice(d.lowrank, d.streams), hyperMid)
    }

    /// The MoE block after a layer's attention and its output projection, which injected the
    /// attention output into `hyperMid` (``attentionInject(_:)``), as the layer traces run
    /// it: the hyper-connection, the router and its top-k with the shared expert, and the
    /// experts with their combine and inject. The streams go from `hyperMid` to `hyper`.
    private func appendMoEBlock(
        _ program: Qwen4ExpMetalProgram, _ mlp: Qwen4ExpMetalMoEBlockWeights, scratch: Scratch
    ) throws {
        let d = dimensions
        try appendHyperConnection(
            program, mlp.connection, streams: hyperMid,
            down: scratch.mlpDown, scratch: scratch)

        // `router_topk_norm` with float logits: each score is its logit, the sum unused.
        guard d.hidden % 128 == 0 else {
            throw Qwen4ExpMetalDecoderError.unsupported(
                "hidden size \(d.hidden) is not a multiple of 128")
        }
        let routerRows = 8
        let routerGroups = (d.experts + routerRows - 1) / routerRows
        // The shared expert's units of two rows, then its gate.
        let sharedGroups = (d.intermediate / 2 + 1 + routerRows - 1) / routerRows
        let experts = mlp.experts
        var shared = try wrap(experts.sharedGate, "shared expert gate projection")
        shared += try wrap(experts.sharedUp, "shared expert up projection")
        shared += try wrap(experts.sharedExpertGate, "shared expert gate")
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.routerTopK,
                template: [
                    ("T", .dtype(d.dtype)), ("E", .int(d.experts)), ("K", .int(d.hidden)),
                    ("TOPK", .int(d.topK)), ("ROWS", .int(routerRows)),
                    ("I", .int(d.intermediate)), ("GS", .int(d.groupSize)),
                ],
                inputs: ([scratch.mixed, try wrap(mlp.router, "router")] + shared).map {
                    .buffer($0)
                },
                outputs: [
                    scratch.logits, scratch.indices, scratch.scores, scratch.arrivals,
                    scratch.activations, scratch.sharedGate,
                ],
                grid: (32 * routerRows * (routerGroups + sharedGroups), 1, 1),
                group: (32 * routerRows, 1, 1)))

        // The routed experts' units only: the shared expert's went with the router.
        let units = d.topK * d.intermediate / 2
        var upInputs = [scratch.mixed, scratch.indices]
        upInputs += try wrap(experts.gate, "expert gate")
        upInputs += try wrap(experts.up, "expert up")
        upInputs += shared
        program.append(
            try custom(
                Qwen4ExpKernelSpecs.moeExpertsUp,
                template: [
                    ("T", .dtype(d.dtype)), ("K", .int(d.topK)), ("D", .int(d.hidden)),
                    ("I", .int(d.intermediate)), ("GS", .int(d.groupSize)),
                ],
                inputs: upInputs.map { .buffer($0) },
                outputs: [scratch.activations, scratch.sharedGate],
                grid: (64 * ((units + 1) / 2), 1, 1), group: (64, 1, 1)))
        var downInputs = [scratch.activations, scratch.sharedGate, scratch.indices, scratch.scores]
        downInputs += try wrap(experts.down, "expert down")
        downInputs += try wrap(experts.sharedDown, "shared expert down projection")
        downInputs += [hyperMid, scratch.mlpDown.slice(d.lowrank, d.streams)]
        // A feature a threadgroup: 19.0 us against 20.0 for mlx's 4 on an M3 Max.
        let features = 1
        program.append(
            try custom(
                Qwen4ExpMetalKernelSpecs.expertsDown,
                template: [
                    ("T", .dtype(d.dtype)), ("K", .int(d.topK)), ("D", .int(d.hidden)),
                    ("I", .int(d.intermediate)), ("GS", .int(d.groupSize)),
                    ("G", .int(d.streams)), ("F", .int(features)),
                ],
                inputs: downInputs.map { .buffer($0) }, outputs: [hyper],
                grid: (32 * (d.topK + 1) * (d.hidden / features), 1, 1),
                group: (32 * (d.topK + 1), 1, 1)))
    }

    /// A full-attention layer as a decode step runs it: the hyper-connection, the fused input
    /// projection, the query and key norms and RoPE, the cache appends, then attention over
    /// every key while they fit the indexer budget, else over the keys of the blocks the QSA
    /// indexer selects; the output gate and projection, then the MoE block.
    private func encodeAttentionLayer(
        _ layer: Qwen4ExpMetalAttentionLayerWeights, into program: Qwen4ExpMetalProgram,
        scratch: Scratch, slot: Int
    ) throws {
        let d = dimensions
        let t = Qwen4ExpTemplateArgument.dtype(d.dtype)
        try appendHyperConnection(
            program, layer.attentionConnection, streams: hyper,
            down: scratch.attentionDown, scratch: scratch)
        let projected = scratch.attentionProjected
        try appendQmv(
            program, try wrap(layer.inProjection, "attention input projection"),
            rows: d.attentionProjected, x: scratch.mixed, y: projected)
        let queryGate = projected.slice(0, 2 * d.queryDim)
        let keySource = projected.slice(2 * d.queryDim, d.kvDim)
        let valueSource = projected.slice(2 * d.queryDim + d.kvDim, d.kvDim)
        let indexerSource = projected.slice(
            2 * d.queryDim + 2 * d.kvDim, (d.indexerHeads + 1) * d.indexerHeadDim)
        let indexerQuerySource = indexerSource.slice(0, d.indexerHeads * d.indexerHeadDim)
        let indexerKeySource = indexerSource.slice(
            d.indexerHeads * d.indexerHeadDim, d.indexerHeadDim)

        // The queries and the key, normed and rotated, the key and values into the caches.
        let queryNorm = try wrap(layer.queryNorm, "query norm")
        let keyNorm = try wrap(layer.keyNorm, "key norm")
        let indexerQueryNorm = try wrap(layer.indexerQueryNorm, "indexer query norm")
        let indexerKeyNorm = try wrap(layer.indexerKeyNorm, "indexer key norm")
        let keys = self.keys[slot]
        let values = self.values[slot]
        let indexerKeys = self.indexerKeys[slot]
        let pooled = self.pooled[slot]
        guard d.headDim % 4 == 0, d.headDim / 4 >= d.rotaryDims / 2, d.headDim / 4 <= 1024 else {
            throw Qwen4ExpMetalDecoderError.unsupported("head size \(d.headDim)")
        }
        let prepare = try custom(
            Qwen4ExpMetalKernelSpecs.attentionPrepare,
            template: [
                ("T", t), ("H", .int(d.heads)), ("KVH", .int(d.kvHeads)), ("D", .int(d.headDim)),
                ("HALF", .int(d.rotaryDims / 2)), ("IDK", .int(d.indexerHeadDim)),
                ("CAP", .int(capacity)),
            ],
            inputs: [
                .buffer(queryGate), .buffer(keySource), .buffer(valueSource),
                .buffer(indexerKeySource), .buffer(queryNorm), .buffer(keyNorm),
                .buffer(try constants([layer.normEps, log2f(d.ropeBase)])),
                .value(.int32(0), .int32, count: 1, rank: 0),
            ],
            outputs: [scratch.queries, keys, values, indexerKeys],
            grid: ((d.heads + d.kvHeads) * d.headDim / 4, 1, 1), group: (d.headDim / 4, 1, 1))
        let preparePosition = prepare.values.firstIndex { $0.0 == 7 }!
        program.append { position in
            var prepare = prepare
            prepare.values[preparePosition].1 = .int32(Int32(position))
            return [prepare]
        }

        let attention = try attentionDispatches(
            scratch: scratch, queryGate: queryGate, keys: keys, values: values,
            indexerKeys: indexerKeys,
            pooled: pooled, indexerQuerySource: indexerQuerySource,
            indexerQueryNorm: indexerQueryNorm, indexerKeyNorm: indexerKeyNorm,
            normEps: layer.normEps)
        program.append { [unowned self] position in
            attention(position, &self.pooledCounts[slot])
        }

        try appendQmv(
            program, try wrap(layer.outProjection, "attention output projection"),
            rows: d.hidden, x: scratch.attentionGated, y: scratch.attended,
            inject: attentionInject(scratch))
        try appendMoEBlock(program, layer.mlp, scratch: scratch)
    }

    /// The attention of the token at a position into `scratch.attentionOut`, as
    /// ``Qwen4ExpAttention`` routes it: mlx's vector attention over every key (two passes
    /// from 1024 keys on large GPUs) while the keys fit the indexer budget, else QSA. QSA
    /// pools the blocks completed since the last token, scores them, selects the top blocks
    /// in the order of mlx's stable sort and attends to their keys and the token's own block.
    private func attentionDispatches(
        scratch: Scratch, queryGate: Qwen4ExpMetalSlice, keys: Qwen4ExpMetalSlice,
        values: Qwen4ExpMetalSlice,
        indexerKeys: Qwen4ExpMetalSlice, pooled: Qwen4ExpMetalSlice,
        indexerQuerySource: Qwen4ExpMetalSlice, indexerQueryNorm: Qwen4ExpMetalSlice,
        indexerKeyNorm: Qwen4ExpMetalSlice, normEps: Float
    ) throws -> (Int, inout Int) -> [Qwen4ExpMetalDispatch] {
        let d = dimensions
        let t = Qwen4ExpTemplateArgument.dtype(d.dtype)
        let gqa = d.heads / d.kvHeads
        let headStride = UInt64(capacity * d.headDim)
        let typeName = qwen4ExpMetalTypeName(d.dtype)
        let flags: [(Int, Qwen4ExpFunctionConstant)] = (20 ... 25).map { ($0, .bool(false)) }
        let strides: [(Int, Qwen4ExpMetalValue)] = [
            (0, .uint64(headStride)), (1, .uint64(UInt64(d.headDim))),
            (2, .uint64(headStride)), (3, .uint64(UInt64(d.headDim))),
        ]
        let scale = d.attentionScale

        // One pass: mlx's sdpa_vector as ``Qwen4ExpMetalKernelSpecs/attention``, a threadgroup
        // per query head.
        guard d.headDim == 256 else {
            throw Qwen4ExpMetalDecoderError.unsupported("head size \(d.headDim)")
        }
        let vector = try custom(
            Qwen4ExpMetalKernelSpecs.attention,
            template: [
                ("T", t), ("D", .int(d.headDim)), ("GQA", .int(gqa)), ("CAP", .int(capacity)),
            ],
            inputs: [
                .buffer(scratch.queries), .buffer(keys), .buffer(values), .buffer(queryGate),
                .buffer(try constants([scale])), .value(.int32(0), .int32, count: 1, rank: 0),
            ],
            outputs: [scratch.attentionGated], grid: (1024 * d.heads, 1, 1), group: (1024, 1, 1))
        let vectorCount = vector.values.firstIndex { $0.0 == 5 }!
        // The output gate after mlx's attention.
        let gateDispatch = try custom(
            Qwen4ExpMetalKernelSpecs.outputGate, template: [("T", t), ("D", .int(d.headDim))],
            inputs: [.buffer(scratch.attentionOut), .buffer(queryGate)],
            outputs: [scratch.attentionGated], grid: (d.queryDim, 1, 1), group: (256, 1, 1))

        // Two passes: mlx's block count for the architecture and the keys.
        let architecture = library.architecture
        func blockCount(_ n: Int) -> Int {
            let simds = gqa
            switch architecture {
            case "s":
                guard n > 1024 && simds > 4 else { return 64 }
                return n <= 8192 ? 128 : n <= 32768 ? 256 : n <= 65536 ? 512 : 1024
            case "d":
                if simds <= 2 && n > 8192 { return 256 }
                if simds >= 6 { return n >= 65536 ? 1024 : n >= 16384 ? 512 : 128 }
                return 128
            default:
                return simds >= 4 ? 64 : 32
            }
        }
        var twoPass = [Int: (Qwen4ExpMetalDispatch, Qwen4ExpMetalDispatch)]()
        func twoPassDispatches(_ blocks: Int) throws -> (
            Qwen4ExpMetalDispatch, Qwen4ExpMetalDispatch
        ) {
            if let pair = twoPass[blocks] { return pair }
            precondition(blocks <= Scratch.sdpaBlocks)
            var name = "sdpa_vector_2pass_1_\(typeName)_\(d.headDim)_\(d.headDim)"
            let constants = flags + [(26, Qwen4ExpFunctionConstant.int(Int32(blocks)))]
            if try library.pipeline(name, constants: constants).maxTotalThreadsPerThreadgroup
                < 32 * gqa, d.dtype == .bfloat16, d.headDim == 256
            {
                name += "_tk1"
            }
            var firstValues: [(Int, Qwen4ExpMetalValue)] = [(7, .int32(0))]
            firstValues += strides.map { ($0.0 + 8, $0.1) }
            firstValues.append((12, .float(scale)))
            let first = try mlx(
                name, constants: constants,
                buffers: [
                    scratch.queries, keys, values, scratch.sdpaPartials, scratch.sdpaSums,
                    scratch.sdpaMaxs,
                ],
                values: firstValues,
                grid: (d.kvHeads, 1, blocks), group: (32, gqa, 1), threadgroups: true)
            let second = try mlx(
                "sdpa_vector_2pass_2_\(typeName)_\(d.headDim)",
                buffers: [
                    scratch.sdpaPartials, scratch.sdpaSums, scratch.sdpaMaxs, scratch.attentionOut,
                ],
                values: [(4, .int32(Int32(blocks)))], grid: (d.heads, 1, 1), group: (1024, 1, 1),
                threadgroups: true)
            twoPass[blocks] = (first, second)
            return (first, second)
        }
        for n in [1024, 1025] where n <= d.indexerBudget {
            _ = try twoPassDispatches(blockCount(n))
        }
        let pairs = twoPass

        // QSA.
        let ratio = d.compressRatio
        let picks = d.blockTopK
        let indexerQueryNormDispatch = try rmsNorm(
            indexerQuerySource, into: scratch.indexerQueries, rows: d.indexerHeads,
            axis: d.indexerHeadDim, weight: indexerQueryNorm, eps: normEps)
        let indexerQueryRope = try rope(
            scratch.indexerQueries, rows: d.indexerHeads, headDim: d.indexerHeadDim, offset: 0,
            scale: 1)
        let maxBlocks = capacity / ratio
        let scores = try custom(
            Qwen4ExpKernelSpecs.qsaScores,
            template: [
                ("T", t), ("HQ", .int(d.indexerHeads)), ("S", .int(1)),
                ("DK", .int(d.indexerHeadDim)), ("R", .int(ratio)),
            ],
            inputs: [
                .buffer(scratch.indexerQueries), .buffer(pooled),
                .value(.int32s([0]), .int32, count: 1, rank: 1),
            ],
            outputs: [scratch.blockScores], grid: (32 * maxBlocks, 1, 1), group: (256, 1, 1))
        let topK = try custom(
            Qwen4ExpMetalKernelSpecs.blockTopK, template: [("KB", .int(picks))],
            inputs: [
                .buffer(scratch.blockScores), .value(.int32(0), .int32, count: 1, rank: 0),
            ],
            outputs: [scratch.top], grid: (1024, 1, 1), group: (1024, 1, 1))
        let qsaTemplate: [(String, Qwen4ExpTemplateArgument)] = [
            ("T", t), ("H", .int(d.heads)), ("KVH", .int(d.kvHeads)), ("D", .int(d.headDim)),
            ("R", .int(ratio)), ("KB", .int(picks)), ("CH", .int(Scratch.qsaChunk)),
            ("S", .int(1)),
        ]
        let chunks = ((picks + 1) * ratio + Scratch.qsaChunk - 1) / Scratch.qsaChunk
        let partials = try custom(
            Qwen4ExpKernelSpecs.qsaPartials, template: qsaTemplate,
            inputs: [
                .buffer(scratch.queries), .buffer(keys), .buffer(values), .buffer(scratch.top),
                .value(.int32s([0]), .int32, count: 1, rank: 1),
                .value(.floats([scale]), .float32, count: 1, rank: 1),
            ],
            outputs: [scratch.qsaMaxs, scratch.qsaSums, scratch.qsaPartials],
            grid: (32 * gqa * chunks, d.kvHeads, 1), group: (32 * gqa, 1, 1),
            shapes: ["k": [1, d.kvHeads, capacity, d.headDim]])
        let reduce = try custom(
            Qwen4ExpKernelSpecs.qsaReduce, template: qsaTemplate,
            inputs: [
                .buffer(scratch.qsaMaxs), .buffer(scratch.qsaSums), .buffer(scratch.qsaPartials),
            ],
            outputs: [scratch.attentionOut], grid: (d.headDim * d.heads, 1, 1),
            group: (d.headDim, 1, 1))
        let pool = try custom(
            Qwen4ExpMetalKernelSpecs.poolBlocks,
            template: [("T", t), ("DK", .int(d.indexerHeadDim)), ("R", .int(ratio))],
            inputs: [.buffer(indexerKeys)], outputs: [pooled],
            grid: (d.indexerHeadDim, 1, 1), group: (256, 1, 1))
        let poolNorm = try rmsNorm(
            pooled, into: pooled, rows: 1, axis: d.indexerHeadDim, weight: indexerKeyNorm,
            eps: normEps)
        let indexerRowBytes = d.indexerHeadDim * d.dtype.size
        let budget = d.indexerBudget

        return { [unowned self] position, pooledCount in
            let n = position + 1
            if n <= budget {
                if (architecture == "d" || architecture == "s") && n >= 1024
                    || (gqa > 1 && n >= 4096)
                {
                    guard let pair = pairs[blockCount(n)] else {
                        preconditionFailure(
                            "qwen4_exp metal decoder: no two-pass attention for \(n)")
                    }
                    var first = pair.0
                    first.values[0].1 = .int32(Int32(n))
                    return [first, pair.1, gateDispatch]
                }
                var vector = vector
                vector.values[vectorCount].1 = .int32(Int32(n))
                return [vector]
            }

            var dispatches = [Qwen4ExpMetalDispatch]()
            let blocks = n / ratio
            if blocks > pooledCount {
                // The blocks completed since the last pooling: their means, norms and RoPE
                // at their first token.
                let first = pooledCount
                let count = blocks - first
                var pool = pool
                pool.offsets[0] += first * ratio * indexerRowBytes
                pool.offsets[1] += first * indexerRowBytes
                pool.threads.width = count * d.indexerHeadDim
                pool.group.width = min(256, pool.threads.width)
                var norm = poolNorm
                norm.offsets[0] += first * indexerRowBytes
                norm.offsets[2] += first * indexerRowBytes
                norm.threads.width *= count
                let slot = pooled.slice(first * d.indexerHeadDim, count * d.indexerHeadDim)
                let rotation = try! self.rope(
                    slot, rows: count, headDim: d.indexerHeadDim, offset: first,
                    scale: Float(ratio), sequence: true)
                dispatches += [pool, norm, rotation]
                pooledCount = blocks
            }
            var queryRope = indexerQueryRope
            queryRope.values[0].1 = .int32(Int32(position))
            var scores = scores
            scores.values[0].1 = .int32s([Int32(position)])
            scores.threads.width = 32 * blocks
            var topK = topK
            topK.values[0].1 = .int32(Int32(blocks))
            var partials = partials
            partials.values[1].1 = .int32s([Int32(position)])
            dispatches += [
                indexerQueryNormDispatch, queryRope, scores, topK, partials, reduce, gateDispatch,
            ]
            return dispatches
        }
    }
}

// MARK: - Engine kernels

/// Kernels only the Metal decoder runs: the steps mlx does with copies and generic
/// elementwise and reduction kernels, written to give the same bits.
enum Qwen4ExpMetalKernelSpecs {
    /// A token's row of a 4-bit embedding (mlx's `affine_dequantize`), into each of `G`
    /// streams.
    static let embedToken = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_embed_token", inputNames: ["token", "w", "scales", "biases"],
        outputNames: ["hyper"],
        source: """
                uint word = thread_position_in_grid.x;
                long row = token[0];
                uint val = w[row * (D / 8) + word];
                long g = row * (D / GS) + (word * 8) / GS;
                T scale = scales[g];
                T bias = biases[g];
                for (int i = 0; i < 8; i++) {
                    uint8_t d = (val >> (4 * i)) & 0x0f;
                    T v = scale * d + bias;
                    for (int s = 0; s < G; s++) hyper[s * D + word * 8 + i] = v;
                }
            """)

    /// A depthwise conv of one output row: each channel's `K` taps `DIL` rows apart, summed in
    /// float in tap order and rounded once, as mlx's implicit GEMM conv sums them.
    static let depthwiseConv = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_depthwise_conv", inputNames: ["x", "w"], outputNames: ["y"],
        source: """
                uint c = thread_position_in_grid.x;
                float acc = 0.0f;
                for (int t = 0; t < K; t++) {
                    acc += static_cast<float>(x[t * DIL * C + c]) * static_cast<float>(w[c * K + t]);
                }
                y[c] = static_cast<T>(acc);
            """)

    /// The router and its top-k in one dispatch: each simdgroup computes one expert's logit
    /// with `qwen4_exp_router`'s arithmetic (lane `l` sums `k = l*4 + 128*j + i` in order of
    /// `j` then `i`, then the same shuffle tree), its loads issued up front; the last
    /// threadgroup to finish ranks all logits as `router_topk_norm` does (descending,
    /// unnormalized), then resets the counter for the next layer. `ROWS` simdgroups a
    /// threadgroup; `K` a multiple of 128.
    ///
    /// The threadgroups after the router's `RT` compute the shared expert's activation as
    /// `qwen4_exp_moe_experts_up` does, which needs only `x` too: a simdgroup per two rows of
    /// its gate and up projections into `act` after the `TOPK` routed experts' `I` values
    /// each, and one for the shared expert gate.
    static let routerTopK = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_router_topk",
        inputNames: [
            "x", "w", "shw", "shs", "shb", "suw", "sus", "sub", "sgw", "sgs", "sgb",
        ],
        outputNames: ["logits", "inds", "scores", "counter", "act", "shared_gate"],
        source: """
                constexpr int CH = K / 128;
                constexpr uint THREADS = ROWS * 32;
                constexpr uint RT = (E + ROWS - 1) / ROWS;
                uint lane = thread_index_in_simdgroup;
                uint t = thread_position_in_threadgroup.x;
                if (threadgroup_position_in_grid.x >= RT) {
                    constexpr int V = 16;
                    constexpr int BLOCK = V * 32;
                    constexpr int D = K;
                    int unit = (threadgroup_position_in_grid.x - RT) * ROWS + simdgroup_index_in_threadgroup;
                    if (unit > I / 2) return;
                    thread float x_thread[V];
                    if (unit == I / 2) {
                        float result = 0;
                        #pragma unroll
                        for (int k = 0; k < D; k += BLOCK) {
                            float sum = load_vector4_from<T, V>(x + k + lane * V, x_thread);
                            int g = (k + lane * V) / GS;
                            result += qdot4<V>(
                                (const device uint8_t*)sgw + (k + lane * V) / 2, x_thread, float(sgs[g]),
                                float(sgb[g]), sum);
                        }
                        result = simd_sum(result);
                        if (lane == 0) shared_gate[0] = static_cast<T>(result);
                        return;
                    }
                    int i = unit * 2;
                    long srow = long(i);
                    const device uint8_t* gw0 = (const device uint8_t*)shw + srow * (D / 2);
                    const device uint8_t* uw0 = (const device uint8_t*)suw + srow * (D / 2);
                    const device T* gs0 = shs + srow * (D / GS);
                    const device T* gb0 = shb + srow * (D / GS);
                    const device T* us0 = sus + srow * (D / GS);
                    const device T* ub0 = sub + srow * (D / GS);
                    constexpr int RW = D / 2;
                    constexpr int RG = D / GS;
                    float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
                    #pragma unroll
                    for (int k = 0; k < D; k += BLOCK) {
                        float sum = load_vector4_from<T, V>(x + k + lane * V, x_thread);
                        int g = (k + lane * V) / GS;
                        int o = (k + lane * V) / 2;
                        g0 += qdot4<V>(gw0 + o, x_thread, float(gs0[g]), float(gb0[g]), sum);
                        g1 += qdot4<V>(gw0 + RW + o, x_thread, float(gs0[RG + g]), float(gb0[RG + g]), sum);
                        u0 += qdot4<V>(uw0 + o, x_thread, float(us0[g]), float(ub0[g]), sum);
                        u1 += qdot4<V>(uw0 + RW + o, x_thread, float(us0[RG + g]), float(ub0[RG + g]), sum);
                    }
                    g0 = simd_sum(g0);
                    g1 = simd_sum(g1);
                    u0 = simd_sum(u0);
                    u1 = simd_sum(u1);
                    if (lane == 0) {
                        #pragma clang fp contract(off)
                        T a = static_cast<T>(g0);
                        T b = static_cast<T>(u0);
                        act[TOPK * I + i] = (a * mlx_sigmoid(a)) * b;
                        T c = static_cast<T>(g1);
                        T d = static_cast<T>(u1);
                        act[TOPK * I + i + 1] = (c * mlx_sigmoid(c)) * d;
                    }
                    return;
                }
                uint row = threadgroup_position_in_grid.x * ROWS + simdgroup_index_in_threadgroup;
                if (row < E) {
                    const device vec<T, 4>* wr = (const device vec<T, 4>*)(w + long(row) * K + lane * 4);
                    const device vec<T, 4>* xr = (const device vec<T, 4>*)(x + lane * 4);
                    vec<T, 4> wv[CH];
                    vec<T, 4> xv[CH];
                    #pragma unroll
                    for (int j = 0; j < CH; j++) {
                        wv[j] = wr[j * 32];
                        xv[j] = xr[j * 32];
                    }
                    float result = 0;
                    #pragma unroll
                    for (int j = 0; j < CH; j++) {
                        for (int i = 0; i < 4; i++) {
                            result += static_cast<float>(wv[j][i]) * static_cast<float>(xv[j][i]);
                        }
                    }
                    for (ushort sn = 16; sn >= 1; sn >>= 1) result += simd_shuffle_down(result, sn);
                    if (lane == 0) {
                        atomic_store_explicit(
                            (device atomic<float>*)(logits + row), result, memory_order_relaxed);
                    }
                }
                threadgroup bool last;
                threadgroup_barrier(mem_flags::mem_device);
                if (t == 0) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    uint arrived = atomic_fetch_add_explicit(
                        (device atomic_uint*)counter, 1u, memory_order_relaxed);
                    last = arrived == RT - 1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!last) return;
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

                // router_topk_norm's 64-bit key (monotone value, then the smaller index) as a
                // 32-bit monotone value with the index compared on a tie.
                threadgroup uint sk[E];
                threadgroup float top_v[TOPK];
                threadgroup float lg[E];
                for (uint e = t; e < E; e += THREADS) {
                    float v = atomic_load_explicit(
                        (device atomic<float>*)(logits + e), memory_order_relaxed);
                    lg[e] = v;
                    uint b = (v == 0.0f) ? 0u : as_type<uint>(v);
                    sk[e] = isnan(v) ? 0xFFFFFFFFu : (b ^ ((uint)(((int)b) >> 31) | 0x80000000u));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = t; e < E; e += THREADS) {
                    uint key = sk[e];
                    uint above = 0;
                    for (uint j = 0; j < E; j += 4) {
                        uint4 k4 = *(threadgroup const uint4*)(sk + j);
                        above += (k4.x > key || (k4.x == key && j < e)) ? 1u : 0u;
                        above += (k4.y > key || (k4.y == key && j + 1 < e)) ? 1u : 0u;
                        above += (k4.z > key || (k4.z == key && j + 2 < e)) ? 1u : 0u;
                        above += (k4.w > key || (k4.w == key && j + 3 < e)) ? 1u : 0u;
                    }
                    if (above < TOPK) {
                        top_v[above] = lg[e];
                        inds[above] = e;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0) {
                    for (int q = 0; q < TOPK; ++q) scores[q] = top_v[q];
                    atomic_store_explicit((device atomic_uint*)counter, 0u, memory_order_relaxed);
                }
            """, header: Qwen4ExpKernelSpecs.moeExpertsUp.header)

    /// mlx's `ArgMax` order (kernels/arg_reduce.metal): a NaN above everything, the first
    /// NaN first, else the larger value, the smaller index on a tie. A total order, so any
    /// reduction tree picks what mlx's one threadgroup picks.
    private static let argmaxHeader = """
        inline bool qwen4_exp_better(float cv, uint ci, float bv, uint bi) {
            if (isnan(cv)) return !isnan(bv) || ci < bi;
            if (isnan(bv)) return false;
            return cv > bv || (cv == bv && ci < bi);
        }
        inline void qwen4_exp_simd_best(thread float& v, thread uint& i) {
            for (ushort o = 16; o > 0; o /= 2) {
                float ov = simd_shuffle_down(v, o);
                uint oi = simd_shuffle_down(i, o);
                if (qwen4_exp_better(ov, oi, v, i)) { v = ov; i = oi; }
            }
        }
        """

    /// The best of each `CHUNK` values of `N`, a threadgroup of 256 threads a chunk.
    static let argmaxPartial = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_argmax_partial", inputNames: ["x"], outputNames: ["vals", "idxs"],
        source: """
                uint tid = thread_position_in_threadgroup.x;
                uint tg = threadgroup_position_in_grid.x;
                uint lane = thread_index_in_simdgroup;
                uint sg = simdgroup_index_in_threadgroup;
                threadgroup float tv[8];
                threadgroup uint ti[8];
                float v = -INFINITY;
                uint i = 0xFFFFFFFF;
                uint end = min(uint(N), (tg + 1) * CHUNK);
                for (uint k = tg * CHUNK + tid; k < end; k += 256) {
                    float xv = static_cast<float>(x[k]);
                    if (qwen4_exp_better(xv, k, v, i)) { v = xv; i = k; }
                }
                qwen4_exp_simd_best(v, i);
                if (lane == 0) { tv[sg] = v; ti[sg] = i; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    v = lane < 8 ? tv[lane] : -INFINITY;
                    i = lane < 8 ? ti[lane] : 0xFFFFFFFF;
                    qwen4_exp_simd_best(v, i);
                    if (lane == 0) { vals[tg] = v; idxs[tg] = i; }
                }
            """, header: argmaxHeader)

    /// The best of the `G` chunks' bests into the token, a threadgroup of 1024 threads.
    static let argmaxFinal = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_argmax_final", inputNames: ["vals", "idxs"], outputNames: ["token"],
        source: """
                uint tid = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg = simdgroup_index_in_threadgroup;
                threadgroup float tv[32];
                threadgroup uint ti[32];
                float v = -INFINITY;
                uint i = 0xFFFFFFFF;
                for (uint k = tid; k < G; k += 1024) {
                    if (qwen4_exp_better(vals[k], idxs[k], v, i)) { v = vals[k]; i = idxs[k]; }
                }
                qwen4_exp_simd_best(v, i);
                if (lane == 0) { tv[sg] = v; ti[sg] = i; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    v = tv[lane];
                    i = ti[lane];
                    qwen4_exp_simd_best(v, i);
                    if (lane == 0) token[0] = i == 0xFFFFFFFF ? 0 : int(i);
                }
            """, header: argmaxHeader)

    /// `qwen4_exp_hyper_connection_up_split` with `C` columns a threadgroup of 1024 threads:
    /// the gate once a threadgroup, then each simdgroup `C * G / 32` rows of one stream and
    /// consecutive columns, their loads first, with the same qdot, sigmoid product and sum
    /// over the streams in order per column.
    static let hyperConnectionUp = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_hyper_connection_up",
        inputNames: ["down", "normed", "w", "scales", "biases"], outputNames: ["mixed"],
        source: """
                constexpr int WORDS = LR / 8;
                constexpr int GROUPS = LR / GS;
                constexpr int V = 8;
                constexpr int R = C * G / 32;
                threadgroup T gate_tg[LR];
                threadgroup T products[C * G];
                uint tid = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg = simdgroup_index_in_threadgroup;
                int d0 = threadgroup_position_in_grid.x * C;
                for (int i = tid; i < LR; i += 1024) {
                    T t = down[i] / static_cast<T>(G);
                    gate_tg[i] = t * mlx_sigmoid(t);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                bool active = lane * V < LR;
                thread float x_thread[V];
                float sum = active ? load_vector4<T, V>(gate_tg + lane * V, x_thread) : 0.0f;
                int s = (sg * R) / C;
                int c0 = (sg * R) % C;
                #pragma unroll
                for (int j = 0; j < R; j++) {
                    int row = s * D + d0 + c0 + j;
                    float result = 0;
                    if (active) {
                        const device uint8_t* wl = (const device uint8_t*)(w + row * WORDS) + lane * 4;
                        int g = row * GROUPS + lane / (GS / V);
                        result = qdot4<V>(wl, x_thread, float(scales[g]), float(biases[g]), sum);
                    }
                    T up = static_cast<T>(simd_sum(result));
                    if (lane == 0) products[(c0 + j) * G + s] = mlx_sigmoid(up) * normed[row];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < C) {
                    T total = 0;
                    for (int i = 0; i < G; i++) {
                        T product = products[tid * G + i];
                        total = i == 0 ? product : static_cast<T>(total + product);
                    }
                    mixed[d0 + tid] = total * static_cast<T>(1.0f / G);
                }
            """, header: Qwen4ExpKernelSpecs.hyperConnectionUpSplit.header)

    /// `qwen4_exp_qmv` with `R` rows a simdgroup and `S` simdgroups a threadgroup: each row
    /// the same per-lane sum over the 512-value blocks in order, then the simd_sum. Rows past
    /// `N` reuse the last row's weights and are not stored.
    static let qmv = qmvSpec(injecting: false)
    /// ``qmv`` whose rows also go into the `G` streams `h` of `N` values as the split
    /// hyper-connection inject kernel rounds them, into `hyper`:
    /// h + y * (2 * sigmoid(inject / G)), per stream.
    static let qmvInject = qmvSpec(injecting: true)

    private static func qmvSpec(injecting: Bool) -> Qwen4ExpKernelSpec {
        let store =
            injecting
            ? """
                    // Lane s the stream s, every lane holding the row's sum.
                    if (lane < G && row <= last_row) {
                        #pragma clang fp contract(off)
                        T yv = static_cast<T>(result[row]);
                        if (lane == 0) y[out_row + row] = yv;
                        T scale = static_cast<T>(2) * mlx_sigmoid(inject[lane] / static_cast<T>(G));
                        int k = lane * N + out_row + row;
                        hyper[k] = static_cast<T>((h[k] + yv * scale));
                    }
            """
            : """
                    if (lane == 0 && row <= last_row) y[out_row + row] = static_cast<T>(result[row]);
            """
        return Qwen4ExpKernelSpec(
            name: injecting ? "qwen4_exp_metal_qmv_inject" : "qwen4_exp_metal_qmv",
            inputNames: ["w", "scales", "biases", "x"] + (injecting ? ["h", "inject"] : []),
            outputNames: ["y"] + (injecting ? ["hyper"] : []),
            source: """
                    constexpr int V = 16;
                    constexpr int BLOCK = V * 32;
                    constexpr int IN_W = K / 2;
                    constexpr int IN_G = K / GS;
                    uint lane = thread_index_in_simdgroup;
                    uint sg = simdgroup_index_in_threadgroup;
                    int out_row = (threadgroup_position_in_grid.x * S + sg) * R;
                    if (out_row >= N) return;
                    int last_row = min(R - 1, N - 1 - out_row);
                    const device uint8_t* ws = (const device uint8_t*)w + out_row * IN_W + lane * 8;
                    const device T* sl = scales + out_row * IN_G + lane / (GS / V);
                    const device T* bl = biases + out_row * IN_G + lane / (GS / V);
                    const device T* xl = x + lane * V;
                    thread float x_thread[V];
                    float result[R];
                    for (int row = 0; row < R; row++) result[row] = 0;
                    #pragma unroll
                    for (int k = 0; k < K; k += BLOCK) {
                        float sum = load_vector4_from<T, V>(xl, x_thread);
                        for (int row = 0; row < R; row++) {
                            int src = min(row, last_row);
                            result[row] += qdot4<V>(
                                ws + src * IN_W, x_thread, float(sl[src * IN_G]), float(bl[src * IN_G]),
                                sum);
                        }
                        ws += BLOCK / 2;
                        sl += BLOCK / GS;
                        bl += BLOCK / GS;
                        xl += BLOCK;
                    }
                    for (int row = 0; row < R; row++) {
                        result[row] = simd_sum(result[row]);
                \(store)
                    }
                """, header: Qwen4ExpKernelSpecs.qmv.header)
    }

    /// `qwen4_exp_moe_experts_down` for one token with `F` features a threadgroup and the
    /// combine and inject spread over the first simdgroup: lane `q` stores feature `q / G` of
    /// stream `q % G`, then `q + 32`, each value from the same operations as the kernel's
    /// single combining thread.
    static let expertsDown = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_experts_down",
        inputNames: Qwen4ExpKernelSpecs.moeExpertsDown.inputNames, outputNames: ["out"],
        source: """
                constexpr int V = 16;
                constexpr int BLOCK = V * 32;
                constexpr int RW = I / 2;
                constexpr int RG = I / GS;
                threadgroup T rows_tg[K + 1][F];
                uint lane = thread_index_in_simdgroup;
                int j = simdgroup_index_in_threadgroup;
                int f0 = threadgroup_position_in_grid.x * F;

                static_assert(F * G <= 32, "a lane per combined value");
                // The combine's loads first, so none waits behind the barrier.
                int q = lane;
                int qs = q % G;
                float lg[K];
                T sgate = 0, inj = 0, hy = 0;
                if (j == 0) {
                    for (int k = 0; k < K; k++) lg[k] = logits[k];
                    sgate = shared_gate[0];
                    if (q < F * G) {
                        inj = inject[qs];
                        hy = hyper[qs * D + f0 + q / G];
                    }
                }

                long row = j < K ? long(idx[j]) * D + f0 : long(f0);
                const device uint8_t* w = (const device uint8_t*)(j < K ? dw : sdw) + row * RW;
                const device T* sc = (j < K ? ds : sds) + row * RG;
                const device T* bi = (j < K ? db : sdb) + row * RG;
                float parts[F];
                for (int r = 0; r < F; r++) parts[r] = 0;
                thread float x_thread[V];
                #pragma unroll
                for (int k = 0; k < I; k += BLOCK) {
                    float sum = load_vector4_from<T, V>(act + j * I + k + lane * V, x_thread);
                    int g = (k + lane * V) / GS;
                    int o = (k + lane * V) / 2;
                    for (int r = 0; r < F; r++) {
                        parts[r] += qdot4<V>(
                            w + r * RW + o, x_thread, float(sc[r * RG + g]), float(bi[r * RG + g]), sum);
                    }
                }
                for (int r = 0; r < F; r++) {
                    float total = simd_sum(parts[r]);
                    if (lane == 0) rows_tg[j][r] = static_cast<T>(total);
                }
                // The softmax and the sigmoids before the barrier: they wait for no row.
                float e[K];
                float inv = 0;
                T sg_gate = 0, scale = 0;
                if (j == 0) {
                    float maxval = Limits<float>::finite_min;
                    for (int j = 0; j < K; j++) {
                        maxval = (maxval < lg[j]) ? lg[j] : maxval;
                    }
                    float lanes[K / 4];
                    for (int l = 0; l < K / 4; l++) {
                        float normalizer = 0;
                        for (int i = 0; i < 4; i++) {
                            e[4 * l + i] = fast::exp(lg[4 * l + i] - maxval);
                            normalizer += e[4 * l + i];
                        }
                        lanes[l] = normalizer;
                    }
                    float total = lanes[0];
                    for (int l = 1; l < K / 4; l++) total += lanes[l];
                    inv = 1 / total;
                    sg_gate = mlx_sigmoid(sgate);
                    {
                        #pragma clang fp contract(off)
                        scale = static_cast<T>(2) * mlx_sigmoid(inj / static_cast<T>(G));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (j != 0 || q >= F * G) return;

                int r = q / G;
                float acc = 0.0f;
                for (int j = 0; j < K; j++) {
                    #pragma clang fp contract(off)
                    acc += static_cast<float>(rows_tg[j][r]) * (e[j] * inv);
                }
                T gated = sg_gate * rows_tg[K][r];
                T y = static_cast<T>(acc) + gated;
                {
                    #pragma clang fp contract(off)
                    out[qs * D + f0 + r] = hy + y * scale;
                }
            """, header: Qwen4ExpKernelSpecs.moeExpertsDown.header)

    /// The step's token into the tokens the decoder produced, at the step's position.
    static let recordToken = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_record_token", inputNames: ["token", "pos"],
        outputNames: ["tokens"],
        source: """
                tokens[pos] = token[0];
            """)

    /// A PLE's n-gram history moves one token on and takes the step's token last.
    static let pleHistory = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_ple_history", inputNames: ["token"], outputNames: ["history"],
        source: """
                for (int i = 0; i < N - 1; i++) history[i] = history[i + 1];
                history[N - 1] = token[0];
            """)

    /// The PLE keys times the queries, each normed row times its norm weight first.
    static let pleProduct = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_ple_product", inputNames: ["k", "wk", "q", "wq"],
        outputNames: ["y"],
        source: """
                uint i = thread_position_in_grid.x;
                y[i] = Multiply()(Multiply()(k[i], wk[i]), Multiply()(q[i], wq[i]));
            """, header: qwen4ExpMLXOperations)

    /// The PLE gate of each stream from its sum, `sqrt(max(|s|, floor)) * sign(s)` with
    /// `s = sum / scale`, and the gated values: the sigmoid of the gate times the values.
    static let pleGate = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_ple_gate", inputNames: ["sums", "value", "scale", "floor"],
        outputNames: ["y"],
        source: """
                uint i = thread_position_in_grid.x;
                T sc = scale[0];
                T fl = floor[0];
                T s = Divide()(sums[i / D], sc);
                T gate = Multiply()(Sqrt()(Maximum()(Abs()(s), fl)), Sign()(s));
                y[i] = Multiply()(Sigmoid()(gate), value[i % D]);
            """, header: qwen4ExpMLXOperations)

    /// A normed row times its norm weight.
    static let pleScale = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_ple_scale", inputNames: ["x", "w"], outputNames: ["y"],
        source: """
                uint i = thread_position_in_grid.x;
                y[i] = Multiply()(x[i], w[i]);
            """, header: qwen4ExpMLXOperations)

    /// The PLE output, the gated values plus the SiLU of the conv, added to the streams; then
    /// each channel's conv state moves one row on.
    static let pleEpilogue = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_ple_epilogue", inputNames: ["conv", "gated"],
        outputNames: ["hyper", "state"],
        source: """
                uint c = thread_position_in_grid.x;
                T y = conv[c];
                hyper[c] = Add()(hyper[c], Add()(gated[c], Multiply()(y, Sigmoid()(y))));
                for (int r = 0; r + 1 < ROWS; r++) state[r * W + c] = state[(r + 1) * W + c];
            """, header: qwen4ExpMLXOperations)

    /// The token's queries and key before attention in one dispatch, a threadgroup of
    /// `D / 4` threads per head: query head `h < H` from the `2 * D` rows of its query and
    /// gate, then key head `h - H`. mlx's `rms_single_row` with the head's norm weight, then
    /// its forward `rope_single` of the first `2 * HALF` values at `pos` (scale 1, base
    /// `params[1]`), then the queries into `q` and the key with its values into the caches
    /// `[KVH, CAP, D]` at `pos`, and the indexer key into theirs `[CAP, IDK]`.
    static let attentionPrepare = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_attention_prepare",
        inputNames: ["qg", "k", "v", "ik", "qw", "kw", "params", "pos"],
        outputNames: ["q", "kc", "vc", "ic"],
        source: """
                constexpr int N_READS = 4;
                constexpr int THREADS = D / N_READS;
                threadgroup float local_inv_mean[1];
                threadgroup float local_sums[32];
                threadgroup T normed[D];
                uint h = threadgroup_position_in_grid.x;
                uint lid = thread_position_in_threadgroup.x;
                uint simd_lane_id = thread_index_in_simdgroup;
                uint simd_group_id = simdgroup_index_in_threadgroup;
                bool query = h < H;
                const device T* x = (query ? qg + h * 2 * D : k + (h - H) * D) + lid * N_READS;
                const device T* w = (query ? qw : kw) + lid * N_READS;
                float eps = params[0];

                float acc = 0;
                float thread_x[N_READS];
                for (int i = 0; i < N_READS; i++) {
                    thread_x[i] = x[i];
                    acc += thread_x[i] * thread_x[i];
                }
                acc = simd_sum(acc);
                if (simd_group_id == 0) {
                    local_sums[simd_lane_id] = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane_id == 0) {
                    local_sums[simd_group_id] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_group_id == 0) {
                    acc = simd_sum(local_sums[simd_lane_id]);
                    if (simd_lane_id == 0) {
                        local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = 0; i < N_READS; i++) {
                    normed[lid * N_READS + i] = w[i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lid < HALF) {
                    float L = 1.0f * static_cast<float>(pos);
                    float d = static_cast<float>(lid) / static_cast<float>(HALF);
                    // mlx's default.metallib is compiled with fast math: its exp2 is the fast
                    // one and the rotation compiles to these fused multiply-adds, which match it
                    // bit for bit over 14M values where the plain expressions differ in a few.
                    float inv_freq = metal::fast::exp2(-d * params[1]);
                    float theta = L * inv_freq;
                    float costheta = metal::fast::cos(theta);
                    float sintheta = metal::fast::sin(theta);
                    float x1 = static_cast<float>(normed[lid]);
                    float x2 = static_cast<float>(normed[lid + HALF]);
                    float rx1 = fma(x1, costheta, -(x2 * sintheta));
                    float rx2 = fma(x2, costheta, x1 * sintheta);
                    normed[lid] = static_cast<T>(rx1);
                    normed[lid + HALF] = static_cast<T>(rx2);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (query) {
                    for (int i = 0; i < N_READS; i++) {
                        q[h * D + lid * N_READS + i] = normed[lid * N_READS + i];
                    }
                    return;
                }
                int kh = h - H;
                long dst = (long(kh) * CAP + pos) * D + lid * N_READS;
                for (int i = 0; i < N_READS; i++) {
                    kc[dst + i] = normed[lid * N_READS + i];
                    vc[dst + i] = v[kh * D + lid * N_READS + i];
                }
                if (kh == 0) {
                    for (int i = lid; i < IDK; i += THREADS) ic[long(pos) * IDK + i] = ik[i];
                }
            """)

    /// The attention output times the sigmoid of its gate, the gate rows `D` after each
    /// head's queries: mlx's `Sigmoid` and `Multiply` on `T`.
    static let outputGate = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_output_gate", inputNames: ["attn", "gate"], outputNames: ["y"],
        source: """
                uint i = thread_position_in_grid.x;
                T g = gate[(i / D) * (2 * D) + D + i % D];
                y[i] = attn[i] * Qwen4ExpSigmoid()(g);
            """,
        header: """
            struct Qwen4ExpSigmoid {
              template <typename T>
              T operator()(T x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };

            """)

    /// mlx's one-pass `sdpa_vector` for one query of `D` values a head and the keys of a
    /// cache of `CAP` rows a head, `n` of them in use, then the output gate
    /// (``outputGate``) into `out`: the same scores, online softmax and combine, with mlx's
    /// fast-math arithmetic written out, each simdgroup's next key and value loaded while it
    /// scores the current ones, and the combine in two rounds of four values a thread.
    static let attention = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_attention",
        inputNames: ["queries", "keys", "values", "gate", "scale", "n"], outputNames: ["out"],
        source: """
                constexpr int BN = 32;
                constexpr int BD = 32;
                constexpr int QK = D / BD;
                static_assert(QK == 8, "two vectors of 4 a thread");
                threadgroup float outputs[4][BN * BD];
                threadgroup float max_scores[BN];
                threadgroup float sum_exp_scores[BN];
                uint sg = simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                int head = threadgroup_position_in_grid.x;
                int kv = head / GQA;
                int count = n;
                const device T* qp = queries + head * D + lane * QK;
                const device T* kp = keys + (long(kv) * CAP + sg) * D + lane * QK;
                const device T* vp = values + (long(kv) * CAP + sg) * D + lane * QK;
                T g = lane < QK ? gate[head * 2 * D + D + sg * QK + lane] : T(0);

                float q[QK], o[QK];
                for (int i = 0; i < QK; i++) {
                    q[i] = scale[0] * static_cast<float>(qp[i]);
                    o[i] = 0;
                }
                float max_score = Limits<float>::finite_min;
                float sum_exp_score = 0;
                vec<T, 4> k0, k1, v0, v1;
                if (int(sg) < count) {
                    k0 = *(const device vec<T, 4>*)(kp);
                    k1 = *(const device vec<T, 4>*)(kp + 4);
                    v0 = *(const device vec<T, 4>*)(vp);
                    v1 = *(const device vec<T, 4>*)(vp + 4);
                }
                for (int i = sg; i < count; i += BN) {
                    float k[QK], v[QK];
                    for (int j = 0; j < 4; j++) {
                        k[j] = k0[j];
                        k[j + 4] = k1[j];
                        v[j] = v0[j];
                        v[j + 4] = v1[j];
                    }
                    kp += BN * D;
                    vp += BN * D;
                    if (i + BN < count) {
                        k0 = *(const device vec<T, 4>*)(kp);
                        k1 = *(const device vec<T, 4>*)(kp + 4);
                        v0 = *(const device vec<T, 4>*)(vp);
                        v1 = *(const device vec<T, 4>*)(vp + 4);
                    }
                    // mlx's metallib is built with fast math: its sums contract to these fmas
                    // and its division is the fast one.
                    float score = 0;
                    for (int j = 0; j < QK; j++) score = fma(q[j], k[j], score);
                    score = simd_sum(score);
                    float new_max = max(max_score, score);
                    float factor = fast::exp(max_score - new_max);
                    float exp_score = fast::exp(score - new_max);
                    max_score = new_max;
                    sum_exp_score = fma(sum_exp_score, factor, exp_score);
                    for (int j = 0; j < QK; j++) {
                        #pragma clang fp contract(off)
                        o[j] = fma(exp_score, v[j], o[j] * factor);
                    }
                }

                if (lane == 0) {
                    max_scores[sg] = max_score;
                    sum_exp_scores[sg] = sum_exp_score;
                }
                for (int i = 0; i < 4; i++) outputs[i][lane * BD + sg] = o[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                max_score = max_scores[lane];
                float new_max = simd_max(max_score);
                float factor = fast::exp(max_score - new_max);
                float sum_exp = simd_sum(sum_exp_scores[lane] * factor);
                float mine = 0;
                for (int round = 0; round < 2; round++) {
                    if (round == 1) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int i = 0; i < 4; i++) outputs[i][lane * BD + sg] = o[4 + i];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    for (int i = 0; i < 4; i++) {
                        float r = simd_sum(outputs[i][sg * BD + lane] * factor);
                        if (int(lane) == round * 4 + i) mine = r;
                    }
                }
                // Lane i gates value sg * QK + i.
                if (int(lane) < QK) {
                    float r = sum_exp == 0 ? mine : fast::divide(mine, sum_exp);
                    T a = static_cast<T>(r);
                    out[head * D + sg * QK + lane] = a * Qwen4ExpSigmoid()(g);
                }
            """,
        header: outputGate.header)

    /// The mean of each block of `R` indexer keys as mlx takes it in float32: its column
    /// reduction sums the rows in this order, each from zero, then the mean scales the sum.
    static let poolBlocks = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_pool_blocks", inputNames: ["keys"], outputNames: ["pooled"],
        source: """
                uint i = thread_position_in_grid.x;
                const device T* kb = keys + long(i / DK) * R * DK + i % DK;
                float s = static_cast<float>(kb[0]) + 0.0f;
                for (int r = 1; r < R; r++) s = (static_cast<float>(kb[r * DK]) + 0.0f) + s;
                pooled[i] = static_cast<T>(s * (1.0f / float(R)));
            """)

    /// The `KB` blocks of highest score, in the order mlx's stable ascending sort leaves them
    /// at its end: by score, ties by index, one threadgroup. A radix select of the
    /// threshold, then a bitonic sort of the picks keyed by (score, index).
    static let blockTopK = Qwen4ExpKernelSpec(
        name: "qwen4_exp_metal_block_top_k", inputNames: ["scores", "blocks"],
        outputNames: ["top"],
        source: """
                uint tid = thread_position_in_threadgroup.x;
                uint threads = threads_per_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg = simdgroup_index_in_threadgroup;
                int n = blocks;
                threadgroup atomic_uint hist[256];
                threadgroup uint shared_prefix;
                threadgroup uint shared_want;
                threadgroup uint simd_totals[32];
                threadgroup atomic_uint picked;
                threadgroup ulong picks[KB];

                uint prefix = 0;
                uint mask = 0;
                uint want = KB;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    for (uint i = tid; i < 256; i += threads) {
                        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = tid; i < n; i += threads) {
                        uint key = qwen4_exp_score_key(scores[i]);
                        if ((key & mask) == prefix) {
                            atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u,
                                memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        uint above = 0;
                        int digit = 255;
                        for (; digit > 0; digit--) {
                            uint c = atomic_load_explicit(&hist[digit], memory_order_relaxed);
                            if (above + c >= want) break;
                            above += c;
                        }
                        shared_prefix = prefix | (uint(digit) << shift);
                        shared_want = want - above;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix = shared_prefix;
                    want = shared_want;
                    mask |= 255u << shift;
                }
                uint ties = atomic_load_explicit(&hist[prefix & 255u], memory_order_relaxed);

                // The threshold's ties of highest index: rank them by index, a contiguous
                // range of blocks per thread.
                int chunk = (n + int(threads) - 1) / int(threads);
                int begin = min(n, int(tid) * chunk);
                int end = min(n, begin + chunk);
                uint mine = 0;
                for (int i = begin; i < end; i++) mine += qwen4_exp_score_key(scores[i]) == prefix;
                uint before = simd_prefix_exclusive_sum(mine);
                if (lane == 31) simd_totals[sg] = before + mine;
                if (tid == 0) atomic_store_explicit(&picked, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint base = 0;
                for (uint s = 0; s < sg; s++) base += simd_totals[s];
                uint rank = base + before;
                for (int i = begin; i < end; i++) {
                    uint key = qwen4_exp_score_key(scores[i]);
                    bool take = key > prefix;
                    if (key == prefix) {
                        take = rank >= ties - want;
                        rank++;
                    }
                    if (take) {
                        uint slot = atomic_fetch_add_explicit(&picked, 1u, memory_order_relaxed);
                        picks[slot] = (ulong(key) << 32) | ulong(uint(i));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint k = 2; k <= KB; k <<= 1) {
                    for (uint j = k >> 1; j > 0; j >>= 1) {
                        for (uint i = tid; i < KB; i += threads) {
                            uint l = i ^ j;
                            if (l > i) {
                                ulong a = picks[i];
                                ulong b = picks[l];
                                if ((a > b) == ((i & k) == 0)) {
                                    picks[i] = b;
                                    picks[l] = a;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                for (uint i = tid; i < KB; i += threads) top[i] = uint(picks[i] & 0xffffffffu);
            """,
        header: """
            // A float's order as an unsigned key: zeros as one, every NaN above +inf, as
            // mlx's sort compares them.
            inline uint qwen4_exp_score_key(float f) {
              if (isnan(f)) return 0xffffffffu;
              uint u = f == 0.0f ? 0u : as_type<uint>(f);
              return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            }

            """)
}

extension Qwen4ExpMetalDecoder {
    /// The block top-k kernel alone on `scores`: the indices of the `picks` highest, in the
    /// order mlx's `argPartition` leaves them. For tests.
    static func blockTopK(_ scores: [Float], picks: Int) throws -> [UInt32] {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
            let input = device.qwen4ExpBuffer(.float32, scores.count),
            let output = device.qwen4ExpBuffer(.uint32, picks)
        else { throw Qwen4ExpMetalDecoderError.noDevice }
        input.store(MLXArray(scores))
        let pipeline = try Qwen4ExpMetalKernelCompiler(device: device).pipeline(
            Qwen4ExpMetalKernelSpecs.blockTopK, template: [("KB", .int(picks))],
            inputs: [input.input(), Qwen4ExpKernelInput(dtype: .int32, count: 1, rank: 0)],
            outputs: [.uint32])
        let commands = queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder(dispatchType: .serial)!
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input.buffer, offset: 0, index: 0)
        Qwen4ExpMetalValue.int32(Int32(scores.count)).set(encoder, at: 1)
        encoder.setBuffer(output.buffer, offset: 0, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: 1024, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        return output.load([picks]).asArray(UInt32.self)
    }
}
