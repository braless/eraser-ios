import CoreML
import Foundation
import Observation
import ZIPFoundation

@MainActor
@Observable
final class ModelStore {
    struct Spec: Identifiable, Hashable {
        let id: String
        let name: String
        let detail: String
        let bytes: Int64
        let remoteURL: URL
    }

    enum Phase: Equatable {
        case idle
        case downloading(Double)
        case installing
        case ready
        case failed(String)
    }

    /// 模型不随包分发，放 GitHub Release，按需下载。
    /// MI-GAN 只有 256 / 512 两档权重，512 细节更好，作为默认。
    static let specs: [Spec] = [
        Spec(
            id: "migan512",
            name: "高清模型",
            detail: "MI-GAN 512 · 细节更完整",
            bytes: 11_380_000,
            remoteURL: URL(string: "https://github.com/braless/eraser-ios/releases/download/models-v1/migan-512-fp16.zip")!
        ),
        Spec(
            id: "migan256",
            name: "标准模型",
            detail: "MI-GAN 256 · 更快、占用更小",
            bytes: 10_630_000,
            remoteURL: URL(string: "https://github.com/braless/eraser-ios/releases/download/models-v1/migan-256-fp16.zip")!
        )
    ]

    private static let selectedKey = "eraser.selectedModel"

    private(set) var installed: Set<String> = []
    private(set) var phases: [String: Phase] = [:]
    private(set) var activeDownload: String?

    /// 当前使用的模型，选择结果持久化
    var selectedID: String {
        didSet { UserDefaults.standard.set(selectedID, forKey: Self.selectedKey) }
    }

    private let root: URL

    init() {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        root = base.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let stored = UserDefaults.standard.string(forKey: Self.selectedKey)
        selectedID = (stored.flatMap { id in Self.specs.contains { $0.id == id } ? id : nil })
            ?? Self.specs[0].id

        refresh()
    }

    // MARK: - 查询

    func phase(for id: String) -> Phase {
        if let phase = phases[id] { return phase }
        return installed.contains(id) ? .ready : .idle
    }

    func modelURL(for id: String) -> URL? {
        let dir = root.appendingPathComponent(id, isDirectory: true)
        let compiled = dir.appendingPathComponent("model.mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) { return compiled }
        let package = dir.appendingPathComponent("model.mlpackage")
        if FileManager.default.fileExists(atPath: package.path) { return package }
        return nil
    }

    func refresh() {
        var found: Set<String> = []
        for spec in Self.specs where modelURL(for: spec.id) != nil {
            found.insert(spec.id)
            phases[spec.id] = .ready
        }
        installed = found
    }

    /// 删掉已安装的模型，用于重新下载（文件损坏、想换档位、腾空间）。
    func delete(_ id: String) {
        let dir = root.appendingPathComponent(id, isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        installed.remove(id)
        phases[id] = .idle
        Haptics.tap()
    }

    // MARK: - 安装

    @discardableResult
    func ensure(_ id: String) async throws -> URL {
        if let url = modelURL(for: id) { return url }
        guard let spec = Self.specs.first(where: { $0.id == id }) else {
            throw InpaintError.modelNotInstalled
        }
        try await install(spec)
        guard let url = modelURL(for: id) else {
            throw InpaintError.modelNotInstalled
        }
        return url
    }

    func install(_ spec: Spec) async throws {
        guard activeDownload == nil else { return }

        activeDownload = spec.id
        phases[spec.id] = .downloading(0)
        defer { activeDownload = nil }

        let dir = root.appendingPathComponent(spec.id, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let zipURL = dir.appendingPathComponent("model.zip")
        try? FileManager.default.removeItem(at: zipURL)

        do {
            try await download(spec, to: zipURL)

            phases[spec.id] = .installing

            let extract = dir.appendingPathComponent("extract", isDirectory: true)
            try? FileManager.default.removeItem(at: extract)
            try FileManager.default.createDirectory(at: extract, withIntermediateDirectories: true)
            try FileManager.default.unzipItem(at: zipURL, to: extract)

            guard let found = Self.findModel(in: extract) else {
                throw InpaintError.badModel("压缩包内没有模型文件")
            }

            let target = dir.appendingPathComponent("model.mlmodelc")
            try? FileManager.default.removeItem(at: target)

            if found.pathExtension == "mlmodelc" {
                try FileManager.default.moveItem(at: found, to: target)
            } else {
                let compiled = try await MLModel.compileModel(at: found)
                try FileManager.default.moveItem(at: compiled, to: target)
            }

            try? FileManager.default.removeItem(at: extract)
            try? FileManager.default.removeItem(at: zipURL)

            installed.insert(spec.id)
            phases[spec.id] = .ready
        } catch {
            phases[spec.id] = .failed(error.localizedDescription)
            throw error
        }
    }

    private func download(_ spec: Spec, to destination: URL) async throws {
        let delegate = DownloadDelegate(destination: destination)
        let session = URLSession(configuration: .default, delegate: delegate, delegateQueue: nil)
        delegate.session = session

        delegate.onProgress = { [weak self] value in
            Task { @MainActor in
                self?.phases[spec.id] = .downloading(value)
            }
        }

        do {
            _ = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<URL, Error>) in
                delegate.onFinish = { result in
                    continuation.resume(with: result)
                }
                session.downloadTask(with: URLRequest(url: spec.remoteURL)).resume()
            }
            session.finishTasksAndInvalidate()
        } catch {
            session.invalidateAndCancel()
            throw error
        }
    }

    // MARK: - 工具

    private static func findModel(in directory: URL) -> URL? {
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey]
        ) else { return nil }

        for case let url as URL in enumerator {
            let ext = url.pathExtension
            if ext == "mlmodelc" || ext == "mlpackage" {
                return url
            }
        }
        return nil
    }

    static func sizeText(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}

private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate {
    private let destination: URL
    private var finished = false

    var session: URLSession?
    var onProgress: ((Double) -> Void)?
    var onFinish: ((Result<URL, Error>) -> Void)?

    init(destination: URL) {
        self.destination = destination
    }

    private func finish(_ result: Result<URL, Error>) {
        guard !finished else { return }
        finished = true
        onFinish?(result)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        guard totalBytesExpectedToWrite > 0 else { return }
        onProgress?(Double(totalBytesWritten) / Double(totalBytesExpectedToWrite))
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        do {
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.moveItem(at: location, to: destination)
            finish(.success(destination))
        } catch {
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            finish(.failure(error))
        }
    }
}
