import SwiftUI
import UIKit

struct EditorView: View {
    let image: UIImage

    @Environment(\.dismiss) private var dismiss
    @Environment(ModelStore.self) private var store

    @State private var strokes: [MaskStroke] = []
    @State private var brush: CGFloat = 0.34
    @State private var result: UIImage?
    @State private var showResult = false
    @State private var isWorking = false
    @State private var progress: Double = 0
    @State private var showModels = false
    @State private var comparing = false
    @State private var toastText: String?
    @State private var toastTask: Task<Void, Never>?
    @State private var didPromptModel = false

    private var displayedImage: UIImage {
        if showResult, !comparing, let result { return result }
        return image
    }

    var body: some View {
        GeometryReader { geo in
            let fit = image.size.aspectFit(in: geo.size)

            ZStack {
                Color.black.ignoresSafeArea()

                Image(uiImage: displayedImage)
                    .resizable()
                    .frame(width: fit.width, height: fit.height)
                    .position(x: geo.size.width / 2, y: geo.size.height / 2)
                    .contentShape(Rectangle())
                    .onLongPressGesture(minimumDuration: 0.12, maximumDistance: 40) {
                    } onPressingChanged: { pressing in
                        guard showResult else { return }
                        withAnimation(.easeOut(duration: 0.16)) {
                            comparing = pressing
                        }
                    }

                if !showResult {
                    MaskCanvasView(strokes: $strokes, brush: brush)
                        .frame(width: fit.width, height: fit.height)
                        .position(x: geo.size.width / 2, y: geo.size.height / 2)
                }

                // 顶部/底部压暗，保证玻璃控件上的白字可读
                VStack(spacing: 0) {
                    LinearGradient(colors: [.black.opacity(0.55), .clear],
                                   startPoint: .top, endPoint: .bottom)
                        .frame(height: 190)
                    Spacer(minLength: 0)
                    LinearGradient(colors: [.clear, .black.opacity(0.7)],
                                   startPoint: .top, endPoint: .bottom)
                        .frame(height: 280)
                }
                .ignoresSafeArea()
                .allowsHitTesting(false)

                topBar
                    .padding(.horizontal, 16)
                    .padding(.top, 58)
                    .frame(maxHeight: .infinity, alignment: .top)

                if !showResult && !strokes.isEmpty && !isWorking {
                    Text("涂抹已完成，点「消除」")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(Color.white.opacity(0.7))
                        .shadow(color: .black.opacity(0.6), radius: 8)
                        .frame(maxHeight: .infinity, alignment: .bottom)
                        .padding(.bottom, 190)
                        .allowsHitTesting(false)
                        .transition(.opacity)
                }

                if showResult {
                    Text(comparing ? "原图" : "长按画面查看原图")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(Color.white.opacity(0.85))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(Color.black.opacity(0.4), in: Capsule())
                        .overlay(Capsule().strokeBorder(Color.white.opacity(0.14), lineWidth: 1))
                        .frame(maxHeight: .infinity, alignment: .top)
                        .padding(.top, 112)
                        .allowsHitTesting(false)
                }

                bottomBar
                    .padding(.horizontal, 12)
                    .padding(.bottom, 22)
                    .frame(maxHeight: .infinity, alignment: .bottom)

                if isWorking {
                    processingOverlay
                }

                if let toastText {
                    toastView(toastText)
                }
            }
        }
        .background(Color.black)
        .onAppear(perform: promptModelIfNeeded)
        .sheet(isPresented: $showModels) {
            ModelDownloadSheet()
                .presentationDetents([.height(520)])
                .presentationDragIndicator(.hidden)
                .presentationBackground(.ultraThinMaterial)
        }
    }

    // MARK: - 顶栏

    private var topBar: some View {
        HStack(spacing: 10) {
            GlassIconButton(systemName: "chevron.left") { dismiss() }

            Spacer()

            if !showResult {
                GlassIconButton(systemName: "arrow.uturn.backward", disabled: strokes.isEmpty) {
                    Haptics.tap()
                    if !strokes.isEmpty { strokes.removeLast() }
                }
                GlassIconButton(systemName: "trash", disabled: strokes.isEmpty) {
                    Haptics.tap()
                    strokes.removeAll()
                }
            }
        }
    }

    // MARK: - 底栏

    private var bottomBar: some View {
        VStack(spacing: 14) {
            if !showResult {
                brushRow
            }
            actionRow
        }
        .padding(16)
        .glass(RoundedRectangle(cornerRadius: Theme.rPanel, style: .continuous))
    }

    private var brushRow: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(Color.white.opacity(0.45))
                .frame(width: 5, height: 5)

            Circle()
                .strokeBorder(Color.white.opacity(0.75), lineWidth: 1.5)
                .frame(width: 27, height: 27)
                .overlay(
                    Circle()
                        .fill(.white)
                        .frame(width: 5 + brush * 15, height: 5 + brush * 15)
                )

            Slider(value: $brush, in: 0.08...1.0)
                .tint(.white)

            Circle()
                .strokeBorder(Color.white.opacity(0.45), lineWidth: 1.5)
                .frame(width: 17, height: 17)
        }
    }

    private var actionRow: some View {
        HStack(spacing: 8) {
            if showResult {
                actionButton("重做", icon: "arrow.uturn.backward") {
                    withAnimation(Theme.spring) {
                        showResult = false
                        result = nil
                    }
                }
                actionButton("保存到相册", icon: "square.and.arrow.down", primary: true) {
                    save()
                }
            } else {
                actionButton("模型", icon: "shippingbox") {
                    showModels = true
                }
                actionButton("消除", icon: "wand.and.sparkles", primary: true) {
                    erase()
                }
            }
        }
    }

    private func actionButton(
        _ title: String,
        icon: String,
        primary: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 15, weight: .semibold))
                Text(title)
                    .font(.system(size: 15, weight: .semibold))
            }
            .foregroundStyle(primary ? Color.white : Theme.ink)
            .padding(.horizontal, primary ? 0 : 18)
            .frame(maxWidth: primary ? .infinity : nil)
            .frame(height: 50)
            .background {
                if primary {
                    Capsule()
                        .fill(Theme.red)
                        .shadow(color: Theme.red.opacity(0.55), radius: 16, y: 6)
                } else {
                    Capsule()
                        .fill(Color.white.opacity(0.09))
                        .overlay(Capsule().strokeBorder(Color.white.opacity(0.10), lineWidth: 1))
                }
            }
        }
        .buttonStyle(PressableButtonStyle(scale: 0.96))
    }

    // MARK: - 处理中

    private var processingOverlay: some View {
        ZStack {
            Color.black.opacity(0.35).ignoresSafeArea()

            VStack(spacing: 18) {
                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.12), lineWidth: 7)
                    Circle()
                        .trim(from: 0, to: max(progress, 0.02))
                        .stroke(Theme.red, style: StrokeStyle(lineWidth: 7, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .shadow(color: Theme.red.opacity(0.7), radius: 8)
                    Text("\(Int(progress * 100))%")
                        .font(.system(size: 22, weight: .bold))
                        .monospacedDigit()
                        .foregroundStyle(Theme.ink)
                }
                .frame(width: 108, height: 108)

                VStack(spacing: 4) {
                    Text("正在消除…")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(Theme.ink)
                    Text("端侧推理 · 照片不出本机")
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.ink3)
                }
            }
            .padding(28)
            .glass(RoundedRectangle(cornerRadius: 28, style: .continuous))
        }
        .transition(.opacity)
    }

    // MARK: - Toast

    private func toastView(_ text: String) -> some View {
        VStack {
            Spacer()
            Text(text)
                .font(.system(size: 13.5, weight: .medium))
                .foregroundStyle(Color.black.opacity(0.9))
                .padding(.horizontal, 20)
                .padding(.vertical, 11)
                .background(Color.white.opacity(0.94), in: Capsule())
                .shadow(color: .black.opacity(0.4), radius: 16, y: 6)
                .padding(.bottom, 130)
        }
        .allowsHitTesting(false)
        .transition(.opacity.combined(with: .move(edge: .bottom)))
    }

    // MARK: - 行为

    private func promptModelIfNeeded() {
        guard !didPromptModel else { return }
        didPromptModel = true
        guard !store.installed.contains(store.selectedID) else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) {
            showModels = true
        }
    }

    private func showToast(_ text: String) {
        toastTask?.cancel()
        withAnimation(Theme.quick) { toastText = text }
        toastTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_900_000_000)
            guard !Task.isCancelled else { return }
            withAnimation(Theme.quick) { toastText = nil }
        }
    }

    private func save() {
        guard let result else { return }
        UIImageWriteToSavedPhotosAlbum(result, nil, nil, nil)
        Haptics.success()
        showToast("已存入相册")
    }

    private func erase() {
        guard !strokes.isEmpty else {
            showToast("先涂抹要消除的区域")
            return
        }
        guard !isWorking else { return }
        guard let cgImage = ImageUtils.normalizedCGImage(from: image) else {
            showToast("图片读取失败")
            return
        }

        let snapshot = strokes
        Haptics.tap()
        withAnimation(Theme.quick) {
            isWorking = true
            progress = 0.04
        }
        pumpProgress()

        Task {
            do {
                let modelURL = try await store.ensure(store.selectedID)
                await MainActor.run { progress = max(progress, 0.3) }
                try await runPipeline(modelURL: modelURL, source: cgImage, strokes: snapshot)
            } catch {
                await MainActor.run {
                    withAnimation(Theme.quick) { isWorking = false }
                    showToast(error.localizedDescription)
                    Haptics.error()
                }
            }
        }
    }

    private func pumpProgress() {
        Task { @MainActor in
            while isWorking && progress < 0.86 {
                try? await Task.sleep(nanoseconds: 130_000_000)
                guard isWorking else { break }
                progress = min(0.86, progress + 0.04)
            }
        }
    }

    private func runPipeline(modelURL: URL, source: CGImage, strokes: [MaskStroke]) async throws {
        let size = CGSize(width: source.width, height: source.height)

        let output: CGImage = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    guard let mask = MaskRasterizer.rasterize(strokes: strokes, size: size) else {
                        throw InpaintError.emptyMask
                    }
                    let engine = try CoreMLInpainter(modelURL: modelURL)
                    let pipeline = InpaintPipeline(engine: engine)
                    let image = try pipeline.run(image: source, mask: mask)
                    continuation.resume(returning: image)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }

        await MainActor.run {
            progress = 1
            result = UIImage(cgImage: output)
            withAnimation(Theme.spring) {
                showResult = true
                isWorking = false
            }
            Haptics.success()
        }
    }
}
