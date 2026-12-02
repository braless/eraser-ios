import SwiftUI

struct ModelDownloadSheet: View {
    @Environment(ModelStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @State private var selected: String = ModelStore.specs[0].id
    @State private var errorText: String?

    var body: some View {
        VStack(spacing: 0) {
            Capsule()
                .fill(Color.white.opacity(0.25))
                .frame(width: 38, height: 5)
                .padding(.top, 10)
                .padding(.bottom, 20)

            VStack(alignment: .leading, spacing: 6) {
                Text("选择消除模型")
                    .font(.system(size: 21, weight: .bold))
                    .foregroundStyle(Theme.ink)

                Text("模型不随 App 打包，下载后离线可用，照片全程不上传。")
                    .font(.system(size: 13))
                    .foregroundStyle(Theme.ink3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 4)
            .padding(.bottom, 18)

            VStack(spacing: 10) {
                ForEach(ModelStore.specs) { spec in
                    card(spec)
                }
            }

            if let errorText {
                Text(errorText)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, 10)
                    .padding(.horizontal, 4)
            }

            Spacer(minLength: 14)

            footer
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 26)
        .onAppear { selected = store.selectedID }
    }

    // MARK: - 卡片

    private func card(_ spec: ModelStore.Spec) -> some View {
        let isSelected = selected == spec.id
        let phase = store.phase(for: spec.id)
        let isPrimary = spec.id == ModelStore.specs[0].id

        return Button {
            Haptics.select()
            selected = spec.id
            store.selectedID = spec.id
        } label: {
            VStack(spacing: 10) {
                HStack(spacing: 13) {
                    Image(systemName: isPrimary ? "sparkles" : "cube.transparent")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(.white)
                        .frame(width: 44, height: 44)
                        .background(
                            Color.white.opacity(0.10),
                            in: RoundedRectangle(cornerRadius: 13, style: .continuous)
                        )

                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 7) {
                            Text(spec.name)
                                .font(.system(size: 15, weight: .semibold))
                                .foregroundStyle(Theme.ink)

                            if isPrimary {
                                Text("推荐")
                                    .font(.system(size: 9.5, weight: .bold))
                                    .foregroundStyle(.white)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Theme.red, in: RoundedRectangle(cornerRadius: 5))
                            }
                        }

                        Text("\(spec.detail) · \(ModelStore.sizeText(spec.bytes))")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Theme.ink3)
                            .lineLimit(1)
                    }

                    Spacer(minLength: 6)

                    trailing(phase: phase, isSelected: isSelected)
                }

                if case .downloading(let value) = phase {
                    ProgressView(value: value)
                        .tint(Theme.red)
                        .progressViewStyle(.linear)
                }
            }
            .padding(14)
            .background(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .fill(isSelected ? Theme.red.opacity(0.12) : Color.white.opacity(0.055))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .strokeBorder(
                        isSelected ? Theme.red.opacity(0.65) : Color.white.opacity(0.10),
                        lineWidth: 1
                    )
            )
        }
        .buttonStyle(PressableButtonStyle(scale: 0.985))
    }

    @ViewBuilder
    private func trailing(phase: ModelStore.Phase, isSelected: Bool) -> some View {
        switch phase {
        case .ready:
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 21))
                .foregroundStyle(Theme.red)
        case .downloading(let value):
            Text("\(Int(value * 100))%")
                .font(.system(size: 12, weight: .semibold))
                .monospacedDigit()
                .foregroundStyle(Theme.ink2)
        case .installing:
            ProgressView().tint(.white)
        case .idle, .failed:
            ZStack {
                Circle()
                    .strokeBorder(
                        isSelected ? Theme.red : Color.white.opacity(0.30),
                        lineWidth: 1.6
                    )
                    .background(Circle().fill(isSelected ? Theme.red : .clear))
                    .frame(width: 22, height: 22)

                if isSelected {
                    Image(systemName: "checkmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(.white)
                }
            }
        }
    }

    // MARK: - 底部

    private var footer: some View {
        VStack(spacing: 14) {
            HStack(spacing: 7) {
                Image(systemName: "wifi")
                    .font(.system(size: 11, weight: .semibold))
                Text("建议在 Wi-Fi 下下载 · 支持断点续传")
                    .font(.system(size: 12))
            }
            .foregroundStyle(Theme.ink3)

            Button(action: start) {
                Text(buttonTitle)
                    .font(.system(size: 16.5, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 54)
                    .background(Theme.red, in: Capsule())
                    .shadow(color: Theme.red.opacity(0.55), radius: 18, y: 8)
            }
            .buttonStyle(PressableButtonStyle(scale: 0.975))
            .disabled(isBusy)
            .opacity(isBusy ? 0.65 : 1)

            if isInstalled {
                HStack(spacing: 22) {
                    Button(action: reinstall) {
                        Label("重新下载", systemImage: "arrow.clockwise")
                    }
                    Button(action: removeModel) {
                        Label("删除模型", systemImage: "trash")
                    }
                }
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Theme.ink2)
                .disabled(isBusy)
                .opacity(isBusy ? 0.4 : 1)
            }
        }
    }

    private var isInstalled: Bool {
        guard let spec = selectedSpec else { return false }
        return store.phase(for: spec.id) == .ready
    }

    /// 重新下载：先删掉现有文件再走一遍完整流程，顺便能修好损坏的模型。
    private func reinstall() {
        guard let spec = selectedSpec else { return }
        Haptics.tap()
        errorText = nil
        store.delete(spec.id)

        Task {
            do {
                try await store.install(spec)
                Haptics.success()
                dismiss()
            } catch {
                errorText = error.localizedDescription
                Haptics.error()
            }
        }
    }

    private func removeModel() {
        guard let spec = selectedSpec else { return }
        errorText = nil
        store.delete(spec.id)
    }

    private var selectedSpec: ModelStore.Spec? {
        ModelStore.specs.first { $0.id == selected }
    }

    private var isBusy: Bool {
        guard let spec = selectedSpec else { return false }
        switch store.phase(for: spec.id) {
        case .downloading, .installing: return true
        default: return false
        }
    }

    private var buttonTitle: String {
        guard let spec = selectedSpec else { return "下载" }
        switch store.phase(for: spec.id) {
        case .ready: return "已就绪，开始消除"
        case .downloading(let value): return "下载中 \(Int(value * 100))%"
        case .installing: return "正在安装…"
        default: return "下载并开始消除"
        }
    }

    private func start() {
        guard let spec = selectedSpec else { return }

        if store.phase(for: spec.id) == .ready {
            dismiss()
            return
        }

        Haptics.tap()
        errorText = nil

        Task {
            do {
                try await store.install(spec)
                Haptics.success()
                dismiss()
            } catch {
                errorText = error.localizedDescription
                Haptics.error()
            }
        }
    }
}
