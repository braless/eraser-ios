import SwiftUI
import PhotosUI

struct HomeView: View {
    var onPick: (UIImage) -> Void

    @State private var pickerItem: PhotosPickerItem?
    @State private var showCamera = false
    @State private var isLoading = false
    @State private var appeared = false

    var body: some View {
        ZStack {
            background

            VStack(alignment: .leading, spacing: 0) {
                header
                    .padding(.top, 76)

                Spacer(minLength: 24)

                introCard

                Spacer(minLength: 24)

                actions
            }
            .padding(.horizontal, 22)
            .padding(.bottom, 30)
            .opacity(appeared ? 1 : 0)
            .offset(y: appeared ? 0 : 14)
        }
        .onAppear {
            withAnimation(.spring(response: 0.55, dampingFraction: 0.86).delay(0.05)) {
                appeared = true
            }
        }
        .onChange(of: pickerItem) { _, newValue in
            guard let newValue else { return }
            load(newValue)
        }
        .fullScreenCover(isPresented: $showCamera) {
            CameraPicker { image in
                showCamera = false
                if let image { onPick(image) }
            }
            .ignoresSafeArea()
        }
    }

    // MARK: - 背景

    private var background: some View {
        ZStack {
            Theme.bg
            RadialGradient(
                colors: [Theme.red.opacity(0.16), .clear],
                center: .init(x: 0.12, y: 0.02),
                startRadius: 0,
                endRadius: 420
            )
            RadialGradient(
                colors: [Theme.blue.opacity(0.14), .clear],
                center: .init(x: 0.95, y: 1.02),
                startRadius: 0,
                endRadius: 460
            )
        }
        .ignoresSafeArea()
    }

    // MARK: - 头部

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 9) {
                Image(systemName: "eraser.fill")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundStyle(.white)
                    .frame(width: 34, height: 34)
                    .background(Theme.red.gradient, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .shadow(color: Theme.red.opacity(0.55), radius: 12, y: 4)

                Text("ERASER")
                    .font(.system(size: 12, weight: .heavy))
                    .tracking(2.2)
                    .foregroundStyle(Theme.ink3)
            }

            Text("消除笔")
                .font(.system(size: 38, weight: .heavy))
                .tracking(-1.2)
                .foregroundStyle(Theme.ink)

            Text("涂抹，然后让它们消失。")
                .font(.system(size: 15))
                .foregroundStyle(Theme.ink3)
        }
    }

    // MARK: - 说明卡

    private var introCard: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "wand.and.sparkles")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(Theme.red)
                    .frame(width: 40, height: 40)
                    .background(Color.white.opacity(0.10), in: RoundedRectangle(cornerRadius: 13, style: .continuous))

                VStack(alignment: .leading, spacing: 2) {
                    Text("三步搞定")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(Theme.ink)
                    Text("选图 · 涂抹 · 消除")
                        .font(.system(size: 13))
                        .foregroundStyle(Theme.ink3)
                }

                Spacer()
            }

            VStack(spacing: 0) {
                stepRow(index: "1", title: "选择照片", detail: "从相册挑一张，或直接拍")
                Divider().overlay(Color.white.opacity(0.08)).padding(.leading, 34)
                stepRow(index: "2", title: "涂抹物体", detail: "手指划过要消失的部分")
                Divider().overlay(Color.white.opacity(0.08)).padding(.leading, 34)
                stepRow(index: "3", title: "一键消除", detail: "端侧模型补全，全程不上传")
            }
        }
        .padding(18)
        .glass(RoundedRectangle(cornerRadius: Theme.rCard, style: .continuous))
    }

    private func stepRow(index: String, title: String, detail: String) -> some View {
        HStack(spacing: 12) {
            Text(index)
                .font(.system(size: 11, weight: .heavy))
                .foregroundStyle(Theme.ink2)
                .frame(width: 22, height: 22)
                .background(Color.white.opacity(0.10), in: Circle())

            Text(title)
                .font(.system(size: 14.5, weight: .medium))
                .foregroundStyle(Theme.ink)

            Spacer(minLength: 8)

            Text(detail)
                .font(.system(size: 12.5))
                .foregroundStyle(Theme.ink3)
                .lineLimit(1)
        }
        .padding(.vertical, 11)
    }

    // MARK: - 操作

    private var actions: some View {
        VStack(spacing: 10) {
            PhotosPicker(selection: $pickerItem, matching: .images, photoLibrary: .shared()) {
                HStack(spacing: 8) {
                    if isLoading {
                        ProgressView()
                            .tint(.black)
                    } else {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 16.5, weight: .semibold))
                    }
                    Text(isLoading ? "载入中…" : "从相册选择")
                        .font(.system(size: 16.5, weight: .semibold))
                }
                .foregroundStyle(Color.black.opacity(0.92))
                .frame(maxWidth: .infinity)
                .frame(height: 56)
                .background(Color.white.opacity(0.95), in: Capsule())
                .shadow(color: .black.opacity(0.35), radius: 18, y: 8)
            }
            .buttonStyle(PressableButtonStyle(scale: 0.97))

            Button {
                Haptics.tap()
                showCamera = true
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "camera")
                        .font(.system(size: 16.5, weight: .semibold))
                    Text("拍摄")
                        .font(.system(size: 16.5, weight: .semibold))
                }
                .foregroundStyle(Theme.ink)
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .glass(Capsule())
            }
            .buttonStyle(PressableButtonStyle(scale: 0.97))
        }
    }

    // MARK: - 载入

    private func load(_ item: PhotosPickerItem) {
        Task { @MainActor in
            isLoading = true
            defer { isLoading = false }
            guard let data = try? await item.loadTransferable(type: Data.self),
                  let image = UIImage(data: data) else {
                Haptics.error()
                return
            }
            pickerItem = nil
            onPick(image)
        }
    }
}
