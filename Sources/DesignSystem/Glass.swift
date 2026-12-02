import SwiftUI

/// Liquid Glass 表面：超薄材质 + 渐变高光 + 描边。
/// 不依赖 iOS 26 SDK 专有 API，iOS 18 起外观一致。
struct GlassSurface<S: InsettableShape>: View {
    let shape: S
    var tint: Double = 1

    var body: some View {
        ZStack {
            shape.fill(.ultraThinMaterial)

            shape.fill(
                LinearGradient(
                    colors: [
                        Color.white.opacity(0.16 * tint),
                        Color.white.opacity(0.05 * tint)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )
            )

            shape.fill(
                LinearGradient(
                    stops: [
                        .init(color: Color.white.opacity(0.15 * tint), location: 0.0),
                        .init(color: .clear, location: 0.42),
                        .init(color: .clear, location: 0.66),
                        .init(color: Color.white.opacity(0.07 * tint), location: 1.0)
                    ],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
            )

            shape.strokeBorder(
                LinearGradient(
                    colors: [
                        Color.white.opacity(0.34),
                        Color.white.opacity(0.10)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                ),
                lineWidth: 1
            )
        }
        .compositingGroup()
        .shadow(color: .black.opacity(0.45), radius: 18, x: 0, y: 10)
    }
}

extension View {
    func glass<S: InsettableShape>(_ shape: S, tint: Double = 1) -> some View {
        background(GlassSurface(shape: shape, tint: tint))
    }
}

struct PressableButtonStyle: ButtonStyle {
    var scale: CGFloat = 0.92

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? scale : 1)
            .animation(Theme.quick, value: configuration.isPressed)
    }
}

struct GlassIconButton: View {
    let systemName: String
    var size: CGFloat = 42
    var disabled: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 16.5, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: size, height: size)
                .glass(Circle())
        }
        .buttonStyle(PressableButtonStyle())
        .disabled(disabled)
        .opacity(disabled ? 0.32 : 1)
    }
}
