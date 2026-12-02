import SwiftUI

/// 涂抹层。用 Canvas 实时绘制软边红色遮罩，撤销栈保留的是矢量笔画而不是位图。
struct MaskCanvasView: View {
    @Binding var strokes: [MaskStroke]
    var brush: CGFloat
    var enabled: Bool = true

    @State private var current: MaskStroke?

    var body: some View {
        GeometryReader { geo in
            let size = geo.size
            Canvas { context, canvasSize in
                var all = strokes
                if let current { all.append(current) }
                for stroke in all {
                    draw(stroke, in: context, size: canvasSize)
                }
            }
            .contentShape(Rectangle())
            .gesture(dragGesture(in: size), including: enabled ? .all : .none)
        }
    }

    private func draw(_ stroke: MaskStroke, in context: GraphicsContext, size: CGSize) {
        let radius = stroke.radius * min(size.width, size.height)
        guard radius > 0.5 else { return }

        let shading = Gradient(stops: [
            .init(color: Theme.red.opacity(0.62), location: 0.00),
            .init(color: Theme.red.opacity(0.52), location: 0.62),
            .init(color: Theme.red.opacity(0.18), location: 0.88),
            .init(color: Theme.red.opacity(0.00), location: 1.00)
        ])

        for point in stroke.points {
            let center = CGPoint(x: point.x * size.width, y: point.y * size.height)
            let rect = CGRect(
                x: center.x - radius,
                y: center.y - radius,
                width: radius * 2,
                height: radius * 2
            )
            context.fill(
                Path(ellipseIn: rect),
                with: .radialGradient(
                    shading,
                    center: center,
                    startRadius: 0,
                    endRadius: radius
                )
            )
        }
    }

    private func dragGesture(in size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .onChanged { value in
                guard size.width > 1, size.height > 1 else { return }
                let p = CGPoint(
                    x: min(max(value.location.x / size.width, 0), 1),
                    y: min(max(value.location.y / size.height, 0), 1)
                )

                if current == nil {
                    current = MaskStroke(points: [p], radius: brush)
                    return
                }

                if let last = current?.points.last {
                    let dx = (p.x - last.x) * size.width
                    let dy = (p.y - last.y) * size.height
                    if dx * dx + dy * dy < 2 { return }
                }
                current?.points.append(p)
            }
            .onEnded { _ in
                if let current { strokes.append(current) }
                current = nil
            }
    }
}
