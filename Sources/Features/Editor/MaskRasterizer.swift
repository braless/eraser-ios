import CoreGraphics
import Foundation

/// 把矢量笔画烘焙成位图遮罩（灰度，白色 = 需要消除）。
enum MaskRasterizer {
    static func rasterize(strokes: [MaskStroke], size: CGSize) -> CGImage? {
        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0, !strokes.isEmpty else { return nil }

        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }

        ctx.setFillColor(gray: 0, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        ctx.setStrokeColor(gray: 1, alpha: 1)
        ctx.setFillColor(gray: 1, alpha: 1)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        for stroke in strokes {
            let radius = stroke.radius * min(size.width, size.height)
            guard radius > 0.5 else { continue }
            ctx.setLineWidth(radius * 2)

            // 归一化坐标是左上原点，CGContext 是左下原点，这里做一次翻转
            let points = stroke.points.map {
                CGPoint(x: $0.x * size.width, y: (1 - $0.y) * size.height)
            }

            if points.count == 1 {
                let p = points[0]
                ctx.fillEllipse(in: CGRect(x: p.x - radius, y: p.y - radius,
                                           width: radius * 2, height: radius * 2))
            } else if points.count > 1 {
                ctx.beginPath()
                ctx.move(to: points[0])
                for p in points.dropFirst() { ctx.addLine(to: p) }
                ctx.strokePath()
            }
        }

        return ctx.makeImage()
    }
}
