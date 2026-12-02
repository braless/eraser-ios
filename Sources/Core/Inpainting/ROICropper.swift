import CoreGraphics
import Foundation

/// 计算需要送进模型的 ROI。
/// 模型固定 512×512，直接把整张 4000px 的原图缩进去会让细节全丢，
/// 所以只裁遮罩附近的一块正方形，推理完再贴回去。
enum ROICropper {
    static func boundingBox(of mask: CGImage) -> CGRect? {
        guard let data = mask.dataProvider?.data,
              let ptr = CFDataGetBytePtr(data) else { return nil }

        let width = mask.width
        let height = mask.height
        let bytesPerRow = mask.bytesPerRow

        var minX = width
        var minY = height
        var maxX = -1
        var maxY = -1

        for y in 0..<height {
            let row = ptr.advanced(by: y * bytesPerRow)
            for x in 0..<width where row[x] > 8 {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
            }
        }

        guard maxX >= minX, maxY >= minY else { return nil }
        return CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    static func roiRect(
        bbox: CGRect,
        imageSize: CGSize,
        expand: CGFloat = 3.0,
        minSide: CGFloat = 192
    ) -> CGRect {
        let side = max(max(bbox.width, bbox.height) * expand, minSide)

        var rect = CGRect(
            x: bbox.midX - side / 2,
            y: bbox.midY - side / 2,
            width: side,
            height: side
        )

        // 贴边时平移回画面内，而不是直接裁小
        if rect.minX < 0 { rect.origin.x = 0 }
        if rect.minY < 0 { rect.origin.y = 0 }
        if rect.maxX > imageSize.width { rect.origin.x = imageSize.width - rect.width }
        if rect.maxY > imageSize.height { rect.origin.y = imageSize.height - rect.height }

        rect.origin.x = max(0, rect.origin.x)
        rect.origin.y = max(0, rect.origin.y)
        rect.size.width = min(rect.width, imageSize.width)
        rect.size.height = min(rect.height, imageSize.height)

        let bounds = CGRect(origin: .zero, size: imageSize)
        return rect.integral.intersection(bounds)
    }
}
