import CoreGraphics
import CoreImage

/// 把模型生成的 patch 贴回原图。
/// 直接硬边贴会看到明显接缝，所以先把遮罩做高斯羽化，再用它作为裁剪蒙版绘制。
enum MaskBlender {
    static func feathered(_ mask: CGImage, sigma: CGFloat) -> CGImage? {
        let ciMask = CIImage(cgImage: mask)
        let blurred = ciMask
            .applyingGaussianBlur(sigma: max(sigma, 0.5))
            .cropped(to: ciMask.extent)
        return ImageUtils.ciContext.createCGImage(blurred, from: ciMask.extent)
    }

    static func composite(
        original: CGImage,
        patch: CGImage,
        mask: CGImage,
        roi: CGRect
    ) -> CGImage? {
        let width = original.width
        let height = original.height

        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        ctx.draw(original, in: CGRect(x: 0, y: 0, width: width, height: height))

        // roi 是左上原点，CGContext 是左下原点
        let target = CGRect(
            x: roi.minX,
            y: CGFloat(height) - roi.maxY,
            width: roi.width,
            height: roi.height
        )

        ctx.saveGState()
        ctx.clip(to: target, mask: mask)
        ctx.draw(patch, in: target)
        ctx.restoreGState()

        return ctx.makeImage()
    }
}
