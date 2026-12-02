import CoreGraphics
import Foundation

/// 一次完整的消除：定位 ROI → 缩放 512 → 推理 → 回贴融合。
struct InpaintPipeline {
    let engine: CoreMLInpainter

    func run(image: CGImage, mask: CGImage) throws -> CGImage {
        guard let bbox = ROICropper.boundingBox(of: mask) else {
            throw InpaintError.emptyMask
        }

        let imageSize = CGSize(width: image.width, height: image.height)
        let roi = ROICropper.roiRect(bbox: bbox, imageSize: imageSize)

        guard roi.width >= 8, roi.height >= 8,
              let sourceROI = image.cropping(to: roi),
              let maskROI = mask.cropping(to: roi) else {
            throw InpaintError.imageProcessingFailed
        }

        let side = CGFloat(CoreMLInpainter.side)
        let square = CGSize(width: side, height: side)

        guard let sourceInput = ImageUtils.resize(sourceROI, to: square),
              let maskInput = ImageUtils.resize(maskROI, to: square) else {
            throw InpaintError.imageProcessingFailed
        }

        let rawOutput = try engine.predict(image: sourceInput, mask: maskInput)

        guard let patch = ImageUtils.resize(rawOutput, to: roi.size) else {
            throw InpaintError.imageProcessingFailed
        }

        let feather = max(2, min(roi.width, roi.height) * 0.014)
        guard let softMask = MaskBlender.feathered(maskROI, sigma: feather),
              let result = MaskBlender.composite(
                original: image,
                patch: patch,
                mask: softMask,
                roi: roi
              ) else {
            throw InpaintError.imageProcessingFailed
        }

        return result
    }
}
