import CoreGraphics
import CoreML
import Foundation

/// CoreML 推理封装。模型的输入输出名称在转换时确定，这里做运行时自省，
/// 这样换模型（MI-GAN / LaMa）不用改代码。
final class CoreMLInpainter {
    static let side = 512

    private let model: MLModel
    private let imageInputName: String
    private let maskInputName: String?
    private let outputName: String
    private let outputIsImage: Bool

    init(modelURL: URL) throws {
        let compiledURL: URL
        if modelURL.pathExtension == "mlmodelc" {
            compiledURL = modelURL
        } else {
            compiledURL = try MLModel.compileModel(at: modelURL)
        }

        let config = MLModelConfiguration()
        config.computeUnits = .all
        let loaded = try MLModel(contentsOf: compiledURL, configuration: config)

        let description = loaded.modelDescription
        let inputs = description.inputDescriptionsByName

        guard let firstImage = inputs.first(where: { $0.value.type == .image }) else {
            throw InpaintError.badModel("缺少图像输入")
        }
        guard let output = description.outputDescriptionsByName.first else {
            throw InpaintError.badModel("缺少输出")
        }

        let maskName = inputs.first {
            $0.key != firstImage.key && $0.value.type == .image
        }?.key

        self.model = loaded
        self.imageInputName = firstImage.key
        self.maskInputName = maskName
        self.outputName = output.key
        self.outputIsImage = output.value.type == .image
    }

    /// 输入已经是 512×512 的 ROI 图与遮罩，输出同尺寸的补全结果。
    func predict(image: CGImage, mask: CGImage) throws -> CGImage {
        let side = CoreMLInpainter.side

        guard let imageBuffer = ImageUtils.pixelBuffer(from: image, width: side, height: side),
              let maskBuffer = ImageUtils.pixelBuffer(from: mask, width: side, height: side) else {
            throw InpaintError.imageProcessingFailed
        }

        var inputs: [String: Any] = [
            imageInputName: MLFeatureValue(pixelBuffer: imageBuffer)
        ]
        if let maskInputName {
            inputs[maskInputName] = MLFeatureValue(pixelBuffer: maskBuffer)
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let output = try model.prediction(from: provider)

        guard let value = output.featureValue(for: outputName) else {
            throw InpaintError.badOutput
        }

        if outputIsImage,
           let buffer = value.imageBufferValue,
           let cgImage = ImageUtils.cgImage(from: buffer) {
            return cgImage
        }

        if let array = value.multiArrayValue,
           let cgImage = ImageUtils.cgImage(fromMultiArray: array) {
            return cgImage
        }

        throw InpaintError.badOutput
    }
}
