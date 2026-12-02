import Foundation

enum InpaintError: LocalizedError {
    case modelNotInstalled
    case emptyMask
    case imageProcessingFailed
    case badOutput
    case badModel(String)

    var errorDescription: String? {
        switch self {
        case .modelNotInstalled:
            return "模型尚未下载，请先下载模型"
        case .emptyMask:
            return "请先涂抹要消除的区域"
        case .imageProcessingFailed:
            return "图像处理失败，换一张试试"
        case .badOutput:
            return "模型输出异常"
        case .badModel(let reason):
            return "模型加载失败：\(reason)"
        }
    }
}
