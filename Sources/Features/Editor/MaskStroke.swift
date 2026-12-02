import CoreGraphics
import Foundation

/// 一笔涂抹。坐标全部归一化到 0...1（左上角原点），与图片实际分辨率解耦。
struct MaskStroke: Identifiable {
    let id = UUID()
    var points: [CGPoint]
    /// 笔刷半径，相对图片短边
    var radius: CGFloat
}
