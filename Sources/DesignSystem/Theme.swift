import SwiftUI

enum Theme {
    // 主色
    static let red = Color(red: 1.00, green: 0.271, blue: 0.361)      // #FF455C
    static let blue = Color(red: 0.039, green: 0.518, blue: 1.00)     // #0A84FF

    // 文本
    static let ink = Color(white: 0.96)
    static let ink2 = Color(white: 0.96).opacity(0.62)
    static let ink3 = Color(white: 0.96).opacity(0.38)

    // 背景
    static let bg = Color(red: 0.043, green: 0.043, blue: 0.055)
    static let bgElevated = Color(red: 0.075, green: 0.075, blue: 0.09)

    // 圆角
    static let rCard: CGFloat = 28
    static let rPanel: CGFloat = 34

    // 动效
    static let spring = Animation.spring(response: 0.36, dampingFraction: 0.82)
    static let quick = Animation.spring(response: 0.24, dampingFraction: 0.9)
}
