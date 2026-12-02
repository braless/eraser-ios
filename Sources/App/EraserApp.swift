import SwiftUI

@main
struct EraserApp: App {
    @State private var modelStore = ModelStore()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(modelStore)
                .preferredColorScheme(.dark)
                .tint(Theme.red)
        }
    }
}
