import SwiftUI

struct PickedPhoto: Identifiable {
    let id = UUID()
    let image: UIImage
}

struct RootView: View {
    @State private var picked: PickedPhoto?

    var body: some View {
        HomeView { image in
            picked = PickedPhoto(image: image)
        }
        .fullScreenCover(item: $picked) { item in
            EditorView(image: item.image)
        }
    }
}
