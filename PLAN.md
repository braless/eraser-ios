# 消除笔 · Eraser — 实现方案

> 一个轻量 iOS 涂抹消除 App（对标 iOS 26 相册「消除」）
> 端侧开源模型 · 首次使用按需下载 · iOS 26 Liquid Glass 设计
> 无本地开发环境 → GitHub Actions 云端构建未签名 IPA

---

## 1. 产品定义

| 项 | 内容 |
|---|---|
| 定位 | 单功能极简工具：选图 → 涂抹 → 消除 → 保存 |
| 安装包体积 | **≤ 6 MB**（不含模型） |
| 模型体积 | 标准包 ≈ **22 MB** / 增强包 ≈ **105 MB**（首次使用 Wi-Fi 下载） |
| 全流程耗时 | A16 以上机型 **< 1.2 s**（512² 推理 80–200 ms） |
| 最低系统 | iOS 18.0（iOS 26 启用原生 Liquid Glass，低版本自动降级 Material） |
| 隐私 | 全本地推理，无网络上传，仅下载模型时联网 |

**核心不做的事**：不做相册管理、不做滤镜、不做社交分享、不做账号体系。保持单点极致。

---

## 2. 模型选型（关键决策）

### 2.1 候选对比

| 模型 | 参数量 | fp16 体积 | 大遮罩质量 | CoreML 转换可行性 | 结论 |
|---|---|---|---|---|---|
| **MI-GAN** (Picsart, 2023) | 6.2 M | ≈ 22 MB | ★★★☆ | **★★★★★** 纯 CNN + 转置卷积，算子全支持 | ✅ **默认模型** |
| **LaMa** (Samsung, 2021) | 51 M | ≈ 105 MB | ★★★★★ | **★★☆☆☆** 含 FFC 快速傅里叶卷积，`torch.fft` 转 CoreML 极易失败 | ⚠️ **可选增强包** |
| AOT-GAN | 15 M | ≈ 32 MB | ★★★ | ★★★★ | 备选 |
| MAT | 60 M+ | ≈ 130 MB | ★★★★☆ | ★★ | 排除（慢） |
| SD-Inpainting | 860 M+ | > 2 GB | ★★★★★ | ✗ | 排除（体积） |

### 2.2 结论与风险预案

**主方案：MI-GAN**。它是为移动端专门设计的，512×512 输出，纯卷积结构，coremltools 转换成功率高，走 ANE 推理。22 MB 的体积完全符合"模型不要大体积"的要求。

**LaMa 的真实坑**：它的核心创新 FFC（Fast Fourier Convolution）内部调用 `torch.fft.rfft2`，coremltools 对 FFT 算子支持一直不完整，转换大概率报 `No Op registered for FFT`。因此：

- LaMa **不作为默认依赖**，而是作为「高清增强包」可选下载；
- 转换在 CI 里跑 `tools/export_coreml.py`，**失败不阻塞主流程**，Release 里只是少了这个资产；
- 若 LaMa 转换失败，增强包降级为 **MI-GAN @ 1024²**（分块推理），或改用 ONNX Runtime Mobile 承载 LaMa ONNX。

> 许可证：MI-GAN 与 LaMa 均为开源研究代码，**正式发布前需逐一核实 LICENSE**（MI-GAN 仓库许可证状态需确认，LaMa 为 Apache-2.0）。App 内「关于」页需署名模型作者。

### 2.3 模型分发

模型不进 App 包，放 **GitHub Release 资产**：

```
https://github.com/<user>/<repo>/releases/download/models-v1/migan-512-fp16.mlpackage.zip   (~22 MB)
https://github.com/<user>/<repo>/releases/download/models-v1/lama-fp16.mlpackage.zip        (~105 MB，可选)
https://github.com/<user>/<repo>/releases/download/models-v1/manifest.json                 (版本 + SHA256)
```

App 内 `manifest.json` 含：模型 id、显示名、体积、SHA256、最低 App 版本、下载 URL。这样换模型/发新版本不用重新发 IPA。

---

## 3. 技术架构

### 3.1 推理管线

```
PhotosPicker
   │  UIImage (可能 4032×3024)
   ▼
① 预缩放        最长边 > 4096 → 等比降到 4096（防 OOM）
   ▼
② ROI 裁剪      mask 外接矩形 → 外扩 3×（最小 128pt）→ 裁成正方形 → 边界钳制
   ▼
③ 归一化        缩放到 512×512，[0,255] → [-1,1]，NCHW float32
   ▼
④ CoreML 推理   MLModel.prediction()  →  ANE / GPU
   ▼
⑤ 反归一化      [-1,1] → [0,255] → 缩回 ROI 原尺寸
   ▼
⑥ 回贴融合      羽化 mask（半径随缩放自适应 4–8px）+ alpha 混合
                 + 颜色迁移（ROI 边缘直方图均值/方差匹配，消除色差接缝）
   ▼
⑦ 输出          原图分辨率合成 → 保存到相册 / 分享
```

**大遮罩分块（v1.1）**：当 ROI 映射到原图的面积 > 512² 等效像素的 4 倍时，切 512 块 + 25% 重叠，用余弦权重融合，避免"糊成一片"。

### 3.2 工程结构

```
image-remove/
├── project.yml                    # XcodeGen 工程描述（纯文本，可 diff，CI 生成 .xcodeproj）
├── Sources/
│   ├── App/
│   │   ├── EraserApp.swift
│   │   └── RootView.swift
│   ├── DesignSystem/
│   │   ├── Glass.swift            # GlassBackground / GlassCapsule / GlassButton（含 iOS<26 降级）
│   │   ├── Theme.swift            # 颜色、圆角、动效曲线常量
│   │   └── Haptics.swift
│   ├── Features/
│   │   ├── Home/                  # 空状态 + 最近照片网格
│   │   ├── Editor/
│   │   │   ├── EditorView.swift
│   │   │   ├── MaskCanvas.swift   # Canvas + DragGesture 笔刷引擎
│   │   │   ├── BrushEngine.swift  # 点插值、软边、撤销栈
│   │   │   └── CompareView.swift  # 长按对比
│   │   └── ModelStore/
│   │       ├── ModelRegistry.swift
│   │       ├── ModelDownloader.swift  # URLSession + 进度 + 断点续传
│   │       └── ModelDownloadSheet.swift
│   └── Core/
│       ├── Inpainting/
│       │   ├── Inpainter.swift        # protocol
│       │   ├── CoreMLInpainter.swift
│       │   ├── ROICropper.swift
│       │   └── MaskBlender.swift
│       ├── ImageIO/                   # 方向归一化、EXIF、HEIC
│       └── Storage/
├── Resources/Assets.xcassets
├── Tests/
├── tools/
│   ├── export_coreml.py           # PyTorch → mlpackage
│   └── make_manifest.py           # 生成 manifest.json + SHA256
└── .github/workflows/
    ├── build-ipa.yml
    └── export-models.yml
```

**依赖极简**：仅 `ZIPFoundation`（解压模型包，SPM）。图片选择用原生 `PhotosPicker`，无第三方 UI 库。

### 3.3 关键实现要点

- **笔刷引擎**：`Canvas` 绘制 mask（红色 55% 透明），`DragGesture(minimumDistance: 0)` 采点，两点间线性插值补点避免快速滑动断笔；笔刷用径向渐变做软边。撤销栈存 `[Stroke]` 而非位图，内存友好。
- **遮罩数据结构**：内部维护 `CGImage`（8-bit gray）作为真实 mask，UI 层是它的可视化投影。提交时 `CVPixelBuffer` 直接喂模型。
- **模型加载**：下载的是 `.mlpackage.zip`，解压后调 `MLModel.compileModel(at:)` 运行时编译（首次约 1–2 s，编译产物缓存到 `Library/Caches`），避免 CI 里预编译 `.mlmodelc` 的版本兼容问题。
- **内存**：4032×3024 的 RGBA 位图约 48 MB，处理时只保留 ROI 与原图缩略，峰值控制在 250 MB 内。
- **中断恢复**：下载支持 `URLSession` 后台任务 + `Range` 断点续传，切后台不断。

---

## 4. UI 设计（iOS 26 Liquid Glass）

### 4.1 设计语言

| Token | 值 |
|---|---|
| 玻璃材质 | `backdrop-filter: blur(28px) saturate(180%)`，叠加 1px 内高光 + 顶部 specular 渐变 |
| 圆角 | 卡片 28 / 胶囊 999 / 大面板 34 |
| 主色 | 消除红 `#FF455C`（遮罩与主按钮统一） |
| 强调 | 系统蓝 `#0A84FF` |
| 字体 | SF Pro / PingFang SC，大标题 34pt Bold，按钮 17pt Semibold |
| 动效 | `.spring(response: 0.36, dampingFraction: 0.82)` |
| 触觉 | 消除完成 `.success`，切工具 `.selection`，滑到最小/最大 `.impact(.rigid)` |

**Liquid Glass 落地方式**：
- iOS 26 SDK：`View.glassEffect(.regular, in: .capsule)`、`GlassEffectContainer(spacing:)` + `glassEffectID(_:in:)` 做工具切换的形变合并动画、`.buttonStyle(.glass)`。
- iOS 18 降级：自定义 `GlassBackground` 用 `.ultraThinMaterial` + 描边 + 内阴影近似，代码走 `if #available(iOS 26.0, *)`。

### 4.2 屏幕流

```
① 首页（空态）
   大标题「消除笔」+ 副标题 + 照片网格
   底部浮动玻璃胶囊： [相册] [相机]
   └─ 点击 → ②
② 编辑器（核心）
   全屏图片，四周暗角
   顶部玻璃胶囊： ← 撤销 重做
   底部玻璃面板：
     笔刷大小滑块（细 ←→ 粗，滑动到头有 rigid 触觉）
     [对比]  [ 消除 ]  [模型]
   └─ 涂抹后点「消除」→ ③
③ 处理中
   玻璃卡片 + 环形进度 + 文案「正在消除…」
   └─ 完成 → ④
④ 结果
   消除后的图，底部玻璃胶囊： [重做] [保存] [分享]
   长按画面 = 查看原图（交叉淡入 0.18s）
   └─ 保存 → 回到 ①，Toast「已存入相册」
⑤ 模型下载 Sheet（首次进入 ② 时自动弹出）
   detent(.medium) + Liquid Glass 背景
   两个卡片：标准 22MB（推荐）/ 高清 105MB
   Wi-Fi 提示 + 下载进度环 + 校验中状态
```

### 4.3 原型

见 `prototype/index.html` —— 可交互，画笔能真的涂，点「消除」会模拟推理结果，支持长按对比。

---

## 5. GitHub Actions 构建 IPA

### 5.1 未签名 IPA（默认，供 AltStore / Sideloadly / TrollStore 自签）

```yaml
name: build-ipa
on:
  push: { branches: [main], paths-ignore: ['**.md', 'prototype/**'] }
  workflow_dispatch:
jobs:
  build:
    runs-on: macos-26          # 若 runner 不可用，降级 macos-15 + 指定 Xcode 26
    steps:
      - uses: actions/checkout@v4
      - run: brew install xcodegen && xcodegen generate
      - run: |
          xcodebuild archive \
            -project ImageEraser.xcodeproj -scheme ImageEraser \
            -sdk iphoneos -configuration Release \
            -destination 'generic/platform=iOS' \
            -archivePath build/App.xcarchive \
            CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY=""
      - run: |
          mkdir -p build/Payload
          cp -R build/App.xcarchive/Products/Applications/ImageEraser.app build/Payload/
          cd build && zip -qry ImageEraser-unsigned.ipa Payload
      - uses: actions/upload-artifact@v4
        with: { name: ImageEraser-unsigned, path: build/ImageEraser-unsigned.ipa }
```

### 5.2 已签名 IPA（可选，需要付费开发者账号）

在 Secrets 里配 `BUILD_CERT_P12` / `P12_PASSWORD` / `PROVISIONING_PROFILE`，走 `xcodebuild -exportArchive` + `ExportOptions.plist`（`method: ad-hoc` 或 `development`），产物可直接装到已注册 UDID 的设备。工作流里用 `if: env.HAS_CERT == 'true'` 分支。

### 5.3 模型导出工作流

独立 `export-models.yml`，手动触发：装 PyTorch → 下载权重 → `export_coreml.py` → 打包 zip → 创建 `models-v1` Release。转换失败时 workflow 输出 warning 而不是 fail。

> ⚠️ **重要前提**：GitHub 免费 runner 跑 Xcode 构建**不需要** Apple 开发者账号，但产出的 IPA 未签名，装到真机必须经自签工具。免费 Apple ID 自签有 **7 天 / 3 个 App** 限制。

---

## 6. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| **M0** | 仓库骨架 + `project.yml` + CI | push 后 Actions 产出可安装的空壳 IPA |
| **M1** | 首页 + 编辑器 + 笔刷引擎 + Liquid Glass 组件 | 能选图、能涂、能撤销，动画顺滑 |
| **M2** | 模型下载器 + CoreML 推理打通 | 真机跑出第一张消除结果 |
| **M3** | ROI / 羽化 / 色彩匹配 / 对比 / 保存 | 接缝不可见，4032px 原图不崩 |
| **M4** | 打磨：触觉、错误态、空态、机型适配、关于页 | 全流程无卡顿，包体 ≤ 6MB |

---

## 7. 待你确认的 4 个决策点

1. **最低系统版本**：`iOS 18.0`（覆盖面大，需写降级分支）还是 `iOS 26.0`（只用原生 Liquid Glass，代码最干净）？
2. **默认模型**：接受「MI-GAN 22MB 默认 + LaMa 105MB 可选」的双档策略吗？还是只要单档（体积最小）？
3. **IPA 签名**：未签名自签包够用吗？还是你有付费开发者账号，要走 ad-hoc 签名？
4. **仓库地址**：GitHub 用户名 / 仓库名给我，我写进 README 和 CI 的 release URL。

确认后我按 M0 → M4 顺序推进，每个阶段都能从 Actions 拿到可安装的包。
