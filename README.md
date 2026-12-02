# 消除笔 · Eraser

轻量的 iOS 涂抹消除 App。选图 → 涂抹 → 消除 → 保存。
端侧开源模型推理，照片不上传；模型不随包分发，首次使用按需下载。
UI 遵循 iOS 26 Liquid Glass 语言，最低支持 iOS 18.0。

```
App 体积   ≈ 3 MB（不含模型）
标准模型   MI-GAN  · 6.2M 参数 · ≈ 23 MB
高清模型   LaMa    · 51M  参数 · ≈ 110 MB（可选）
```

---

## 安装（未签名 IPA）

CI 产出的 `Eraser-unsigned.ipa` **未签名**，需要自签后才能装到真机：

1. 打开 [Actions](https://github.com/braless/eraser-ios/actions) → 最新一次 `Build IPA` → 下载 `Eraser-unsigned-ipa` 产物
2. 用 [Sideloadly](https://sideloadly.io/) / AltStore / TrollStore 自签安装
3. 免费 Apple ID 自签有 7 天有效期、最多 3 个 App 的限制

> 需要长期使用请配付费开发者账号，在 `.github/workflows/build-ipa.yml` 里补 `xcodebuild -exportArchive` 分支。

## 首次使用

App 本身不含模型。进入编辑器后会自动弹出模型下载页，选「标准模型」下载即可（支持断点续传）。
下载完成后 `MLModel.compileModel` 会编译一次并缓存到 Application Support，后续启动直接加载。

---

## 本地构建

```bash
brew install xcodegen
xcodegen generate
open Eraser.xcodeproj
```

`Eraser.xcodeproj` 由 `project.yml` 生成，**不提交到仓库**。改工程配置请改 `project.yml`。

## 目录

```
project.yml                  XcodeGen 工程描述
Sources/
  App/                       入口与导航
  DesignSystem/              Liquid Glass 组件、主题、触觉
  Features/
    Home/                    选图 / 拍照
    Editor/                  涂抹编辑、笔刷引擎、遮罩栅格化
    ModelStore/              模型下载、解压、编译、缓存
  Core/
    Inpainting/              ROI 裁剪、CoreML 推理、羽化融合
    ImageIO/                 方向归一化、像素缓冲、张量转换
Resources/Assets.xcassets    App 图标与强调色
tools/                       模型导出脚本（PyTorch → CoreML）
prototype/index.html         UI 原型（可交互）
PLAN.md                      设计与技术方案
```

## 推理管线

```
原图 ──► 方向归一化 / 限长 4096
      ──► 遮罩外接矩形外扩 3×，裁成正方形 ROI
      ──► 缩放到 512×512
      ──► CoreML（ANE/GPU）
      ──► 缩回 ROI 尺寸
      ──► 遮罩高斯羽化 + 蒙版合成
      ──► 原图分辨率输出
```

只裁 ROI 而不是整图缩放，是因为 512 的模型吃不下 4000px 的细节；局部裁剪能让小物体消除保持清晰。

## 模型

模型文件不放在仓库里，放在 Release 资产 `models-v1` 下：

```
migan-512-fp16.zip     MI-GAN，默认
lama-fp16.zip          LaMa，可选
```

转换用 `tools/export_coreml.py`，输出 `.mlpackage`（输入 `image` + `mask` 两张 512×512 图，输出补全结果）。

> LaMa 的 FFC 用到 `torch.fft.rfft2`，coremltools 支持不完整，转换可能失败 —— 这也是默认选 MI-GAN 的原因。

## License

App 代码 MIT。模型权重版权归各自作者所有（MI-GAN / LaMa），使用前请核实其许可证。
