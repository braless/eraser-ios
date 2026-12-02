#!/usr/bin/env python3
"""
MI-GAN 生成器 -> Core ML (.mlpackage)

权重来源：官方 Google Drive 文件夹（gdown），里面已经有一个导出好的
TorchScript：`migan_512_places2.pt`（约 30 MB）。优先直接用它，
不再跑官方的 export_inference_model（那个要读 580 MB 的 .pkl，而且
.pkl 里带 CUDA 设备信息，在 CPU runner 上会报反序列化错误）。

为什么不用 HuggingFace 上的 migan_pipeline_v2.onnx：
    那是「整条流水线」，内部用 NonZero / ReduceMin / Range 动态算裁剪框，
    转 TorchScript 时尺寸会被固化成常量 —— 模型只对 trace 那一刻的 mask
    位置有效。而且 onnx2torch 对图里的 Gather 直接报错
    （indices.shape[-1]=128 > data.dim()=1）。

前置条件（workflow 准备）：
    --weights 目录下已有 gdown 下来的 migan_512_places2.pt

用法:
    python tools/export_generator.py --weights weights --out out/migan-512-fp16.mlpackage
"""

import argparse
import glob
import os
import sys


def load_module(path, torch):
    """优先当 TorchScript 加载，失败再当普通 nn.Module。"""
    try:
        module = torch.jit.load(path, map_location="cpu")
        return module.eval(), "torchscript"
    except Exception:  # noqa: BLE001
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.nn.Module):
            return obj.eval(), "nn.Module"
        raise RuntimeError(f"{path} 既不是 TorchScript 也不是 nn.Module（{type(obj)}）")


def forward_arity(module) -> int:
    """探测 forward 接受几个张量参数。"""
    try:
        schema = module.forward.schema
        return sum(
            arg.type.kind() == "Tensor" for arg in schema.arguments
        )
    except Exception:  # noqa: BLE001
        return 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--out", default="out/migan-512-fp16.mlpackage")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    args = parser.parse_args()

    import numpy as np
    import torch
    import coremltools as ct

    size = args.resolution
    tag = str(size)

    # ------------------------------------------------------------------ #
    # 1. 挑权重：优先 TorchScript
    # ------------------------------------------------------------------ #
    pts = sorted(glob.glob(os.path.join(args.weights, "**", "*.pt"), recursive=True))
    print("[weights] .pt 候选:")
    for p in pts:
        print(f"          {p} ({os.path.getsize(p) / 1e6:.1f} MB)")

    matched = [p for p in pts if tag in os.path.basename(p)]
    if not matched:
        print(f"[fatal] 没有匹配分辨率 {size} 的 .pt", file=sys.stderr)
        return 1

    weights_path = matched[0]
    print(f"[weights] 选用 {weights_path}")

    module, kind = load_module(weights_path, torch)
    print(f"[weights] 加载方式 = {kind}")

    arity = forward_arity(module)
    print(f"[weights] forward 张量参数个数 = {arity}")

    # ------------------------------------------------------------------ #
    # 2. 包装成 App 需要的接口：image(3ch) + mask(3ch) -> image(3ch)
    # ------------------------------------------------------------------ #
    class Wrapper(torch.nn.Module):
        def __init__(self, inner, inner_arity):
            super().__init__()
            self.inner = inner
            self.inner_arity = inner_arity

        def forward(self, image, mask):
            gray = mask.mean(dim=1, keepdim=True)
            if self.inner_arity >= 2:
                return self.inner(image, gray)
            # 单输入版本：通常是 4 通道拼接
            return self.inner(torch.cat([image, gray], dim=1))

    wrapped = Wrapper(module, arity).eval()

    dummy_image = torch.zeros(1, 3, size, size)
    dummy_mask = torch.zeros(1, 3, size, size)
    dummy_mask[:, :, size // 2 - 32:size // 2 + 32, size // 2 - 32:size // 2 + 32] = 1.0

    print("[trace] 封装并 trace")
    try:
        with torch.no_grad():
            runnable = torch.jit.trace(wrapped, (dummy_image, dummy_mask), strict=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] trace 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    with torch.no_grad():
        probe = runnable(dummy_image, dummy_mask)
    if isinstance(probe, (list, tuple)):
        probe = probe[0]
    print(f"[trace] 输出 shape={tuple(probe.shape)} "
          f"min={float(probe.min()):.3f} max={float(probe.max()):.3f}")

    # ------------------------------------------------------------------ #
    # 3. 转 Core ML
    # ------------------------------------------------------------------ #
    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32

    print(f"[coreml] converting ({args.precision}, {size}x{size})")
    try:
        mlmodel = ct.convert(
            runnable,
            inputs=[
                ct.ImageType(name="image", shape=(1, 3, size, size),
                             scale=1.0 / 255.0, bias=[0.0, 0.0, 0.0],
                             color_layout=ct.colorlayout.RGB),
                ct.ImageType(name="mask", shape=(1, 3, size, size),
                             scale=1.0 / 255.0, bias=[0.0, 0.0, 0.0],
                             color_layout=ct.colorlayout.RGB),
            ],
            outputs=[
                ct.ImageType(name="output", shape=(1, 3, size, size),
                             scale=255.0, bias=[0.0, 0.0, 0.0],
                             color_layout=ct.colorlayout.RGB),
            ],
            convert_to="mlprogram",
            compute_precision=precision,
            minimum_deployment_target=ct.target.iOS18,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] coremltools 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mlmodel.save(args.out)

    total = 0
    for root, _, files in os.walk(args.out):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    print(f"[done ] {args.out}  ({total / 1e6:.1f} MB)")

    # ------------------------------------------------------------------ #
    # 4. 预览三联图（用 PyTorch 模块出图，coremltools.predict 只能在 macOS 跑）
    # ------------------------------------------------------------------ #
    try:
        from PIL import Image

        rng = np.random.default_rng(7)
        img = rng.integers(70, 190, size=(size, size, 3), dtype=np.uint8)
        img[170:370, 190:340] = np.array([225, 85, 70], dtype=np.uint8)

        mask = np.zeros((size, size), dtype=np.uint8)
        mask[150:390, 170:360] = 255

        t_img = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        t_mask = torch.from_numpy(mask[None, None].astype(np.float32) / 255.0).repeat(1, 3, 1, 1)

        with torch.no_grad():
            out = runnable(t_img, t_mask)
        if isinstance(out, (list, tuple)):
            out = out[0]

        arr = out.detach().cpu().numpy()[0]
        if arr.shape[0] == 3:
            arr = arr.transpose(1, 2, 0)
        if float(arr.max()) <= 1.5:
            arr = arr * 255.0
        out_img = np.clip(arr, 0, 255).astype(np.uint8)

        hole = float(np.abs(out_img[150:390, 170:360].astype(np.float32)
                            - img[150:390, 170:360].astype(np.float32)).mean())
        outside = float(np.abs(out_img[0:40, 0:40].astype(np.float32)
                               - img[0:40, 0:40].astype(np.float32)).mean())
        print(f"[preview] hole_changed={hole:.2f} outside_kept={outside:.2f}")

        canvas = Image.new("RGB", (size * 3 + 16, size), (12, 12, 14))
        canvas.paste(Image.fromarray(img), (0, 0))
        canvas.paste(Image.fromarray(np.stack([mask] * 3, axis=-1)), (size + 8, 0))
        canvas.paste(Image.fromarray(out_img), (size * 2 + 16, 0))
        os.makedirs("out", exist_ok=True)
        canvas.save("out/preview.png")
        print("[preview] out/preview.png")
    except Exception as exc:  # noqa: BLE001
        print(f"[preview] 跳过: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
