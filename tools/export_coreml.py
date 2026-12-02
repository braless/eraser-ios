#!/usr/bin/env python3
"""
MI-GAN -> Core ML (.mlpackage)

路线（不需要 Google Drive，也不需要原始 .pkl 权重）：
    HuggingFace 官方 ONNX 全流程模型
        -> onnx2torch 转回 PyTorch
        -> torch.jit.trace
        -> coremltools 转 mlprogram

产出模型的接口（与 App 内部约定一致）：
    输入 image : 512x512 RGB，0-255（内部自动归一化）
    输入 mask  : 512x512 RGB，白色 = 要消除的区域（内部取均值转灰度）
    输出 image : 512x512 RGB

用法:
    pip install torch onnx onnx2torch coremltools numpy pillow
    python tools/export_coreml.py --out out/migan-512-fp16.mlpackage
"""

import argparse
import os
import sys
import urllib.request

ONNX_URL = (
    "https://huggingface.co/andraniksargsyan/migan/"
    "resolve/main/migan_pipeline_v2.onnx"
)


def download(url: str, dest: str) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"[skip] already have {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")
        return dest

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    print(f"[get ] {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
    print()
    os.replace(tmp, dest)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="out/migan-512-fp16.mlpackage")
    parser.add_argument("--onnx", default="out/migan_pipeline_v2.onnx")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
        import coremltools as ct
        import onnx
        import onnx2torch
    except ImportError as exc:
        print(f"缺少依赖: {exc}", file=sys.stderr)
        print("pip install torch onnx onnx2torch coremltools numpy pillow", file=sys.stderr)
        return 1

    onnx_path = download(ONNX_URL, args.onnx)

    print("[onnx] loading graph")
    graph = onnx.load(onnx_path)

    print("[onnx] converting to pytorch")
    inner = onnx2torch.convert(graph).eval()

    class Pipeline(torch.nn.Module):
        """把 App 的输入约定翻译成官方 ONNX 管线的约定。"""

        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.inner = module

        def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            img_u8 = (image * 255.0).round().clamp(0, 255).to(torch.uint8)
            # App: 白色 = 要消除。官方管线: 255 = 已知区域, 0 = 待修复
            mask_gray = mask.mean(dim=1, keepdim=True)
            mask_u8 = ((1.0 - mask_gray) * 255.0).round().clamp(0, 255).to(torch.uint8)

            out = self.inner(img_u8, mask_u8)
            if isinstance(out, (list, tuple)):
                out = out[0]
            if out.dtype == torch.uint8:
                out = out.float() / 255.0
            return out

    wrapped = Pipeline(inner).eval()

    size = args.size
    dummy_image = torch.rand(1, 3, size, size)
    dummy_mask = torch.zeros(1, 3, size, size)

    print("[trace] torch.jit.trace")
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, (dummy_image, dummy_mask), strict=False)

    if not args.skip_check:
        print("[check] running traced model")
        with torch.no_grad():
            probe = traced(dummy_image, dummy_mask)
        print(f"        output shape={tuple(probe.shape)} "
              f"min={probe.min():.3f} max={probe.max():.3f}")
        if not torch.isfinite(probe).all():
            print("输出包含 NaN/Inf，转换中止", file=sys.stderr)
            return 1

    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32

    print(f"[coreml] converting ({args.precision}, {size}x{size})")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, size, size),
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            ),
            ct.ImageType(
                name="mask",
                shape=(1, 3, size, size),
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            ),
        ],
        outputs=[
            ct.ImageType(
                name="output",
                shape=(1, 3, size, size),
                scale=255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS18,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mlmodel.save(args.out)

    total = 0
    for root, _, files in os.walk(args.out):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    print(f"[done] {args.out}  ({total / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
