#!/usr/bin/env python3
"""
从 MI-GAN 官方仓库导出「纯生成器」并转成 Core ML。

为什么不用 HuggingFace 上的 migan_pipeline_v2.onnx：
    那是「整条流水线」，内部用 NonZero / ReduceMin / Range 动态计算裁剪框。
    转 TorchScript 时这些尺寸会被固化成常量 —— 模型只对 trace 那一刻的 mask
    位置有效，换个位置就失效。而且 onnx2torch 对这条图里的 Gather 直接报错
    （indices.shape[-1]=128 > data.dim()=1）。

    官方仓库的 export_inference_model 导出的是**固定分辨率**推理模型：
    输入 512x512 图像 + 512x512 mask，输出 512x512，正好是 App 需要的形态。

前置条件（由 workflow 准备）：
    MI-GAN 仓库已 clone 到 --repo
    权重已用 gdown 下到 --weights（含 migan_512_places2.pkl）

用法:
    python tools/export_generator.py --repo MI-GAN --weights weights \
        --out out/migan-512-fp16.mlpackage
"""

import argparse
import glob
import os
import subprocess
import sys


def run(cmd, cwd=None, env=None, allow_fail=False):
    print("$ " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, env=env)
    if result.returncode != 0 and not allow_fail:
        raise RuntimeError(f"命令失败 (exit {result.returncode}): {' '.join(cmd)}")
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="MI-GAN")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--out", default="out/migan-512-fp16.mlpackage")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--exported", default="out/exported")
    args = parser.parse_args()

    import numpy as np
    import torch
    import coremltools as ct

    repo = os.path.abspath(args.repo)
    if not os.path.isdir(repo):
        print(f"[fatal] 仓库不存在: {repo}", file=sys.stderr)
        return 1

    # ------------------------------------------------------------------ #
    # 1. 找权重
    # ------------------------------------------------------------------ #
    pkls = sorted(glob.glob(os.path.join(args.weights, "**", "*.pkl"), recursive=True))
    pkls += sorted(glob.glob(os.path.join(args.weights, "**", "*.pt"), recursive=True))
    print(f"[weights] 候选 {len(pkls)} 个:")
    for p in pkls:
        print(f"          {p} ({os.path.getsize(p) / 1e6:.1f} MB)")

    if not pkls:
        print(f"[fatal] {args.weights} 下没有 .pkl/.pt，gdown 可能失败或被限流", file=sys.stderr)
        return 1

    target = str(args.resolution)
    preferred = [p for p in pkls if target in os.path.basename(p)]
    weights_path = (preferred or pkls)[0]
    print(f"[weights] 选用 {weights_path}")

    # ------------------------------------------------------------------ #
    # 2. 官方导出脚本
    # ------------------------------------------------------------------ #
    examples = os.path.join(repo, "examples")
    images_dir = masks_dir = None
    for cand in sorted(glob.glob(os.path.join(examples, "*", "images"))):
        if target in cand:
            images_dir = cand
            masks_dir = os.path.join(os.path.dirname(cand), "masks")
            break
    if images_dir is None:
        for cand in sorted(glob.glob(os.path.join(examples, "*", "images"))):
            images_dir = cand
            masks_dir = os.path.join(os.path.dirname(cand), "masks")
            break

    print(f"[examples] images={images_dir}")
    print(f"[examples] masks ={masks_dir}")

    env = dict(os.environ)
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")

    export_dir = os.path.abspath(args.exported)
    os.makedirs(export_dir, exist_ok=True)

    cmd = [
        sys.executable, "-m", "scripts.export_inference_model",
        "--model-path", os.path.abspath(weights_path),
        "--output-dir", export_dir,
        "--resolution", str(args.resolution),
    ]
    if images_dir:
        cmd += ["--origs-dir", images_dir]
    if masks_dir and os.path.isdir(masks_dir):
        cmd += ["--masks-dir", masks_dir]

    print("[export] 运行官方导出脚本")
    try:
        run(cmd, cwd=repo, env=env)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] 官方导出脚本失败: {exc}", file=sys.stderr)
        for root, _, files in os.walk(export_dir):
            for f in files:
                print(f"          {os.path.join(root, f)}")
        return 2

    produced = sorted(glob.glob(os.path.join(export_dir, "**", "*"), recursive=True))
    print("[export] 产物:")
    for p in produced:
        if os.path.isfile(p):
            print(f"          {p} ({os.path.getsize(p) / 1e6:.1f} MB)")

    torchscripts = [p for p in produced if p.endswith(".pt") or p.endswith(".pth")]
    onnx_files = [p for p in produced if p.endswith(".onnx")]

    # ------------------------------------------------------------------ #
    # 3. 转 Core ML
    # ------------------------------------------------------------------ #
    size = args.resolution
    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32

    inputs = [
        ct.ImageType(name="image", shape=(1, 3, size, size),
                     scale=1.0 / 255.0, bias=[0.0, 0.0, 0.0],
                     color_layout=ct.colorlayout.RGB),
        ct.ImageType(name="mask", shape=(1, 3, size, size),
                     scale=1.0 / 255.0, bias=[0.0, 0.0, 0.0],
                     color_layout=ct.colorlayout.RGB),
    ]
    outputs = [
        ct.ImageType(name="output", shape=(1, 3, size, size),
                     scale=255.0, bias=[0.0, 0.0, 0.0],
                     color_layout=ct.colorlayout.RGB),
    ]

    mlmodel = None
    runnable = None

    if torchscripts:
        pt = torchscripts[0]
        print(f"[coreml] 从 TorchScript 直接转换 {pt}")
        try:
            ts = torch.jit.load(pt, map_location="cpu").eval()
            runnable = ts
            mlmodel = ct.convert(
                ts, inputs=inputs, outputs=outputs,
                convert_to="mlprogram", compute_precision=precision,
                minimum_deployment_target=ct.target.iOS18,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[coreml] TorchScript 直转失败: {type(exc).__name__}: {exc}")

    if mlmodel is None and onnx_files:
        print(f"[coreml] 回退到 ONNX 路径 {onnx_files[0]}")
        try:
            import onnx
            import onnx2torch

            graph = onnx.load(onnx_files[0])
            inner = onnx2torch.convert(graph).eval()

            class Wrap(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, image, mask):
                    gray = mask.mean(dim=1, keepdim=True)
                    # 官方约定 255=已知；App 约定 白=消除
                    m = ((1.0 - gray) * 255.0).round().clamp(0, 255)
                    out = self.m(image, m)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    return out

            wrapped = Wrap(inner).eval()
            dummy = (torch.zeros(1, 3, size, size), torch.zeros(1, 3, size, size))
            with torch.no_grad():
                traced = torch.jit.trace(wrapped, dummy, strict=False)
            runnable = traced
            mlmodel = ct.convert(
                traced, inputs=inputs, outputs=outputs,
                convert_to="mlprogram", compute_precision=precision,
                minimum_deployment_target=ct.target.iOS18,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[fatal] ONNX 回退也失败: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 4

    if mlmodel is None:
        print("[fatal] 没有可转换的产物（既没有 .pt 也没有 .onnx）", file=sys.stderr)
        return 3

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mlmodel.save(args.out)

    total = 0
    for root, _, files in os.walk(args.out):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    print(f"[done ] {args.out}  ({total / 1e6:.1f} MB)")

    # ------------------------------------------------------------------ #
    # 4. 预览图：输入 / 遮罩 / 输出 三联，供人工确认
    # ------------------------------------------------------------------ #
    # 注意：coremltools 的 predict 只能在 macOS 上跑，
    # 所以这里用转换前的 PyTorch 模块出预览图，验证的是模型逻辑本身。
    if runnable is None:
        return 0

    try:
        from PIL import Image

        rng = np.random.default_rng(7)
        img = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
        img[180:360, 200:330] = np.array([220, 90, 70], dtype=np.uint8)

        mask = np.zeros((size, size), dtype=np.uint8)
        mask[160:380, 180:350] = 255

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

        hole_changed = float(np.abs(out_img[160:380, 180:350].astype(np.float32)
                                    - img[160:380, 180:350].astype(np.float32)).mean())
        outside_kept = float(np.abs(out_img[0:40, 0:40].astype(np.float32)
                                    - img[0:40, 0:40].astype(np.float32)).mean())
        print(f"[preview] hole_changed={hole_changed:.2f} outside_kept={outside_kept:.2f}")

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
