#!/usr/bin/env python3
"""
MI-GAN 生成器 -> Core ML (.mlpackage)，用官方自带结果自动标定预处理。

权重：官方 Google Drive（gdown）里的 `migan_{256,512}_places2.pt`（state_dict）。
网络结构：官方仓库 `lib.model_zoo.migan_inference.Generator(resolution=N)`。

标定方法（oracle）：
    官方仓库同时提供了 images / masks / **results/migan** 三套文件，
    最后一套就是官方实现跑出来的正确输出。拿它当标准答案，
    对每种预处理组合逐像素算 MAE，最小的那组就是正确的。
    这比之前「和输入图比洞外相关性」精确得多 —— 那个只是代理指标，
    而且 Pearson 相关系数对逐通道仿射不变，整体偏色也能拿高分。

用法:
    python tools/export_generator.py --repo MI-GAN --weights weights \
        --resolution 512 --out out/migan-512-fp16.mlpackage
"""

import argparse
import glob
import importlib
import itertools
import os
import sys


DATASETS = {
    256: "places2_256_freeform",
    512: "places2_512_object",
}


def strip_prefixes(state):
    for prefix in ("module.", "model.", "generator.", "_orig_mod.", "net."):
        if state and all(k.startswith(prefix) for k in state):
            print(f"[arch] strip prefix {prefix}")
            state = {k[len(prefix):]: v for k, v in state.items()}
    return state


def load_generator(repo, weights_path, resolution, torch):
    sys.path.insert(0, repo)
    module = None
    for name in ("lib.model_zoo.migan_inference", "lib.model_zoo.migan"):
        try:
            module = importlib.import_module(name)
            print(f"[arch] import {name} ok")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[arch] import {name} failed: {type(exc).__name__}: {exc}")

    if module is None:
        raise RuntimeError("无法导入官方模型定义")

    obj = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return obj.eval(), "nn.Module"

    state = strip_prefixes(dict(obj))
    model = module.Generator(resolution=resolution)
    result = model.load_state_dict(state, strict=False)
    print(f"[arch] load missing={len(result.missing_keys)} "
          f"unexpected={len(result.unexpected_keys)}")
    return model.eval(), "state_dict"


def run_config(model, img, mask, cfg, torch, np):
    """按一种预处理组合跑一次，返回 0-255 的 uint8 图。"""
    in_norm, out_norm, invert, masked = cfg

    gray = mask.astype(np.float32) / 255.0
    if invert:
        gray = 1.0 - gray

    x = img.astype(np.float32) / 255.0
    if in_norm == "pm1":
        x = x * 2.0 - 1.0
    elif in_norm == "x255":
        x = x * 255.0

    if masked:
        # 先归一化再置零，和官方 dataloader 的顺序一致
        x = x * (1.0 - gray[..., None])

    t_img = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))
    t_mask = torch.from_numpy(gray[None, None].copy())
    if in_norm == "x255":
        t_mask = t_mask * 255.0

    with torch.no_grad():
        y = model(torch.cat([t_img, t_mask], dim=1))
    if isinstance(y, (list, tuple)):
        y = y[0]

    arr = y.detach().cpu().numpy()[0].transpose(1, 2, 0)
    if out_norm == "pm1to255":
        arr = (arr + 1.0) * 127.5
    elif out_norm == "x255":
        arr = arr * 255.0
    gen = np.clip(arr, 0, 255).astype(np.float32)

    # 官方 results 是「生成结果按遮罩贴回原图」之后的成品，
    # 这里做同样的事再比，否则洞外区域会被算成误差。
    m = mask.astype(np.float32)[..., None] / 255.0
    blended = img.astype(np.float32) * (1.0 - m) + gen * m
    return np.clip(blended, 0, 255).astype(np.uint8)


def find_reference(repo, resolution, sample):
    """官方结果图：优先 results/migan/<n>.png，其次 results/<n>.png。"""
    dataset = DATASETS.get(resolution)
    if dataset is None:
        return None, None
    base = os.path.join(repo, "examples", dataset)
    for sub in (os.path.join("results", "migan"), "results"):
        hit = find_file(os.path.join(base, sub), sample)
        if hit:
            return base, hit
    return base, None


IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def find_file(directory, stem):
    for ext in IMG_EXTS:
        path = os.path.join(directory, f"{stem}{ext}")
        if os.path.exists(path):
            return path
    return None


def pick_sample(base, sample):
    """256 / 512 两个数据集的图片命名和扩展名都不一致，找不到就退到目录里第一张。"""
    hit = find_file(os.path.join(base, "images"), sample)
    if hit:
        return sample

    hits = []
    for ext in IMG_EXTS:
        hits += glob.glob(os.path.join(base, "images", f"*{ext}"))
    if not hits:
        return None
    stem = os.path.splitext(os.path.basename(sorted(hits)[0]))[0]
    print(f"[sample] {sample} 不存在，改用 {stem}")
    return stem


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="MI-GAN")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--out", default="out/migan-512-fp16.mlpackage")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--sample", default="1")
    args = parser.parse_args()

    import numpy as np
    import torch
    import coremltools as ct
    from PIL import Image

    size = args.resolution
    repo = os.path.abspath(args.repo)

    pts = sorted(glob.glob(os.path.join(args.weights, "**", f"*{size}*.pt"), recursive=True))
    if not pts:
        print(f"[fatal] 没有匹配 {size} 的 .pt", file=sys.stderr)
        return 1
    print(f"[weights] {pts[0]}")

    model, kind = load_generator(repo, pts[0], size, torch)
    print(f"[weights] {kind}")

    # ---- 样例 + 官方结果 ----
    base, ref_path = find_reference(repo, size, args.sample)
    stem = pick_sample(base, args.sample)
    if stem is None:
        print(f"[fatal] {base}/images 下没有样例图", file=sys.stderr)
        return 2
    if stem != args.sample:
        _, ref_path = find_reference(repo, size, stem)

    img_path = find_file(os.path.join(base, "images"), stem)
    mask_path = find_file(os.path.join(base, "masks"), stem)

    if img_path is None or mask_path is None:
        print(f"[fatal] 缺少样例 {base}/images|masks/{stem}", file=sys.stderr)
        return 2

    img_np = np.array(Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC))
    mask_np = np.array(Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST))

    ref_np = None
    if ref_path:
        ref_np = np.array(Image.open(ref_path).convert("RGB").resize((size, size), Image.BICUBIC))
        print(f"[oracle] 官方结果 {ref_path}")
    else:
        print("[oracle] 没找到官方结果，退回默认组合")

    # ---- 标定 ----
    if ref_np is not None:
        print("[calib] 与官方输出逐像素比 MAE（越小越接近标准答案）")
        results = []
        for cfg in itertools.product(("01", "pm1", "x255"),
                                     ("x255", "pm1to255", "identity"),
                                     (False, True),
                                     (False, True)):
            out = run_config(model, img_np, mask_np, cfg, torch, np)
            mae = float(np.abs(out.astype(np.float32) - ref_np.astype(np.float32)).mean())
            results.append((mae, cfg, out))
            print(f"        in={cfg[0]:4} out={cfg[1]:9} inv={str(cfg[2]):5} "
                  f"masked={str(cfg[3]):5} -> MAE={mae:7.2f}")

        results.sort(key=lambda r: r[0])
        best_mae, cfg, best_out = results[0]
        print(f"[calib] 最优 {cfg} MAE={best_mae:.2f}")
        if best_mae > 25:
            print(f"[fatal] 最优 MAE={best_mae:.1f}，与官方实现差距过大，模型不可用",
                  file=sys.stderr)
            return 3
        if best_mae > 12:
            print(f"[warn ] MAE={best_mae:.1f} 偏高，请看 preview-{size}.png 人工确认")
    else:
        # 512 上标定出来的组合：输入 0-1、mask 反相（1=已知）、输出 (x+1)*127.5
        cfg = ("01", "pm1to255", True, False)
        best_mae = -1.0
        best_out = run_config(model, img_np, mask_np, cfg, torch, np)

    in_norm, out_norm, invert, masked = cfg

    # ---- 封装成 App 需要的接口 ----
    class Wrapper(torch.nn.Module):
        def __init__(self, inner, in_norm, out_norm, invert, masked):
            super().__init__()
            self.inner = inner
            self.in_norm = in_norm
            self.out_norm = out_norm
            self.invert = invert
            self.masked = masked

        def forward(self, image, mask):
            gray = mask.mean(dim=1, keepdim=True)
            if self.invert:
                gray = 1.0 - gray

            x = image
            if self.in_norm == "pm1":
                x = x * 2.0 - 1.0
            elif self.in_norm == "x255":
                x = x * 255.0
            if self.masked:
                x = x * (1.0 - gray)
            if self.in_norm == "x255":
                gray = gray * 255.0

            out = self.inner(torch.cat([x, gray], dim=1))
            if isinstance(out, (list, tuple)):
                out = out[0]

            if self.out_norm == "pm1to255":
                out = (out + 1.0) * 127.5
            elif self.out_norm == "x255":
                out = out * 255.0
            # coremltools 不允许给输出 ImageType 设 scale，这里必须已经落在 0-255
            return torch.clamp(out, 0.0, 255.0)

    wrapped = Wrapper(model, in_norm, out_norm, invert, masked).eval()

    dummy_image = torch.zeros(1, 3, size, size)
    dummy_mask = torch.zeros(1, 3, size, size)
    half = size // 8
    dummy_mask[:, :, size // 2 - half:size // 2 + half,
               size // 2 - half:size // 2 + half] = 1.0

    print("[trace] torch.jit.trace")
    try:
        with torch.no_grad():
            runnable = torch.jit.trace(wrapped, (dummy_image, dummy_mask), strict=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] trace 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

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
            outputs=[ct.ImageType(name="output", color_layout=ct.colorlayout.RGB)],
            convert_to="mlprogram",
            compute_precision=precision,
            minimum_deployment_target=ct.target.iOS18,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] coremltools 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mlmodel.save(args.out)

    total = 0
    for root, _, files in os.walk(args.out):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    print(f"[done ] {args.out}  ({total / 1e6:.1f} MB)")

    # ---- 四联图：输入 | 遮罩 | 官方 | 我的 ----
    try:
        panels = [Image.fromarray(img_np),
                  Image.fromarray(np.stack([mask_np] * 3, axis=-1))]
        if ref_np is not None:
            panels.append(Image.fromarray(ref_np))
        panels.append(Image.fromarray(best_out))

        gap = 8
        sheet = Image.new("RGB", (size * len(panels) + gap * (len(panels) - 1), size), (12, 12, 14))
        for i, p in enumerate(panels):
            sheet.paste(p, (i * (size + gap), 0))
        os.makedirs("out", exist_ok=True)
        out_png = f"out/preview-{size}.png"
        sheet.save(out_png)
        print(f"[preview] {out_png}（输入 | 遮罩 | 官方 | 我的）")
    except Exception as exc:  # noqa: BLE001
        print(f"[preview] 跳过: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
