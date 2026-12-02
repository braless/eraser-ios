#!/usr/bin/env python3
"""
MI-GAN 生成器 -> Core ML (.mlpackage)

预处理**完全照抄**官方 `scripts/export_inference_model.py`：

    img  = (ToTensor()(img) - 0.5) * 2          # [-1, 1]
    mask = ToTensor()(mask)[0:1]                 # [0, 1]
    x    = cat([mask - 0.5, img * mask], dim=1)  # 4 通道：mask 在**第 0 通道**
    out  = G(x)
    y    = img * mask + out * (1 - mask)         # 贴回
    y    = y * 127.5 + 127.5                     # 回 0-255

之前一直用 [rgb, mask] 的顺序，属于结构性错误，任何归一化组合都救不回来。

标定用官方自带的 `examples/*/results/migan/` 当 oracle，逐像素算 MAE。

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


DATASETS = {256: "places2_256_freeform", 512: "places2_512_object"}
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def find_file(directory, stem):
    for ext in IMG_EXTS:
        path = os.path.join(directory, f"{stem}{ext}")
        if os.path.exists(path):
            return path
    return None


def pick_sample(base, sample):
    if find_file(os.path.join(base, "images"), sample):
        return sample
    hits = []
    for ext in IMG_EXTS:
        hits += glob.glob(os.path.join(base, "images", f"*{ext}"))
    if not hits:
        return None
    stem = os.path.splitext(os.path.basename(sorted(hits)[0]))[0]
    print(f"[sample] {sample} 不存在，改用 {stem}")
    return stem


def find_reference(repo, resolution, sample):
    dataset = DATASETS.get(resolution)
    if dataset is None:
        return None, None
    base = os.path.join(repo, "examples", dataset)
    for sub in (os.path.join("results", "migan"), "results"):
        hit = find_file(os.path.join(base, sub), sample)
        if hit:
            return base, hit
    return base, None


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


def roi_box(mask, np, expand=3.0, min_side_ratio=0.25):
    ys, xs = np.where(mask > 127)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    h, w = mask.shape[:2]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0 + 1, y1 - y0 + 1) * expand
    side = max(side, min(w, h) * min_side_ratio)
    side = int(min(round(side), min(w, h)))
    left = int(max(0, min(round(cx - side / 2), w - side)))
    top = int(max(0, min(round(cy - side / 2), h - side)))
    return left, top, side


def run_official(model, img, mask, invert, torch, np, size, use_roi):
    """照抄官方配方跑一次，返回 (贴回成品, 原始生成结果)，都是 uint8。"""
    from PIL import Image as PILImage

    m01 = mask.astype(np.float32) / 255.0
    if invert:
        m01 = 1.0 - m01

    if use_roi:
        box = roi_box(mask, np)
    else:
        box = None

    if box:
        left, top, side = box
        sub_img = img[top:top + side, left:left + side]
        sub_m = m01[top:top + side, left:left + side]
    else:
        left, top, side = 0, 0, img.shape[0]
        sub_img, sub_m = img, m01

    if side != size:
        sub_img = np.array(PILImage.fromarray(sub_img).resize((size, size), PILImage.BICUBIC))
        sub_m = np.array(
            PILImage.fromarray((sub_m * 255).astype(np.uint8)).resize((size, size), PILImage.NEAREST)
        ).astype(np.float32) / 255.0

    img_n = (sub_img.astype(np.float32) / 255.0 - 0.5) * 2.0      # [-1,1]
    t_img = torch.from_numpy(np.ascontiguousarray(img_n.transpose(2, 0, 1)[None]))
    t_mask = torch.from_numpy(sub_m[None, None].copy())

    x = torch.cat([t_mask - 0.5, t_img * t_mask], dim=1)           # [mask, r*m, g*m, b*m]
    with torch.no_grad():
        out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[0]

    y = t_img * t_mask + out * (1.0 - t_mask)                      # 贴回
    y = (y * 127.5 + 127.5).clamp(0, 255)

    arr = y.detach().cpu().numpy()[0].transpose(1, 2, 0).astype(np.float32)
    gen = out.detach().cpu().numpy()[0].transpose(1, 2, 0)
    gen = np.clip(gen * 127.5 + 127.5, 0, 255).astype(np.float32)

    if side != size:
        arr = np.array(
            PILImage.fromarray(arr.astype(np.uint8)).resize((side, side), PILImage.BICUBIC)
        ).astype(np.float32)
        gen = np.array(
            PILImage.fromarray(gen.astype(np.uint8)).resize((side, side), PILImage.BICUBIC)
        ).astype(np.float32)

    full = img.astype(np.float32).copy()
    full[top:top + side, left:left + side] = arr
    gen_full = img.astype(np.float32).copy()
    gen_full[top:top + side, left:left + side] = gen

    return (np.clip(full, 0, 255).astype(np.uint8),
            np.clip(gen_full, 0, 255).astype(np.uint8))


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

    pts = sorted(glob.glob(os.path.join(args.weights, "**", f"*{size}*.pt"), recursive=True),
                 key=lambda p: (0 if "places2" in os.path.basename(p) else 1, p))
    if not pts:
        print(f"[fatal] 没有匹配 {size} 的 .pt", file=sys.stderr)
        return 1
    print(f"[weights] {pts[0]}")

    model, kind = load_generator(repo, pts[0], size, torch)
    print(f"[weights] {kind}")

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
        print("[oracle] 没找到官方结果，无法标定")

    results = []
    if ref_np is not None:
        print("[calib] 官方配方 + 极性/ROI 组合，与官方输出比 MAE")
        for invert, use_roi in itertools.product((False, True), (False, True)):
            out, raw = run_official(model, img_np, mask_np, invert, torch, np, size, use_roi)
            mae = float(np.abs(out.astype(np.float32) - ref_np.astype(np.float32)).mean())
            results.append((mae, (invert, use_roi), out, raw))
            print(f"        invert={str(invert):5} roi={str(use_roi):5} -> MAE={mae:7.2f}")

        results.sort(key=lambda r: r[0])
        best_mae, cfg, best_out, _ = results[0]
        print(f"[calib] 最优 invert={cfg[0]} roi={cfg[1]} MAE={best_mae:.2f}")
        if best_mae > 8:
            print(f"[fatal] MAE={best_mae:.1f} 仍然偏高，权重可能和架构不匹配",
                  file=sys.stderr)
            return 3
    else:
        cfg = (True, False)
        best_mae = -1.0
        best_out, _ = run_official(model, img_np, mask_np, True, torch, np, size, False)
        results = [(0.0, cfg, best_out, best_out)]

    invert, _ = cfg

    class Wrapper(torch.nn.Module):
        """App 传进来：image 0-1 RGB、mask 0-1（白 = 要消除）。"""

        def __init__(self, inner, invert):
            super().__init__()
            self.inner = inner
            self.invert = invert

        def forward(self, image, mask):
            m = mask.mean(dim=1, keepdim=True)
            if self.invert:
                m = 1.0 - m

            img_n = image * 2.0 - 1.0
            out = self.inner(torch.cat([m - 0.5, img_n * m], dim=1))
            if isinstance(out, (list, tuple)):
                out = out[0]

            y = img_n * m + out * (1.0 - m)
            return torch.clamp(y * 127.5 + 127.5, 0.0, 255.0)

    wrapped = Wrapper(model, invert).eval()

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

    try:
        panels = [Image.fromarray(img_np),
                  Image.fromarray(np.stack([mask_np] * 3, axis=-1))]
        labels = ["input", "mask"]
        if ref_np is not None:
            panels.append(Image.fromarray(ref_np))
            labels.append("official")
        panels.append(Image.fromarray(best_out))
        labels.append(f"mine MAE={best_mae:.1f}")

        gap = 8
        sheet = Image.new("RGB", (size * len(panels) + gap * (len(panels) - 1), size), (12, 12, 14))
        for i, p in enumerate(panels):
            sheet.paste(p, (i * (size + gap), 0))
        os.makedirs("out", exist_ok=True)
        out_png = f"out/preview-{size}.png"
        sheet.save(out_png)
        print(f"[preview] {out_png}  ← {' | '.join(labels)}")
    except Exception as exc:  # noqa: BLE001
        print(f"[preview] 跳过: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
