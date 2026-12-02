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


def roi_box(mask, np, expand=3.0, min_side_ratio=0.25):
    """mask 外接框外扩成正方形，和 App 里的 ROICropper 一个思路。"""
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


def normalize_separable_weights(model, torch):
    """对齐训练版的权重归一化。

    `lib/model_zoo/migan.py` 的 Conv2d.forward 里有：
        w = w * (w.square().sum(dim=[1,2,3]) + 1e-8).rsqrt()
    也就是每次前向都对卷积核做 L2 归一化。而 `migan_inference.py` 用的是
    普通 nn.Conv2d，没有这一步。若 checkpoint 存的是未归一化的原始权重，
    直接灌进推理版会得到结构对但数值全错的结果。

    L2 归一化是幂等的，已归一化的权重再算一次不变，所以默认执行是安全的。
    只处理 SeparableConv2d 的 conv1/conv2 —— fromrgb/torgb 和固定的
    downsample/upsample filter 在训练版里本来就不归一化。
    """
    count = 0
    sample = []
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Conv2d) or module.weight is None:
                continue
            if not (name.endswith("conv1") or name.endswith("conv2")):
                continue
            w = module.weight
            norm = w.square().sum(dim=[1, 2, 3], keepdim=True).sqrt()
            if len(sample) < 3:
                sample.append(round(float(norm.mean()), 3))
            w.div_(norm.add(1e-8))
            count += 1
    print(f"[norm] 归一化 {count} 个 conv 权重，前 3 个平均范数 {sample}")
    return model


def run_config(model, img, mask, cfg, torch, np, size, use_roi=True):
    """按一种预处理组合跑一次，返回 (贴回原图的成品, 原始生成结果)。"""
    from PIL import Image as PILImage

    in_norm, out_norm, invert, masked, order = cfg

    gray = mask.astype(np.float32) / 255.0
    if invert:
        gray = 1.0 - gray

    # 和官方流水线 / App 一致：先裁 mask 附近的正方形再放大到模型分辨率，
    # 否则洞在整帧里占比太小，模型会直接把原物体抄过去（幽灵）。
    box = roi_box(mask, np) if use_roi else None
    if box:
        left, top, side = box
        sub_img = img[top:top + side, left:left + side]
        sub_mask = mask[top:top + side, left:left + side]
    else:
        left, top, side = 0, 0, img.shape[0]
        sub_img, sub_mask = img, mask

    if side != size:
        sub_img = np.array(PILImage.fromarray(sub_img).resize((size, size), PILImage.BICUBIC))
        sub_mask = np.array(PILImage.fromarray(sub_mask).resize((size, size), PILImage.NEAREST))

    sub_gray = sub_mask.astype(np.float32) / 255.0
    if invert:
        sub_gray = 1.0 - sub_gray

    # 很多这类仓库走 OpenCV，权重是按 BGR 训的
    if order == "bgr":
        sub_img = sub_img[..., ::-1]

    x = sub_img.astype(np.float32) / 255.0
    if in_norm == "pm1":
        x = x * 2.0 - 1.0
    elif in_norm == "x255":
        x = x * 255.0

    if masked:
        x = x * (1.0 - sub_gray[..., None])

    t_img = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))
    t_mask = torch.from_numpy(sub_gray[None, None].copy())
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
    if order == "bgr":
        gen = gen[..., ::-1]

    if side != size:
        gen = np.array(
            PILImage.fromarray(gen.astype(np.uint8)).resize((side, side), PILImage.BICUBIC)
        ).astype(np.float32)

    gen_full = img.astype(np.float32).copy()
    gen_full[top:top + side, left:left + side] = gen

    # 官方 results 是「生成结果按遮罩贴回原图」之后的成品，这里做同样的事再比
    m = mask.astype(np.float32)[..., None] / 255.0
    blended = img.astype(np.float32) * (1.0 - m) + gen_full * m
    return np.clip(blended, 0, 255).astype(np.uint8), np.clip(gen_full, 0, 255).astype(np.uint8)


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
    parser.add_argument("--no-normalize", action="store_true",
                        help="跳过权重 L2 归一化（用于对比验证）")
    args = parser.parse_args()

    import numpy as np
    import torch
    import coremltools as ct
    from PIL import Image

    size = args.resolution
    repo = os.path.abspath(args.repo)

    # 权重目录里同时有 ffhq（人脸）和 places2（场景）两套，样例是 Places365，
    # 必须优先选 places2，否则等于拿人脸模型跑风景图。
    pts = sorted(glob.glob(os.path.join(args.weights, "**", f"*{size}*.pt"), recursive=True),
                 key=lambda p: (0 if "places2" in os.path.basename(p) else 1, p))
    if not pts:
        print(f"[fatal] 没有匹配 {size} 的 .pt", file=sys.stderr)
        return 1
    print(f"[weights] {pts[0]}")

    model, kind = load_generator(repo, pts[0], size, torch)
    print(f"[weights] {kind}")

    if not args.no_normalize:
        model = normalize_separable_weights(model, torch)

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
                                     (False, True),
                                     ("rgb", "bgr")):
            out, raw = run_config(model, img_np, mask_np, cfg, torch, np, size)
            mae = float(np.abs(out.astype(np.float32) - ref_np.astype(np.float32)).mean())
            results.append((mae, cfg, out, raw))
            print(f"        in={cfg[0]:4} out={cfg[1]:9} inv={str(cfg[2]):5} "
                  f"masked={str(cfg[3]):5} {cfg[4]} -> MAE={mae:7.2f}")

        results.sort(key=lambda r: r[0])
        best_mae, cfg, best_out, _ = results[0]
        print(f"[calib] 最优 {cfg} MAE={best_mae:.2f}")
        # 官方实现和这里的差异如果超过这个量级，模型一定有问题，不能发布。
        if best_mae > 8:
            print(f"[fatal] 最优 MAE={best_mae:.1f}，与官方实现差距过大，拒绝发布",
                  file=sys.stderr)
            print("[hint] 说明权重和 migan_inference.Generator 不匹配。"
                  "下一步应该用官方 scripts/export_inference_model 重新导出，"
                  "并把 .pkl 的 torch.load 改成 map_location='cpu' 绕过 CUDA 元数据。",
                  file=sys.stderr)
            return 3
    else:
        # 512 上标定出来的组合：输入 0-1、mask 反相（1=已知）、输出 (x+1)*127.5
        cfg = ("01", "pm1to255", True, False, "rgb")
        best_mae = -1.0
        best_out, _ = run_config(model, img_np, mask_np, cfg, torch, np, size)
        results = [(0.0, cfg, best_out, best_out)]

    in_norm, out_norm, invert, masked, order = cfg

    # ---- 封装成 App 需要的接口 ----
    class Wrapper(torch.nn.Module):
        def __init__(self, inner, in_norm, out_norm, invert, masked, order):
            super().__init__()
            self.inner = inner
            self.in_norm = in_norm
            self.out_norm = out_norm
            self.invert = invert
            self.masked = masked
            self.order = order

        def forward(self, image, mask):
            gray = mask.mean(dim=1, keepdim=True)
            if self.invert:
                gray = 1.0 - gray

            x = torch.flip(image, dims=[1]) if self.order == "bgr" else image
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
            if self.order == "bgr":
                out = torch.flip(out, dims=[1])
            # coremltools 不允许给输出 ImageType 设 scale，这里必须已经落在 0-255
            return torch.clamp(out, 0.0, 255.0)

    wrapped = Wrapper(model, in_norm, out_norm, invert, masked, order).eval()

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
        labels = ["input", "mask"]

        if ref_np is not None:
            panels.append(Image.fromarray(ref_np))
            labels.append("official")

        print("[preview] 前 4 名配置的原始生成结果（未贴回原图）：")
        for rank, (mae, c, _blended, raw) in enumerate(results[:4]):
            panels.append(Image.fromarray(raw))
            labels.append(f"#{rank + 1} {c} MAE={mae:.1f}")
            print(f"          #{rank + 1} {c} MAE={mae:.2f}")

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
