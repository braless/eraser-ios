#!/usr/bin/env python3
"""
用官方自带的结果当 oracle，标定预处理。

官方仓库里 places2_512_object/ 同时给了：
    images/1.png          输入
    masks/1.png           遮罩（白 = 要消除）
    results/migan/1.png   **官方实现跑出来的正确输出**

最后这个就是标准答案。之前的做法是拿「洞外区域和输入图的相关性」当评分，
那只是代理指标 —— 模型本来就不是无损重建，代理指标会误导。直接和官方
输出逐像素比，才是精确的。

用法:
    python tools/oracle_compare.py --repo MI-GAN --weights weights --sample 1
"""

import argparse
import glob
import importlib
import itertools
import os
import sys


def load_generator(repo, weights_path, resolution, torch):
    sys.path.insert(0, repo)
    module = None
    for name in ("lib.model_zoo.migan_inference", "lib.model_zoo.migan"):
        try:
            module = importlib.import_module(name)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[arch] import {name} failed: {exc}")

    if module is None:
        raise RuntimeError("无法导入官方模型定义")

    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(state, torch.nn.Module):
        return state.eval()

    for prefix in ("module.", "model.", "generator.", "_orig_mod."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}

    model = module.Generator(resolution=resolution)
    result = model.load_state_dict(state, strict=False)
    print(f"[arch] load missing={len(result.missing_keys)} "
          f"unexpected={len(result.unexpected_keys)}")
    return model.eval()


def run_config(model, img, mask, cfg, torch, np):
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

    # 官方 results 是贴回原图之后的成品，这里同样贴回再比
    m = mask.astype(np.float32)[..., None] / 255.0
    blended = img.astype(np.float32) * (1.0 - m) + gen * m
    return np.clip(blended, 0, 255).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="MI-GAN")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--sample", default="1")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--out", default="out/oracle.png")
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    repo = os.path.abspath(args.repo)
    base = os.path.join(repo, "examples", "places2_512_object")
    img_path = os.path.join(base, "images", f"{args.sample}.png")
    mask_path = os.path.join(base, "masks", f"{args.sample}.png")
    ref_path = os.path.join(base, "results", "migan", f"{args.sample}.png")

    for p in (img_path, mask_path, ref_path):
        if not os.path.exists(p):
            print(f"[fatal] 缺少 {p}", file=sys.stderr)
            return 1

    size = args.resolution
    img = np.array(Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC))
    mask = np.array(Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST))
    ref = np.array(Image.open(ref_path).convert("RGB").resize((size, size), Image.BICUBIC))
    print(f"[data] {args.sample}: image={img.shape} mask={mask.shape} ref={ref.shape}")

    pts = sorted(glob.glob(os.path.join(args.weights, "**", f"*{size}*.pt"), recursive=True))
    if not pts:
        print("[fatal] 找不到权重", file=sys.stderr)
        return 1
    print(f"[weights] {pts[0]}")

    model = load_generator(repo, pts[0], size, torch)

    print("[oracle] 逐组合和官方输出比 MAE（越小越接近标准答案）")
    rows = []
    for cfg in itertools.product(("01", "pm1", "x255"),
                                 ("x255", "pm1to255", "identity"),
                                 (False, True),
                                 (False, True)):
        out = run_config(model, img, mask, cfg, torch, np)
        mae = float(np.abs(out.astype(np.float32) - ref.astype(np.float32)).mean())
        rows.append((mae, cfg, out))
        print(f"        in={cfg[0]:4} out={cfg[1]:9} inv={str(cfg[2]):5} "
              f"masked={str(cfg[3]):5} -> MAE={mae:7.2f}")

    rows.sort(key=lambda r: r[0])
    best_mae, best_cfg, best_out = rows[0]
    print(f"\n[oracle] 最优 {best_cfg} MAE={best_mae:.2f}")
    print(f"[oracle] 判定: {'✅ 与官方一致' if best_mae < 4 else '❌ 仍有偏差'}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sheet = Image.new("RGB", (size * 4 + 24, size), (12, 12, 14))
    sheet.paste(Image.fromarray(img), (0, 0))
    sheet.paste(Image.fromarray(np.stack([mask] * 3, axis=-1)), (size + 8, 0))
    sheet.paste(Image.fromarray(ref), (size * 2 + 16, 0))
    sheet.paste(Image.fromarray(best_out), (size * 3 + 24, 0))
    sheet.save(args.out)
    print(f"[sheet] {args.out}  （输入 | 遮罩 | 官方 | 我的）")

    return 0


if __name__ == "__main__":
    sys.exit(main())
