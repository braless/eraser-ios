#!/usr/bin/env python3
"""
MI-GAN 生成器 -> Core ML (.mlpackage)

权重：官方 Google Drive（gdown）里的 `migan_512_places2.pt`（29.6 MB）。
      它是 state_dict，不是 TorchScript，需要借官方仓库的网络结构实例化。

关键点：`Generator.forward(x)` 只接受 4 通道 rgb+mask，内部**不做任何归一化**，
        归一化和 mask 约定完全由调用方决定。所以这里不靠猜 —— 用网格搜索
        在真实样例图上试遍 (输入归一化 x 输出反归一化 x mask 极性)，
        以「洞外区域与原图的相关性」为评分自动选出正确组合。

为什么不用 HuggingFace 上的 migan_pipeline_v2.onnx：
    那是整条流水线，内部用 NonZero/ReduceMin/Range 动态算裁剪框，
    trace 会把尺寸固化成常量，模型只对 trace 时的 mask 位置有效；
    而且 onnx2torch 对图里的 Gather 直接报错。

用法:
    python tools/export_generator.py --repo MI-GAN --weights weights \
        --out out/migan-512-fp16.mlpackage
"""

import argparse
import glob
import importlib
import os
import sys


# --------------------------------------------------------------------------- #
# 权重
# --------------------------------------------------------------------------- #

def strip_prefixes(state):
    for prefix in ("module.", "model.", "generator.", "_orig_mod.", "net."):
        if state and all(k.startswith(prefix) for k in state):
            print(f"[arch] 去掉前缀 {prefix}")
            state = {k[len(prefix):]: v for k, v in state.items()}
    return state


def build_from_state_dict(repo, state, resolution, torch):
    sys.path.insert(0, repo)

    module = None
    for name in ("lib.model_zoo.migan_inference", "lib.model_zoo.migan", "lib.model_zoo"):
        try:
            module = importlib.import_module(name)
            print(f"[arch] import {name} ok")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[arch] import {name} failed: {type(exc).__name__}: {exc}")

    if module is None:
        return None

    classes = [n for n in dir(module) if isinstance(getattr(module, n), type)]
    candidates = [n for n in classes if "enerator" in n] or classes
    print(f"[arch] candidates: {candidates}")

    for name in candidates:
        cls = getattr(module, name)
        for kwargs in ({"resolution": resolution}, {"img_size": resolution},
                       {"size": resolution}, {}):
            try:
                model = cls(**kwargs)
            except Exception as exc:  # noqa: BLE001
                print(f"[arch] {name}(**{kwargs}) -> {type(exc).__name__}: {exc}")
                continue

            try:
                result = model.load_state_dict(state, strict=False)
            except Exception as exc:  # noqa: BLE001
                print(f"[arch] {name}(**{kwargs}) load -> {type(exc).__name__}: {exc}")
                continue

            missing = list(getattr(result, "missing_keys", []))
            unexpected = list(getattr(result, "unexpected_keys", []))
            print(f"[arch] {name}(**{kwargs}) load ok "
                  f"missing={len(missing)} unexpected={len(unexpected)}")
            if not missing and not unexpected:
                print(f"[arch] 命中 {name}")
                return model.eval()

    return None


# --------------------------------------------------------------------------- #
# 归一化网格搜索
# --------------------------------------------------------------------------- #

def evaluate(model, img_np, mask_np, cfg, size, torch, np):
    """跑一次前向，返回 (校正后 MAE, 逐通道 gain, 校正后输出图)。

    注意：不能用相关系数当评分 —— Pearson 对逐通道仿射不变，
    整体偏色的图照样能拿 0.86。必须用校正后的像素误差。
    """
    in_norm, out_norm, invert, order, masked = cfg

    gray = mask_np.astype(np.float32) / 255.0
    if invert:
        gray = 1.0 - gray

    src = img_np.astype(np.float32) / 255.0
    if order == "bgr":
        src = src[..., ::-1]

    x_img = torch.from_numpy(np.ascontiguousarray(src.transpose(2, 0, 1)[None]))
    m01 = torch.from_numpy(gray[None, None].copy())

    if in_norm == "pm1":
        x_img = x_img * 2.0 - 1.0
    elif in_norm == "x255":
        x_img = x_img * 255.0

    # 官方 dataloader 的顺序是「先归一化，再把洞置零」，
    # 洞在归一化空间里落在 0；先置零再归一化会变成 -1，分布完全不同。
    if masked:
        x_img = x_img * (1.0 - m01)

    x_mask = m01 * 255.0 if in_norm == "x255" else m01

    with torch.no_grad():
        y = model(torch.cat([x_img, x_mask], dim=1))
    if isinstance(y, (list, tuple)):
        y = y[0]

    arr = y.detach().cpu().numpy()[0].transpose(1, 2, 0)
    if out_norm == "pm1to255":
        arr = (arr + 1.0) * 127.5
    elif out_norm == "x255":
        arr = arr * 255.0
    # identity：输出本来就在 0-255
    if order == "bgr":
        arr = arr[..., ::-1]
    out = np.clip(arr, 0, 255).astype(np.uint8)

    keep = mask_np < 128
    gain = np.ones(3, dtype=np.float32)
    bias = np.zeros(3, dtype=np.float32)
    for c in range(3):
        s = img_np[..., c][keep].astype(np.float32)
        d = out[..., c][keep].astype(np.float32)
        if d.std() < 1e-3:
            continue
        design = np.stack([d, np.ones_like(d)], axis=1)
        coef, *_ = np.linalg.lstsq(design, s, rcond=None)
        gain[c], bias[c] = float(coef[0]), float(coef[1])

    corrected = np.clip(out.astype(np.float32) * gain + bias, 0, 255)
    mae = float(np.abs(corrected[keep] - img_np.astype(np.float32)[keep]).mean())

    return mae, gain, bias, corrected.astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="MI-GAN")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--out", default="out/migan-512-fp16.mlpackage")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    args = parser.parse_args()

    import numpy as np
    import torch
    import coremltools as ct
    from PIL import Image

    size = args.resolution
    tag = str(size)

    pts = sorted(glob.glob(os.path.join(args.weights, "**", "*.pt"), recursive=True))
    matched = [p for p in pts if tag in os.path.basename(p)]
    if not matched:
        print(f"[fatal] 没有匹配 {size} 的 .pt", file=sys.stderr)
        return 1

    weights_path = matched[0]
    print(f"[weights] {weights_path}")
    obj = torch.load(weights_path, map_location="cpu", weights_only=False)

    if isinstance(obj, torch.nn.Module):
        model = obj.eval()
    elif isinstance(obj, dict):
        print(f"[weights] state_dict，{len(obj)} 个张量")
        model = build_from_state_dict(os.path.abspath(args.repo), strip_prefixes(dict(obj)), size, torch)
        if model is None:
            print("[fatal] 无法用官方结构加载 state_dict", file=sys.stderr)
            return 2
    else:
        print(f"[fatal] 不认识的权重类型 {type(obj)}", file=sys.stderr)
        return 2

    # ---- 样例图 ----
    hits = sorted(glob.glob(os.path.join(os.path.abspath(args.repo), "examples", "*", "images", "*")))
    hits = [h for h in hits if h.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not hits:
        print("[fatal] 仓库里找不到样例图，无法标定归一化", file=sys.stderr)
        return 3

    print(f"[sample] {os.path.basename(hits[0])}")
    img_np = np.array(Image.open(hits[0]).convert("RGB").resize((size, size), Image.BICUBIC))

    cy, cx, half = size // 2, size // 2, size // 6
    mask_np = np.zeros((size, size), dtype=np.uint8)
    mask_np[cy - half:cy + half, cx - half:cx + half] = 255

    # ---- 网格搜索 ----
    print("[calib] 网格搜索（评分 = 校正后洞外 MAE，越小越好）")
    results = []
    for in_norm in ("01", "pm1", "x255"):
        for out_norm in ("x255", "pm1to255", "identity"):
            for invert in (False, True):
                for order in ("rgb", "bgr"):
                    for masked in (False, True):
                        cfg = (in_norm, out_norm, invert, order, masked)
                        mae, g, b, out = evaluate(model, img_np, mask_np, cfg, size, torch, np)
                        results.append((mae, cfg, g, b, out))
                        print(f"        in={in_norm:3} out={out_norm:8} inv={str(invert):5} "
                              f"{order} masked={str(masked):5} -> MAE={mae:6.2f} "
                              f"gain={np.round(g, 2).tolist()}")

    results.sort(key=lambda r: r[0])
    best_mae, cfg, gain, bias, best_out = results[0]
    in_norm, out_norm, invert, order, masked = cfg
    print(f"[calib] 最优 in={in_norm} out={out_norm} invert={invert} {order} "
          f"masked={masked} MAE={best_mae:.2f} gain={np.round(gain, 3).tolist()}")

    # 先把最优结果出图 —— 即使后面卡在阈值上也要有人眼可判的产物
    try:
        canvas = Image.new("RGB", (size * 3 + 16, size), (12, 12, 14))
        canvas.paste(Image.fromarray(img_np), (0, 0))
        canvas.paste(Image.fromarray(np.stack([mask_np] * 3, axis=-1)), (size + 8, 0))
        canvas.paste(Image.fromarray(best_out), (size * 2 + 16, 0))
        os.makedirs("out", exist_ok=True)
        canvas.save("out/preview.png")
        print("[preview] out/preview.png（已做色偏校正）")
    except Exception as exc:  # noqa: BLE001
        print(f"[preview] 跳过: {type(exc).__name__}: {exc}")

    if best_mae > 25:
        print(f"[fatal] 最优组合 MAE={best_mae:.1f} 过高，模型输出不可用",
              file=sys.stderr)
        return 4
    if best_mae > 12:
        print(f"[warn ] MAE={best_mae:.1f} 偏高，请人工确认 preview.png")

    # ---- 用最优参数封装 ----
    class Wrapper(torch.nn.Module):
        def __init__(self, inner, cfg, gain, bias):
            super().__init__()
            self.inner = inner
            self.in_norm, self.out_norm, self.invert, self.order, self.masked = cfg
            self.register_buffer("gain", torch.tensor(gain).view(1, 3, 1, 1))
            self.register_buffer("bias", torch.tensor(bias).view(1, 3, 1, 1))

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
                # 先归一化再置零，与官方 dataloader 一致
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
            # 烘进色偏校正，保证 Core ML 输出落在训练域
            return torch.clamp(out * self.gain + self.bias, 0.0, 255.0)

    wrapped = Wrapper(model, cfg, gain, bias).eval()

    dummy_image = torch.zeros(1, 3, size, size)
    dummy_mask = torch.zeros(1, 3, size, size)
    dummy_mask[:, :, cy - half:cy + half, cx - half:cx + half] = 1.0

    print("[trace] torch.jit.trace")
    try:
        with torch.no_grad():
            runnable = torch.jit.trace(wrapped, (dummy_image, dummy_mask), strict=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] trace 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5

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
        return 6

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mlmodel.save(args.out)

    total = 0
    for root, _, files in os.walk(args.out):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    print(f"[done ] {args.out}  ({total / 1e6:.1f} MB)")

    # ---- 预览三联图 ----
    try:
        canvas = Image.new("RGB", (size * 3 + 16, size), (12, 12, 14))
        canvas.paste(Image.fromarray(img_np), (0, 0))
        canvas.paste(Image.fromarray(np.stack([mask_np] * 3, axis=-1)), (size + 8, 0))
        canvas.paste(Image.fromarray(best_out), (size * 2 + 16, 0))
        os.makedirs("out", exist_ok=True)
        canvas.save("out/preview.png")
        print("[preview] out/preview.png")
    except Exception as exc:  # noqa: BLE001
        print(f"[preview] 跳过: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
