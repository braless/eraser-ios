#!/usr/bin/env python3
"""
MI-GAN 生成器 -> Core ML (.mlpackage)

权重：官方 Google Drive（gdown）里的 `migan_512_places2.pt`（29.6 MB）。
      注意它是 **state_dict**，不是 TorchScript —— 没有计算图，
      必须借官方仓库里的网络结构来实例化。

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
# 权重加载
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
    for name in (
        "lib.model_zoo.migan_inference",
        "lib.model_zoo.migan",
        "lib.model_zoo",
    ):
        try:
            module = importlib.import_module(name)
            print(f"[arch] import {name} ok")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[arch] import {name} failed: {type(exc).__name__}: {exc}")

    if module is None:
        return None

    classes = [n for n in dir(module) if isinstance(getattr(module, n), type)]
    print(f"[arch] classes: {classes}")

    candidates = [n for n in classes if "enerator" in n] or classes
    print(f"[arch] candidates: {candidates}")

    for name in candidates:
        cls = getattr(module, name)
        for kwargs in (
            {"resolution": resolution},
            {"img_size": resolution},
            {"size": resolution},
            {},
        ):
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
            if missing:
                print(f"         missing sample: {missing[:5]}")
            if unexpected:
                print(f"         unexpected sample: {unexpected[:5]}")

            if not missing and not unexpected:
                print(f"[arch] 命中 {name}")
                return model.eval()

    return None


# --------------------------------------------------------------------------- #
# 调用形态探测
# --------------------------------------------------------------------------- #

def probe(model, size, torch):
    """返回 (kind, output)。MI-GAN 生成器一般是 4 通道拼接输入。"""
    attempts = [
        ("concat4", lambda: model(torch.zeros(1, 4, size, size))),
        ("two_3_1", lambda: model(torch.zeros(1, 3, size, size), torch.zeros(1, 1, size, size))),
        ("two_3_3", lambda: model(torch.zeros(1, 3, size, size), torch.zeros(1, 3, size, size))),
    ]
    for kind, fn in attempts:
        try:
            with torch.no_grad():
                out = fn()
            if isinstance(out, (list, tuple)):
                out = out[0]
            print(f"[probe] {kind} ok -> {tuple(out.shape)}")
            return kind, out
        except Exception as exc:  # noqa: BLE001
            print(f"[probe] {kind} failed: {type(exc).__name__}: {str(exc)[:120]}")
    return None, None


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

    size = args.resolution
    tag = str(size)

    pts = sorted(glob.glob(os.path.join(args.weights, "**", "*.pt"), recursive=True))
    print("[weights] .pt 候选:")
    for p in pts:
        print(f"          {p} ({os.path.getsize(p) / 1e6:.1f} MB)")

    matched = [p for p in pts if tag in os.path.basename(p)]
    if not matched:
        print(f"[fatal] 没有匹配 {size} 的 .pt", file=sys.stderr)
        return 1

    weights_path = matched[0]
    print(f"[weights] 选用 {weights_path}")

    obj = torch.load(weights_path, map_location="cpu", weights_only=False)

    if isinstance(obj, torch.nn.Module):
        print("[weights] 直接是 nn.Module")
        model = obj.eval()
    elif isinstance(obj, dict):
        print(f"[weights] 是 state_dict，共 {len(obj)} 个张量，需要网络结构")
        state = strip_prefixes(dict(obj))
        model = build_from_state_dict(os.path.abspath(args.repo), state, size, torch)
        if model is None:
            print("[fatal] 无法用官方结构加载 state_dict", file=sys.stderr)
            return 2
    else:
        print(f"[fatal] 不认识的权重类型 {type(obj)}", file=sys.stderr)
        return 2

    import inspect
    try:
        src = inspect.getsource(type(model).forward)
        print("[arch] Generator.forward 源码:")
        print(src[:1500])
    except Exception as exc:  # noqa: BLE001
        print(f"[arch] 取不到 forward 源码: {type(exc).__name__}: {exc}")

    kind, _ = probe(model, size, torch)
    if kind is None:
        print("[fatal] 模型无法调用，输入形态未知", file=sys.stderr)
        return 3

    class Wrapper(torch.nn.Module):
        def __init__(self, inner, call_kind):
            super().__init__()
            self.inner = inner
            self.call_kind = call_kind

        def forward(self, image, mask):
            # 输入 [0,1] -> [-1,1]，MI-GAN 生成器按这个范围训练
            gray = mask.mean(dim=1, keepdim=True)
            if self.call_kind == "concat4":
                out = self.inner(torch.cat([image * 2.0 - 1.0, gray], dim=1))
            elif self.call_kind == "two_3_1":
                out = self.inner(image * 2.0 - 1.0, gray)
            else:
                out = self.inner(image * 2.0 - 1.0, mask)
            if isinstance(out, (list, tuple)):
                out = out[0]
            # 输出 [-1,1] -> [0,255]。coremltools 不允许给输出 ImageType 设 scale，
            # 所以在这里就还原成像素值。
            return torch.clamp((out + 1.0) * 127.5, 0.0, 255.0)

    wrapped = Wrapper(model, kind).eval()

    dummy_image = torch.zeros(1, 3, size, size)
    dummy_mask = torch.zeros(1, 3, size, size)
    dummy_mask[:, :, size // 2 - 32:size // 2 + 32, size // 2 - 32:size // 2 + 32] = 1.0

    print("[trace] torch.jit.trace")
    try:
        with torch.no_grad():
            runnable = torch.jit.trace(wrapped, (dummy_image, dummy_mask), strict=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] trace 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    with torch.no_grad():
        probe_out = runnable(dummy_image, dummy_mask)
    if isinstance(probe_out, (list, tuple)):
        probe_out = probe_out[0]
    print(f"[trace] out shape={tuple(probe_out.shape)} "
          f"min={float(probe_out.min()):.3f} max={float(probe_out.max()):.3f}")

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
                # 输出不能指定 shape，也不能设 scale —— 模型内部已经乘回 0-255
                ct.ImageType(name="output", color_layout=ct.colorlayout.RGB),
            ],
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

    # 预览三联图（用 torch 模块出图，coremltools.predict 只能在 macOS 跑）
    try:
        from PIL import Image

        repo = os.path.abspath(args.repo)
        sample = None
        hits = sorted(glob.glob(os.path.join(repo, "examples", "*", "images", "*")))
        hits = [h for h in hits if h.lower().endswith((".jpg", ".jpeg", ".png"))]
        if hits:
            sample = hits[0]

        if sample:
            print(f"[preview] 仓库样例 {os.path.basename(sample)}")
            img = np.array(Image.open(sample).convert("RGB").resize((size, size), Image.BICUBIC))
        else:
            print("[preview] 无样例图，改用合成图")
            rng = np.random.default_rng(7)
            img = rng.integers(70, 190, size=(size, size, 3), dtype=np.uint8)
            img[170:370, 190:340] = np.array([225, 85, 70], dtype=np.uint8)

        cy, cx, half = size // 2, size // 2, size // 6
        mask = np.zeros((size, size), dtype=np.uint8)
        mask[cy - half:cy + half, cx - half:cx + half] = 255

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

        hole = float(np.abs(out_img[cy - half:cy + half, cx - half:cx + half].astype(np.float32)
                            - img[cy - half:cy + half, cx - half:cx + half].astype(np.float32)).mean())
        outside = float(np.abs(out_img[0:40, 0:40].astype(np.float32)
                               - img[0:40, 0:40].astype(np.float32)).mean())
        print(f"[preview] hole_changed={hole:.2f} outside_kept={outside:.2f}")

        # 诊断：洞外区域逐通道相关性，用来判断是通道顺序问题还是归一化问题
        keep = mask < 128
        inp = img.astype(np.float32)
        outp = out_img.astype(np.float32)
        for i in range(3):
            for j in range(3):
                a = inp[..., i][keep]
                b = outp[..., j][keep]
                if a.std() < 1e-3 or b.std() < 1e-3:
                    continue
                print(f"[diag] corr in{i} -> out{j} = {float(np.corrcoef(a, b)[0, 1]):+.3f}")
        for c in range(3):
            print(f"[diag] ch{c}: in_mean={inp[..., c][keep].mean():6.1f} "
                  f"out_mean={outp[..., c][keep].mean():6.1f} "
                  f"out_min={outp[..., c].min():6.1f} out_max={outp[..., c].max():6.1f}")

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
