#!/usr/bin/env python3
"""
MI-GAN -> Core ML (.mlpackage)

路线（不需要 Google Drive，也不需要原始 .pkl 权重）：
    HuggingFace 官方 ONNX 全流程模型
        -> 常量折叠（Constant 节点 -> initializer）
        -> onnx2torch 转回 PyTorch
        -> torch.jit.trace
        -> coremltools 转 mlprogram

产出模型的接口（与 App 内部约定一致）：
    输入 image : 512x512 RGB，0-255（内部自动归一化）
    输入 mask  : 512x512 RGB，白色 = 要消除的区域（内部取均值转灰度）
    输出 image : 512x512 RGB

用法:
    pip install -r tools/requirements.txt
    python tools/export_coreml.py --out out/migan-512-fp16.mlpackage
"""

import argparse
import os
import sys
import urllib.request
from collections import Counter

ONNX_URL = (
    "https://huggingface.co/andraniksargsyan/migan/"
    "resolve/main/migan_pipeline_v2.onnx"
)


# --------------------------------------------------------------------------- #
# 下载
# --------------------------------------------------------------------------- #

def download(url: str, dest: str) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"[get ] cached {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")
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


# --------------------------------------------------------------------------- #
# 图诊断 + 修复
# --------------------------------------------------------------------------- #

def describe(model) -> dict:
    graph = model.graph
    op_counter = Counter(node.op_type for node in graph.node)

    print(f"[graph] nodes={len(graph.node)} initializers={len(graph.initializer)}")
    type_names = {1: "float32", 2: "uint8", 3: "int8", 6: "int32", 7: "int64", 10: "float16"}
    for i in graph.input:
        tt = i.type.tensor_type
        dims = [d.dim_value or d.dim_param for d in tt.shape.dim]
        print(f"[graph] input {i.name}: {type_names.get(tt.elem_type, tt.elem_type)} {dims}")
    for o in graph.output:
        tt = o.type.tensor_type
        dims = [d.dim_value or d.dim_param for d in tt.shape.dim]
        print(f"[graph] output {o.name}: {type_names.get(tt.elem_type, tt.elem_type)} {dims}")
    print("[graph] ops: " + ", ".join(f"{k}x{v}" for k, v in op_counter.most_common(25)))

    return {"ops": op_counter}


def fold_constants(model) -> int:
    """把 Constant 节点的张量搬进 graph.initializer。

    onnx2torch 的 Conv 转换器直接 graph.initializers[node.input[1]] 取权重，
    权重如果以 Constant 节点形式存在就会 KeyError。
    """
    import onnx

    graph = model.graph
    existing = {init.name for init in graph.initializer}

    keep = []
    folded = 0

    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            name = node.output[0]
            value = None
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    value = attr.t
            if value is not None and name not in existing:
                tensor = onnx.TensorProto()
                tensor.CopyFrom(value)
                tensor.name = name
                graph.initializer.append(tensor)
                existing.add(name)
                folded += 1
                continue
        keep.append(node)

    if folded:
        graph.ClearField("node")
        graph.node.extend(keep)

    print(f"[fold] Constant -> initializer: {folded}")
    return folded


def find_producer(model, tensor_name: str) -> str:
    for node in model.graph.node:
        if tensor_name in node.output:
            return f"op={node.op_type} inputs={list(node.input)}"
    for init in model.graph.initializer:
        if init.name == tensor_name:
            return "initializer（已存在，说明 onnx2torch 内部映射有问题）"
    return "未找到生产者"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="out/migan-512-fp16.mlpackage")
    parser.add_argument("--onnx", default="out/migan_pipeline_v2.onnx")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--skip-simplify", action="store_true")
    args = parser.parse_args()

    try:
        import numpy as np  # noqa: F401
        import torch
        import coremltools as ct
        import onnx
        import onnx2torch
    except ImportError as exc:
        print(f"[fatal] 缺少依赖: {exc}", file=sys.stderr)
        return 1

    print(f"[env  ] torch={torch.__version__} coremltools={ct.__version__}")

    onnx_path = download(ONNX_URL, args.onnx)

    print("[onnx ] loading graph")
    model = onnx.load(onnx_path)
    info = describe(model)

    fold_constants(model)

    if not args.skip_simplify:
        try:
            from onnxsim import simplify
            model, ok = simplify(model, check_n=0)
            print(f"[simpl] onnxsim ok={ok} nodes={len(model.graph.node)}")
            describe(model)
        except Exception as exc:  # noqa: BLE001
            print(f"[simpl] skipped onnxsim: {type(exc).__name__}: {exc}")

    print("[torch] onnx2torch.convert")
    try:
        inner = onnx2torch.convert(model).eval()
    except KeyError as exc:
        missing = str(exc).strip("'\"")
        print(f"[fatal] missing tensor: {missing}", file=sys.stderr)
        print(f"        producer: {find_producer(model, missing)}", file=sys.stderr)
        print(f"        ops: {info['ops'].most_common(15)}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] onnx2torch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"        ops: {info['ops'].most_common(15)}", file=sys.stderr)
        return 2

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
    # 注意：不能全 0。官方管线用 NonZero 求 mask 的 bbox，
    # 空 mask 会让 Gather 拿到空索引直接抛错。
    dummy_mask = torch.zeros(1, 3, size, size)
    _h = size // 8
    dummy_mask[:, :, size // 2 - _h:size // 2 + _h, size // 2 - _h:size // 2 + _h] = 1.0

    print("[trace] torch.jit.trace")
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrapped, (dummy_image, dummy_mask), strict=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] trace failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    print("[check] smoke run")
    with torch.no_grad():
        probe = traced(dummy_image, dummy_mask)
    print(f"        shape={tuple(probe.shape)} min={probe.min():.3f} max={probe.max():.3f}")
    if not torch.isfinite(probe).all():
        print("[fatal] output has NaN/Inf", file=sys.stderr)
        return 3

    # 关键校验：官方 pipeline 用 NonZero/ReduceMin/Range 动态算裁剪框，
    # trace 会把 Range 的尺寸固化成常量。如果不同位置的 mask 表现不一致，
    # 说明几何被写死了，这个模型不能用。
    print("[verify] mask 位置泛化校验")
    generalize_ok = True
    probe_image = torch.rand(1, 3, size, size)
    for tag, (cx, cy, half) in {
        "center": (size // 2, size // 2, size // 8),
        "offset": (size // 3, size * 2 // 3, size // 14),
    }.items():
        m = torch.zeros(1, 3, size, size)
        m[:, :, cy - half:cy + half, cx - half:cx + half] = 1.0
        with torch.no_grad():
            out = traced(probe_image, m)

        if tuple(out.shape[-2:]) != (size, size):
            print(f"        [{tag}] 输出尺寸异常 {tuple(out.shape)}")
            generalize_ok = False
            continue

        hole_changed = (out[:, :, cy - half:cy + half, cx - half:cx + half]
                        - probe_image[:, :, cy - half:cy + half, cx - half:cx + half]
                        ).abs().mean().item()
        outside_kept = (out[:, :, 0:16, 0:16] - probe_image[:, :, 0:16, 0:16]).abs().mean().item()
        print(f"        [{tag}] hole_changed={hole_changed:.4f} outside_kept={outside_kept:.4f}")

        if hole_changed < 1e-3:
            print(f"        [{tag}] 洞内没被修改 —— 模型没生效")
            generalize_ok = False
        if outside_kept > 0.02:
            print(f"        [{tag}] 洞外被改动 —— 裁剪几何被 trace 写死")
            generalize_ok = False

    if not generalize_ok:
        print("[fatal] 该 pipeline 模型对 mask 位置不泛化，无法用于 App。"
              "需要改用 generator-only 路线（官方 .pkl 权重 + export_inference_model）。",
              file=sys.stderr)
        return 5

    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32

    print(f"[coreml] converting ({args.precision}, {size}x{size})")
    try:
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
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] coremltools failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mlmodel.save(args.out)

    total = 0
    for root, _, files in os.walk(args.out):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    print(f"[done ] {args.out}  ({total / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
