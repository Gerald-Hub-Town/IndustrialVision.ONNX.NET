"""阶段一 02 号脚本：将 YOLOv8n 导出为 .onnx 格式。

选型与参数考量（为什么这样导出）：
1. format="onnx" + opset=17：
   ONNX 是"训练侧 → 部署侧"的标准中间表示。opset（算子集版本）选 17，
   是 ONNX Runtime 稳定支持且覆盖 YOLOv8 全部算子的成熟版本。
   opset 太低会导出失败，太高则下游推理引擎可能尚未支持。
2. dynamic=False（静态 shape，batch=1）：
   - 动态 shape（dynamic=True）允许任意 batch/分辨率，看似灵活，
     但推理引擎无法预先做内存计划优化，实际吞吐通常更差；
   - 产线视觉检测是"固定相机、固定分辨率、逐帧推理"的场景，
     静态 640x640 + batch=1 更贴合真实约束 —— 灵活性不是免费的。
   - 阶段四若需要批量推理，可再导出一份静态 batch=N 的变体。
3. simplify=True：用 onnxslim 折叠常量、合并算子，模型更小、图更简洁，
   对推理端友好（这是无损的结构优化，不改变计算结果）。
"""
import hashlib
import json
import shutil
from pathlib import Path

import onnx
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "yolov8n.pt"

EXPORT_KWARGS = dict(
    format="onnx",
    imgsz=640,
    opset=17,
    dynamic=False,
    simplify=True,
    batch=1,
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))  # 不存在时自动下载到 models/
    exported = Path(model.export(**EXPORT_KWARGS))  # ultralytics 返回导出文件路径

    # ultralytics 默认导出到权重同目录，统一收进 models/
    dest = MODELS_DIR / exported.name
    if exported.resolve() != dest.resolve():
        shutil.move(str(exported), dest)

    # 用 onnx 官方库做结构体检：输入输出 shape、opset —— 这是要写进文档的事实
    onnx_model = onnx.load(str(dest))
    inp = onnx_model.graph.input[0]
    out = onnx_model.graph.output[0]
    meta = {
        "model_file": dest.name,
        "source_weights": MODEL_PATH.name,
        "export_kwargs": EXPORT_KWARGS,
        "file_size_bytes": dest.stat().st_size,
        "sha256": sha256_of(dest),
        "opset": onnx_model.opset_import[0].version,
        "input": {"name": inp.name, "shape": [d.dim_value for d in inp.type.tensor_type.shape.dim]},
        "output": {"name": out.name, "shape": [d.dim_value for d in out.type.tensor_type.shape.dim]},
    }

    out_json = MODELS_DIR / "yolov8n_onnx_meta.json"
    out_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[done] ONNX 模型 -> {dest}")
    print("[done] 元信息（opset/shape/SHA256）-> models/yolov8n_onnx_meta.json")


if __name__ == "__main__":
    main()
