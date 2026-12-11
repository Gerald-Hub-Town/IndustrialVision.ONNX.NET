"""阶段一 01 号脚本：ultralytics 官方管线对 ONNX 模型跑单张图片推理基准。

为什么参考基准用 ONNX 模型而不是 .pt：
1. 同构原则：黄金标准评估集（03 号脚本）建立在静态 640x640 的 ONNX 模型上，
   参考基准必须与部署模式完全同构，否则数量对比无约束力。
   （实测教训：pt 动态模型 predict 时用最小矩形 letterbox，实际输入是
   480x640/640x480 等非方形，与静态方形 ONNX 的输出天然不同 —— 这不是 bug，
   是开发管线与部署管线的本质差异，但会污染黄金标准的比对。）
2. ultralytics 原生支持加载 .onnx 推理（内部调 onnxruntime），
   静态 shape 模型会自动用方形 640 输入，与我们的预处理完全一致。
3. 记录单张图片的基准耗时：warmup 后计时多次取中位数（抗抖动）。

默认参数说明（与 ultralytics predict 默认值一致，保证可比性）：
- imgsz=640    推理输入边长（letterbox 到 640x640）
- conf=0.25    置信度阈值
- iou=0.7      NMS 的 IoU 阈值
"""
import json
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "assets" / "images"
OUT_DIR = ROOT / "assets" / "baseline"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "yolov8n.onnx"  # 参考基准与部署模式同构：直接用 ONNX

IMGSZ = 640
CONF = 0.25
IOU = 0.7
REPEAT = 11  # 每张图计时 11 次，丢弃首次 warmup，取中位数


def infer_one(model: YOLO, img_path: Path) -> dict:
    """跑一次推理，返回结构化检测结果 + 耗时（毫秒）。"""
    t0 = time.perf_counter()
    results = model.predict(
        source=str(img_path), imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    r = results[0]
    boxes = r.boxes
    names = r.names  # 例如 {0: 'person', 16: 'dog', ...}
    detections = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        detections.append(
            {
                "bbox_xyxy": [round(float(v), 6) for v in boxes.xyxy[i].tolist()],
                "conf": round(float(boxes.conf[i]), 6),
                "cls_id": cls_id,
                "cls_name": names[cls_id],
            }
        )
    return {
        "image": img_path.name,
        "inference_time_ms": round(elapsed_ms, 3),
        "num_detections": len(detections),
        "detections": detections,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        raise SystemExit("models/yolov8n.onnx 不存在，请先运行 02_export_onnx.py")
    model = YOLO(str(MODEL_PATH))
    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    if not image_paths:
        raise SystemExit("assets/images 下没有图片，请先运行 00_download_test_images.py")

    # warmup：首次调用含模型加载与内核初始化，不代表稳态性能
    model.predict(source=str(image_paths[0]), imgsz=IMGSZ, verbose=False)

    records = []
    for p in image_paths:
        rec, times = None, []
        for k in range(REPEAT):
            rec = infer_one(model, p)
            times.append(rec["inference_time_ms"])
        # 丢弃第 1 次 warmup，取中位数
        rec["inference_time_ms"] = sorted(times[1:])[len(times[1:]) // 2]
        records.append(rec)
        print(
            f"[ok] {p.name}: {rec['num_detections']} 个目标, "
            f"中位耗时 {rec['inference_time_ms']} ms"
        )

    out_file = OUT_DIR / "ultralytics_baseline.json"
    out_file.write_text(
        json.dumps(
            {
                "model": MODEL_PATH.name,
                "imgsz": IMGSZ,
                "conf": CONF,
                "iou": IOU,
                "device": "cpu",
                "repeat": REPEAT,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[done] ultralytics 基准结果 -> {out_file}")


if __name__ == "__main__":
    main()
