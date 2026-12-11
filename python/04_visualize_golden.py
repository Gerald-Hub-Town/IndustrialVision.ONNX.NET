"""阶段一 04 号脚本（学习辅助）：把黄金标准检测结果画到原图上。

用途：让"黄金标准"从 JSON 数字变成看得见的图。
- 红框 + 类别名 + 置信度 = assets/golden 里 C 段数据的可视化
- 打开 assets/viz/ 下的图片，与 assets/baseline/ultralytics_baseline.json
  逐项对照，直观理解"黄金标准"到底固化了什么
"""
import json
from pathlib import Path

import cv2

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "assets" / "images"
GOLDEN = ROOT / "assets" / "golden"
OUT = ROOT / "assets" / "viz"

# 类别名称：ultralytics 对 detect 任务内置 COCO 80 类，按 cls_id 索引
MODEL_PATH = ROOT / "models" / "yolov8n.onnx"
NAMES = YOLO(str(MODEL_PATH)).names  # {0: 'person', 1: 'bicycle', ...}
assert len(NAMES) == 80, f"类别数异常: {len(NAMES)}"

BOX_COLOR = (0, 0, 255)      # 红框（BGR）
TEXT_COLOR = (255, 255, 255)


def draw(image_name: str, detections: list[dict]) -> None:
    img = cv2.imread(str(IMAGES / image_name))
    for d in detections:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 2)
        label = f"{NAMES[d['cls_id']]} {d['conf']:.2f}"
        # 文字底衬（黑）+ 文字（白），保证任何背景都可读
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 - 6 if y1 - 6 > th else y1 + th + 6
        cv2.rectangle(img, (x1, ty - th - 3), (x1 + tw + 3, ty + 3), (0, 0, 0), -1)
        cv2.putText(img, label, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
    cv2.imwrite(str(OUT / image_name), img)
    print(f"[ok] {image_name}: {len(detections)} 个框已画出 -> assets/viz/{image_name}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for json_file in sorted(GOLDEN.glob("*_detections.json")):
        record = json.loads(json_file.read_text(encoding="utf-8"))
        draw(record["image"], record["detections"])
    print("[done] 可视化图 -> assets/viz/（与 golden JSON 逐框对应）")


if __name__ == "__main__":
    main()
