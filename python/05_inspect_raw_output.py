"""阶段一 05 号脚本（学习辅助）：打开 B 段数据，看模型原始输出长什么样。

回答一个问题：[1, 84, 8400] 这 70 万个数字到底长什么样？
以及：其中一个数字是怎么变成 golden JSON 里的一条检测框的？
"""
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "assets" / "golden"
STEM = "000000000139"  # 客厅场景（唯一同时保存了 A/B/C 三段完整数据的图）

raw = np.load(GOLDEN / f"{STEM}_raw_output.npy")   # [1, 84, 8400]
print(f"B 段张量 shape: {raw.shape}  (= 1 张图, 84 个数字/候选, 8400 个候选)")

pred = raw[0]                        # [84, 8400]
boxes = pred[:4].T                   # [8400, 4]  每行 = (中心x, 中心y, 宽, 高)
scores = pred[4:].T                  # [8400, 80] 每行 = 80 个类别的概率

names = YOLO(str(ROOT / "models/yolov8n.onnx")).names

best_cls = scores.argmax(axis=1)     # 每个候选最像的类别
best_conf = scores.max(axis=1)       # 该类别的概率

# 看看 8400 个候选的"普遍状态"：绝大多数是背景，分数接近 0
print(f"\n8400 个候选中，最高类别分数 > 0.25 的只有 {int((best_conf > 0.25).sum())} 个，"
      f"其余 {8400 - int((best_conf > 0.25).sum())} 个都是低分背景噪声")

# 拿分数最高的 3 个候选，看看它们的 84 个数字长什么样
top = np.argsort(-best_conf)[:3]
for rank, i in enumerate(top, 1):
    cx, cy, w, h = boxes[i]
    print(f"\n第 {rank} 名候选 #格{i}:")
    print(f"  前 4 个数字(框位置): 中心=({cx:.1f}, {cy:.1f}) 大小={w:.1f}x{h:.1f}（640x640 图上像素）")
    k = best_cls[i]
    print(f"  后 80 个数字(类别分数): 最高的是第 {k} 类 = {names[k]}, 分数 = {best_conf[i]:.4f}")

# 现场把第 1 名候选变成 golden JSON 里的框（复现后处理的最后一步：坐标逆变换）
record = json.loads((GOLDEN / f"{STEM}_detections.json").read_text(encoding="utf-8"))
scale = record["letterbox"]["scale"]
pad_x, pad_y = record["letterbox"]["pad_xy"]

i = top[0]
cx, cy, w, h = boxes[i]
x1 = (cx - w / 2 - pad_x) / scale    # 640 空间 -> 原图坐标：先减灰边，再除缩放比
y1 = (cy - h / 2 - pad_y) / scale
x2 = (cx + w / 2 - pad_x) / scale
y2 = (cy + h / 2 - pad_y) / scale
print(f"\n--- 后处理最后一步演示：第 1 名候选 -> 原图坐标 ---")
print(f"现场计算: bbox=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}), conf={best_conf[i]:.4f}")
print(f"golden JSON 第 1 条: bbox={record['detections'][0]['bbox_xyxy']}, "
      f"conf={record['detections'][0]['conf']}, cls={record['detections'][0]['cls_id']}")
print("（两者应一致 —— 这就是 B 段数字变成 C 段检测框的过程）")
