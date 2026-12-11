"""阶段一 03 号脚本：构建"黄金标准评估集"（golden set）——项目的度量衡。

三段式黄金数据的设计（这是本阶段最重要的工程决策）：

  [输入图片] --A: 预处理--> [1,3,640,640] 张量 --B: ONNX 推理--> [1,84,8400]
             --C: 后处理--> 检测框 xyxy / conf / cls（原图坐标）

  A 段（preprocessed.npy）：letterbox + RGB + CHW + /255 后的输入张量
  B 段（raw_output.npy）：  ONNX Runtime 的原始输出张量
  C 段（detections.json）： 最终检测框 + conf/cls + 全部阈值参数

为什么存三段而不是只存最终框：
阶段二用 C# 逐段复现 A→B→C，若最终结果对不上，有三段数据就能立即
定位漂移发生在哪一段（预处理漂移？推理数值误差？后处理算法差异？），
而不是整条链路盲猜。分段对齐是跨语言推理移植的标准调试手段。

文件体积控制：
A/B 段是 float32 大张量（每张约 4.9MB + 2.8MB），默认只为第一张图保存，
其余图片只存 C 段（ detections.json 很小）。对齐调试主要看一张完整链路
即可，需要时可加 --all-tensors 全量保存。

预处理必须与 ultralytics 完全一致，否则 B、C 段全部失真。实现要点：
- letterbox：等比缩放 + 114 灰边填充（上/下、左/右按 round(x-0.1)/round(x+0.1) 分配）
- BGR→RGB：OpenCV 读图是 BGR，模型训练用 RGB
- HWC→CHW + /255：模型期望归一化的 float32 通道优先张量
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "assets" / "images"
GOLDEN_DIR = ROOT / "assets" / "golden"
MODELS_DIR = ROOT / "models"
BASELINE_FILE = ROOT / "assets" / "baseline" / "ultralytics_baseline.json"

IMGSZ = 640
CONF_THRES = 0.25
IOU_THRES = 0.7
MAX_DET = 300
COLOR_PAD = (114, 114, 114)


# ---------- A 段：预处理（逐行对应 C# 端将来要复现的算法） ----------
def letterbox(img: np.ndarray, new_shape: int = IMGSZ):
    """等比缩放并填充到正方形。返回 (letterbox 图, 缩放比 r, float 填充 (dw, dh))。"""
    h0, w0 = img.shape[:2]
    r = min(new_shape / h0, new_shape / w0)  # 取小的缩放比，保证长边不超界
    new_unpad_w, new_unpad_h = round(w0 * r), round(h0 * r)
    dw, dh = (new_shape - new_unpad_w) / 2, (new_shape - new_unpad_h) / 2  # float，逆变换用
    if (h0, w0) != (new_unpad_h, new_unpad_w):
        img = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    # 与 ultralytics 一致：pad 按 round(x-0.1)/round(x+0.1) 分到两侧
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=COLOR_PAD)
    return img, r, (dw, dh)


def preprocess(img_bgr: np.ndarray):
    """BGR 图 -> [1,3,640,640] float32 张量。返回 (张量, 缩放比, float pad)。"""
    lb, r, pad = letterbox(img_bgr)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)          # BGR -> RGB
    chw = rgb.transpose(2, 0, 1)                        # HWC -> CHW
    blob = chw.astype(np.float32) / 255.0               # 归一化
    return blob[None, ...].copy(), r, pad               # [1,3,640,640]


# ---------- B 段：ONNX 推理 ----------
def infer_onnx(session: ort.InferenceSession, blob: np.ndarray) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: blob})[0]   # [1,84,8400]
    return output


# ---------- C 段：后处理 ----------
def xywh_to_xyxy(boxes_xywh: np.ndarray) -> np.ndarray:
    """(cx, cy, w, h) -> (x1, y1, x2, y2)。"""
    xyxy = boxes_xywh.copy()
    xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
    return xyxy


def iou_matrix(a: np.ndarray, b: np.ndarray) -> float:
    """两个框 [x1,y1,x2,y2] 的 IoU（交并比）。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_nms(xyxy: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray, iou_thres: float) -> list[int]:
    """贪心 NMS：按分数降序，保留最高分框，剔除同类中与其 IoU 超阈值的框。

    与 ultralytics 内部行为一致（agnostic=False）：不同类别之间互不抑制
    （官方实现是给坐标加 cls*7680 偏移，等价于"仅同类比较 IoU"）。
    手写的意义：C# 端也要实现同样的算法 —— 理解它才能对齐它。
    """
    order = np.argsort(-scores)  # 分数降序
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        suppress = [
            j for j in rest
            if cls_ids[j] == cls_ids[i] and iou_matrix(xyxy[i], xyxy[j]) > iou_thres
        ]
        order = np.array([j for j in rest if j not in suppress], dtype=rest.dtype)
    return keep[:MAX_DET]


def postprocess(raw: np.ndarray, r: float, pad: tuple[float, float], orig_hw: tuple[int, int]):
    """[1,84,8400] -> 原图坐标系的检测框列表。

    YOLOv8 输出布局（anchor-free，无 objectness 分支）：
    raw[0] 形状 [84, 8400]：前 4 行是 letterbox 坐标系的 (cx,cy,w,h)，
    后 80 行是各类别分数（模型内已过 sigmoid，导出后无需再算）。
    """
    pred = raw[0]                        # [84, 8400]
    boxes_cxcywh = pred[:4, :].T         # [8400, 4]
    cls_scores = pred[4:, :].T           # [8400, 80]

    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

    mask = confs > CONF_THRES
    boxes_cxcywh, confs, cls_ids = boxes_cxcywh[mask], confs[mask], cls_ids[mask]

    if len(confs) == 0:
        return []

    xyxy = xywh_to_xyxy(boxes_cxcywh)
    keep = greedy_nms(xyxy, confs, cls_ids, IOU_THRES)

    # 逆变换回原图坐标：先减 float pad，再除缩放比，最后裁剪到图内
    dw, dh = pad
    orig_h, orig_w = orig_hw
    detections = []
    for i in keep:
        x1, y1, x2, y2 = xyxy[i]
        x1, y1 = (x1 - dw) / r, (y1 - dh) / r
        x2, y2 = (x2 - dw) / r, (y2 - dh) / r
        x1, y1 = max(0.0, min(x1, orig_w)), max(0.0, min(y1, orig_h))
        x2, y2 = max(0.0, min(x2, orig_w)), max(0.0, min(y2, orig_h))
        detections.append(
            {
                # 注意：必须显式 float() 转为 Python float —— numpy 2.x 下
                # np.float32 与 Python float 混算结果仍是 np.float32，
                # json.dumps 无法序列化 numpy 标量（实测踩过的坑）
                "bbox_xyxy": [
                    round(float(x1), 6),
                    round(float(y1), 6),
                    round(float(x2), 6),
                    round(float(y2), 6),
                ],
                "conf": round(float(confs[i]), 6),
                "cls_id": int(cls_ids[i]),
            }
        )
    # 与 ultralytics baseline 对齐：按 conf 降序输出，便于逐项对比
    detections.sort(key=lambda d: -d["conf"])
    return detections


# ---------- 主流程 ----------
def main() -> None:
    ap = argparse.ArgumentParser(description="构建黄金标准评估集")
    ap.add_argument("--all-tensors", action="store_true", help="为全部图片保存 A/B 段大张量")
    args = ap.parse_args()

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    if not image_paths:
        raise SystemExit("assets/images 下没有图片，请先运行 00_download_test_images.py")

    onnx_path = MODELS_DIR / "yolov8n.onnx"
    if not onnx_path.exists():
        raise SystemExit("models/yolov8n.onnx 不存在，请先运行 02_export_onnx.py")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    baseline = (
        json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        if BASELINE_FILE.exists()
        else None
    )

    perf_records, golden_index = [], []
    for idx, p in enumerate(image_paths):
        img_bgr = cv2.imread(str(p))  # OpenCV 默认 BGR
        if img_bgr is None:
            raise SystemExit(f"无法读取图片 {p}")
        orig_h, orig_w = img_bgr.shape[:2]

        # A 段
        blob, r, pad = preprocess(img_bgr)
        if idx == 0 or args.all_tensors:
            np.save(GOLDEN_DIR / f"{p.stem}_preprocessed.npy", blob)

        # B 段（耗时统计：warmup 3 次 + 计时 20 次取中位数/均值）
        for _ in range(3):
            infer_onnx(session, blob)
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            raw = infer_onnx(session, blob)
            times.append((time.perf_counter() - t0) * 1000)
        if idx == 0 or args.all_tensors:
            np.save(GOLDEN_DIR / f"{p.stem}_raw_output.npy", raw)

        # C 段
        detections = postprocess(raw, r, pad, (orig_h, orig_w))
        record = {
            "image": p.name,
            "orig_size": [orig_h, orig_w],
            "imgsz": IMGSZ,
            "conf_thres": CONF_THRES,
            "iou_thres": IOU_THRES,
            "letterbox": {"scale": round(r, 8), "pad_xy": [round(pad[0], 8), round(pad[1], 8)]},
            "detections": detections,
        }
        out_json = GOLDEN_DIR / f"{p.stem}_detections.json"
        out_json.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        golden_index.append(
            {"image": p.name, "preprocessed": f"{p.stem}_preprocessed.npy" if idx == 0 or args.all_tensors else None,
             "raw_output": f"{p.stem}_raw_output.npy" if idx == 0 or args.all_tensors else None,
             "detections": out_json.name}
        )

        times_sorted = sorted(times)
        perf_records.append(
            {
                "image": p.name,
                "provider": session.get_providers()[0],
                "warmup_runs": 3,
                "timed_runs": len(times),
                "latency_ms_median": round(times_sorted[len(times) // 2], 3),
                "latency_ms_mean": round(sum(times) / len(times), 3),
                "latency_ms_p95": round(times_sorted[int(len(times) * 0.95) - 1], 3),
            }
        )
        print(f"[ok] {p.name}: {len(detections)} 个目标, "
              f"中位 {perf_records[-1]['latency_ms_median']} ms "
              f"({session.get_providers()[0]})")

        # sanity check：与 ultralytics 官方管线对比（存在 baseline 时）
        if baseline:
            base_rec = next((x for x in baseline["records"] if x["image"] == p.name), None)
            if base_rec:
                n_base, n_gold = base_rec["num_detections"], len(detections)
                note = "数量一致" if n_base == n_gold else f"数量不一致({n_base} vs {n_gold})需检查"
                print(f"     vs ultralytics: {note}")

    perf = {"model": "yolov8n.onnx", "records": perf_records}
    (GOLDEN_DIR / "perf_baseline.json").write_text(
        json.dumps(perf, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (GOLDEN_DIR / "index.json").write_text(
        json.dumps(golden_index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[done] 黄金标准三段数据 -> {GOLDEN_DIR}")
    print(f"[done] 推理耗时基准 -> {GOLDEN_DIR / 'perf_baseline.json'}")


if __name__ == "__main__":
    main()
