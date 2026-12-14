using Microsoft.ML.OnnxRuntime.Tensors;

namespace IndustrialVision.Onnx.Inference.Postprocessing;

/// <summary>
/// YOLOv8 后处理：模型原始输出 [1, 4+C, 8400] → 最终检测框（原图坐标）。
/// 与 Python 侧 03_build_golden_set.py 的手写实现逐行同构：
/// 1. 逐候选取 80 类（C 类）最大分数，大于置信度阈值才保留；
/// 2. 置信度降序 + per-class 贪心 NMS（仅同类比较 IoU，与官方 agnostic=False 语义一致）；
/// 3. 保留者做坐标逆变换（640 灰边空间 → 原图空间），按置信度降序输出。
/// </summary>
public sealed class YoloPostprocessor
{
    private readonly int _numClasses;
    private readonly float _confThres;
    private readonly float _iouThres;
    private readonly int _maxDet;

    public YoloPostprocessor(
        int numClasses,
        float confThreshold = 0.25f,
        float iouThreshold = 0.7f,
        int maxDetections = 300)
    {
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        _numClasses = numClasses;
        _confThres = confThreshold;
        _iouThres = iouThreshold;
        _maxDet = maxDetections;
    }

    /// <summary>候选的解码后形态（640 空间 xyxy）。</summary>
    private readonly record struct Candidate(
        int Idx, float Conf, int Cls,
        float X1, float Y1, float X2, float Y2);

    public IReadOnlyList<Detection> Process(
        DenseTensor<float> raw,
        double scale, int padLeft, int padTop,
        int origWidth, int origHeight)
    {
        int anchors = raw.Dimensions[2];    // 8400
        int channels = raw.Dimensions[1];   // 4 + C
        if (channels != 4 + _numClasses)
            throw new ArgumentException($"raw output channels={channels}, expect 4+{_numClasses}");

        Span<float> data = raw.Buffer.Span; // NCHW 扁平布局：每段 anchors 个连续元素

        // 1) 逐候选解码：4 个框参数 + C 个类别分数（取最大者）
        var passed = new List<Candidate>();
        for (int i = 0; i < anchors; i++)
        {
            int bestCls = -1;
            float best = 0f;
            for (int c = 4; c < channels; c++)
            {
                float s = data[c * anchors + i];
                if (s > best)
                {
                    best = s;
                    bestCls = c - 4;
                }
            }

            if (best <= _confThres) continue; // 与 Python 侧一致：严格大于阈值才保留

            float cx = data[i], cy = data[anchors + i], w = data[2 * anchors + i], h = data[3 * anchors + i];
            passed.Add(new Candidate(
                i, best, bestCls,
                cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2));
        }

        if (passed.Count == 0) return Array.Empty<Detection>();

        // 2) 置信度降序（分数相等时按候选序号，保证确定性）
        passed.Sort((a, b) => a.Conf != b.Conf
            ? b.Conf.CompareTo(a.Conf)
            : a.Idx.CompareTo(b.Idx));

        // 3) per-class 贪心 NMS：每个候选只与"已保留"的同类候选比 IoU
        var kept = new List<Candidate>(passed.Count);
        foreach (var cand in passed)
        {
            bool suppressed = false;
            foreach (var k in kept)
            {
                if (k.Cls != cand.Cls) continue;
                if (IoU(k.X1, k.Y1, k.X2, k.Y2, cand.X1, cand.Y1, cand.X2, cand.Y2) > _iouThres)
                {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) kept.Add(cand);
        }

        // 4) 坐标逆变换：先减灰边、再除缩放比 → 原图坐标；clip 回图边界
        //    （ultralytics scale_boxes → clip_boxes 同款：候选中心可落在画布边缘，
        //    逆变换后 x2 可能超出原图宽，如 641.33 → 640）
        var result = new List<Detection>(Math.Min(kept.Count, _maxDet));
        foreach (var k in kept)
        {
            if (result.Count >= _maxDet) break;
            float x1 = (float)((k.X1 - padLeft) / scale);
            float y1 = (float)((k.Y1 - padTop) / scale);
            float x2 = (float)((k.X2 - padLeft) / scale);
            float y2 = (float)((k.Y2 - padTop) / scale);
            result.Add(new Detection(
                k.Cls, k.Conf,
                Math.Clamp(x1, 0f, origWidth),
                Math.Clamp(y1, 0f, origHeight),
                Math.Clamp(x2, 0f, origWidth),
                Math.Clamp(y2, 0f, origHeight)));
        }
        return result;
    }

    /// <summary>标准 IoU：float 全程（与 Python 侧 numpy float32 运算精度一致）。</summary>
    private static float IoU(float ax1, float ay1, float ax2, float ay2,
                             float bx1, float by1, float bx2, float by2)
    {
        float ix1 = Math.Max(ax1, bx1);
        float iy1 = Math.Max(ay1, by1);
        float ix2 = Math.Min(ax2, bx2);
        float iy2 = Math.Min(ay2, by2);
        float iw = Math.Max(0f, ix2 - ix1);
        float ih = Math.Max(0f, iy2 - iy1);
        float inter = iw * ih;
        float union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
        return union > 0f ? inter / union : 0f;
    }
}
