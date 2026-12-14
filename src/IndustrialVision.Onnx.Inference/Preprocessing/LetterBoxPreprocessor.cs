using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace IndustrialVision.Onnx.Inference.Preprocessing;

/// <summary>
/// letterbox 的完整输出：模型输入张量 + 逆变换参数（scale 与 pad）。
/// 逆变换参数随结果一起返回——它们是后处理把坐标换算回原图的必需信息，
/// 也是阶段一黄金基线 C 段 JSON 里记录的同款参数（自描述数据的好处）。
/// </summary>
public sealed record LetterBoxResult(
    DenseTensor<float> Tensor,
    double Scale,
    int PadLeft,
    int PadTop,
    int OrigWidth,
    int OrigHeight);

/// <summary>
/// letterbox 预处理：等比缩放 + 114 灰边 → BGR 转 RGB → HWC 转 CHW → /255 归一化。
/// 数学行为与 ultralytics LetterBox(center=True) 逐位对齐（Python 侧 03 脚本同款公式）：
/// 1. scale 取 640/高 与 640/宽 的最小值（等比，绝不拉伸变形）；
/// 2. 不足 640 的方向用 114 号灰补齐，pad 按 round(x-0.1)/round(x+0.1) 分摊（奇偶半像素的分配规则）；
/// 3. OpenCV 完成缩放/补边/通道转换（与 Python 侧 opencv 同源实现），归一化在托管侧完成。
/// </summary>
public sealed class LetterBoxPreprocessor
{
    private readonly int _size;
    private readonly byte _padValue;

    public LetterBoxPreprocessor(int size = 640, byte padValue = 114)
    {
        _size = size;
        _padValue = padValue;
    }

    public LetterBoxResult Run(Mat bgr)
    {
        if (bgr.Empty()) throw new ArgumentException("input Mat is empty");
        if (bgr.Channels() != 3) throw new ArgumentException($"expect 3-channel BGR, got {bgr.Channels()}");

        int h0 = bgr.Rows, w0 = bgr.Cols;

        // 1) 等比缩放比：double 计算，与 Python float64 语义一致（round 行为依赖这个精度）
        double scale = Math.Min((double)_size / h0, (double)_size / w0);
        int newW = (int)Math.Round(w0 * scale, MidpointRounding.ToEven);
        int newH = (int)Math.Round(h0 * scale, MidpointRounding.ToEven);

        // 2) pad 分配：半宽 padding 按 round(x-0.1) / round(x+0.1) 分摊；
        //    Math.Round 默认银行家舍入（ToEven），与 Python 3 的 round() 一致，必须显式声明
        double dw = (_size - newW) / 2.0;
        double dh = (_size - newH) / 2.0;
        int padLeft   = (int)Math.Round(dw - 0.1, MidpointRounding.ToEven);
        int padRight  = (int)Math.Round(dw + 0.1, MidpointRounding.ToEven);
        int padTop    = (int)Math.Round(dh - 0.1, MidpointRounding.ToEven);
        int padBottom = (int)Math.Round(dh + 0.1, MidpointRounding.ToEven);

        // 3) 缩放（仅尺寸变化时）+ 灰边填充
        using var canvas = new Mat();
        if (newW != w0 || newH != h0)
        {
            using var resized = new Mat();
            Cv2.Resize(bgr, resized, new Size(newW, newH), 0, 0, InterpolationFlags.Linear);
            Cv2.CopyMakeBorder(resized, canvas, padTop, padBottom, padLeft, padRight,
                BorderTypes.Constant, new Scalar(_padValue, _padValue, _padValue));
        }
        else
        {
            Cv2.CopyMakeBorder(bgr, canvas, padTop, padBottom, padLeft, padRight,
                BorderTypes.Constant, new Scalar(_padValue, _padValue, _padValue));
        }

        // 4) BGR → RGB（模型训练用的通道序）
        using var rgb = new Mat();
        Cv2.CvtColor(canvas, rgb, ColorConversionCodes.BGR2RGB);

        // 5) HWC(byte 0..255) → CHW(float32 0..1)：
        //    按通道平面重排，同时完成 /255 归一化。单循环完成两件事，避免中间数组。
        var tensor = new DenseTensor<float>(new[] { 1, 3, _size, _size });
        Span<float> flat = tensor.Buffer.Span;
        int rowBytes = (int)rgb.Step();
        var row = new byte[rowBytes];
        for (int c = 0; c < 3; c++)
        {
            int plane = c * _size * _size;
            for (int y = 0; y < _size; y++)
            {
                Marshal.Copy(rgb.Data + y * rowBytes, row, 0, rowBytes);
                int rowBase = plane + y * _size;
                for (int x = 0; x < _size; x++)
                {
                    flat[rowBase + x] = row[x * 3 + c] / 255f;
                }
            }
        }

        return new LetterBoxResult(tensor, scale, padLeft, padTop, w0, h0);
    }
}
