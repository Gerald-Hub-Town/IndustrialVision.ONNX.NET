using IndustrialVision.Onnx.Inference;
using IndustrialVision.Onnx.Inference.Preprocessing;
using IndustrialVision.Onnx.Tests.TestSupport;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using Xunit;

namespace IndustrialVision.Onnx.Tests;

/// <summary>
/// 阶段二验收：C# 管线对阶段一黄金基线的三段对齐 + 端到端回归。
///
/// 测试矩阵（三段定位法在 C# 侧的落地）：
///   A 段  Preprocess          ：C# letterbox vs golden 预处理张量
///   B1 段 同输入推理           ：golden A 张量喂 C# ORT vs golden raw 张量（隔离推理引擎）
///   B2 段 预处理+推理链        ：C# A → C# 推理 vs golden raw（叠加验证链路）
///   C 段  Postprocess         ：golden raw 喂 C# 后处理 vs golden detections.json（隔离后处理）
///   E2E  端到端               ：C# 全链路 vs golden detections.json（5 图全回归）
///
/// 验收线 1e-3；A/B 段预期逐位一致（容差收紧到 1e-6 以便尽早暴露漂移）。
/// </summary>
public class ParityTests
{
    private const double SegmentTol = 1e-6;   // A/B 段预期逐位一致
    private const double ParityTol = 1e-3;    // 验收线（C 段/端到端）

    private static YoloOnnxDetector CreateDetector() => new(Golden.ModelOnnx);

    private static double MaxAbsDiff(DenseTensor<float> a, DenseTensor<float> b)
    {
        Assert.Equal(a.Dimensions.ToArray(), b.Dimensions.ToArray());
        Span<float> sa = a.Buffer.Span, sb = b.Buffer.Span;
        double max = 0;
        for (int i = 0; i < sa.Length; i++)
        {
            double d = Math.Abs(sa[i] - sb[i]);
            if (d > max) max = d;
        }
        return max;
    }

    private static void AssertParity(IReadOnlyList<Inference.Postprocessing.Detection> actual, GoldenDetections expected, double tol)
    {
        Assert.Equal(expected.Detections.Count, actual.Count);
        for (int i = 0; i < actual.Count; i++)
        {
            var a = actual[i];
            var e = expected.Detections[i];
            Assert.True(a.ClsId == e.ClsId, $"det[{i}] cls {a.ClsId} != {e.ClsId}");
            Assert.True(Math.Abs(a.Conf - e.Conf) < tol, $"det[{i}] conf {a.Conf} vs {e.Conf}");
            float[] pa = [a.X1, a.Y1, a.X2, a.Y2];
            float[] pe = [e.X1, e.Y1, e.X2, e.Y2];
            for (int k = 0; k < 4; k++)
                Assert.True(Math.Abs(pa[k] - pe[k]) < tol, $"det[{i}] coord[{k}] {pa[k]} vs {pe[k]}");
        }
    }

    // ---------- A 段：预处理 ----------

    [Fact]
    public void Preprocess_MatchesGoldenTensor()
    {
        var stem = "000000000139";
        var expected = Golden.LoadPreprocessed(stem);
        var goldenDet = Golden.LoadDetections(stem);

        using var mat = Cv2.ImRead(Golden.ImagePath(stem), ImreadModes.Color);
        Assert.False(mat.Empty());
        using var detector = CreateDetector();
        var lb = detector.Preprocess(mat);

        // letterbox 参数也要对齐（golden JSON 是自描述的）
        Assert.Equal(goldenDet.Scale, lb.Scale, 12);
        Assert.Equal(goldenDet.PadLeft, lb.PadLeft);
        Assert.Equal(goldenDet.PadTop, lb.PadTop);

        double diff = MaxAbsDiff(lb.Tensor, expected);
        Assert.True(diff < SegmentTol, $"preprocess max|diff| = {diff}");
    }

    // ---------- B1 段：同一输入下，C# 推理引擎 vs golden raw ----------

    [Fact]
    public void Inference_SameInput_MatchesGoldenRawOutput()
    {
        var stem = "000000000139";
        var goldenA = Golden.LoadPreprocessed(stem);
        var goldenB = Golden.LoadRawOutput(stem);
        var goldenDet = Golden.LoadDetections(stem);

        using var detector = CreateDetector();
        var lb = new LetterBoxResult(goldenA, goldenDet.Scale, goldenDet.PadLeft, goldenDet.PadTop,
            goldenDet.OrigSize[1], goldenDet.OrigSize[0]);
        var actual = detector.Infer(lb);

        double diff = MaxAbsDiff(actual, goldenB);
        Assert.True(diff < SegmentTol, $"inference max|diff| = {diff}");
    }

    // ---------- B2 段：C# 预处理 + C# 推理的链路 ----------

    [Fact]
    public void Preprocess_Then_Inference_MatchesGoldenRawOutput()
    {
        var stem = "000000000139";
        var goldenB = Golden.LoadRawOutput(stem);

        using var mat = Cv2.ImRead(Golden.ImagePath(stem), ImreadModes.Color);
        using var detector = CreateDetector();
        var lb = detector.Preprocess(mat);
        var actual = detector.Infer(lb);

        double diff = MaxAbsDiff(actual, goldenB);
        Assert.True(diff < ParityTol, $"preprocess+inference max|diff| = {diff}");
    }

    // ---------- C 段：后处理 ----------

    [Fact]
    public void Postprocess_FromGoldenRaw_MatchesGoldenDetections()
    {
        var stem = "000000000139";
        var goldenB = Golden.LoadRawOutput(stem);
        var goldenDet = Golden.LoadDetections(stem);

        using var detector = CreateDetector();
        // goldenB 仅占位：Postprocess 不读取 lb.Tensor，只取逆变换参数与原图尺寸
        var lb = new LetterBoxResult(goldenB, goldenDet.Scale, goldenDet.PadLeft, goldenDet.PadTop,
            goldenDet.OrigSize[1], goldenDet.OrigSize[0]);
        var actual = detector.Postprocess(goldenB, lb);

        AssertParity(actual, goldenDet, ParityTol);
    }

    // ---------- 端到端 ----------

    [Fact]
    public void EndToEnd_MatchesGoldenDetections()
    {
        AssertEndToEnd("000000000139");
    }

    [Fact]
    public void EndToEnd_AllFiveImages_MatchGoldenDetections()
    {
        foreach (var stem in Golden.AllStems)
        {
            AssertEndToEnd(stem);
        }
    }

    private static void AssertEndToEnd(string stem)
    {
        var goldenDet = Golden.LoadDetections(stem);
        using var detector = CreateDetector();
        var actual = detector.Detect(Golden.ImagePath(stem));
        AssertParity(actual, goldenDet, ParityTol);
    }

    // ---------- 参数契约 ----------

    [Fact]
    public void Stage1Options_MatchGoldenContract()
    {
        foreach (var stem in Golden.AllStems)
        {
            var g = Golden.LoadDetections(stem);
            Assert.Equal(DetectionOptions.Stage1Defaults.ImageSize, g.ImageSize);
            Assert.Equal(DetectionOptions.Stage1Defaults.ConfThreshold, (float)g.ConfThres);
            Assert.Equal(DetectionOptions.Stage1Defaults.IouThreshold, (float)g.IouThres);
        }
    }
}
