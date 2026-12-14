using IndustrialVision.Onnx.Inference.Preprocessing;
using IndustrialVision.Onnx.Inference.Postprocessing;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace IndustrialVision.Onnx.Inference;

/// <summary>
/// YOLOv8 ONNX 推理器：把"读图 → letterbox → 推理 → 后处理"组装成一条链。
/// 同时按段暴露 Preprocess / Infer / Postprocess——黄金基线的三段对齐测试
/// 与阶段三的分段性能压测都依赖分段入口，而不只是端到端黑盒。
/// </summary>
public sealed class YoloOnnxDetector : IDisposable
{
    private readonly InferenceSession _session;
    private readonly LetterBoxPreprocessor _preprocessor;
    private readonly YoloPostprocessor _postprocessor;
    private readonly string _inputName;
    private readonly string _outputName;

    public YoloOnnxDetector(string onnxPath, DetectionOptions? options = null)
    {
        options ??= DetectionOptions.Stage1Defaults;

        // GraphOptimizationLevel.EnableAll：ORT 会做算子融合等图级优化，
        // 数值语义不变（对齐测试验证这一点），收益在阶段三度量
        using var sessionOptions = new SessionOptions();
        sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        _session = new InferenceSession(onnxPath, sessionOptions);

        _inputName = _session.InputMetadata.Keys.Single();
        _outputName = _session.OutputMetadata.Keys.Single();

        // 类别数从模型输出形状推断：静态导出时输出为 [1, 4+C, 8400]
        int[] outDims = _session.OutputMetadata[_outputName].Dimensions;
        if (outDims.Length != 3 || outDims[1] < 5)
            throw new InvalidOperationException($"unexpected output shape [{string.Join(',', outDims)}]");
        int numClasses = outDims[1] - 4;

        _preprocessor = new LetterBoxPreprocessor(options.ImageSize, options.PadValue);
        _postprocessor = new YoloPostprocessor(
            numClasses, options.ConfThreshold, options.IouThreshold, options.MaxDetections);
    }

    /// <summary>A 段：图 → letterbox 输入张量（含逆变换参数）。</summary>
    public LetterBoxResult Preprocess(Mat bgr) => _preprocessor.Run(bgr);

    /// <summary>B 段：输入张量 → 模型原始输出 [1, 4+C, 8400]。</summary>
    public DenseTensor<float> Infer(LetterBoxResult input)
    {
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName, input.Tensor),
        };
        using var results = _session.Run(inputs);
        Tensor<float> output = results.Single(r => r.Name == _outputName).AsTensor<float>();
        return output.ToDenseTensor();
    }

    /// <summary>C 段：原始输出 → 最终检测框（原图坐标，已 clip 到图边界）。</summary>
    public IReadOnlyList<Detection> Postprocess(DenseTensor<float> raw, LetterBoxResult input) =>
        _postprocessor.Process(raw, input.Scale, input.PadLeft, input.PadTop, input.OrigWidth, input.OrigHeight);

    /// <summary>端到端：BGR Mat → 检测框。</summary>
    public IReadOnlyList<Detection> Detect(Mat bgr)
    {
        LetterBoxResult lb = Preprocess(bgr);
        DenseTensor<float> raw = Infer(lb);
        return Postprocess(raw, lb);
    }

    /// <summary>端到端：图片文件路径 → 检测框。</summary>
    public IReadOnlyList<Detection> Detect(string imagePath)
    {
        using var mat = Cv2.ImRead(imagePath, ImreadModes.Color);
        if (mat.Empty()) throw new FileNotFoundException($"cannot read image: {imagePath}");
        return Detect(mat);
    }

    public void Dispose() => _session.Dispose();
}
