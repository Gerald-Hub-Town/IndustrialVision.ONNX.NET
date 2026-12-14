namespace IndustrialVision.Onnx.Inference;

/// <summary>
/// 检测参数。默认值与阶段一黄金基线的生成参数严格一致（Python 侧 03_build_golden_set.py）。
/// 参数是跨语言契约的一部分：任何一项与基线不一致，阶段二的对齐测试都会失败。
/// </summary>
public sealed record DetectionOptions
{
    /// <summary>模型输入边长（letterbox 目标画布，静态导出为 640x640）。</summary>
    public int ImageSize { get; init; } = 640;

    /// <summary>置信度阈值：候选最高类别分数大于该值才保留。</summary>
    public float ConfThreshold { get; init; } = 0.25f;

    /// <summary>NMS 的 IoU 阈值：同类候选重叠超过该值则抑制。</summary>
    public float IouThreshold { get; init; } = 0.7f;

    /// <summary>单图最多保留的检测数。</summary>
    public int MaxDetections { get; init; } = 300;

    /// <summary>letterbox 灰边灰度值（ultralytics 训练时的固定填充色，必须同值）。</summary>
    public byte PadValue { get; init; } = 114;

    /// <summary>阶段一基线参数（IMGSZ=640, CONF=0.25, IOU=0.7, MAX_DET=300, 灰边 114）。</summary>
    public static DetectionOptions Stage1Defaults { get; } = new();
}
