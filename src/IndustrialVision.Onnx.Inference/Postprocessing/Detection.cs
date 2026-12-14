namespace IndustrialVision.Onnx.Inference.Postprocessing;

/// <summary>
/// 一条最终检测：原图坐标系（左上/右下两角）+ 类别 id + 置信度。
/// 对应阶段一黄金基线 C 段 detections.json 的每条记录。
/// </summary>
public sealed record Detection(
    int ClsId,
    float Conf,
    float X1, float Y1,
    float X2, float Y2);
