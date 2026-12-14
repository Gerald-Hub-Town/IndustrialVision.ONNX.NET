using System.Text.Json;
using System.Text.Json.Serialization;
using IndustrialVision.Onnx.Inference.Postprocessing;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace IndustrialVision.Onnx.Tests.TestSupport;

/// <summary>
/// 阶段一黄金基线的访问层：仓库根定位、C 段 JSON 反序列化、A/B 段 npy 加载。
/// </summary>
public static class Golden
{
    public static string RepoRoot { get; } = FindRepoRoot();

    public static string ModelOnnx => Path.Combine(RepoRoot, "models", "yolov8n.onnx");

    public static string ImagePath(string stem) => Path.Combine(RepoRoot, "assets", "images", $"{stem}.jpg");

    /// <summary>参与基线的 5 张图（stem）。000000000139 是唯一保存了 A/B 段张量的图。</summary>
    public static readonly string[] AllStems =
    [
        "000000000139", "000000039769", "000000184791", "000000289393", "000000480985",
    ];

    public static DenseTensor<float> LoadPreprocessed(string stem) =>
        NpyReader.Load(Path.Combine(RepoRoot, "assets", "golden", $"{stem}_preprocessed.npy"));

    public static DenseTensor<float> LoadRawOutput(string stem) =>
        NpyReader.Load(Path.Combine(RepoRoot, "assets", "golden", $"{stem}_raw_output.npy"));

    public static GoldenDetections LoadDetections(string stem)
    {
        string path = Path.Combine(RepoRoot, "assets", "golden", $"{stem}_detections.json");
        var dto = JsonSerializer.Deserialize<GoldenJson>(File.ReadAllText(path))
            ?? throw new InvalidDataException($"empty golden json: {path}");
        return new GoldenDetections(
            dto.OrigSize, dto.Letterbox.Scale,
            (int)dto.Letterbox.PadXy[0], (int)dto.Letterbox.PadXy[1],
            dto.ConfThres, dto.IouThres, dto.ImageSize,
            dto.Detections.Select(d => new Detection(
                d.ClsId, (float)d.Conf,
                (float)d.Bbox[0], (float)d.Bbox[1], (float)d.Bbox[2], (float)d.Bbox[3])).ToList());
    }

    private static string FindRepoRoot()
    {
        // 测试程序集位于 tests/.../bin/Debug/net8.0，向上找包含 assets/golden 的目录
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 10 && dir is not null; i++, dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "assets", "golden")))
                return dir.FullName;
        }
        throw new DirectoryNotFoundException("repo root (assets/golden) not found above " + AppContext.BaseDirectory);
    }

    private sealed class GoldenJson
    {
        [JsonPropertyName("orig_size")] public int[] OrigSize { get; set; } = [];
        [JsonPropertyName("imgsz")] public int ImageSize { get; set; }
        [JsonPropertyName("conf_thres")] public double ConfThres { get; set; }
        [JsonPropertyName("iou_thres")] public double IouThres { get; set; }
        [JsonPropertyName("letterbox")] public LetterboxJson Letterbox { get; set; } = new();
        [JsonPropertyName("detections")] public List<DetJson> Detections { get; set; } = [];
    }

    private sealed class LetterboxJson
    {
        [JsonPropertyName("scale")] public double Scale { get; set; }
        [JsonPropertyName("pad_xy")] public double[] PadXy { get; set; } = [];
    }

    private sealed class DetJson
    {
        [JsonPropertyName("bbox_xyxy")] public double[] Bbox { get; set; } = [];
        [JsonPropertyName("conf")] public double Conf { get; set; }
        [JsonPropertyName("cls_id")] public int ClsId { get; set; }
    }
}

public sealed record GoldenDetections(
    int[] OrigSize,
    double Scale,
    int PadLeft,
    int PadTop,
    double ConfThres,
    double IouThres,
    int ImageSize,
    IReadOnlyList<Detection> Detections);
