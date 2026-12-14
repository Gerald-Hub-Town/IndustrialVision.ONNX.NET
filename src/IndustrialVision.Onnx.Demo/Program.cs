using System.Diagnostics;
using IndustrialVision.Onnx.Inference;
using IndustrialVision.Onnx.Inference.Postprocessing;
using OpenCvSharp;

// ============================================================================
// 阶段二演示：C# 推理管线跑 5 张基线图
//   1) 每张图画出 C# 检测框 → assets/viz_cs/（与 Python 侧 assets/viz/ 肉眼对比，框应完全重合）
//   2) 打印分段耗时（预处理/推理/后处理）—— 初步性能感受，正式基准在阶段三 BenchmarkDotNet
// ============================================================================

static string FindRepoRoot()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    for (int i = 0; i < 10 && dir is not null; i++)
    {
        if (Directory.Exists(Path.Combine(dir.FullName, "assets", "golden")))
            return dir.FullName;
        dir = dir.Parent;
    }
    throw new DirectoryNotFoundException("repo root (assets/golden) not found");
}

// COCO 80 类名（与 ultralytics names 顺序一致；PCB 模型将来换自己的类名表）
string[] cocoNames =
[
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
];

var root = FindRepoRoot();
var outDir = Path.Combine(root, "assets", "viz_cs");
Directory.CreateDirectory(outDir);

var goldenDir = Path.Combine(root, "assets", "golden");
string[] stems = Directory.GetFiles(goldenDir, "*_detections.json")
    .Select(f => Path.GetFileNameWithoutExtension(f)![..^"_detections".Length])
    .OrderBy(s => s, StringComparer.Ordinal)
    .ToArray();

Console.WriteLine($"=== C# 推理演示：{stems.Length} 张基线图，输出 {Path.GetRelativePath(root, outDir)} ===");
Console.WriteLine($"环境：.NET {Environment.Version}，ONNX Runtime CPU（阶段三引入 DirectML/GPU）\n");

using var detector = new YoloOnnxDetector(Path.Combine(root, "models", "yolov8n.onnx"));
var sw = new Stopwatch();
const int WarmupRuns = 2;
const int TimedRuns = 10;

foreach (var stem in stems)
{
    string imagePath = Path.Combine(root, "assets", "images", $"{stem}.jpg");
    using var src = Cv2.ImRead(imagePath, ImreadModes.Color);
    if (src.Empty())
    {
        Console.WriteLine($"{stem}: 图片读取失败，跳过");
        continue;
    }

    // ---- 预热（JIT、原生库加载、内存分配器稳定） ----
    for (int i = 0; i < WarmupRuns; i++) detector.Detect(src);

    // ---- 分段计时（各段独立计时，中位数） ----
    double[] preMs = new double[TimedRuns], infMs = new double[TimedRuns], postMs = new double[TimedRuns];
    double[] e2eMs = new double[TimedRuns];
    for (int i = 0; i < TimedRuns; i++)
    {
        sw.Restart(); var lb = detector.Preprocess(src); sw.Stop(); preMs[i] = sw.Elapsed.TotalMilliseconds;
        sw.Restart(); var raw = detector.Infer(lb); sw.Stop(); infMs[i] = sw.Elapsed.TotalMilliseconds;
        sw.Restart(); detector.Postprocess(raw, lb); sw.Stop(); postMs[i] = sw.Elapsed.TotalMilliseconds;

        sw.Restart(); detector.Detect(src); sw.Stop(); e2eMs[i] = sw.Elapsed.TotalMilliseconds;
    }
    Array.Sort(preMs); Array.Sort(infMs); Array.Sort(postMs); Array.Sort(e2eMs);

    // ---- 检测结果画框（与 Python 04 号脚本同款可视化） ----
    var dets = detector.Detect(src);
    foreach (var d in dets)
    {
        var rect = new Rect((int)d.X1, (int)d.Y1, (int)(d.X2 - d.X1), (int)(d.Y2 - d.Y1));
        Cv2.Rectangle(src, rect, Scalar.Red, 2);
        string label = $"{cocoNames[d.ClsId]} {d.Conf:F2}";
        var textPos = new Point((int)d.X1, Math.Max(12, (int)d.Y1 - 6));
        Cv2.PutText(src, label, textPos, HersheyFonts.HersheySimplex, 0.5, Scalar.Red, 1, LineTypes.AntiAlias);
    }
    string outPath = Path.Combine(outDir, $"{stem}.jpg");
    Cv2.ImWrite(outPath, src);

    Console.WriteLine(
        $"{stem}: {dets.Count} 框 | 预处理 {preMs[TimedRuns / 2]:F1} ms + 推理 {infMs[TimedRuns / 2]:F1} ms + 后处理 {postMs[TimedRuns / 2]:F1} ms | 端到端中位 {e2eMs[TimedRuns / 2]:F1} ms");
}

Console.WriteLine("\n提示：把 assets/viz_cs/ 与阶段一 Python 侧的 assets/viz/ 同名图并排打开 —— 框应完全重合（逐位一致的可视化证明）。");
