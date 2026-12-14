# 阶段二：C# 基础闭环 —— 与 Python 黄金基线逐位对齐

> 目标：用 .NET 8 + Microsoft.ML.OnnxRuntime + OpenCvSharp4 复现整条推理管线，
> 对阶段一黄金基线做**三段对齐验收（误差 < 1e-3，实际 A/B 段逐位一致）**。
> 本文按"步骤明细 → 与阶段一的对比 → 阶段二暴露的问题（引出阶段三）"组织。

---

## 一、这个阶段为什么存在

阶段一产出的是 Python 侧自证（黄金基线三段数据），但生产环境（.NET 上位机）需要 C# 调用同一个模型。
阶段二回答的问题是：**换个语言、换个运行时，同一个 ONNX 模型能不能复现一模一样的结果？**

- 为什么不能"差不多就行"：检测框坐标差 1 个像素、置信度差 0.001，在缺陷判定阈值边缘就是"判 OK 还是判 NG"的分歧。部署侧必须与算法侧**数值一致**，阈值实验、复检闭环才有意义。
- 验收线 1e-3 的来源：跨语言浮点运算存在 ~1e-7 量级的固有噪声（float32 vs double 中间精度），1e-3 是"数值一致"的工程化表达——逐位一致是理想态，1e-3 内是可验收态。阶段二实测达到的是 **A/B 段逐位一致、C 段/端到端 ~1e-6**，远优于验收线。

---

## 二、步骤明细（每步：干什么 / 怎么干 / 通过什么干）

### 步骤 1：搭建解决方案骨架
- **干什么**：`IndustrialVision.sln` + `src/IndustrialVision.Onnx.Inference`（推理类库）+ `tests/IndustrialVision.Onnx.Tests`（xUnit）。
- **怎么干**：dotnet CLI（`new sln` / `new classlib` / `new xunit` / `sln add` / `add reference`），目标框架 net8.0（LTS，产线兼容性优先）。
- **为什么分库和测试**：类库是阶段四产线管线的复用件；测试是验收工具，不进产品代码。

### 步骤 2：选型与依赖
| 依赖 | 版本 | 选择理由 |
|---|---|---|
| Microsoft.ML.OnnxRuntime | **1.32.0** | ONNX Runtime 官方 C# 绑定；**与 Python 侧 onnxruntime 同版本号**——推理内核是同一个原生库，数值一致性最大化（B1 段测试实证：逐位一致） |
| OpenCvSharp4 + runtime.win | 4.14.0 | OpenCV 的 .NET 绑定。letterbox 的 resize/补边/通道转换与 Python opencv **同源实现**，从根上规避"两种 resize 算法对不齐"的风险 |
| xunit + Microsoft.NET.Test.Sdk | 模板默认 | .NET 生态标准测试栈 |

**为什么不选其他方案**：
- 不用 ML.NET（高层封装黑盒化，无法做分段控制与逐位对齐）；
- 不用纯 System.Drawing/SkiaSharp 手写图像处理（无法保证与 Python OpenCV 逐位一致）；
- 不用 TensorRT/Barracuda（生态不对口；GPU 加速统一到阶段三用 DirectML，匹配核显）。

### 步骤 3：实现 C# letterbox 预处理（A 段）
- **干什么**：原图 → 等比缩放 + 114 灰边 → BGR 转 RGB → HWC 转 CHW → /255 → `[1,3,640,640]` float32 张量，同时返回逆变换参数（scale、pad、原图尺寸）。
- **怎么干**：`Cv2.Resize / CopyMakeBorder / CvtColor`（OpenCV 同源内核）+ `Marshal.Copy` 逐行取像素 + `Span<float>` 单循环完成 HWC→CHW 重排与归一化（不产生中间数组）。
- **三个逐位一致的细节**（任何一个错都会让 A 段测试失败）：
  1. **银行家舍入**：Python `round()` 与 C# `Math.Round` 默认都是"四舍六入五取偶"，C# 显式声明 `MidpointRounding.ToEven`；
  2. **pad 分配规则**：`round(x-0.1)` / `round(x+0.1)` 分摊半像素 padding（ultralytics 同款公式）；
  3. **scale 用 double**：若用 float，1e-8 级误差会被 `round(w0*scale)` 的舍入边界放大。
- **验证**：A 段测试 max|diff| < 1e-6（实测逐位一致），且 scale/pad 与 golden JSON 记录一致。

### 步骤 4：实现推理封装（B 段）
- **干什么**：`InferenceSession` 加载 `yolov8n.onnx` → 输入 `DenseTensor<float>` → 输出 `[1,84,8400]`。
- **怎么干**：输入/输出名从 `Session.InputMetadata/OutputMetadata` 动态推断（不硬编码 `images/output0`）；**类别数从输出形状推断**（`[1, 4+C, 8400]` → C）——将来换 136 类 PCB 模型，C# 代码零改动，这正是"模型是资产"的落地。
- **验证**：
  - **B1（同输入隔离推理引擎）**：golden A 张量直接喂 C# ORT → 与 golden B 逐位一致（同一原生库、同一版本，证明推理引擎无差异）；
  - **B2（预处理+推理链）**：C# 预处理输出喂 C# ORT → 与 golden B 差异 < 1e-3（叠加验证整条张量链）。

### 步骤 5：实现后处理（C 段）
- **干什么**：`[1,84,8400]` → 最终检测框（原图坐标）。
- **怎么干**（与 Python 03 脚本逐行同构）：
  1. 逐候选取 80 类最大分数，`> 0.25` 才保留（严格大于，与 Python 一致）；
  2. 置信度降序 + **per-class 贪心 NMS**（仅同类比 IoU，等价官方 `agnostic=False`）；IoU 全程 float 运算（对齐 numpy float32 精度）；
  3. 坐标逆变换（减 pad、除 scale）→ **clip 到图边界** → maxDet 截断。
- **验证**：golden raw 喂 C# 后处理 vs golden JSON——数量、顺序、cls、conf、坐标全部对齐。

### 步骤 6：测试侧支持层（npy 读取器 + golden 访问）
- **干什么**：`NpyReader`（~70 行，解析 npy v1/v2 头 + float32 数据 → DenseTensor）；`Golden`（仓库根定位 + JSON 强类型反序列化）。
- **为什么自写 npy 解析器**：npy 格式极简（magic + 头字典 + 原始数据），自写换来**零第三方依赖**，且实现过程本身就是对 B 段内存布局的理解验证。

### 步骤 7：对齐测试矩阵（7 个测试，`dotnet test` 全绿）

| # | 测试 | 验证什么 | 容差 | 实测 |
|---|---|---|---|---|
| 1 | Preprocess_MatchesGoldenTensor | A 段：C# letterbox vs golden 预处理张量 | 1e-6 | 逐位一致 |
| 2 | Inference_SameInput_MatchesGoldenRawOutput | B1：同输入隔离推理引擎 | 1e-6 | 逐位一致 |
| 3 | Preprocess_Then_Inference_MatchesGoldenRawOutput | B2：C# 预处理+推理链 | 1e-3 | 逐位一致 |
| 4 | Postprocess_FromGoldenRaw_MatchesGoldenDetections | C 段：隔离后处理 | 1e-3 | ~1e-6 |
| 5 | EndToEnd_MatchesGoldenDetections | 端到端（139 图） | 1e-3 | ~1e-6 |
| 6 | EndToEnd_AllFiveImages_MatchGoldenDetections | 端到端 5 图全回归 | 1e-3 | ~1e-6 |
| 7 | Stage1Options_MatchGoldenContract | 参数契约（阈值/尺寸） | 精确 | 通过 |

### 步骤 8：调试实录 —— 一次真实的三段定位法实战
- **现象**：6/7 通过，端到端某图 `det[0].x2 = 641.3298 vs golden 640`。
- **定位**：640 恰为原图宽 → 联想 ultralytics 官方后处理有 `scale_boxes → clip_boxes`（框夹回图边界）→ 对照 03 脚本确认 clip 存在（第 158-159 行）→ C# 漏实现。
- **修复**：`Math.Clamp(x, 0, origWidth)`；原图尺寸经 `LetterBoxResult` 自描述传递（golden JSON 的 `orig_size` 字段提供了交叉验证）。
- **教训**：后处理的完整语义 = 解码 + NMS + 逆变换 + **clip**，漏一环就是 1.3 像素级的系统性偏差——这类偏差人工看"大概齐"，只有对齐测试能揪出来。

---

## 三、与阶段一的对比：互相验证了什么

| 维度 | 阶段一给了阶段二什么 | 阶段二回馈验证了阶段一什么 |
|---|---|---|
| 三段数据 | 分段定位的"标准答案"，C 段对不上时不用整链排查 | 三段设计可跨语言复用（Python 产 → C# 消费），不是一次性产物 |
| 自描述 JSON | scale/pad/orig_size/阈值都记录在案，C# 直接取用无需猜 | 自描述设计的必要性实证——clip 修复就是靠 `orig_size` |
| 参数契约 | IMGSZ/CONF/IOU 成为跨语言契约 | 契约测试（#7）把"参数也是基线的一部分"固化成代码 |
| 模型文件 | 同一个 onnx，两端零转换 | "换模型不改代码"从口号变成 `numClasses = outDims[1] - 4` 的一行事实 |
| 回归网 | —— | 阶段三改（GPU/INT8/内存池）每一步都有 7 项测试兜底 |

**一句话**：阶段一是"把正确性固化成文件"，阶段二是"证明另一个语言/运行时可以逐位复现这个正确性"——两者合起来才是完整的"可部署基线"。

---

## 四、阶段二暴露的问题（为什么需要阶段三）

1. **性能是黑盒**：功能正确了，但每段耗时多少？瓶颈在预处理、推理还是后处理？产线节拍（如 1 秒 20 帧）能不能扛住？——需要 BenchmarkDotNet 分段基准，而不是"感觉挺快"。
2. **高频流下的内存压力**：每帧新分配 DenseTensor（705,600 float ≈ 2.7MB）+ Mat + 中间数组；产线相机持续出图时 GC 频繁回收 → 卡顿尖峰——需要 ArrayPool 复用内存。
3. **CPU 独跑**：推理 ~50ms/帧（i5-10400），核显 UHD 630 闲置——DirectML 执行提供者的收益与精度影响需要量化数据。
4. **模型体积与算力**：FP32 onnx 12MB；INT8 量化可到 ~3MB 且提速，但精度损失多少？是否仍满足 1e-3 级验收？——需要量化 + 对齐测试联动。

**阶段三 = 性能优化**：DirectML GPU 加速 + ArrayPool 内存复用 + INT8 量化 + BenchmarkDotNet 分段压测，**每一项优化都要同时报告"速度收益"和"精度损失"，并用阶段二的 7 项对齐测试守护正确性**。

---

## 五、复现指南

```powershell
# 前置：.NET SDK 8+（本机 10.0.100，net8.0 runtime 8.0.18）；阶段一已产出 models/yolov8n.onnx 与 assets/golden
dotnet test tests/IndustrialVision.Onnx.Tests
```

## 六、产物清单
- `src/IndustrialVision.Onnx.Inference/`：`DetectionOptions`（参数契约）/ `LetterBoxPreprocessor`（A 段）/ `YoloOnnxDetector`（B 段 + 门面）/ `YoloPostprocessor`（C 段）/ `Detection`（结果模型）
- `tests/IndustrialVision.Onnx.Tests/`：`ParityTests`（7 项对齐测试）/ `NpyReader` / `Golden`
- 本文档 `docs/stage2.md`
