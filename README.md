# IndustrialVision.ONNX.NET

![.NET](https://img.shields.io/badge/.NET-8.0-512BD4) ![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![YOLOv8](https://img.shields.io/badge/YOLOv8-detect-blue) ![ONNX%20Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32-gray) ![License](https://img.shields.io/badge/license-MIT-green)

**从 .NET 工程师视角打通"工业视觉检测"的 AI 应用工程化落地全链路。**

本项目演示并实现：如何把一个在 Python 生态训练的目标检测模型（YOLOv8），通过 ONNX 标准中间表示部署到 .NET 侧，完成 **推理结果对齐 → 性能优化 → 模拟产线微架构** 的完整工程闭环。不是调库 demo，而是一份可复现、可度量、可迁移的工程实践记录。

## 为什么是"工业视觉 + ONNX"

- **ONNX 是训练与部署之间的标准桥梁**：Python 训练侧（PyTorch）→ ONNX → 任意推理端（C#/C++/Java），这是工业界部署 AI 模型的事实标准。
- **工业上位机市场是 .NET 的主场**：相机采集、运动控制、PLC 通讯的上位机软件大量运行在 .NET 栈上，"把 AI 推理塞进已有 .NET 产线软件"是真实高频需求。
- **全程可度量**：每个阶段都有验收标准（坐标误差 < 1e-3、FPS 对比表、GC 指标），拒绝"看起来能跑"。

## 项目路线图

| 阶段 | 内容 | 关键产出 | 状态 |
|---|---|---|---|
| 一 | Python 侧基准：加载 YOLOv8 → 导出 ONNX → 黄金标准评估集 | golden 三段数据 + 基准耗时 | 完成 `v0.1.0` |
| 二 | C# 基础闭环：预处理/推理/后处理重写，与 Python 结果对齐 | `Onnx.Inference` 库 + 对齐测试（误差 < 1e-3） | 完成 `v0.2.0` |
| 三 | 性能优化：GPU Provider + ArrayPool 内存池 + INT8 量化 + 压测 | BenchmarkDotNet 报告（FPS/延迟/GC） | 未开始 |
| 四 | 模拟产线：相机模拟 → 有界队列背压 → 异步消费 → 落库报警 | `Pipeline` 可运行演示 + 架构图 | 未开始 |

每阶段一份讲解文档（`docs/stage1.md` ~ `stage4.md`），覆盖"做了什么、为什么这么做、为什么不用别的方案"。

## 目录结构

```
IndustrialVision.ONNX.NET/
├── docs/                  # 各阶段讲解文档 + benchmark 报告
├── python/                # 阶段一：Python 基准脚本（编号即执行顺序）
├── models/                # 导出的 .onnx 部署权重 + 元信息
├── assets/
│   ├── images/            # 固定测试图（COCO val2017，SHA256 可校验）
│   ├── golden/            # 黄金标准三段数据（预处理张量/原始输出/检测框）
│   └── baseline/          # ultralytics 官方管线基准（最高参考）
├── src/                   # 阶段二起：C# 推理核心库 / 产线模拟
├── tests/                 # 阶段二起：Python↔C# 对齐测试
└── benchmarks/            # 阶段三：BenchmarkDotNet
```

## 快速开始（阶段二：C# 侧）

要求：.NET SDK 8+，且已完成阶段一（`models/yolov8n.onnx` 与 `assets/golden` 存在）。

```powershell
dotnet test tests/IndustrialVision.Onnx.Tests
# 7 项对齐测试全绿 = C# 管线与 Python 黄金基线逐位对齐（A/B 段 1e-6，端到端 ~1e-6）
```

测试矩阵与设计说明见 [docs/stage2.md](docs/stage2.md)。

## 快速开始（阶段一：Python 侧）

要求：Windows / Linux / macOS，Python 3.11。

```powershell
# 1. 创建虚拟环境（示例为 Miniconda；venv 亦可）
conda create -y -p .conda-env python=3.11
.conda-env\python.exe -m pip install -r python/requirements.txt

# 2. 按依赖顺序执行（02 在 01 之前：参考基准直接用 ONNX 模型，与部署模式同构）
.conda-env\python.exe python\00_download_test_images.py   # 下载固定测试图
.conda-env\python.exe python\02_export_onnx.py            # 导出 ONNX
.conda-env\python.exe python\01_infer_baseline.py         # ultralytics(ONNX) 推理基准
.conda-env\python.exe python\03_build_golden_set.py       # 生成黄金标准评估集
```

## 相关项目

姊妹项目 [SoftExamRAG.NET](https://github.com/Gerald-Hub-Town/SoftExamRAG.NET)：.NET 8 + Semantic Kernel 的 RAG 工程化实战（混合检索、Rerank、检索质量评估）。

## License

MIT
