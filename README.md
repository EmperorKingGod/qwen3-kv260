# Qwen3-0.6B on KV260

A research prototype for Qwen3-0.6B inference on the AMD Kria KV260. The CPU handles tokenization and prefill. The FPGA design exposes two reusable decode kernels for grouped-query attention (GQA) and INT8-weight matrix-vector multiplication (W8 GEMV). The same C++ kernels can be tested on a CPU without an FPGA.

这是一个面向 KV260 的 Qwen3-0.6B 推理原型。双头 GQA 在片上复用同组 K/V，并对两个查询分别计算在线 Softmax。W8 GEMV 使用逐输出行的 INT8 权重和 FP32 scale。运行时支持 BF16 KV、INT8 KV 和 BF16 K + INT8 V 三种硬件缓存格式，单批解码限制为 512 个位置。

| 目录 | 内容 |
| --- | --- |
| `src/`、`tests/` | 单头标量基线、打包 Attention、共享 GQA 核心及原生测试 |
| `hls/` | 算子级 HLS 仿真、综合入口和报告提取脚本 |
| `end_to_end/` | 推理运行时、模型准备、GQA/GEMV 顶层、KV260 构建和自检 |
| `tools/` | Qwen3 Attention 样本导出与 KV 格式误差分析 |

## 无板测试

安装支持 C++11 的 GCC。在 Windows 的 PowerShell 中，从仓库根目录执行以下两组 C++ 测试。若 G++ 未加入 PATH，可将第一条的 `g++` 替换为编译器路径，并给 `build_native.ps1` 传入同一路径。

```powershell
New-Item -ItemType Directory -Force build | Out-Null
g++ -std=c++11 -O2 -static -DDECODE_PACKED_TEST -DDECODE_COMPARE_BASELINE src/decode_attention.cpp src/decode_attention_packed.cpp tests/test_decode_attention.cpp -o build/test_packed.exe
.\build\test_packed.exe
.\end_to_end\build_native.ps1
```

这两组测试使用程序生成的输入，无需下载模型。要跑完整模型、重新生成硬件或执行 KV260 自检，请看 [端到端复现指南](end_to_end/README.md)。本仓库发布源码和测试。模型由脚本从 Qwen 官方仓库下载，HLS 与 Vivado 产物由构建脚本生成。

## 验证范围

CPU 原生测试用于验证算子数值。Vitis HLS 和 Vivado 脚本用于复现综合、RTL 协同仿真及布局布线；真实板卡性能需要在 KV260 上另行测量。当前公开版未提供实板吞吐或功耗数据。

## 参考与许可证

- [Qwen3-0.6B 官方模型](https://huggingface.co/Qwen/Qwen3-0.6B) 提供模型配置与权重。模型文件遵循其上游许可证。
- [TeLLMe FPGA](https://github.com/UCI-CORSA/TeLLMe_FPGA_2026) 与 [FlexLLM](https://github.com/Crazy-James26/FlexLLM/tree/main/Modules) 是本项目的研究参考。
- 仓库代码和文档采用 [MIT 许可证](LICENSE)。
