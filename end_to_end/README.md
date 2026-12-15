# 端到端复现

## 1. 软件模型与原生算子

在本目录安装 Python 3.11 或 3.12、NumPy 和 Tokenizers。下载脚本固定官方模型 revision 并验证 SHA-256。模型文件约 1.5 GB，W8 导出还需要约 0.6 GB。

```powershell
python -m pip install -r requirements.txt
python -m tools.download_weights models/qwen3-0.6b
python chatbot.py --model-dir models/qwen3-0.6b --prompt "What is 2 + 3?" --max-new 12 --benchmark
```

如果已有同一版本的官方权重，可用 `--model-dir` 指向模型目录。Windows 下编译原生 C++ 库并运行测试后，可以用同一模型验证 W8 解码。

```powershell
.\build_native.ps1
python -m tools.export_w8 models/qwen3-0.6b models/qwen3-w8
python chatbot.py --model-dir models/qwen3-0.6b --w8-dir models/qwen3-w8 `
  --backend native --library build/qwen3_fpga.dll --prompt "What is 2 + 3?" --max-new 12 --benchmark
```

Linux 下可以从本目录编译并运行同一测试。

```bash
mkdir -p build
g++ -O2 -std=c++11 -ffp-contract=off -I ../src -shared -fPIC src/gqa_top.cpp src/gemv_top.cpp -o build/libqwen3_fpga.so
g++ -O2 -std=c++11 -ffp-contract=off -I ../src src/gqa_top.cpp src/gemv_top.cpp tests/kernels.cpp -o build/kernels
./build/kernels
```

使用 `python -m tools.check_model --help` 查看对照 Transformers logits 的录制和验证选项。用 `python -m on_board_test.decode_profile --help` 查看定长上下文的分段计时。默认 Prefill 在 CPU 上执行。`--offload-prefill` 通过现有核逐 token 因果重放，用于功能联调。

## 2. 重新生成 KV260 硬件

在 Windows 安装 Vitis HLS、Vivado 2026.1 和 KV260 board files。从仓库根目录调用 PowerShell 构建脚本。选择一个存在的磁盘上的短 ASCII 路径，末级目录应尚未创建。

```powershell
.\end_to_end\build_hardware.ps1 -Scratch C:\qwenkv -Bitstream
```

默认从 PATH 查找 `vitis-run` 和 `vivado`。工具在其他目录时可通过 `-VitisRun` 和 `-Vivado` 传入对应的 `.bat` 路径。加 `-Cosim` 运行 RTL 协同仿真。省略 `-Bitstream` 可以只生成 Block Design，使用 `-NoBlockDesign` 则只综合并导出两个 HLS IP。

PS 通过 HPM0 控制两个核，PL 从 HP0 访问 PS DDR。位流和 HWH 生成到暂存目录的 `build/overlay`，GQA 和 GEMV 的寄存器头文件分别由相应的 HLS IP 导出。

## 3. 板上自检

在 KV260 的 PYNQ 环境中，将匹配的位流、HWH 和两个寄存器头文件放到本目录，并安装 Python 依赖。

```bash
python -m on_board_test.selftest qacc.bit xqwen3_gqa2_hw.h --gemv-header xqwen3_w8_gemv_hw.h
python chatbot.py --model-dir models/qwen3-0.6b --w8-dir models/qwen3-w8 \
  --backend kv260 --bitstream qacc.bit --register-header xqwen3_gqa2_hw.h \
  --gemv-register-header xqwen3_w8_gemv_hw.h --prompt "hello" --benchmark
```

硬件接口与缓存格式可在 `src/gqa_top.cpp`、`src/gemv_top.cpp` 和 `runtime/` 中查看。请保留配套的硬件产物和工具版本，以便复现板端结果。
