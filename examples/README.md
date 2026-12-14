# Examples

This directory contains examples demonstrating how to use the MLPerf Inference
Endpoint Benchmarking System.

## Available Examples

### [01_LocalBenchmark](01_LocalBenchmark/)

Local model benchmarking with a small HuggingFace model, demonstrating custom
DataLoader and event hooks.

### [02_ServerBenchmarking](02_ServerBenchmarking/)

Benchmarking a real-world model served via open-source serving systems such as
[vLLM](https://github.com/vllm-project/vllm) and
[SGLang](https://github.com/sgl-project/sglang).

### [03_BenchmarkComparison](03_BenchmarkComparison/)

Compare `inference-endpoint` with [vLLM's](https://github.com/vllm-project/vllm)
benchmarking tool.

### [04_GPTOSS120B_Example](04_GPTOSS120B_Example/)

End-to-end example for benchmarking `openai/gpt-oss-120b` with vLLM or SGLang,
including YAML configs and Python scripts for AIME25, GPQA, and LiveCodeBench
accuracy evaluation.

### [05_Llama_Examples](05_Llama_Examples/)

Sample yaml configurations for benchmarking `meta-llama/Llama-3.1-8B-Instruct`
(offline + online) and `meta-llama/Llama-2-70b-chat-hf` (online).

### [08_Qwen3-VL-235B-A22B_Example](08_Qwen3-VL-235B-A22B_Example/)

Sample yaml configuration to benchmark the multimodal `Qwen/Qwen3-VL-235B-A22B`
model on a visual reasoning workload.

### [12_Personal_Assistant_Agent_Example](12_Personal_Assistant_Agent_Example/)

A personal assistant (computer-use) agent workload: one run measures
`MiniMaxAI/MiniMax-M3.1-Flash` serving performance on replayed computer-use
agent traffic (H Company `h_cua_perf`), then, on the same server, how well the
model completes 216 OSWorld desktop tasks through the CUA-Lite service.

## Getting Help

- For general usage: See main [README](../README.md)
- For development: See [DEVELOPMENT.md](../docs/DEVELOPMENT.md)
- For CLI reference: See
  [CLI_QUICK_REFERENCE.md](../docs/CLI_QUICK_REFERENCE.md)
