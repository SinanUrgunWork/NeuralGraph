"""
src/serving/vllm_server.py
---------------------------
Fine-tuned Mistral-7B serving with vLLM.

NOTE: This script runs on a GPU server (Vast.ai, RunPod, Lambda Labs, etc.)
      vLLM does not run on CPU on a local machine.

WHAT IS vLLM?
    - 10-30x faster inference than Hugging Face Transformers
    - PagedAttention: manages KV cache efficiently
    - Continuous batching: optimizes requests of varying lengths
    - OpenAI-compatible API: drop-in replacement (just change base_url)

INSTALLATION (on a GPU server):
    pip install vllm
    python src/serving/vllm_server.py

COMMAND LINE:
    python -m vllm.entrypoints.openai.api_server \\
        --model mistralai/Mistral-7B-Instruct-v0.2 \\
        --host 0.0.0.0 \\
        --port 8001 \\
        --dtype bfloat16 \\
        --max-model-len 4096 \\
        --gpu-memory-utilization 0.95

USAGE:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8001/v1", api_key="not-needed")
    response = client.chat.completions.create(
        model="mistralai/Mistral-7B-Instruct-v0.2",
        messages=[{"role": "user", "content": "What is a Transformer?"}]
    )
"""
from __future__ import annotations

import subprocess
import sys

from src.logger import get_logger
from src.settings import load_config, settings

log = get_logger(__name__)


def start_vllm_server(
    model: str | None = None,
    host: str = "0.0.0.0",
    port: int = 8001,
    dtype: str = "bfloat16",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.95,
    lora_adapter: str | None = None,
):
    """
    Starts the vLLM server as a subprocess.

    Args:
        model: HuggingFace model ID or local path
        host: Host to listen on
        port: Port to listen on
        dtype: Model dtype (bfloat16 for A100/4090, float16 for older GPUs)
        max_model_len: Maximum context length
        gpu_memory_utilization: Fraction of GPU memory to use (0.95 = 95%)
        lora_adapter: LoRA adapter path (for fine-tuned model)
    """
    config = load_config()
    model = model or config["finetuning"]["base_model"]

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--host", host,
        "--port", str(port),
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--trust-remote-code",
    ]

    if lora_adapter:
        cmd.extend([
            "--enable-lora",
            "--lora-modules",
            f"neuralgraph-lora={lora_adapter}",
        ])

    log.info("vllm_start", model=model, host=host, port=port)
    print(f"Starting vLLM server: {' '.join(cmd)}")

    process = subprocess.run(cmd)
    return process


if __name__ == "__main__":
    config = load_config()
    ft_cfg = config["finetuning"]
    start_vllm_server(
        model=ft_cfg["base_model"],
        lora_adapter=ft_cfg["output_dir"],
    )
