"""Minimal V1 inference smoke test; not an accuracy or throughput benchmark."""
import os
import torch
from vllm import LLM, SamplingParams


def main():
    assert torch.cuda.is_available(), "CUDA is not available"
    print("GPU:", torch.cuda.get_device_name(0))
    llm = LLM(
        model=os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"),
        dtype="float16",
        gpu_memory_utilization=0.7,
        max_model_len=2048,
        enforce_eager=True,
    )
    outputs = llm.chat(
        [{"role": "user", "content": "Explain the difference between prefill and decode."}],
        SamplingParams(temperature=0.0, max_tokens=128),
    )
    assert outputs and outputs[0].outputs[0].token_ids, "No generated tokens"
    print(outputs[0].outputs[0].text)
    print("Inference smoke test passed (not a correctness evaluation).")


if __name__ == "__main__":
    main()
