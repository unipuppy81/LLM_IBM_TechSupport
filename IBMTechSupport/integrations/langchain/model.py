"""LangChain 프롬프트를 기존 V2의 Qwen + QLoRA 모델로 생성한다."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from langchain_core.runnables import RunnableLambda


def load_runtime():
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from IBMTechSupport.scripts.agent import qlora_rag_runtime

    return qlora_rag_runtime


def generate_from_messages(model, tokenizer, generation_config, messages):
    """이미 구성된 메시지를 사용하여 기존 V2와 동일하게 추론한다."""
    import torch

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    input_tokens = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, generation_config=generation_config)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - start

    generated_tokens = outputs[0, input_tokens:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    return answer, generation_seconds, input_tokens


def generate_answer(messages: list[dict]) -> tuple[str, float, int]:
    """기존 모델 로딩 및 GPU 메모리 해제 방식을 재사용한다."""
    runtime = load_runtime()
    from inference_core import load_inference

    model = tokenizer = gen = None
    try:
        model, tokenizer, gen = load_inference(runtime.CONFIG, runtime.ADAPTER, True)
        return generate_from_messages(model, tokenizer, gen, messages)
    finally:
        del model, tokenizer, gen
        runtime.clear_cuda()


model_runnable = RunnableLambda(generate_answer)


def self_test() -> None:
    from unittest.mock import Mock, patch

    import torch

    from .prompt import create_prompt_runnable

    runtime = load_runtime()
    from inference_core import generate_rag_answer

    question = "Does StoredIQ support TLS 1.2?"
    documents = [{
        "chunk_id": "a",
        "filename": "a.txt",
        "text": "StoredIQ 7.6.0.5 and above support TLS 1.2.",
    }]
    prompt = create_prompt_runnable(runtime.CONFIG["prompt"])
    messages = prompt.invoke({"question": question, "documents": documents})

    # 실제 모델을 로딩하지 않고 기존 추론과 신규 추론을 비교한다.
    model = Mock()
    model.device = "cpu"
    model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value.to.return_value = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    tokenizer.decode.return_value = " Example answer. "
    gen = Mock()

    with patch("torch.cuda.is_available", return_value=False):
        native = generate_rag_answer(
            model, tokenizer, gen, question, documents, runtime.CONFIG["prompt"]
        )
        native_messages = tokenizer.apply_chat_template.call_args
        with patch("inference_core.load_inference", return_value=(model, tokenizer, gen)) as load:
            with patch.object(runtime, "clear_cuda") as clear:
                result = model_runnable.invoke(messages)
                load.assert_called_once_with(runtime.CONFIG, runtime.ADAPTER, True)
                clear.assert_called_once_with()
                assert tokenizer.apply_chat_template.call_args == native_messages
                assert result[0] == native[0] == "Example answer."
                assert result[2] == native[2] == 3
                assert result[1] >= 0.0

                # 생성 오류가 발생해도 메모리 정리 함수가 호출된다.
                clear.reset_mock()
                model.generate.side_effect = RuntimeError("GPU failure")
                try:
                    model_runnable.invoke(messages)
                except RuntimeError as exc:
                    assert str(exc) == "GPU failure"
                else:
                    raise AssertionError("Generation error was not propagated")
                clear.assert_called_once_with()

    print("LangChain Model Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.question.strip() or len(args.question) > 6000:
        parser.error("Expected a nonempty question of at most 6000 characters")

    from .context import context_runnable
    from .prompt import prompt_runnable
    from .retriever import IBMTechSupportRetriever

    question = args.question.strip()
    retrieval_chain = IBMTechSupportRetriever() | context_runnable
    documents = retrieval_chain.invoke(question)
    if not documents:
        print("No selected documents. Generation skipped.")
        return

    generation_chain = prompt_runnable | model_runnable
    answer, seconds, tokens = generation_chain.invoke({
        "question": question,
        "documents": documents,
    })
    # 검증 단계가 아직 연결되지 않았으므로 후보 답변으로만 출력한다.
    print(json.dumps({
        "candidate": answer,
        "generation_seconds": seconds,
        "input_tokens": tokens,
        "selected_chunks": len(documents),
        "verified": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
