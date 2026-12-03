"""기존 V2 프롬프트를 LangChain ChatPromptTemplate으로 구성한다."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


def load_prompt_config() -> dict:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from IBMTechSupport.scripts.agent.qlora_rag_runtime import CONFIG

    return CONFIG["prompt"]


def format_contexts(documents: list[dict]) -> str:
    # 기존 build_rag_prompt()의 문서 표현 형식을 유지한다.
    return "\n\n".join(
        f"Document {index}\n"
        f"Source: {document['filename']}\n"
        f"Content:\n{document['text']}"
        for index, document in enumerate(documents, start=1)
    )


def create_prompt_runnable(prompt_config: dict | None = None):
    if prompt_config is None:
        prompt_config = load_prompt_config()

    # 기존 시스템 지시문과 사용자 템플릿을 그대로 사용한다.
    template = ChatPromptTemplate.from_messages([
        SystemMessage(content=prompt_config["system"]),
        ("human", prompt_config["user_template"]),
    ])

    def prepare_input(data: dict) -> dict:
        return {
            "question": data["question"],
            "contexts": format_contexts(data["documents"]),
        }

    def to_messages(prompt_value) -> list[dict]:
        system, human = prompt_value.to_messages()
        # Hugging Face tokenizer.apply_chat_template() 입력 형식.
        return [
            {"role": "system", "content": system.content},
            {"role": "user", "content": human.content},
        ]

    return (
        RunnableLambda(prepare_input)
        | template
        | RunnableLambda(to_messages)
    )


def build_prompt(data: dict) -> list[dict]:
    return create_prompt_runnable().invoke(data)


prompt_runnable = RunnableLambda(build_prompt)


def self_test() -> None:
    config = load_prompt_config()

    from inference_core import build_rag_prompt

    chain = create_prompt_runnable(config)
    documents = [
        {"chunk_id": "a", "filename": "a.txt", "text": "First evidence.\n"},
        {"chunk_id": "b", "filename": "b.txt", "text": "Use {TLS_VERSION}."},
    ]
    question = "Does StoredIQ support TLS 1.2?"

    # 기존 프롬프트와 시스템/사용자 메시지를 정확하게 비교한다.
    for selected in (documents, documents[:1], []):
        for query in (question, "What does {version} mean?"):
            data = {"question": query, "documents": selected}
            expected = build_rag_prompt(query, selected, config)
            assert chain.invoke(data) == expected
            assert prompt_runnable.invoke(data) == expected

    print("LangChain Prompt Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()


if __name__ == "__main__":
    main()
