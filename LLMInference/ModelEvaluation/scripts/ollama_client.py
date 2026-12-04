"""모델 평가에 재사용하는 비스트리밍 Ollama 클라이언트(파이썬 표준 라이브러리만 사용)."""

import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# 기본 평가 모델: Qwen2.5 1.5B FP16
DEFAULT_MODEL = "qwen2.5:1.5b-instruct-fp16"


def chat(prompt, model=DEFAULT_MODEL, *, temperature=0.0, seed=42,
         num_ctx=4096, num_predict=128, keep_alive="10m",
         base_url="http://localhost:11434", timeout=300):
    """독립적인 질문 하나를 전달하고 Ollama API의 전체 응답을 반환한다.

    매 호출마다 새 메시지를 구성하므로 이전 평가 문항의 대화 기록은 전달하지 않는다.
    temperature는 생성 무작위성, seed는 난수 시드, num_ctx는 컨텍스트 크기,
    num_predict는 최대 생성 토큰 수를 지정한다.
    keep_alive는 모델을 메모리에 유지하는 시간이며 timeout의 단위는 초이다.
    """
    # 모델 태그, 질문 및 생성 설정을 API 요청 본문으로 구성한다.
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,  # 생성이 끝난 후 전체 응답을 한 번에 받는다.
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    # 요청 본문을 UTF-8 JSON으로 변환해 Ollama 채팅 API에 전달한다.
    request = Request(
        base_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # HTTP 요청을 실행하고 JSON 응답을 파이썬 객체로 변환한다.
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    # 서버가 HTTP 오류를 반환하면 응답 본문을 함께 전달한다.
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    # 서버 연결 실패 또는 시간 초과를 처리한다.
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Ollama connection failed: {exc}") from exc
    # 응답이 정상적으로 완료됐으며 텍스트 답변이 존재하는지 확인한다.
    if result.get("error") or result.get("done") is not True:
        raise RuntimeError(f"Incomplete or failed Ollama response: {result}")
    if not isinstance(result.get("message", {}).get("content"), str):
        raise RuntimeError("Ollama response has no text content")
    # 채점과 성능 분석에 필요한 메타데이터까지 포함해 반환한다.
    return result


def main():
    """명령줄 인자를 받아 단일 추론 요청을 테스트한다."""
    # 명령줄에서 모델과 생성 설정을 변경할 수 있도록 인자를 정의한다.
    parser = argparse.ArgumentParser(description="Test the Ollama evaluation client")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="What is 2 + 2? Answer only with the number.")
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    # 명령줄 인자를 읽고 공통 추론 함수를 호출한다.
    args = parser.parse_args()
    result = chat(args.prompt, model=args.model, num_predict=args.num_predict,
                  num_ctx=args.num_ctx, seed=args.seed, temperature=args.temperature)
    # 한글이 포함된 응답도 읽을 수 있도록 JSON을 출력한다.
    print(json.dumps(result, ensure_ascii=False, indent=2))


# 직접 실행할 때만 테스트를 수행하고, 다른 평가 모듈에서 가져올 때는 실행하지 않는다.
if __name__ == "__main__":
    main()
