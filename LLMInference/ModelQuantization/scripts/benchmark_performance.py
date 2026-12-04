"""Ollama 추론 속도와 GPU 자원 사용량을 동일 요청 구간에서 측정한다."""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:11434"
MODELS = {
    "fp16": ("qwen2.5:1.5b-instruct-fp16", "d8035f049126b916d6dd500c31d123e369f9e32867b05001c09c1da56fef739f"),
    "q8_0": ("qwen2.5:1.5b-instruct-q8_0", "b19683a34698365318287452c1711a7dd94253eba73c1f834e09a09c2b8d9415"),
    "q4_k_m": ("qwen2.5:1.5b-instruct-q4_K_M", "65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b"),
}
FIELDS = ["memory.used", "power.draw", "utilization.gpu", "temperature.gpu", "power.limit"]
KEYS = ["vram_mib", "power_w", "gpu_util_pct", "temperature_c", "power_limit_w"]
VRAM_LIMIT = 8192


def write_json(path, value):
    """JSON을 임시 파일에 기록한 뒤 교체한다."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def api(path, payload=None):
    """로컬 Ollama API의 JSON 응답을 읽는다."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(BASE + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result


def smi(gpu, fields):
    """지정 GPU의 정보를 한 번 조회한다."""
    return subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=" + ",".join(fields),
                                    "--format=csv,noheader,nounits"], text=True, encoding="utf-8", errors="replace", timeout=15).strip()


def rate(count, duration):
    """나노초 단위 API 시간에서 초당 토큰 수를 계산한다."""
    return count * 1e9 / duration if isinstance(count, (int, float)) and count > 0 and isinstance(duration, (int, float)) and duration > 0 else None


def prompt_for(round_number, phase):
    """동일 라운드에서 정밀도별로 같은 합성 프롬프트를 사용한다."""
    # 앞부분을 달리하여 워밍업 프롬프트의 긴 접두사 캐시 재사용을 줄인다.
    prefixes = {"cold": "Cedar", "warm": "Quartz", "measure": "Maple"}
    records = "\n".join(f"Record {i:02d}: a service receives requests, validates inputs, checks a cache, writes logs, and returns a response." for i in range(1, 25))
    return (f"{prefixes[phase]} benchmark round {round_number}.\n" + records +
            "\nWrite a detailed technical explanation of this service in English. "
            "Include at least 40 numbered observations with full sentences. Do not end early.")


def generate(model, prompt, num_predict):
    """스트리밍 응답과 서버 타이밍, 클라이언트 관측 시간을 기록한다."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "stream": True, "keep_alive": "10m", "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": num_predict}}
    req = Request(BASE + "/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    first = last = final = None
    chunks = []
    start = time.monotonic()
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.strip():
                continue
            item = json.loads(line)
            now = time.monotonic()
            if item.get("error"):
                raise RuntimeError(item["error"])
            content = item.get("message", {}).get("content", "")
            if content:
                if first is None:
                    first = now
                last = now
                chunks.append(content)
            if item.get("done"):
                final = item
                break
    end = time.monotonic()
    if final is None or first is None:
        raise RuntimeError("완료 응답 또는 출력 텍스트가 없습니다.")
    count = final.get("eval_count", 0)
    if rate(count, final.get("eval_duration")) is None:
        raise RuntimeError("유효한 생성 토큰 수 또는 생성 시간이 없습니다.")
    return {"start_s": start, "end_s": end, "wall_ms": (end-start)*1000,
            "ttft_ms": (first-start)*1000,
            "tpot_proxy_ms": (last-first)*1000/(count-1) if count > 1 and last > first else None,
            "prefill_tps": rate(final.get("prompt_eval_count"), final.get("prompt_eval_duration")),
            "decode_tps": rate(count, final.get("eval_duration")),
            "load_ms": final["load_duration"]/1e6 if isinstance(final.get("load_duration"), (int, float)) else None,
            "prompt_eval_count": final.get("prompt_eval_count"), "eval_count": count,
            "done_reason": final.get("done_reason"), "api_final": final, "response": "".join(chunks), "request": payload}


class Sampler:
    """nvidia-smi 지속 조회의 수신 시각과 장치 전체 측정값을 보존한다."""
    def __init__(self, path, gpu, interval):
        self.path = path
        self.gpu = gpu
        self.interval = interval
        self.samples = []
        self.lock = threading.Lock()
        self.error = None

    def __enter__(self):
        self.stderr = self.path.with_name("nvidia_smi_stderr.log").open("w", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "-i", str(self.gpu), "--query-gpu=" + ",".join(FIELDS),
                                          "--format=csv,noheader,nounits", "--loop-ms=" + str(self.interval)],
                                         stdout=subprocess.PIPE, stderr=self.stderr, text=True, encoding="utf-8", errors="replace", bufsize=1)
        except Exception:
            self.stderr.close()
            raise
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()
        return self

    def read(self):
        """수신한 각 샘플을 CSV에 즉시 기록한다."""
        try:
            with self.path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["time_s", *KEYS])
                writer.writeheader()
                for line in self.proc.stdout:
                    stamp = time.monotonic()
                    values = next(csv.reader([line], skipinitialspace=True))
                    if len(values) != len(KEYS):
                        continue
                    row = {"time_s": stamp}
                    for key, value in zip(KEYS, values):
                        try:
                            row[key] = float(value)
                        except ValueError:
                            row[key] = None
                    if any(row[key] is None for key in ("vram_mib", "power_w", "power_limit_w")):
                        raise RuntimeError("GPU 메모리 또는 전력 조회가 지원되지 않습니다.")
                    writer.writerow(row)
                    file.flush()
                    with self.lock:
                        self.samples.append(row)
        except Exception as error:
            self.error = error

    def snapshot(self):
        """샘플링 오류를 확인하고 현재까지의 기록을 복사한다."""
        if self.error:
            raise RuntimeError(f"GPU 샘플링 실패: {self.error}")
        if self.proc.poll() is not None:
            raise RuntimeError("nvidia-smi 샘플링 프로세스가 종료되었습니다.")
        with self.lock:
            return list(self.samples)

    def wait_after(self, stamp, timeout=10):
        """지정 시점 이후 샘플을 받을 때까지 대기한다."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rows = self.snapshot()
            if rows and rows[-1]["time_s"] >= stamp:
                return rows
            time.sleep(0.025)
        raise RuntimeError("GPU 샘플 수신 시간 초과: nvidia-smi 출력 확인 필요")

    def __exit__(self, *args):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.thread.join(timeout=5)
        self.proc.stdout.close()
        self.stderr.close()


def window(rows, start, end):
    """구간 내 관측 피크와 경계 선형 보간 기반 에너지를 계산한다."""
    inside = [r for r in rows if start <= r["time_s"] <= end]
    before = next((r for r in reversed(rows) if r["time_s"] <= start), None)
    after = next((r for r in rows if r["time_s"] >= end), None)
    if not inside or before is None or after is None or end <= start:
        raise RuntimeError("측정 구간을 포함하는 GPU 샘플이 부족합니다.")
    points = [before, *inside, after]
    energy = 0.0
    for a, b in zip(points, points[1:]):
        t0, t1 = a["time_s"], b["time_s"]
        lo, hi = max(t0, start), min(t1, end)
        if hi <= lo or t1 <= t0:
            continue
        p0 = a["power_w"] + (b["power_w"]-a["power_w"])*(lo-t0)/(t1-t0)
        p1 = a["power_w"] + (b["power_w"]-a["power_w"])*(hi-t0)/(t1-t0)
        energy += (p0+p1)/2*(hi-lo)
    utils = [r["gpu_util_pct"] for r in inside if r["gpu_util_pct"] is not None]
    temps = [r["temperature_c"] for r in inside if r["temperature_c"] is not None]
    return {"samples": len(inside), "peak_vram_mib": max(r["vram_mib"] for r in inside),
            "mean_power_w": energy/(end-start), "peak_power_w": max(r["power_w"] for r in inside),
            "energy_j": energy, "mean_gpu_util_pct": statistics.mean(utils) if utils else None,
            "max_temperature_c": max(temps) if temps else None,
            "power_limits_w": sorted({r["power_limit_w"] for r in inside}),
            "max_sample_gap_ms": max((b["time_s"]-a["time_s"])*1000 for a,b in zip(points,points[1:]))}


def loaded():
    """적재된 모델 목록을 반환한다."""
    return api("/api/ps")["models"]


def unload_experiment_models():
    """실험 모델만 언로드하고 다른 모델이 적재되어 있으면 중단한다."""
    names = {v[0] for v in MODELS.values()}
    active = [item.get("name", item.get("model")) for item in loaded()]
    for name in active:
        if name not in names:
            raise RuntimeError(f"다른 모델이 적재되어 있습니다. 직접 종료 후 재실행: {name}")
    for name in active:
        api("/api/generate", {"model": name, "keep_alive": 0, "stream": False})
    for _ in range(100):
        if not loaded():
            return
        time.sleep(0.1)
    raise RuntimeError("모델 언로드 확인 실패")


def placement(model, digest):
    """서버의 적재 크기 및 VRAM 크기로 GPU 전량 적재를 검증한다."""
    items = loaded()
    if len(items) != 1 or items[0].get("name", items[0].get("model")) != model:
        raise RuntimeError(f"단일 모델 적재 조건 불충족: {items}")
    item = items[0]
    size, vram = item.get("size", 0), item.get("size_vram", 0)
    if item.get("digest") != digest or not size or vram < size:
        raise RuntimeError(f"모델 digest 또는 GPU 전량 적재 조건 불충족: {item}")
    if item.get("context_length") not in (None, 4096):
        raise RuntimeError(f"컨텍스트 설정 불일치: {item}")
    return item


def append_jsonl(path, record):
    """개별 요청 결과를 즉시 보존한다."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def summarize(records):
    """정밀도별 측정 요청을 집계하고 FP16 대비 비율을 계산한다."""
    metrics = ["prefill_tps", "decode_tps", "ttft_ms", "tpot_proxy_ms", "wall_ms", "load_ms",
               "peak_vram_mib", "delta_peak_vram_mib", "idle_peak_vram_mib", "mean_power_w", "peak_power_w", "energy_j", "tokens_per_j", "eval_count", "prompt_eval_count"]
    summaries = {}
    for precision in MODELS:
        group = [r for r in records if r["precision"] == precision and r["phase"] == "measure"]
        if not group:
            continue
        cold = [r["load_ms"] for r in records if r["precision"] == precision and r["phase"] == "cold" and r["load_ms"] is not None]
        result = {"runs": len(group), "cold_load_ms_median": statistics.median(cold) if cold else None,
                  "observed_peak_vram_all_phases_mib": max(r["peak_vram_mib"] for r in records if r["precision"] == precision),
                  "done_reasons": {reason: sum(r["done_reason"] == reason for r in group) for reason in {r["done_reason"] for r in group}}}
        for key in metrics:
            values = [r[key] for r in group if r.get(key) is not None]
            result[key] = {"n": len(values), "median": statistics.median(values) if values else None,
                           "mean": statistics.mean(values) if values else None, "min": min(values) if values else None,
                           "max": max(values) if values else None, "stdev": statistics.stdev(values) if len(values)>1 else None}
        summaries[precision] = result
    base = summaries.get("fp16")
    if base:
        for result in summaries.values():
            result["relative_to_fp16_pct"] = {key: (result[key]["median"]/base[key]["median"]-1)*100
                for key in metrics if result[key]["median"] is not None and base[key]["median"] not in (None, 0)}
    return summaries



def write_summary_csv(path, results):
    """비교에 필요한 대표값을 CSV로 출력한다. 세부 분포는 JSON에 보존한다."""
    metrics = ["prefill_tps", "decode_tps", "ttft_ms", "tpot_proxy_ms", "wall_ms", "load_ms",
               "idle_peak_vram_mib", "delta_peak_vram_mib", "mean_power_w", "energy_j", "tokens_per_j", "eval_count", "prompt_eval_count"]
    fields = ["precision", "runs", "cold_load_ms_median", "peak_vram_mib_max", "observed_peak_vram_all_phases_mib", "peak_power_w_max", *[k+"_median" for k in metrics]]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for precision, result in results.items():
            row = {"precision": precision, "runs": result["runs"],
                   "cold_load_ms_median": result["cold_load_ms_median"],
                   "peak_vram_mib_max": result["peak_vram_mib"]["max"],
                   "observed_peak_vram_all_phases_mib": result["observed_peak_vram_all_phases_mib"],
                   "peak_power_w_max": result["peak_power_w"]["max"]}
            row.update({k+"_median": result[k]["median"] for k in metrics})
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k,v in row.items()})


def main():
    parser = argparse.ArgumentParser(description="양자화별 추론 성능 및 GPU 자원 측정")
    parser.add_argument("--machine", choices=("COM1", "COM2"), help="선택적 기존 장비 식별자")
    parser.add_argument("--precision", type=str.lower, choices=["all", *MODELS], default="all")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--power-limit-w", type=float, default=200.0, help="기대 GPU 전력 제한(W)")
    args = parser.parse_args()
    if args.repeats < 1 or args.interval_ms < 50 or args.gpu < 0 or args.power_limit_w <= 0:
        parser.error("반복 횟수 1 이상, 샘플링 간격 50ms 이상, GPU 인덱스 0 이상 필요")
    selected = list(MODELS) if args.precision == "all" else [args.precision]
    gpu_info = smi(args.gpu, ["name", "uuid", "driver_version", "memory.total", "power.limit"])
    name, uuid, driver, total, cap = next(csv.reader([gpu_info], skipinitialspace=True))
    expected = {"COM1": "RTX 3060 Ti", "COM2": "RTX 3080 Ti"}.get(args.machine)
    if (expected and expected not in name) or abs(float(cap)-args.power_limit_w) > 0.5:
        raise RuntimeError(f"장비 또는 전력 제한 불일치: {gpu_info}")
    tags = {m["name"]: m for m in api("/api/tags")["models"]}
    for p in selected:
        model, digest = MODELS[p]
        if tags.get(model, {}).get("digest") != digest:
            raise RuntimeError(f"설치 모델 digest 불일치: {model}")
    run = ROOT / "results" / "performance" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run.mkdir(parents=True, exist_ok=False)
    config = {"machine": args.machine, "gpu": {"name": name, "uuid": uuid, "driver": driver, "total_mib": float(total), "power_limit_w": float(cap)},
              "python": sys.version, "platform": platform.platform(), "ollama": api("/api/version"),
              "models": {p: tags[MODELS[p][0]] for p in selected}, "settings": vars(args), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "protocol": "라운드별 순서 교차, 모델별 언로드 후 2회 워밍업(64토큰), 측정 1회(256토큰), 동일 라운드 동일 프롬프트, num_ctx=4096, temp=0, seed=42",
              "limits": "장치 전체 관측값, 샘플링 간격은 요청값, TTFT 첫 텍스트 청크, TPOT 근사, power.draw 센서 평균화 가능, 8GiB 관측 한도는 다른 GPU의 적재 가능성을 보장하지 않음"}
    write_json(run / "config.json", config)
    records = []
    print(f"결과 저장 위치: {run}", flush=True)
    try:
        with Sampler(run / "gpu_samples.csv", args.gpu, args.interval_ms) as sampler:
            sampler.wait_after(time.monotonic())
            for round_index in range(args.repeats):
                offset = round_index % len(selected)
                order = selected[offset:] + selected[:offset]
                for p in order:
                    model, digest = MODELS[p]
                    unload_experiment_models()
                    time.sleep(1)
                    start = time.monotonic()
                    time.sleep(1)
                    end = time.monotonic()
                    idle = window(sampler.wait_after(end), start, end)
                    if idle["peak_vram_mib"] >= VRAM_LIMIT:
                        raise RuntimeError("유휴 VRAM이 8GiB 실험 한도 이상입니다.")
                    for phase in ("cold", "warm", "measure"):
                        result = generate(model, prompt_for(round_index+1, phase), 256 if phase == "measure" else 64)
                        gpu = window(sampler.wait_after(result["end_s"]), result["start_s"], result["end_s"])
                        ps = placement(model, digest)
                        record = {"precision": p, "model": model, "round": round_index+1, "phase": phase, **result, **gpu,
                                  "idle": idle, "idle_peak_vram_mib": idle["peak_vram_mib"], "delta_peak_vram_mib": gpu["peak_vram_mib"]-idle["peak_vram_mib"],
                                  "tokens_per_j": result["eval_count"]/gpu["energy_j"] if gpu["energy_j"]>0 else None, "placement": ps}
                        append_jsonl(run / "requests.jsonl", record)
                        if gpu["peak_vram_mib"] > VRAM_LIMIT or any(abs(x-float(cap))>0.5 for x in gpu["power_limits_w"]):
                            raise RuntimeError("관측 VRAM 8GiB 한도 초과 또는 전력 제한 변경")
                        records.append(record)
                        if phase == "measure":
                            print(f"[{round_index+1}/{args.repeats}] {p}: decode={record['decode_tps']:.2f} tok/s, VRAM={record['peak_vram_mib']:.0f} MiB, Power={record['mean_power_w']:.2f} W, tokens={record['eval_count']}", flush=True)
            unload_experiment_models()
        results = summarize(records)
        write_summary_csv(run / "summary.csv", results)
        write_json(run / "summary.json", {"complete": True, "machine": args.machine, "results": results})
    except BaseException as error:
        write_json(run / "status.json", {"complete": False, "error": str(error), "valid_requests": len(records)})
        try:
            unload_experiment_models()
        except Exception as cleanup_error:
            print(f"언로드 확인 필요: {cleanup_error}", file=sys.stderr)
        raise
    write_json(run / "status.json", {"complete": True, "valid_requests": len(records)})
    print(f"측정 완료: {run / 'summary.json'}")


if __name__ == "__main__":
    main()
