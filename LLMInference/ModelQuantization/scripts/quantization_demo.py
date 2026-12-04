"""합성 가중치로 FP16 및 대칭 INT8/INT4 양자화의 오차와 저장량을 비교한다."""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import struct
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fp16(value):
    """IEEE 754 binary16으로 변환한 뒤 실수로 복원한다."""
    return struct.unpack('<e', struct.pack('<e', value))[0]


def pack_codes(codes, bits):
    """부호 있는 정수를 실제 8비트 또는 4비트 바이트열로 저장한다."""
    if bits not in (4, 8):
        raise ValueError('4비트 또는 8비트만 지원한다.')
    if any(not -(2 ** (bits - 1)) <= q < 2 ** (bits - 1) for q in codes):
        raise ValueError('정수 표현 범위를 벗어났다.')
    if bits == 8:
        return struct.pack(f'<{len(codes)}b', *codes)
    # 하위 니블에 첫 번째 값, 상위 니블에 두 번째 값을 저장한다.
    return bytes((codes[i] & 15) | ((codes[i + 1] & 15) << 4 if i + 1 < len(codes) else 0)
                 for i in range(0, len(codes), 2))


def unpack_codes(payload, count, bits):
    """패킹된 정수의 부호를 복원하고 마지막 패딩을 제거한다."""
    if bits not in (4, 8) or count < 0 or len(payload) != (count * bits + 7) // 8:
        raise ValueError('잘못된 비트 수 또는 바이트열 길이')
    if bits == 8:
        return list(struct.unpack(f'<{count}b', payload))
    values = [q for byte in payload for q in (byte & 15, byte >> 4)]
    return [q - 16 if q >= 8 else q for q in values[:count]]


def quantize(weights, bits, block_size):
    """블록마다 FP16 스케일과 패킹된 대칭 정수를 저장한다."""
    if bits not in (4, 8) or block_size < 1:
        raise ValueError('잘못된 정밀도 또는 블록 크기')
    if not weights or any(not math.isfinite(w) for w in weights):
        raise ValueError('유한한 값으로 구성된 비어 있지 않은 벡터가 필요하다.')
    qmax = 2 ** (bits - 1) - 1
    payload = bytearray()
    blocks = []
    for start in range(0, len(weights), block_size):
        block = weights[start:start + block_size]
        raw_scale = max(abs(w) for w in block) / qmax
        scale = fp16(raw_scale)
        # 극소 스케일이 0으로 반올림되는 경우 최소 양의 binary16을 사용한다.
        if raw_scale > 0 and scale == 0:
            scale = 2 ** -24
        codes = [max(-qmax, min(qmax, round(w / scale))) if scale else 0 for w in block]
        payload.extend(struct.pack('<e', scale))
        payload.extend(pack_codes(codes, bits))
        blocks.append({'start': start, 'count': len(block), 'scale': scale})
    return bytes(payload), blocks


def dequantize(payload, count, bits, block_size):
    """스케일과 정수를 바이트열에서 읽어 가중치를 복원한다."""
    if bits not in (4, 8) or count < 1 or block_size < 1:
        raise ValueError('잘못된 복원 설정')
    restored = []
    offset = 0
    for start in range(0, count, block_size):
        n = min(block_size, count - start)
        size = (n * bits + 7) // 8
        if offset + 2 + size > len(payload):
            raise ValueError('바이트열이 잘렸다.')
        scale = struct.unpack_from('<e', payload, offset)[0]
        if not math.isfinite(scale) or scale < 0:
            raise ValueError('잘못된 스케일')
        offset += 2
        codes = unpack_codes(payload[offset:offset + size], n, bits)
        offset += size
        restored.extend(scale * q for q in codes)
    if offset != len(payload):
        raise ValueError('불필요한 바이트가 존재한다.')
    return restored


def metrics(original, restored, stored_bytes):
    """FP32 기준 수치 오차와 실제 바이트열의 압축률을 계산한다."""
    errors = [abs(a - b) for a, b in zip(original, restored, strict=True)]
    n = len(original)
    mse = math.fsum(e * e for e in errors) / n
    norm_a = math.sqrt(math.fsum(x * x for x in original))
    norm_b = math.sqrt(math.fsum(x * x for x in restored))
    cosine = math.fsum(a * b for a, b in zip(original, restored, strict=True)) / (norm_a * norm_b) if norm_a and norm_b else None
    return {'mae': math.fsum(errors) / n, 'mse': mse, 'rmse': math.sqrt(mse),
            'max_abs_error': max(errors), 'cosine_similarity': cosine,
            'stored_bytes': stored_bytes, 'bits_per_weight': 8 * stored_bytes / n,
            'reduction_vs_fp16_pct': (1 - stored_bytes / (2 * n)) * 100,
            'compression_vs_fp16': 2 * n / stored_bytes}


def make_weights(count, seed):
    """동일한 정규분포 벡터와 일부 극단값을 추가한 벡터를 생성한다."""
    rng = random.Random(seed)
    normal = [rng.gauss(0, 0.1) for _ in range(count)]
    outliers = normal.copy()
    for i in range(0, count, 256):
        outliers[i] = 2.0 if (i // 256) % 2 == 0 else -2.0
    # 원본을 FP32로 고정하여 정밀도별 입력이 달라지지 않도록 한다.
    return {name: list(struct.unpack(f'<{count}f', struct.pack(f'<{count}f', *values)))
            for name, values in [('normal', normal), ('outliers', outliers)]}


def self_test():
    """정수 패킹, 영 벡터, 부분 블록, 오차 계산을 검증한다."""
    for bits in (4, 8):
        qmax = 2 ** (bits - 1) - 1
        codes = [-qmax, -1, 0, 1, qmax]
        packed = pack_codes(codes, bits)
        assert len(packed) == (len(codes) * bits + 7) // 8
        assert unpack_codes(packed, len(codes), bits) == codes
        for weights in ([0.0] * 5, [-1., -0.1, 0., 0.1, 1.], [1e-12, -1e-12, 0.]):
            data, blocks = quantize(weights, bits, 3)
            decoded = dequantize(data, len(weights), bits, 3)
            assert len(decoded) == len(weights)
            assert len(data) == sum(2 + (b['count'] * bits + 7) // 8 for b in blocks)
            if not any(weights):
                assert decoded == weights
            else:
                for b in blocks:
                    for i in range(b['start'], b['start'] + b['count']):
                        # FP16 스케일의 반올림과 끝점 클리핑에 작은 여유를 둔다.
                        assert abs(weights[i] - decoded[i]) <= b['scale'] * 0.51 + 1e-12
            try:
                dequantize(data[:-1], len(weights), bits, 3)
            except ValueError:
                pass
            else:
                raise AssertionError('잘린 바이트열이 허용되었다.')
    assert pack_codes([-7, 7, -1], 4) == bytes([0x79, 0x0f])
    assert fp16(1.0) == 1.0
    assert metrics([1., 2.], [1., 2.], 4)['rmse'] == 0
    assert metrics([1., 3.], [0., 1.], 4)['mse'] == 2.5
    print('Self-test: PASS')


def main():
    """재현 가능한 수치 실험을 실행하고 원본 데이터와 요약을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--machine', choices=['COM1', 'COM2'], help='선택적 기존 장비 식별자')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--count', type=int, default=4096)
    parser.add_argument('--block-size', type=int, default=32)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    if not 1 <= args.count <= 1000000 or not 1 <= args.block_size <= args.count:
        parser.error('count는 1~1000000, block-size는 1~count 범위여야 한다.')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = ROOT / 'results' / 'quantization_demo' / run_id
    output.mkdir(parents=True, exist_ok=False)
    summary = {'complete': False, 'machine': args.machine, 'run_id': run_id, 'seed': args.seed,
               'count': args.count, 'block_size': args.block_size, 'python': platform.python_version(), 'platform': platform.platform(),
               'processor': platform.processor(),
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'source': 'synthetic_fp32', 'rounding': 'nearest_ties_to_even',
               'scale_dtype': 'fp16', 'results': {}}
    rows = []
    for scenario, weights in make_weights(args.count, args.seed).items():
        source = struct.pack(f'<{len(weights)}f', *weights)
        (output / f'{scenario}_fp32.bin').write_bytes(source)
        summary['results'][scenario] = {'input_sha256': hashlib.sha256(source).hexdigest(), 'formats': {}}
        restored_all = {}
        methods = [('fp16', None, None), ('int8_tensor', 8, len(weights)), ('int4_tensor', 4, len(weights)),
                   ('int8_block', 8, args.block_size), ('int4_block', 4, args.block_size)]
        for name, bits, size in methods:
            if bits is None:
                data = struct.pack(f'<{len(weights)}e', *weights)
                restored = list(struct.unpack(f'<{len(weights)}e', data))
                blocks = []
            else:
                data, blocks = quantize(weights, bits, size)
                restored = dequantize(data, len(weights), bits, size)
            (output / f'{scenario}_{name}.bin').write_bytes(data)
            result = metrics(weights, restored, len(data))
            result.update({'block_count': len(blocks), 'block_size': size, 'scale_bytes': 2 * len(blocks),
                           'payload_sha256': hashlib.sha256(data).hexdigest()})
            summary['results'][scenario]['formats'][name] = result
            rows.append({'scenario': scenario, 'format': name, **result})
            restored_all[name] = restored
            print(f'{scenario:8} {name:12} MAE={result["mae"]:.8f} RMSE={result["rmse"]:.8f} '
                  f'bytes={len(data)} bits/w={result["bits_per_weight"]:.4f}')
        with (output / f'{scenario}_weights.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'fp32', *restored_all])
            for i, w in enumerate(weights):
                writer.writerow([i, w, *(v[i] for v in restored_all.values())])
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary['complete'] = True
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'결과 저장 위치: {output / "summary.json"}')


if __name__ == '__main__':
    main()
