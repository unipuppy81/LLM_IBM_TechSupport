"""Container-only CUDA/asset/import checks for both versions. No full model load."""
import hashlib
import json
from pathlib import Path
import sys


def check_digest(path, expected, text=False):
    if text:
        raw = path.read_bytes()
        lf = raw.replace(b'\r\n', b'\n')
        values = (raw, lf, lf.replace(b'\n', b'\r\n'))
        ok = any(hashlib.sha256(value).hexdigest() == expected for value in values)
    else:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        ok = digest.hexdigest() == expected
    if not ok:
        raise RuntimeError(f'Frozen adapter digest mismatch: {path.name}')


def compiler_probe():
    """Exercise the compiler and Python/C headers as the runtime user."""
    import os
    import shutil
    import subprocess
    import sysconfig
    import tempfile
    cc = os.environ.get('CC', 'cc')
    if shutil.which(cc) is None:
        raise RuntimeError(f'C compiler missing: {cc}')
    with tempfile.TemporaryDirectory(prefix='agent-cc-') as directory:
        source = Path(directory) / 'probe.c'
        output = Path(directory) / 'probe.so'
        source.write_text('#include <Python.h>\n#include <stdint.h>\nint probe(void) { return 1; }\n', encoding='utf-8')
        subprocess.run([cc, '-shared', '-fPIC', '-I' + sysconfig.get_path('include'),
                        str(source), '-o', str(output)], check=True, timeout=60)
        if not output.is_file():
            raise RuntimeError('Compiler probe produced no shared library')
    print('C compiler and Python/C headers: PASS')


def main():
    compiler_probe()
    import preflight
    preflight.main()  # existing V1 CUDA probe and asset checks
    import torch
    import bitsandbytes as bnb
    import peft
    import accelerate
    from agent.qlora_rag_runtime import ADAPTER, NLI_THRESHOLD, APP_THRESHOLD
    from agent.model_router import REGISTRY, DEFAULT_VERSION
    from agent.multi_model_chat import UI_DIR, app
    from inference_core import load_inference
    if not callable(load_inference) or DEFAULT_VERSION != 'v2' or set(REGISTRY) != {'v1','v2'}:
        raise RuntimeError('Version registry or loader mismatch')
    if (NLI_THRESHOLD, APP_THRESHOLD) != (0.0003734179772436619, 0.29709747433662415):
        raise RuntimeError('Frozen C1 thresholds changed')
    for name in ('chat_workspace.html','chat_workspace.css','chat_workspace.js','chat.css'):
        if not (UI_DIR / name).is_file():
            raise FileNotFoundError(f'Missing UI asset: {name}')
    for path in ('/models','/health','/ask','/ask/stream','/chat','/metrics'):
        if path not in {route.path for route in app.routes}:
            raise RuntimeError(f'Missing API route: {path}')
    check_digest(ADAPTER / 'adapter_config.json', 'c7dd481e38b35a660840cf48a59278eccd8958474e03c4f9dde0a1faf370cbf1', text=True)
    check_digest(ADAPTER / 'adapter_model.safetensors', '1661b14972f9166e07c0d9e3431e50f70c9a78e3c0cdc871c767786a544f6b83')
    # Exercise Linux bitsandbytes NF4 + nested quantization on the real GPU.
    # This is a tiny synthetic probe, not a generation/accuracy test.
    with torch.inference_mode():
        layer = bnb.nn.Linear4bit(128, 64, bias=False, compute_dtype=torch.float16,
                                 compress_statistics=True, quant_type='nf4').to('cuda')
        output = layer(torch.ones((1,128), device='cuda', dtype=torch.float16))
        if tuple(output.shape) != (1,64) or not torch.isfinite(output).all().item():
            raise RuntimeError('NF4 CUDA probe failed')
        if layer.weight.quant_state is None:
            raise RuntimeError('NF4 quantization state missing')
    print(json.dumps({'versioned_preflight':'PASS','adapter_sha256':'PASS','nf4_cuda_probe':'PASS',
                      'bitsandbytes':bnb.__version__,'peft':peft.__version__,
                      'accelerate':accelerate.__version__,'full_model_inference_tested':False},indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Versioned preflight failed: {type(exc).__name__}: {exc}',file=sys.stderr)
        raise SystemExit(1)
