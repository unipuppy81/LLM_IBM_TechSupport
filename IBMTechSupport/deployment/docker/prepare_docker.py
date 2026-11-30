"""Export selected runtime versions from the working Windows Python environment."""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
from pathlib import Path
import re
import sys
import shutil

REQUIRED = (
    'transformers', 'sentence-transformers', 'huggingface-hub', 'numpy',
    'scipy', 'scikit-learn', 'faiss-cpu', 'bm25s', 'PyYAML', 'fastapi',
    'uvicorn', 'httpx', 'pydantic', 'safetensors', 'tokenizers', 'tqdm',
)
OPTIONAL = (
    'accelerate', 'bitsandbytes', 'peft', 'sentencepiece', 'protobuf',
    'pandas', 'datasets', 'regex', 'nltk', 'PyStemmer', 'psutil', 'orjson',
    'jinja2', 'starlette', 'einops', 'joblib', 'threadpoolctl', 'rank-bm25',
    'pyarrow', 'networkx', 'fsspec', 'packaging', 'requests',
)


def collect_versions(version=metadata.version):
    values = {}
    missing = []
    for name in REQUIRED + OPTIONAL:
        try:
            value = version(name)
        except metadata.PackageNotFoundError:
            if name in REQUIRED:
                missing.append(name)
            continue
        if not re.fullmatch(r'[A-Za-z0-9.!+_-]+', value):
            raise ValueError(f'Unexpected version for {name}: {value!r}')
        values[name] = value
    if missing:
        raise RuntimeError('Missing runtime distributions in active venv: ' + ', '.join(missing))
    return values


def torch_settings(version, cuda, override=None):
    if not cuda or not re.fullmatch(r'\d+\.\d+', cuda):
        raise RuntimeError('Run from the working CUDA-enabled PyTorch environment.')
    public = version.split('+', 1)[0]
    if not re.fullmatch(r'\d+\.\d+\.\d+(?:\.post\d+)?', public):
        raise ValueError('A stable torch release is required; nightly/custom builds need manual review.')
    index = override or ('https://download.pytorch.org/whl/cu' + cuda.replace('.', ''))
    if not re.fullmatch(r'https://download\.pytorch\.org/whl/cu\d+', index):
        raise ValueError('Use an official stable PyTorch CUDA wheel index URL.')
    return public, index


def stage_sources(project, destination):
    required = ('scripts/rag_pipeline.py', 'scripts/agent/serve_chat.py',
                'scripts/agent/chat_ui/index.html', 'scripts/agent/chat_ui/chat.css',
                'scripts/agent/chat_ui/chat.js', 'configs/rag/v3.yaml')
    missing = [name for name in required if not (project / name).is_file()]
    if missing:
        raise FileNotFoundError('Project files missing: ' + ', '.join(missing))
    if destination.is_symlink():
        raise RuntimeError('Refusing a symlinked build_context directory')
    if destination.exists():
        shutil.rmtree(destination)
    for base in ('scripts', 'configs'):
        for source in (project / base).rglob('*'):
            relative = source.relative_to(project)
            if not source.is_file() or source.is_symlink():
                continue
            if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
                continue
            if any(word in source.name.lower() for word in ('credentials', 'secret')):
                continue
            ui = relative.parent == Path('scripts/agent/chat_ui')
            allowed = (source.suffix == '.py' if base == 'scripts' else source.suffix in ('.yaml', '.yml', '.json'))
            if not allowed and not (ui and source.suffix in ('.html', '.css', '.js')):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    missing = [name for name in required if not (destination / name).is_file()]
    if missing:
        raise RuntimeError('Required source could not be staged: ' + ', '.join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--torch-index', help='Override with a verified official CUDA wheel index')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Use the original Python 3.12 virtual environment.')
    import torch
    values = collect_versions()
    public, index = torch_settings(torch.__version__, torch.version.cuda, args.torch_index)
    root = Path(__file__).resolve().parent
    stage_sources(root.parents[1], root / 'build_context')
    lines = ['# Selected direct/runtime pins; transitive Linux wheels are resolved by pip.',
             f'torch=={public}'] + [f'{name}=={value}' for name, value in sorted(values.items(), key=lambda x: x[0].lower())]
    (root / 'requirements.lock.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (root / '.env.build').write_text(f'AGENT_TORCH_VERSION={public}\nAGENT_TORCH_INDEX={index}\n', encoding='utf-8')
    print(f'Python 3.12 / torch {public} / CUDA {torch.version.cuda}')
    print(f'Wheel index: {index}; pinned distributions: {len(lines)-1}')
    print('Created requirements.lock.txt, .env.build and build_context (source/config only).')
    print('Linux wheel availability is checked during Docker build.')


if __name__ == '__main__':
    main()
