"""Check CUDA and existing local assets without loading model weights or downloading."""
from pathlib import Path
import json
import sys


def main():
    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from dense_search import CHUNKS_PATH, INDEX_PATH, MODEL_DIR
    from hybrid_search import BM25_INDEX_DIR
    from reranker_search import RERANKER_MODEL
    from evaluate.grounding_verifier_score_experiment import MODEL, REV
    # Catch missing runtime imports before starting the server.
    import load_base_model, rag_pipeline, stage2_retrieval
    from agent.serve_chat import UI_DIR

    root = Path('/app/IBMTechSupport')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in container. Check WSL2 / NVIDIA driver / GPU reservation.')
    # A tiny CUDA operation also checks that a kernel can actually execute.
    probe = (torch.ones(1, device='cuda') + 1).item()
    if probe != 2:
        raise RuntimeError('CUDA kernel probe failed')
    config = yaml.safe_load((root / 'configs/rag/v3.yaml').read_text(encoding='utf-8-sig'))
    qwen = root / config['model']['path']
    paths = [qwen / 'config.json', Path(MODEL_DIR) / 'config.json', Path(CHUNKS_PATH),
             Path(INDEX_PATH), Path(BM25_INDEX_DIR) / 'params.index.json', UI_DIR / 'index.html']
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing assets or incompatible paths: ' + ', '.join(missing))
    reranker = Path(snapshot_download(RERANKER_MODEL, local_files_only=True))
    nli = Path(snapshot_download(MODEL, revision=REV, local_files_only=True))
    for path in (reranker, nli):
        if not (path / 'config.json').is_file():
            raise FileNotFoundError(f'Incomplete snapshot: {path}')
        if not any(p.is_file() for p in path.glob('*.safetensors')) and not any(p.is_file() for p in path.glob('pytorch_model*.bin')):
            raise FileNotFoundError(f'Missing or broken model weight link: {path}')
    print(json.dumps({'cuda_available': True, 'gpu': torch.cuda.get_device_name(0),
                      'torch': torch.__version__, 'cuda': torch.version.cuda,
                      'asset_paths_checked': len(paths), 'hf_cache': str(HF_HUB_CACHE),
                      'reranker_cache': True, 'nli_cache': True,
                      'model_weights_loaded': False, 'passed': True}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Preflight failed: {exc}', file=sys.stderr)
        raise SystemExit(1)
