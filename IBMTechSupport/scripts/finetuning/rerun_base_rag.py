"""Rerun the historical 120-case Base + Strict RAG in a fresh directory."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import run_final_test as evaluation


def prepare():
    from run_stage0 import validate

    source = evaluation.OUT / 'final_test_v2'
    evaluation.LOCK = source / 'freeze.json'
    evaluation.CACHE = source / 'retrieval_cache.json'
    lock = evaluation.read(evaluation.LOCK)
    baseline = evaluation.read(source / 'base_rag/metrics.json')
    audit = evaluation.read(source / 'leakage_audit.json')
    spec = baseline['spec']
    for key, path in [('lock_sha256', evaluation.LOCK),
                      ('test_sha256', evaluation.TEST),
                      ('cache_sha256', evaluation.CACHE)]:
        evaluation.require(evaluation.sha(path) == spec[key], f'Baseline input changed: {path}')
    evaluation.require(audit['passed'] and audit['lock_sha256'] == spec['lock_sha256']
                       and audit['test_sha256'] == spec['test_sha256'], 'Baseline audit mismatch')
    records = validate(evaluation.TEST)
    evaluation.require(len(records) == 120 and sum(not r['is_impossible'] for r in records) == 80,
                       'Expected 120 cases: 80 answerable, 40 impossible')
    evaluation.cached(records)
    cfg = lock['configs']['rag']
    evaluation.require(cfg['guardrails']['enabled'] and cfg['retrieval']['method'] == 'stage3'
                       and cfg['retrieval']['top_k'] == 5 and cfg['guardrails']['retry_top_k'] == 10
                       and not cfg['guardrails'].get('top5_recheck'), 'Unexpected historical RAG config')
    model_dir = (evaluation.ROOT / cfg['model']['path']).resolve()
    model_assets = {p: digest for p, digest in lock['assets'].items()
                    if Path(p).resolve().is_relative_to(model_dir)}
    evaluation.require(bool(model_assets), 'No frozen Base model assets')
    for path, digest in model_assets.items():
        evaluation.require(evaluation.sha(Path(path)) == digest, f'Base model changed: {path}')
    scripts = evaluation.ROOT / 'scripts'
    current = {str(p.relative_to(evaluation.ROOT)): evaluation.sha(p) for p in scripts.rglob('*.py')}
    changed = [str(p) for p, digest in lock['assets'].items()
               if Path(p).suffix == '.py' and (not Path(p).exists() or evaluation.sha(Path(p)) != digest)]
    return lock, records, dict(source=str(source), inputs=spec, current_script_sha256=current,
                              changed_historical_python_files=changed,
                              note='Historical config/cache/model; current code. Not a new independent test.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    lock, records, provenance = prepare()
    print('Verified historical config, model, test 120 cases and retrieval cache.', flush=True)
    print('Changed historical Python files:', len(provenance['changed_historical_python_files']), flush=True)
    if args.check_only:
        return
    provenance['environment'] = evaluation.environment()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    evaluation.DEST = evaluation.OUT / 'base_rag_reruns' / stamp
    evaluation.DEST.mkdir(parents=True, exist_ok=False)
    evaluation.write(evaluation.DEST / 'rerun_manifest.json', provenance)
    # evaluate() retains the original Strict Judge, generator, Verifier and quality Judge.
    # Inputs were verified above; source changes are recorded instead of claiming a frozen runtime.
    evaluation.test_records = lambda: (lock, records)
    print('New output:', evaluation.DEST, flush=True)
    evaluation.evaluate('base_rag')
    print('Completed generation and quality Judge:', evaluation.DEST / 'base_rag', flush=True)


if __name__ == '__main__':
    main()
