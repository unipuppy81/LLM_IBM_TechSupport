"""Unified entry point for the four frozen LoRA/QLoRA training recipes.

Default: read-only historical artifact preflight. Training requires an explicit
new run name and --execute. The historic trainer implementations and manifests
are deliberately preserved; this module unifies their orchestration, not their
numerical training implementations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
METHODS = ('lora', 'qlora')
KINDS = ('closed', 'context')
SETTINGS = dict(epochs=2, max_length=2048, grad_accum=8,
                learning_rate=2e-4, limit=0, seed=42)
EXPECTED = {'closed': 548, 'context': 539}
CONTEXT_WEIGHT = 0.175


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_new(path, obj):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def run_paths(root, name):
    # Single component, no separators, no traversal, no Windows device names.
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name),
            'Run name must contain 1–64 ASCII letters, digits, underscores or hyphens.')
    require(name.upper() not in {'CON', 'PRN', 'AUX', 'NUL',
            *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))},
            'Reserved Windows run name.')
    result_base = root / 'evaluate_results' / 'finetuning_unified'
    model_base = root / 'models' / 'finetuning' / 'unified_runs'
    # Reject directory junctions/symlinks that escape the expected tree.
    for base in (result_base, model_base):
        require(base.resolve().is_relative_to(root.resolve()), 'Output base escapes project.')
    run = result_base / name
    model_run = model_base / name
    require(not run.exists() and not run.is_symlink(), f'Existing result run protected: {run}')
    require(not model_run.exists() and not model_run.is_symlink(), f'Existing model run protected: {model_run}')
    return run, model_run / 'adapter'


def historical_backend():
    # The historical runners use both bare sibling imports and scripts imports.
    for path in (str(ROOT / 'scripts'), str(HERE)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return importlib.import_module('run_final_qlora')


def check_history(old):
    """Original frozen inputs, training settings, and all four adapter digests."""
    require(old.SETTINGS == SETTINGS, 'Historical training settings differ.')
    configs, records, hashes, context_manifest = old.validate_all()
    require(len(records) == 106 and sum(r['is_impossible'] for r in records) == 29,
            'Validation dataset differs.')
    require(context_manifest['negative_weight'] == CONTEXT_WEIGHT, 'Context weight differs.')
    checked = {}
    for kind in KINDS:
        lora = old.ADAPTERS[kind]
        lora_hash = old.adapter_check(lora)
        require(lora_hash == hashes[kind], f'{kind} LoRA hash mismatch.')
        qlora = old.MODEL_OUT / kind / 'qlora'
        marker = old.read(old.OUT / kind / 'training_complete.json')
        spec = marker['spec']
        require(spec['kind'] == kind and spec['settings'] == SETTINGS and spec['quantization'] == old.QUANT,
                f'{kind} QLoRA training specification differs.')
        require(spec['original_adapter'] == lora_hash, f'{kind} original adapter provenance differs.')
        qlora_hash = old.adapter_check(qlora)
        require(qlora_hash == marker['adapter_sha256'], f'{kind} QLoRA hash mismatch.')
        checked[f'{kind}_lora'] = lora_hash
        checked[f'{kind}_qlora'] = qlora_hash
    return configs, context_manifest, checked


def print_check(checked):
    for kind in KINDS:
        for method in METHODS:
            key = f'{kind}_{method}'
            print(f'PASS {key}: config + adapter SHA256 ({len(checked[key])} files)')
    print('PASS: frozen training/validation inputs and all four adapters verified (read-only).')
    print('No training or model inference executed.')


def train_recipe(old, configs, cm, method, kind, run, target):
    """One fresh process per training run. Preserve the matched LoRA loop."""
    import torch
    import train_lora as trainer
    import run_data_composition_test3 as ctx

    require(torch.cuda.is_available(), 'CUDA GPU required.')
    require((trainer.LORA_R, trainer.LORA_ALPHA, trainer.LORA_DROPOUT) == (8, 16, .05),
            'Original adapter parameters differ.')
    require(ctx.WEIGHT == CONTEXT_WEIGHT and ctx.SETTINGS == SETTINGS, 'Context recipe differs.')
    if method == 'qlora':
        import train_qlora as qtrainer
        require(qtrainer.QUANT_TYPE == 'nf4' and qtrainer.COMPUTE_DTYPE == torch.float16,
                'Original QLoRA precision differs.')
        trainer.load_lora_model = qtrainer.load_qlora_model

    source = old.CLOSED / 'train.json' if kind == 'closed' else old.CONTEXT / 'train_run' / 'train.json'
    spec = {
        'kind': kind, 'method': method, 'settings': SETTINGS,
        'prompt': configs[kind]['prompt'], 'training_sha256': sha(source),
        'validation_sha256': sha(old.VAL), 'base_model_files': cm['model_files'],
        'negative_weight': CONTEXT_WEIGHT if kind == 'context' else None,
        'quantization': old.QUANT if method == 'qlora' else None,
        'runner_sha256': sha(Path(__file__)),
        'original_trainer_sha256': sha(Path(trainer.__file__)),
        'historical_runner_sha256': sha(Path(old.__file__)),
    }
    if method == 'qlora':
        spec['quantized_loader_sha256'] = sha(Path(qtrainer.__file__))
    if kind == 'context':
        spec['packed_inputs'] = {name: sha(old.CONTEXT / 'inputs' / name)
                                 for name in ('train.json', 'oracle.json')}
        spec['context_recipe_sha256'] = sha(Path(ctx.__file__))
    # Exclusive directory creation prevents overwriting an existing run. Do not
    # remove partial runs on failure: they are evidence and block name reuse.
    run.mkdir(parents=True, exist_ok=False)
    target.parent.mkdir(parents=True, exist_ok=False)
    write_new(run / 'experiment.json', spec)
    if kind == 'closed':
        snapshot = run / 'train.json'
        shutil.copyfile(source, snapshot)
        require(sha(snapshot) == spec['training_sha256'], 'Training snapshot mismatch.')
        trainer.TRAIN_PATH, trainer.VAL_PATH = snapshot, old.VAL
        trainer.RESULT_DIR, trainer.LORA_DIR = run / 'training', target
        trainer.SYSTEM_PROMPT = configs[kind]['prompt']['system']
        trainer.MAX_QUESTION_TOKENS, trainer.MAX_ANSWER_TOKENS = 192, 160
        trainer.train_lora(argparse.Namespace(**SETTINGS))
        metrics_path = run / 'training' / 'lora_train_metrics.json'
    else:
        (run / 'train_run').mkdir()
        shutil.copyfile(source, run / 'train_run' / 'train.json')
        require(sha(run / 'train_run' / 'train.json') == spec['training_sha256'], 'Training snapshot mismatch.')
        (run / 'inputs').mkdir()
        for name, digest in spec['packed_inputs'].items():
            shutil.copyfile(old.CONTEXT / 'inputs' / name, run / 'inputs' / name)
            require(sha(run / 'inputs' / name) == digest, 'Packed input snapshot mismatch.')
        ctx.adapter = lambda unused: target
        ctx.train(run, cm)
        metrics_path = run / 'train_run' / 'training' / 'lora_train_metrics.json'
    metrics = old.read(metrics_path)
    n = EXPECTED[kind]
    require((metrics['train_samples'], metrics['val_samples']) == (n, 106), 'Training counts differ.')
    require(len(metrics['history']) == SETTINGS['epochs'] and all(
        h['optimizer_steps'] == math.ceil(n / SETTINGS['grad_accum'])
        for h in metrics['history']), 'Optimizer update counts differ.')
    hashes = old.adapter_check(target)
    write_new(run / 'training_complete.json', {
        'spec': spec, 'adapter': str(target), 'adapter_sha256': hashes,
        'metrics': metrics, 'metrics_source': str(metrics_path),
        'note': 'Both methods use the matched historical LoRA training loop; QLoRA changes the model loader.',
    })
    print(f'PASS: completed {method}/{kind}: {target}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action')
    sub.add_parser('check', help='Read-only historical artifact preflight (default).')
    sub.add_parser('self-test', help='CPU-only CLI and output safety tests.')
    train = sub.add_parser('train', help='Train a new isolated run using a frozen recipe.')
    train.add_argument('--method', required=True, choices=METHODS)
    train.add_argument('--kind', required=True, choices=KINDS)
    train.add_argument('--run-name', required=True)
    train.add_argument('--execute', action='store_true', help='Explicitly enable training; otherwise only plan.')
    args = parser.parse_args(argv)
    args.action = args.action or 'check'
    return args


def self_test():
    import tempfile
    import unittest

    class Tests(unittest.TestCase):
        def test_default(self):
            self.assertEqual(parse_args([]).action, 'check')
        def test_explicit_training(self):
            args = parse_args(['train', '--kind', 'closed', '--method', 'lora', '--run-name', 'new'])
            self.assertFalse(args.execute)
        def test_four_recipes(self):
            for kind in KINDS:
                for method in METHODS:
                    args = parse_args(['train', '--kind', kind, '--method', method, '--run-name', 'new', '--execute'])
                    self.assertEqual((args.kind, args.method, args.execute), (kind, method, True))
        def test_new_paths(self):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run, target = run_paths(root, 'test_1')
                self.assertEqual(run, root / 'evaluate_results/finetuning_unified/test_1')
                self.assertEqual(target, root / 'models/finetuning/unified_runs/test_1/adapter')
                self.assertFalse(run.exists())
                self.assertFalse(target.exists())
        def test_invalid_names(self):
            with tempfile.TemporaryDirectory() as tmp:
                for name in ('../old', 'a/b', 'a\\b', 'CON', 'COM1', 'x.y', ''):
                    with self.subTest(name=name), self.assertRaises(RuntimeError):
                        run_paths(Path(tmp), name)
        def test_existing_result(self):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run, _ = run_paths(root, 'new')
                run.mkdir(parents=True)
                with self.assertRaises(RuntimeError):
                    run_paths(root, 'new')
        def test_existing_model(self):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _, target = run_paths(root, 'new')
                target.parent.mkdir(parents=True)
                with self.assertRaises(RuntimeError):
                    run_paths(root, 'new')
        def test_no_overwrite(self):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'manifest.json'
                write_new(path, {'original': True})
                with self.assertRaises(FileExistsError):
                    write_new(path, {'original': False})
                self.assertEqual(json.loads(path.read_text()), {'original': True})
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main(argv=None):
    args = parse_args(argv)
    if args.action == 'self-test':
        self_test()
        return
    if args.action == 'train':
        run, target = run_paths(ROOT, args.run_name)
        if not args.execute:
            print(f'Recipe: {args.method}/{args.kind}')
            print(f'Settings: {SETTINGS}')
            print(f'Results: {run}\nAdapter: {target}')
            print('Plan only: no models or training data loaded; no files modified.')
            return
    old = historical_backend()
    configs, cm, checked = check_history(old)
    print_check(checked)
    if args.action == 'train':
        train_recipe(old, configs, cm, args.method, args.kind, run, target)


if __name__ == '__main__':
    main()
