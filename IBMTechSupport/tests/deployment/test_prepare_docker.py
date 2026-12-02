import tempfile
import unittest
from pathlib import Path
import importlib.metadata as metadata
from prepare_docker import collect_versions, torch_settings, stage_sources, REQUIRED


class DockerPreparationTests(unittest.TestCase):
    def test_cuda_index(self):
        self.assertEqual(torch_settings('2.8.0+cu128', '12.8'),
                         ('2.8.0', 'https://download.pytorch.org/whl/cu128'))

    def test_cpu_rejected(self):
        with self.assertRaises(RuntimeError):
            torch_settings('2.8.0+cpu', None)

    def test_missing_package(self):
        def missing(name):
            raise metadata.PackageNotFoundError(name)
        with self.assertRaises(RuntimeError):
            collect_versions(missing)

    def test_runtime_versions(self):
        def versions(name):
            if name in REQUIRED:
                return '1.2.3'
            raise metadata.PackageNotFoundError(name)
        self.assertEqual(set(collect_versions(versions)), set(REQUIRED))

    def test_staging_does_not_copy_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'project'
            dest = Path(tmp) / 'stage'
            names = ['scripts/rag_pipeline.py', 'scripts/agent/serve_chat.py',
                     'scripts/agent/chat_ui/index.html', 'scripts/agent/chat_ui/chat.css',
                     'scripts/agent/chat_ui/chat.js', 'configs/rag/v3.yaml']
            extras = ['models/model.safetensors', 'data/index.faiss', 'scripts/.env',
                      'configs/credentials.json', 'scripts/log.jsonl']
            for name in names + extras:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('test')
            stage_sources(root, dest)
            self.assertEqual(sorted(p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file()), sorted(names))

if __name__ == '__main__':
    unittest.main()
