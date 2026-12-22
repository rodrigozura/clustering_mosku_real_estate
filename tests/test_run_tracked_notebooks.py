import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_tracked_notebooks as runner


class StagedRunnerTests(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode'
        self.root = Path(tempfile.mkdtemp(prefix='native-mlflow-tests-', dir=base))
        self.stage = self.root / 'mlartifacts' / 'native-integration-staging' / 'case'
        (self.stage / 'sources').mkdir(parents=True)
        (self.stage / 'executed').mkdir()
        (self.stage / 'checks').mkdir()

    def test_rejects_traversal_and_remote_stage(self):
        for name in ('../escape', 'https://host/a', r'\\host\share'):
            with self.assertRaises(ValueError):
                runner.validate_stage(self.root, name)

    def test_preflight_is_default_and_read_only(self):
        with patch.object(runner, 'preflight', return_value={'ok': True}) as check, \
             patch.object(runner, 'execute') as execute:
            runner.main(['--stage', str(self.stage.relative_to(self.root))], root=self.root)
            check.assert_called_once()
            execute.assert_not_called()

    def test_refuses_existing_partial(self):
        (self.stage / 'executed' / 'partial.ipynb').write_text('keep', encoding='utf8')
        with self.assertRaises(FileExistsError):
            runner.ensure_unused(self.stage)
        self.assertEqual((self.stage / 'executed' / 'partial.ipynb').read_text(), 'keep')

    def test_wrong_source_hash_is_rejected(self):
        path = self.stage / 'sources' / 'test.txt'
        path.write_text('actual', encoding='utf8')
        with self.assertRaises(ValueError):
            runner.verify_file(self.root, {'path': path.relative_to(self.root).as_posix(),
                                           'bytes': path.stat().st_size, 'sha256': '0' * 64})

    def test_failure_records_error_without_retry(self):
        with patch.object(runner, 'execute_notebook', side_effect=RuntimeError('fixture')) as launch, \
             patch.object(runner, 'all_run_ids', return_value=[]):
            with self.assertRaises(RuntimeError):
                runner.execute(self.root, self.stage, {'run_ids_before': []})
        import json
        report = json.loads((self.stage / 'checks' / 'execution.json').read_text(encoding='utf8'))
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(launch.call_count, 1)
        with self.assertRaises(FileExistsError):
            runner.ensure_unused(self.stage)

    def test_failure_retains_partial_without_touching_root(self):
        import nbformat
        book = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('x = 1')])
        original = self.root / '01_limpieza_eda.ipynb'
        original.write_bytes(b'original-notebook')
        source = self.stage / 'sources' / original.name
        nbformat.write(book, source)
        def fail(client, env):
            self.assertEqual(env['NATIVE_MLFLOW_SOURCE_DIR'], str(self.stage / 'sources'))
            client.nb.cells[0].outputs = [nbformat.v4.new_output('stream', name='stdout', text='partial')]
            raise RuntimeError('fixture error')
        with self.assertRaises(RuntimeError):
            runner.execute_notebook(self.root, self.stage, original.name, 0, launch=fail)
        partial = self.stage / 'executed' / original.name
        self.assertTrue(partial.exists())
        self.assertEqual(original.read_bytes(), b'original-notebook')
        self.assertEqual(nbformat.read(partial, as_version=4).cells[0].outputs[0].text, 'partial')


if __name__ == '__main__':
    unittest.main()
