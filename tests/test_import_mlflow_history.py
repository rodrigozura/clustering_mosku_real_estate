import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'import_mlflow_history.py'
spec = importlib.util.spec_from_file_location('history', SCRIPT)
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)
SCRATCH = Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode'


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='mlflow-history-tests-', dir=SCRATCH))
        (self.root / 'docs').mkdir()
        (self.root / 'data_sets').mkdir()
        (self.root / 'data_sets' / 'data.csv').write_bytes(b'data')
        (self.root / 'CONCLUSIONES.md').write_text('evidence', encoding='utf-8')
        table = '<table><thead><tr><th>k</th><th>seed</th><th>inertia</th></tr></thead><tbody><tr><td>1</td><td>42</td><td>1.20</td></tr></tbody></table>'
        png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/aKkAAAAASUVORK5CYII='
        book = {'cells': [{'id': 'final-kmeans-summary', 'cell_type': 'code', 'outputs': [{'data': {'text/html': [table], 'image/png': png}}]}]}
        (self.root / '03_clustering_final.ipynb').write_text(json.dumps(book), encoding='utf-8')
        (self.root / 'docs' / 'old.ipynb').write_text(json.dumps(book), encoding='utf-8')

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_tables_preserve_values_and_index(self):
        html = '<table><thead><tr><th></th><th>a&amp;b</th><th>x</th></tr></thead><tbody><tr><th>7</th><td>−1.00</td><td>NaN</td></tr><tr><th>8</th><td></td><td>2</td></tr></tbody></table>'
        table = history.parse_saved_tables(html)[0]
        self.assertEqual(table['rows'], [{'index': '7', 'a&b': '−1.00', 'x': 'NaN'}, {'index': '8', 'a&b': '', 'x': '2'}])

    def test_plan_identity_and_no_store(self):
        first = history.make_plan(self.root)
        self.assertEqual(first['notebook_count'], 2)
        self.assertEqual(first['current_configurations']['kmeans'], 1)
        self.assertEqual(first['historical_output_cell_units'], 1)
        self.assertFalse((self.root / 'mlflow_clustering.db').exists())
        (self.root / 'odd').mkdir()
        (self.root / 'odd' / 'task.md').write_text('ignored')
        self.assertEqual(first['import_key'], history.make_plan(self.root)['import_key'])
        (self.root / 'data_sets' / 'data.csv').write_bytes(b'changed')
        self.assertNotEqual(first['import_key'], history.make_plan(self.root)['import_key'])

    def test_reject_outside_path(self):
        with self.assertRaises(ValueError):
            history.notebook_inventory(self.root, self.root.parent / 'outside.ipynb')

    def test_separate_tables_and_status_strings(self):
        html = ('<table><thead><tr><th>k</th><th>seed</th><th>mean</th></tr></thead>'
                '<tbody><tr><td>2</td><td>99</td><td>1.2</td></tr></tbody></table>'
                '<table><thead><tr><th>min_samples</th><th>quantile</th><th>eps</th>'
                '<th>status</th></tr></thead><tbody><tr><td>16</td><td>0.95</td>'
                '<td>0.3634</td><td>GUARD_BLOCKED</td></tr></tbody></table>'
                '<table><thead><tr><th>k</th><th>seed</th><th>bic</th><th>converged</th>'
                '</tr></thead><tbody><tr><td>1</td><td>11</td><td>−1.00</td>'
                '<td>True</td></tr></tbody></table>')
        tables = history.parse_saved_tables(html)
        self.assertEqual(len(tables), 3)
        self.assertEqual(tables[1]['rows'][0]['status'], 'GUARD_BLOCKED')
        self.assertEqual(tables[2]['rows'][0]['bic'], '−1.00')
        self.assertEqual(tables[2]['rows'][0]['converged'], 'True')

    def test_source_classification_and_protection(self):
        (self.root / '.gitignore').write_text('ignored', encoding='utf-8')
        (self.root / 'docs' / 'registro_mlflow.md').write_text('excluded', encoding='utf-8')
        sources = history.collect_sources(self.root)
        by_path = {s['path']: s for s in sources}
        self.assertEqual(by_path['data_sets/data.csv']['classification'], 'manifest')
        self.assertNotIn('docs/registro_mlflow.md', by_path)
        self.assertIn('.gitignore', {s['path'] for s in history.protect_sources(self.root)})

    def test_html_and_presentation_are_identity_bearing_artifacts(self):
        html = self.root / 'docs' / 'report.html'
        deck = self.root / 'docs' / 'archived presentation with spaces.pptx'
        html.write_bytes(b'<html>historical report</html>')
        deck.write_bytes(b'opaque presentation bytes')
        first = history.make_plan(self.root)
        sources = {s['path']: s for s in first['sources']}
        for name in ('docs/report.html', 'docs/archived presentation with spaces.pptx'):
            self.assertEqual(sources[name]['classification'], 'artifact')
        html.write_bytes(b'<html>changed</html>')
        second = history.make_plan(self.root)
        self.assertNotEqual(first['import_key'], second['import_key'])
        deck.write_bytes(b'changed presentation bytes')
        self.assertNotEqual(second['import_key'], history.make_plan(self.root)['import_key'])

    def test_dbscan_result_metrics_in_local_store(self):
        table = ('<table><thead><tr><th>min_samples</th><th>quantile</th><th>eps</th>'
                 '<th>neighbor_entries</th><th>status</th><th>assigned_n</th><th>sample_n</th><th>groups</th>'
                 '</tr></thead><tbody><tr><td>8</td><td>0.9</td><td>0.2287</td>'
                 '<td>2012745</td><td>COMPLETED</td><td>46079</td><td>1893</td><td>33</td></tr>'
                 '<tr><td>16</td><td>0.95</td><td>0.3634</td><td>7122257</td><td>GUARD_BLOCKED</td>'
                 '<td>NaN</td><td></td><td>NaN</td></tr></tbody></table>')
        path = self.root / '03_clustering_final.ipynb'
        book = json.loads(path.read_bytes())
        book['cells'].append({'id': 'final-dbscan-summary', 'cell_type': 'code',
                              'outputs': [{'data': {'text/html': table}}]})
        path.write_text(json.dumps(book), encoding='utf-8')
        (self.root / 'docs' / 'report.html').write_bytes(b'<html>report</html>')
        (self.root / 'docs' / 'archived presentation with spaces.pptx').write_bytes(b'opaque')
        code = '''
import importlib.util,pathlib,sys
spec=importlib.util.spec_from_file_location("history",sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
root=pathlib.Path(sys.argv[2]); m.import_history(root); assert m.verify_history(root)['ok']
'''
        subprocess.run([sys.executable, '-B', '-c', code, str(SCRIPT), str(self.root)],
                       check=True, capture_output=True, text=True, encoding='utf-8')
        connection = history.open_existing_store(self.root)
        try:
            runs = dict(connection.execute("SELECT value,run_uuid FROM tags WHERE key='model_execution_status' AND value IN ('guard_blocked','completed_saved_evidence') AND run_uuid IN (SELECT run_uuid FROM tags WHERE key='algorithm' AND value='dbscan')"))
            blocked = dict(connection.execute('SELECT key,value FROM latest_metrics WHERE run_uuid=?', (runs['guard_blocked'],)))
            complete = dict(connection.execute('SELECT key,value FROM latest_metrics WHERE run_uuid=?', (runs['completed_saved_evidence'],)))
            self.assertEqual(blocked, {'neighbor_entries': 7122257.0})
            self.assertEqual(complete, {'neighbor_entries': 2012745.0, 'assigned_n': 46079.0, 'sample_n': 1893.0, 'groups': 33.0})
        finally:
            connection.close()
        artifacts = [p for p in (self.root / 'mlartifacts').rglob('*') if p.is_file()]
        self.assertTrue(any(p.name == 'report.html' and p.read_bytes() == b'<html>report</html>' for p in artifacts))
        self.assertTrue(any(p.name == 'archived presentation with spaces.pptx' and p.read_bytes() == b'opaque' for p in artifacts))
        writable = sqlite3.connect(self.root / 'mlflow_clustering.db')
        try:
            writable.execute("UPDATE latest_metrics SET value=0 WHERE run_uuid=? AND key='neighbor_entries'", (runs['guard_blocked'],))
            writable.commit()
        finally:
            writable.close()
        with self.assertRaisesRegex(ValueError, 'metrics mismatch'):
            history.verify_history(self.root)

    def test_escaping_symlink_rejected(self):
        link = self.root / 'docs' / 'escape.md'
        try:
            link.symlink_to(self.root.parent / 'outside.md')
        except OSError:
            self.skipTest('Creating symlinks requires local OS permission')
        with self.assertRaises(ValueError):
            history.collect_sources(self.root)

    def test_verify_absent_store_does_not_create_storage(self):
        with self.assertRaises(FileNotFoundError):
            history.open_existing_store(self.root)
        self.assertFalse((self.root / 'mlflow_clustering.db').exists())
        self.assertFalse((self.root / 'mlartifacts').exists())

    def test_store_paths_reject_remote_and_escape(self):
        with self.assertRaises(ValueError):
            history.local_store_paths(self.root, 'https://example.invalid/store')
        with self.assertRaises(ValueError):
            history.local_store_paths(self.root, self.root.parent / 'outside.db')

    def test_create_and_reopen_isolated_store(self):
        code = '''
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("history", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = pathlib.Path(sys.argv[2])
client = module.create_local_store(root)
experiment = client.create_experiment("fixture", artifact_location=(root / "mlartifacts" / "fixture").as_uri())
run = client.create_run(experiment, tags={"source": "fixture"})
client.set_terminated(run.info.run_id, "FINISHED")
print(run.info.run_id)
'''
        process = subprocess.run([sys.executable, '-B', '-c', code, str(SCRIPT), str(self.root)],
                                 check=True, capture_output=True, text=True, encoding='utf-8')
        run_id = process.stdout.strip().splitlines()[-1]
        connection = history.open_existing_store(self.root)
        try:
            count = connection.execute('SELECT COUNT(*) FROM runs WHERE run_uuid = ?', (run_id,)).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(count, 1)

    def test_import_creates_evidence_and_preserves_missing_status_and_source(self):
        table = ('<table><thead><tr><th>min_samples</th><th>quantile</th><th>eps</th>'
                 '<th>status</th><th>silhouette</th></tr></thead><tbody><tr><td>16</td>'
                 '<td>0.95</td><td>0.3634</td><td>GUARD_BLOCKED</td><td>NaN</td>'
                 '</tr></tbody></table>')
        path = self.root / '03_clustering_final.ipynb'
        book = json.loads(path.read_bytes())
        book['cells'].append({'id': 'final-dbscan-summary', 'cell_type': 'code',
                              'outputs': [{'data': {'text/html': table}}]})
        path.write_text(json.dumps(book), encoding='utf-8')
        original = path.read_bytes()
        code = '''
import importlib.util, json, pathlib, sys
spec = importlib.util.spec_from_file_location("history", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
root = pathlib.Path(sys.argv[2])
print(json.dumps([m.import_history(root), m.import_history(root)]))
'''
        process = subprocess.run([sys.executable, '-B', '-c', code, str(SCRIPT), str(self.root)],
                                 check=True, capture_output=True, text=True, encoding='utf-8')
        first, second = json.loads(process.stdout.strip().splitlines()[-1])
        self.assertEqual(first['created'], 6)
        self.assertEqual(first['artifacts_written'], 16)
        self.assertEqual(second['created'], 0)
        self.assertEqual(second['reused'], first['created'])
        cli = subprocess.run([sys.executable, '-B', str(SCRIPT), '--import', '--root', str(self.root)],
                             check=True, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(json.loads(cli.stdout.strip().splitlines()[-1])['created'], 0)
        self.assertEqual(path.read_bytes(), original)
        connection = history.open_existing_store(self.root)
        try:
            blocked = connection.execute("SELECT run_uuid FROM tags WHERE key='model_execution_status' AND value='guard_blocked'").fetchall()
            self.assertEqual(len(blocked), 1)
            self.assertEqual(connection.execute("SELECT count(*) FROM metrics WHERE run_uuid=? AND key='silhouette'", blocked[0]).fetchone()[0], 0)
        finally:
            connection.close()
        artifacts = list((self.root / 'mlartifacts').rglob('*'))
        self.assertTrue(any(p.name.endswith('.png') for p in artifacts))
        self.assertTrue(any(p.name.endswith('.csv') for p in artifacts))
        self.assertTrue(any(p.name == '03_clustering_final.ipynb' and p.read_bytes() == original for p in artifacts if p.is_file()))
        self.assertFalse(any(p.name == 'data.csv' for p in artifacts))

    def test_verify_absent_store(self):
        with self.assertRaises(FileNotFoundError):
            history.verify_history(self.root)
        self.assertFalse((self.root / 'mlflow_clustering.db').exists())
        self.assertFalse((self.root / 'mlartifacts').exists())

    def test_recovery_and_corruption_fail_closed(self):
        code = '''
import importlib.util, json, pathlib, sqlite3, sys
spec=importlib.util.spec_from_file_location("history",sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
root=pathlib.Path(sys.argv[2]); before=m.protect_sources(root)
try: m.import_history(root, _fail_after_create="notebook:03_clustering_final.ipynb")
except RuntimeError: pass
else: raise AssertionError("injection did not fail")
with m.open_existing_store(root) as db:
 old={row[0]:row[1] for row in db.execute("select run_uuid,value from tags where key='unit_identity'")}
result=m.import_history(root)
with m.open_existing_store(root) as db:
 new={row[0]:row[1] for row in db.execute("select run_uuid,value from tags where key='unit_identity'")}
assert all(new[k]==v for k,v in old.items())
assert m.verify_history(root)['ok']
again=m.import_history(root); assert again['created']==0
image=next((root/'mlartifacts').rglob('*.png')); original=image.read_bytes()
for change in ('corrupt','missing'):
 if change=='corrupt': image.write_bytes(b'corrupt')
 else: image.unlink()
 for op in (m.verify_history,m.import_history):
  try: op(root)
  except (ValueError,RuntimeError): pass
  else: raise AssertionError(change+" accepted")
 image.write_bytes(original)
with m.open_existing_store(root) as db:
 final={row[0]:row[1] for row in db.execute("select run_uuid,value from tags where key='unit_identity'")}
assert final==new and before==m.protect_sources(root)
print(json.dumps({'before':old,'after':new,'result':result}))
'''
        process = subprocess.run([sys.executable, '-B', '-c', code, str(SCRIPT), str(self.root)],
                                 check=True, capture_output=True, text=True, encoding='utf-8')
        report = json.loads(process.stdout.strip().splitlines()[-1])
        self.assertEqual(len(report['before']), 3)
        self.assertEqual(len(report['after']), 5)
        self.assertEqual(report['result']['created'], 2)
        self.assertEqual(report['result']['reused'], 3)
        cli = subprocess.run([sys.executable, '-B', str(SCRIPT), '--verify', '--root', str(self.root)],
                             check=True, capture_output=True, text=True, encoding='utf-8')
        self.assertTrue(json.loads(cli.stdout.strip().splitlines()[-1])['ok'])


if __name__ == '__main__':
    unittest.main()
