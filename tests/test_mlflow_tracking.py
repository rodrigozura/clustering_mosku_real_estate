import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


WORKER = r"""
import json, os, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.mlflow_tracking import NativeTracker

root = Path(sys.argv[1])
case = sys.argv[2]
os.environ['MLFLOW_TRACKING_URI'] = 'https://dummy-user:dummy-secret@invalid.example'
os.environ['MLFLOW_REGISTRY_URI'] = 'https://dummy-user:dummy-secret@invalid.example'
os.environ['MLFLOW_WORKSPACE_STORE_URI'] = 'https://dummy-user:dummy-secret@invalid.example'
with patch('socket.socket.connect', side_effect=AssertionError('network forbidden')):
    if case == 'source_binding':
        name = '01_limpieza_eda.ipynb'
        original = root / name
        staged = root / 'staged'
        staged.mkdir()
        original.write_text(json.dumps({'cells':[{'cell_type':'code','id':'old','source':['old_code'], 'outputs':[]}]}), encoding='utf8')
        (staged / name).write_text(json.dumps({'cells':[{'cell_type':'code','id':'new','source':['new_code'], 'outputs':[{'secret':'old-output'}]}]}), encoding='utf8')
        os.environ['NATIVE_MLFLOW_SOURCE_DIR'] = str(staged)
        t = NativeTracker(root, 'staged', source_notebook=original)
        saved = json.loads(Path(t.client.download_artifacts(t.stage_run_id, 'source_inputs.json')).read_text(encoding='utf8'))
        assert saved['cells'][0]['source'] == ['new_code'] and 'old-output' not in json.dumps(saved)
        del os.environ['NATIVE_MLFLOW_SOURCE_DIR']
        t = NativeTracker(root, 'original', source_notebook=original)
        saved = json.loads(Path(t.client.download_artifacts(t.stage_run_id, 'source_inputs.json')).read_text(encoding='utf8'))
        assert saved['cells'][0]['source'] == ['old_code']
    elif case == 'source_binding_paths':
        name = '01_limpieza_eda.ipynb'
        for bad in (r'\\host\share', 'https://host/path', '../escape'):
            os.environ['NATIVE_MLFLOW_SOURCE_DIR'] = bad
            try: NativeTracker(root, 'bad', source_notebook=root / name)
            except ValueError: pass
            else: raise AssertionError('unsafe override accepted')
            assert not (root / 'mlflow_clustering.db').exists()
    elif case == 'paths':
        for bad in (r'\\host\share', 'https://host/path', 'file://host/path'):
            try: NativeTracker(bad, 'bad')
            except ValueError: pass
            else: raise AssertionError('remote root accepted: ' + bad)
        import builtins
        real_import = builtins.__import__
        def unavailable(name, *args, **kwargs):
            if name == 'mlflow': raise ModuleNotFoundError("No module named 'mlflow'", name='mlflow')
            return real_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=unavailable):
            try: NativeTracker(root, 'missing dependency')
            except RuntimeError as exc: assert 'existing project Python environment' in str(exc)
            else: raise AssertionError('missing dependency was not explained')
        assert not (root / 'mlflow_clustering.db').exists()
        from mlflow import MlflowClient
        uri = 'sqlite:///' + (root / 'mlflow_clustering.db').as_posix()
        client = MlflowClient(tracking_uri=uri, registry_uri=uri, workspace_store_uri=uri)
        client.create_experiment('current-physical-pipeline', artifact_location='https://invalid.example/artifacts')
        try: NativeTracker(root, 'bad')
        except ValueError: pass
        else: raise AssertionError('foreign artifact location accepted')
        assert not client.search_runs([client.get_experiment_by_name('current-physical-pipeline').experiment_id])
    else:
        t = NativeTracker(root, '03 clustering')
        parent = t.stage_run_id
        if case == 'model':
            import pandas as pd
            import mlflow
            import mlflow.sklearn
            from sklearn.cluster import KMeans
            from unittest.mock import patch
            raw = pd.DataFrame({'total_area':[1.,2.,8.,9.,15.,16.], 'rooms':[1.,2.,3.,4.,5.,6.],
                                'antiguedad':[9.,8.,7.,6.,5.,4.], 'floor_ratio':[.1,.2,.3,.4,.5,.6]})
            z = (raw - raw.mean()) / raw.std(ddof=0)
            z.columns = ['total_area_z','rooms_z','antiguedad_z','floor_ratio_z']
            r = t.config_run('KMeans', {'n_clusters':3, 'random_state':99}, final=True)
            model = KMeans(n_clusters=3, random_state=99, n_init=1)
            t.fit(r, model, z)
            t.metrics(r, {'inertia':float(model.inertia_), 'silhouette':.42,
                          'calinski_harabasz':3., 'davies_bouldin':.5})
            with patch.object(KMeans, 'fit', side_effect=AssertionError('refit forbidden')):
                info = t.publish_final(r, model, raw, z, groups={'0':'small'}, selection_criterion='interpretability')
            selected = t.client.get_run(parent)
            assert selected.info.run_name == '03 | FINAL | KMeans | K=3 | seed=99'
            assert selected.data.tags['source_run_id'] == r
            assert selected.data.tags['selection_criterion'] == 'interpretability'
            assert selected.data.metrics['silhouette'] == .42
            logged = t.client.get_logged_model(info.model_id)
            assert logged.source_run_id == r
            assert logged.artifact_location.startswith('file:')
            assert t.client.get_run(r).data.tags['final_model_id'] == info.model_id
            assert selected.data.tags['final_model_id'] == info.model_id
            assert os.environ['MLFLOW_TRACKING_URI'] == 'https://dummy-user:dummy-secret@invalid.example'
            assert mlflow.active_run() is None
            uri = logged.artifact_location
            reloaded = mlflow.sklearn.load_model(uri)
            assert np.array_equal(reloaded.predict(z), model.predict(z))
            assert np.allclose(reloaded.cluster_centers_, model.cluster_centers_)
            from mlflow.models import Model
            from mlflow.utils.file_utils import local_file_uri_to_path
            model_info = Model.load(str(Path(local_file_uri_to_path(uri)) / 'MLmodel'))
            assert model_info.signature.inputs.input_names() == list(z.columns)
            assert 'sklearn' in model_info.flavors
            pre = json.loads(Path(t.client.download_artifacts(r, 'preprocessing.json')).read_text(encoding='utf8'))
            assert json.loads(Path(t.client.download_artifacts(r, 'groups.json')).read_text(encoding='utf8')) == {'0':'small'}
            assert pre['raw_feature_order'] == list(raw.columns) and pre['ddof'] == 0 and pre['training_n'] == 6
            assert np.allclose((raw.to_numpy() - pre['means']) / pre['std_ddof0'], z.to_numpy(), rtol=0, atol=1e-12)
            assert t.client.get_run(r).info.status == 'RUNNING'
            t.finish(r); t.finish_stage()
            assert 'dummy-secret' not in str(selected.data)
            for p in (root / 'mlartifacts').rglob('*'):
                if p.is_file(): assert b'dummy-secret' not in p.read_bytes()
        elif case == 'model_guards':
            import pandas as pd
            from sklearn.cluster import KMeans
            raw = pd.DataFrame({'total_area':[1.,2.,8.,9.,15.,16.], 'rooms':[1.,2.,3.,4.,5.,6.],
                                'antiguedad':[9.,8.,7.,6.,5.,4.], 'floor_ratio':[.1,.2,.3,.4,.5,.6]})
            z = (raw - raw.mean()) / raw.std(ddof=0)
            z.columns = ['total_area_z','rooms_z','antiguedad_z','floor_ratio_z']
            r = t.config_run('KMeans', {'n_clusters':3, 'random_state':99}, final=True)
            model = KMeans(n_clusters=3, random_state=99, n_init=1)
            t.fit(r, model, z)
            def reject(run_id, raw_value, z_value):
                try: t.publish_final(run_id, model, raw_value, z_value, groups={}, selection_criterion='interpretability')
                except ValueError: return
                raise AssertionError('invalid model contract accepted')
            reject(r, raw, z.iloc[:, ::-1])
            reject(r, raw.assign(rooms=float('nan')), z)
            reject(r, raw.assign(rooms=1.), z)
            reject(r, raw, z + .01)
            wrong = t.config_run('KMeans', {'n_clusters':2, 'random_state':99}, final=True)
            reject(wrong, raw, z)
            assert not t.client.list_artifacts(r)
            import mlflow
            import mlflow.sklearn
            with patch('mlflow.active_run', return_value=object()):
                reject(r, raw, z)
            with patch('mlflow.sklearn.log_model', side_effect=RuntimeError('logging failure')):
                try: t.publish_final(r, model, raw, z, groups={}, selection_criterion='interpretability')
                except RuntimeError: pass
                else: raise AssertionError('logging failure swallowed')
            assert t.client.get_run(r).data.tags['model_execution_status'] == 'completed'
            assert t.client.get_run(parent).data.tags['model_logging_status'] == 'failed'
            try: t.finish_stage()
            except ValueError: pass
            else: raise AssertionError('parent finished despite model logging failure')
        elif case == 'names':
            r = t.config_run('KMeans', {'n_clusters': 3, 'random_state': 99}, final=True)
            run = t.client.get_run(r)
            assert run.info.run_name == 'KMeans | K=3 | seed=99 | FINAL'
            assert run.data.tags['mlflow.parentRunId'] == parent
            assert run.data.tags['algorithm'] == run.data.params['algorithm'] == 'KMeans'
            assert run.data.params['n_clusters'] == '3' and run.data.params['random_state'] == '99'
            t.params(r, {'n_clusters': 3})
            try: t.params(r, {'n_clusters': 4})
            except ValueError: pass
            else: raise AssertionError('immutable parameter changed')
            db = t.config_run('DBSCAN', {'q': 90, 'eps': 0.1, 'min_samples': 5})
            assert 'q=90 | eps=0.1 | min_samples=5' in t.client.get_run(db).info.run_name
        elif case == 'success':
            from sklearn.cluster import KMeans
            r = t.config_run('KMeans', {'n_clusters': 3})
            x = np.array([[0.,0.],[0.,1.],[5.,5.],[5.,6.],[9.,9.],[9.,10.]])
            model = KMeans(n_clusters=3, random_state=99, n_init=1)
            assert t.fit(r, model, x) is model
            t.finish(r); t.finish_stage()
            assert t.client.get_run(r).data.tags['model_execution_status'] == 'completed'
            assert t.client.get_run(parent).info.status == 'FINISHED'
        elif case == 'failed':
            class BadFit:
                calls = 0
                def fit(self, x):
                    self.calls += 1
                    raise ValueError('expected failure')
            r = t.config_run('bad', {})
            model = BadFit()
            try: t.fit(r, model, [])
            except ValueError: pass
            else: raise AssertionError('failure swallowed')
            assert model.calls == 1
            assert t.client.get_run(r).info.status == 'FAILED'
            assert t.client.get_run(r).data.tags['model_execution_status'] == 'failed'
            try: t.finish(r)
            except ValueError: pass
            else: raise AssertionError('failed run marked finished')
            try: t.finish_stage()
            except ValueError: pass
            else: raise AssertionError('parent with failed child marked finished')
            assert t.client.get_run(parent).info.status == 'RUNNING'
        elif case == 'guard':
            r = t.config_run('DBSCAN', {'eps': .1, 'min_samples': 5})
            try: t.finish_stage()
            except ValueError: pass
            else: raise AssertionError('running child accepted')
            t.guard_blocked(r, 'memory guard'); t.finish(r); t.finish_stage()
            run = t.client.get_run(r)
            assert run.info.status == 'FINISHED' and run.data.tags['model_execution_status'] == 'guard_blocked'
            assert not run.data.metrics
        elif case == 'metrics':
            a = t.config_run('A', {}); b = t.config_run('B', {})
            t.metrics(a, {'valid': .25, 'undefined': float('nan'), 'invalid': True, 'infinite': float('inf')})
            data = t.client.get_run(a).data
            assert data.metrics == {'valid': .25}
            assert set(json.loads(data.tags['missing_metrics'])) == {'undefined', 'invalid', 'infinite'}
            assert not t.client.get_run(b).data.metrics
        elif case == 'artifacts':
            import pandas as pd
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            frame = pd.DataFrame({'value': [1.123456789012345]}); before = frame.copy(deep=True)
            fig, ax = plt.subplots(); ax.plot([1,2]); before_lines = len(ax.lines)
            t.table(parent, 'table.csv', frame); t.figure(parent, 'figure.png', fig)
            t.json(parent, 'values.json', {'value': 1})
            pd.testing.assert_frame_equal(frame, before)
            assert plt.fignum_exists(fig.number) and len(ax.lines) == before_lines
            nb = root / 'source.ipynb'
            nb.write_text(json.dumps({'cells':[{'cell_type':'code','id':'a','source':['x=1'],'outputs':[{'secret':'old-output'}]},{'cell_type':'markdown','id':'b','source':['hi']}]}), encoding='utf8')
            t.source_inputs(parent, nb); t.dataset_manifest(parent, [nb])
            try: t.source_inputs(parent, root / '..' / 'escape.ipynb')
            except ValueError: pass
            else: raise AssertionError('source traversal accepted')
            link = root / 'linked.ipynb'
            try: link.symlink_to(nb)
            except OSError: print('SYMLINK_CHECK_SKIPPED: creation unavailable')
            else:
                try: t.source_inputs(parent, link)
                except ValueError: pass
                else: raise AssertionError('source symlink accepted')
            source = Path(t.client.download_artifacts(parent, 'source_inputs.json')).read_text(encoding='utf8')
            assert 'x=1' in source and 'old-output' not in source
            assert set(json.loads(source)['cells'][0]) == {'id','cell_type','source'}
            for bad in ('../escape.json', r'..\escape.json', '/escape.json', 'https://host/escape'):
                try: t.json(parent, bad, {})
                except ValueError: pass
                else: raise AssertionError('unsafe artifact name accepted: ' + bad)
            for p in (root / 'mlartifacts').rglob('*'):
                if p.is_file(): assert b'dummy-secret' not in p.read_bytes()
            for r in [parent]:
                assert 'dummy-secret' not in str(t.client.get_run(r).data)
"""


class NativeTrackingTests(unittest.TestCase):
    def run_case(self, case):
        base = Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode'
        root = Path(tempfile.mkdtemp(prefix='native-mlflow-tests-', dir=base))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
                   PYTHONUTF8='1', MLFLOW_DISABLE_AGENT_HINT='1', TEMP=str(root), TMP=str(root), TMPDIR=str(root))
        try:
            result = subprocess.run([sys.executable, '-B', '-c', WORKER, str(root), case],
                                    capture_output=True, text=True, encoding='utf-8', env=env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            if 'SYMLINK_CHECK_SKIPPED' in result.stdout:
                print('Source symlink check skipped: creation unavailable on this system')
        finally:
            print('Retained isolated fixture:', root)

    def test_names_and_hierarchy(self): self.run_case('names')
    def test_successful_fit(self): self.run_case('success')
    def test_failed_fit_and_parent(self): self.run_case('failed')
    def test_guard_and_running_parent(self): self.run_case('guard')
    def test_metrics_attribution(self): self.run_case('metrics')
    def test_artifacts_and_source(self): self.run_case('artifacts')
    def test_local_paths_and_remote_experiment(self): self.run_case('paths')
    def test_model_flavor_roundtrip(self): self.run_case('model')
    def test_model_selection_and_scaler_guards(self): self.run_case('model_guards')
    def test_staged_source_binding(self): self.run_case('source_binding')
    def test_staged_source_binding_rejects_unsafe_paths(self): self.run_case('source_binding_paths')


if __name__ == '__main__':
    unittest.main()
