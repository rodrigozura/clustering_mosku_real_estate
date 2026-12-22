"""Explicit local MLflow tracking for native notebook executions.

Runs are independent of MLflow's global active-run state. A kernel interruption
may leave runs RUNNING; callers must finish only after their evidence is logged.
"""
import hashlib
import json
import math
import numbers
import os
import re
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

RAW_FEATURES = ('total_area', 'rooms', 'antiguedad', 'floor_ratio')
STANDARDIZED_FEATURES = tuple(name + '_z' for name in RAW_FEATURES)


def preprocessing_contract(raw_frame, standardized_frame):
    """Verify population z-scores; the model accepts standardized columns only."""
    import numpy as np
    if any(name not in raw_frame.columns for name in RAW_FEATURES):
        raise ValueError('Missing raw physical features')
    if list(standardized_frame.columns) != list(STANDARDIZED_FEATURES):
        raise ValueError('Standardized input columns or order differ from contract')
    raw = raw_frame.loc[:, list(RAW_FEATURES)].to_numpy(dtype=float)
    z = standardized_frame.to_numpy(dtype=float)
    if raw.shape != z.shape or not len(raw) or not np.isfinite(raw).all() or not np.isfinite(z).all():
        raise ValueError('Invalid or nonfinite preprocessing inputs')
    means = raw.mean(axis=0)
    std = raw.std(axis=0, ddof=0)
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Population standard deviations must be finite and positive')
    if not np.allclose((raw - means) / std, z, atol=1e-12, rtol=0):
        raise ValueError('Standardized inputs do not match the raw population')
    return {'raw_feature_order': list(RAW_FEATURES), 'standardized_feature_order': list(STANDARDIZED_FEATURES),
            'means': means.tolist(), 'std_ddof0': std.tolist(), 'ddof': 0, 'training_n': len(raw),
            'model_input_contract': 'standardized columns only; not a raw-input pipeline'}


class NativeTracker:
    def __init__(self, root, stage_name, source_notebook=None):
        raw_root = os.fspath(root)
        if raw_root.startswith(('\\\\', '//')) or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', raw_root):
            raise ValueError('Root must be a local filesystem path')
        self.root = Path(raw_root).resolve(strict=True)
        project = Path(__file__).resolve().parent.parent
        scratch = (Path(os.environ.get('LOCALAPPDATA', '')) / 'Temp' / 'opencode').resolve()
        if self.root != project and not (self.root.parent == scratch and self.root.name.startswith(('native-mlflow-tests-', 'native-mlflow-model-'))):
            raise ValueError('Root must be the project or an approved isolated fixture')
        actual_source = source_notebook
        override = os.environ.get('NATIVE_MLFLOW_SOURCE_DIR')
        if override is not None:
            if override.startswith(('\\\\', '//')) or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', override):
                raise ValueError('Source override must be a local project directory')
            directory = Path(override)
            if not override or '..' in directory.parts:
                raise ValueError('Unsafe source override')
            allowed = {'01_limpieza_eda.ipynb', '02_objetivos_preparacion.ipynb', '03_clustering_final.ipynb'}
            if source_notebook is None:
                raise ValueError('Source override requires a logical notebook')
            logical = Path(source_notebook)
            if logical.name not in allowed or logical != self.root / logical.name:
                raise ValueError('Source override requires a root notebook basename')
            actual_source = self._source_path(directory / logical.name)
        database = self.root / 'mlflow_clustering.db'
        artifacts = self.root / 'mlartifacts'
        for path in (database, artifacts, artifacts / 'current'):
            if path.is_symlink() or not path.resolve().is_relative_to(self.root):
                raise ValueError('Tracking paths must remain inside the project')
        try:
            from mlflow import MlflowClient
        except ModuleNotFoundError as exc:
            if exc.name == 'mlflow':
                raise RuntimeError('MLflow is unavailable; use the existing project Python environment') from exc
            raise
        uri = 'sqlite:///' + database.as_posix()
        self.client = MlflowClient(tracking_uri=uri, registry_uri=uri, workspace_store_uri=uri)
        location = (artifacts / 'current').as_uri()
        experiment = self.client.get_experiment_by_name('current-physical-pipeline')
        if experiment is None:
            experiment_id = self.client.create_experiment('current-physical-pipeline', artifact_location=location)
        else:
            if experiment.lifecycle_stage != 'active' or experiment.artifact_location.rstrip('/') != location:
                raise ValueError('Unexpected experiment artifact location')
            experiment_id = experiment.experiment_id
        self.experiment_id = experiment_id
        self._children = []
        self._fitted = {}
        self.stage_run_id = self.client.create_run(experiment_id, run_name=stage_name,
            tags={'native_execution': 'true', 'execution_mode': 'native', 'stage': stage_name}).info.run_id
        if actual_source is not None:
            self.source_inputs(self.stage_run_id, actual_source)

    def config_run(self, algorithm, params, *, final=False):
        name = [algorithm]
        k = params.get('n_clusters', params.get('n_components'))
        if k is not None:
            name.append(f'K={k}')
        for key, label in [('random_state', 'seed'), ('q', 'q'), ('eps', 'eps'), ('min_samples', 'min_samples')]:
            if key in params and params[key] is not None:
                name.append(f'{label}={params[key]}')
        if final:
            name.append('FINAL')
        run = self.client.create_run(self.experiment_id, run_name=' | '.join(name), tags={
            'mlflow.parentRunId': self.stage_run_id, 'algorithm': algorithm,
            'native_execution': 'true', 'execution_mode': 'native', 'model_execution_status': 'running'})
        self._children.append(run.info.run_id)
        self.params(run.info.run_id, dict(params, algorithm=algorithm))
        return run.info.run_id

    def params(self, run_id, values):
        from mlflow.entities import Param
        old = self.client.get_run(run_id).data.params
        entries = []
        for key, value in values.items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
            if len(text) > 8000:
                raise ValueError(f'Parameter exceeds MLflow limit: {key}')
            if key in old and old[key] != text:
                raise ValueError(f'Immutable parameter conflict: {key}')
            if key not in old:
                entries.append(Param(key, text))
        if entries:
            self.client.log_batch(run_id, params=entries, synchronous=True)

    def fit(self, run_id, estimator, X):
        run = self.client.get_run(run_id)
        if run.info.status != 'RUNNING' or run.data.tags.get('model_execution_status') != 'running':
            raise ValueError('Fit requires a running, uncompleted configuration')
        start = time.perf_counter()
        try:
            result = estimator.fit(X)
        except Exception:
            self.client.set_tag(run_id, 'model_execution_status', 'failed')
            self.client.set_terminated(run_id, status='FAILED')
            raise
        self.metrics(run_id, {'fit_elapsed_seconds': time.perf_counter() - start})
        self.client.set_tag(run_id, 'model_execution_status', 'completed')
        self._fitted[run_id] = estimator
        return result

    def guard_blocked(self, run_id, reason):
        run = self.client.get_run(run_id)
        if run.info.status != 'RUNNING' or run.data.tags.get('model_execution_status') != 'running':
            raise ValueError('Guard requires a running, uncompleted configuration')
        self.client.set_tag(run_id, 'model_execution_status', 'guard_blocked')
        self.client.set_tag(run_id, 'guard_reason', reason)

    def metrics(self, run_id, values):
        from mlflow.entities import Metric
        now = int(time.time() * 1000)
        entries, missing = [], {}
        for key, value in values.items():
            if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value):
                entries.append(Metric(key, float(value), now, 0))
            else:
                missing[key] = 'not a finite numeric scalar'
        if entries:
            self.client.log_batch(run_id, metrics=entries, synchronous=True)
        if missing:
            old = self.client.get_run(run_id).data.tags.get('missing_metrics', '{}')
            missing = dict(json.loads(old), **missing)
            self.client.set_tag(run_id, 'missing_metrics', json.dumps(missing, sort_keys=True))

    def _artifact(self, run_id, name, writer):
        path = Path(name)
        if path.name != name or name in ('', '.', '..') or '/' in name or '\\' in name or ':' in name:
            raise ValueError('Artifact name must be a filename')
        run = self.client.get_run(run_id)
        expected = self.root / 'mlartifacts' / 'current' / run_id / 'artifacts'
        if run.info.experiment_id != self.experiment_id or run.info.artifact_uri.rstrip('/') != expected.as_uri():
            raise ValueError('Unexpected run artifact location')
        for part in (self.root / 'mlartifacts', self.root / 'mlartifacts' / 'current', expected.parent, expected):
            if part.is_symlink() or not part.resolve().is_relative_to(self.root):
                raise ValueError('Unsafe artifact location')
        staging = self.root / 'mlartifacts' / 'native-staging'
        if staging.is_symlink() or not staging.resolve().is_relative_to(self.root):
            raise ValueError('Unsafe staging path')
        staging.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=staging) as directory:
            local = Path(directory) / name
            writer(local)
            self.client.log_artifact(run_id, str(local))

    def json(self, run_id, name, value):
        self._artifact(run_id, name, lambda path: path.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding='utf-8'))

    def table(self, run_id, name, frame):
        self._artifact(run_id, name, lambda path: frame.to_csv(path, index=False, float_format='%.17g'))

    def figure(self, run_id, name, figure):
        self._artifact(run_id, name, lambda path: figure.savefig(path, format='png'))

    def source_inputs(self, run_id, notebook):
        path = self._source_path(notebook)
        raw = path.read_bytes()
        data = json.loads(raw)
        cells = [{'id': c.get('id'), 'cell_type': c['cell_type'], 'source': c.get('source', [])}
                 for c in data['cells'] if c['cell_type'] in ('code', 'markdown')]
        self.json(run_id, 'source_inputs.json', {'path': path.relative_to(self.root).as_posix(),
                  'sha256': hashlib.sha256(raw).hexdigest(), 'cells': cells})

    def dataset_manifest(self, run_id, paths):
        entries = []
        for item in paths:
            path = self._source_path(item)
            raw = path.read_bytes()
            entries.append({'path': path.relative_to(self.root).as_posix(), 'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest()})
        self.json(run_id, 'dataset_manifest.json', entries)

    def _source_path(self, item):
        raw = os.fspath(item)
        if raw.startswith(('\\\\', '//')) or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', raw):
            raise ValueError('Source must be a local project path')
        path = Path(raw)
        if '..' in path.parts:
            raise ValueError('Source traversal is not allowed')
        path = path if path.is_absolute() else self.root / path
        if not path.is_relative_to(self.root):
            raise ValueError('Source must be inside the project')
        current = self.root
        for part in path.relative_to(self.root).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError('Source symlinks are not allowed')
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(self.root):
            raise ValueError('Source must be inside the project')
        return resolved

    def finish(self, run_id, status='FINISHED'):
        run = self.client.get_run(run_id)
        state = run.data.tags.get('model_execution_status')
        if run.info.status != 'RUNNING':
            raise ValueError('Cannot change the status of a terminated run')
        if status == 'FINISHED' and state not in (None, 'completed', 'guard_blocked'):
            raise ValueError('Cannot finish a configuration before successful fit or guard')
        self.client.set_terminated(run_id, status=status)

    def finish_stage(self, status='FINISHED'):
        if status == 'FINISHED':
            if self.client.get_run(self.stage_run_id).data.tags.get('model_logging_status') == 'failed':
                raise ValueError('Cannot finish stage after model logging failure')
            for run_id in self._children:
                run = self.client.get_run(run_id)
                if run.info.status != 'FINISHED' or run.data.tags.get('model_execution_status') not in ('completed', 'guard_blocked'):
                    raise ValueError('Cannot finish stage with unfinished or failed configurations')
        self.finish(self.stage_run_id, status)

    def publish_final(self, run_id, estimator, raw_frame, standardized_frame, *, groups, selection_criterion):
        """Log the already-fitted selected KMeans model and its standardized-input contract."""
        import mlflow
        import mlflow.sklearn
        from mlflow.models import Model, infer_signature
        from mlflow.tracking._tracking_service import utils as tracking_utils
        from mlflow.tracking._model_registry import utils as registry_utils
        from mlflow.utils import workspace_utils
        from sklearn.cluster import KMeans

        run = self.client.get_run(run_id)
        params = run.data.params
        if (run_id not in self._children or self._fitted.get(run_id) is not estimator
                or run.info.status != 'RUNNING' or run.data.tags.get('model_execution_status') != 'completed'
                or params.get('algorithm') != 'KMeans' or params.get('n_clusters') != '3'
                or params.get('random_state') != '99' or not isinstance(estimator, KMeans)
                or estimator.n_clusters != 3 or estimator.random_state != 99
                or not hasattr(estimator, 'cluster_centers_')):
            raise ValueError('Selected model must be the completed KMeans K=3 seed=99 fit')
        if not isinstance(selection_criterion, str) or not selection_criterion.strip():
            raise ValueError('A selection criterion is required')
        contract = preprocessing_contract(raw_frame, standardized_frame)
        # Validate payloads before creating model artifacts.
        json.dumps(groups, ensure_ascii=False, allow_nan=False)
        if mlflow.active_run() is not None:
            raise ValueError('An active MLflow run cannot be reused for model logging')

        uri = 'sqlite:///' + (self.root / 'mlflow_clustering.db').as_posix()
        env_keys = ('MLFLOW_TRACKING_URI', 'MLFLOW_REGISTRY_URI', 'MLFLOW_WORKSPACE_STORE_URI',
                    'MLFLOW_RUN_ID', 'TEMP', 'TMP', 'TMPDIR')
        previous_env = {key: os.environ.get(key) for key in env_keys}
        previous_tracking = tracking_utils._tracking_uri
        previous_registry = registry_utils._registry_uri
        previous_workspace = workspace_utils._workspace_store_uri
        previous_temp = tempfile.tempdir
        scratch = (Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode').resolve(strict=True)
        try:
            mlflow.set_tracking_uri(uri)
            mlflow.set_registry_uri(uri)
            workspace_utils.set_workspace_store_uri(uri)
            with tempfile.TemporaryDirectory(prefix='native-mlflow-model-', dir=scratch) as directory:
                tempfile.tempdir = directory
                for key in ('TEMP', 'TMP', 'TMPDIR'):
                    os.environ[key] = directory
                mlflow.start_run(run_id=run_id, log_system_metrics=False)
                try:
                    requirements = [f'{name}=={version(name)}' for name in
                                    ('mlflow', 'scikit-learn', 'numpy', 'scipy', 'pandas', 'cloudpickle')]
                    info = mlflow.sklearn.log_model(estimator, name='final_kmeans_k3',
                        signature=infer_signature(standardized_frame.astype('float64')),
                        pip_requirements=requirements,
                        metadata={'input_contract': 'standardized columns only; not a raw-input pipeline'})
                finally:
                    # Pop fluent state without falsely completing the configuration.
                    mlflow.end_run(status='RUNNING')
                logged = self.client.get_logged_model(info.model_id)
                expected_root = (self.root / 'mlartifacts' / 'current' / 'models').as_uri() + '/'
                if logged.source_run_id != run_id or not logged.artifact_location.startswith(expected_root):
                    raise ValueError('Unexpected logged model source or artifact location')
                model_dir = self.root / 'mlartifacts' / 'current' / 'models' / info.model_id / 'artifacts'
                if logged.artifact_location.rstrip('/') != model_dir.as_uri():
                    raise ValueError('Unexpected model artifact path')
                metadata_path = self._source_path(model_dir / 'MLmodel')
                model_metadata = Model.load(str(metadata_path))
                flavor = model_metadata.flavors.get('sklearn')
                if not flavor or model_metadata.signature.inputs.input_names() != list(STANDARDIZED_FEATURES):
                    raise ValueError('Logged model flavor or input signature is invalid')
                self._source_path(model_dir / flavor['pickled_model'])
                self.json(run_id, 'preprocessing.json', contract)
                self.json(run_id, 'groups.json', groups)
                model_tags = {'final_model_id': info.model_id, 'final_model_uri': info.model_uri,
                              'model_input_contract': 'standardized columns only',
                              'model_logging_status': 'completed'}
                for target in (run_id, self.stage_run_id):
                    for key, value in model_tags.items():
                        self.client.set_tag(target, key, value)
                for key, value in {'source_run_id': run_id, 'selection_criterion': selection_criterion,
                                   'selected_algorithm': 'KMeans', 'selected_k': '3', 'selected_seed': '99',
                                   'mlflow.runName': '03 | FINAL | KMeans | K=3 | seed=99'}.items():
                    self.client.set_tag(self.stage_run_id, key, value)
                selected = {key: run.data.metrics[key] for key in
                            ('inertia', 'silhouette', 'calinski_harabasz', 'davies_bouldin') if key in run.data.metrics}
                self.metrics(self.stage_run_id, selected)
                return info
        except Exception:
            self.client.set_tag(self.stage_run_id, 'model_logging_status', 'failed')
            raise
        finally:
            tempfile.tempdir = previous_temp
            mlflow.set_tracking_uri(previous_tracking)
            mlflow.set_registry_uri(previous_registry)
            workspace_utils.set_workspace_store_uri(previous_workspace)
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
