"""Inventory saved research evidence without executing notebooks or MLflow."""
import argparse
import base64
import csv
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

SCHEMA = 'retrospective-evidence-v1'
CURRENT = {'final-kmeans-summary': ('kmeans', {'k', 'seed', 'inertia'}),
           'final-dbscan-summary': ('dbscan', {'min_samples', 'quantile', 'eps', 'status'}),
           'final-gmm-summary': ('gmm', {'k', 'seed', 'bic'})}
RESULT_METRICS = ('inertia', 'iterations', 'bic', 'aic', 'log_likelihood_mean',
                  'min_cov_eigenvalue', 'posterior_max_mean', 'posterior_max_q25',
                  'silhouette', 'calinski_harabasz', 'davies_bouldin', 'noise_fraction',
                  'assigned_n', 'sample_n', 'groups', 'neighbor_entries')


def inside(root, path):
    root = Path(root).resolve(strict=True)
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'Source escapes root: {path}')
    return resolved


def collect_sources(root):
    root = Path(root).resolve(strict=True)
    paths = [root / n for n in ('01_limpieza_eda.ipynb', '02_objetivos_preparacion.ipynb', '03_clustering_final.ipynb', 'CONCLUSIONES.md')]
    for folder, patterns in [('docs', ('*.ipynb', '*.md', '*.html', '*.pptx')), ('resultados_clustering', ('**/*',)),
                             ('data_sets', ('**/*.csv',)), ('data_sets_transformados', ('**/*.csv',))]:
        directory = root / folder
        inside(root, directory)
        if directory.exists():
            for pattern in patterns:
                paths.extend(directory.glob(pattern))
    facts = []
    for path in sorted(set(paths), key=lambda p: p.relative_to(root).as_posix()):
        inside(root, path)
        if path.name == 'registro_mlflow.md' and path.parent == root / 'docs':
            continue
        if not path.is_file():
            continue
        raw = path.read_bytes()
        rel = path.relative_to(root).as_posix()
        facts.append({'path': rel, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                      'classification': 'manifest' if rel.split('/')[0] in ('data_sets', 'data_sets_transformados') else 'artifact'})
    return facts


def protect_sources(root):
    """Return an immutable-source baseline; tracking outputs are not sources."""
    root = Path(root).resolve(strict=True)
    facts = collect_sources(root)
    ignore = inside(root, root / '.gitignore')
    if ignore.is_file():
        raw = ignore.read_bytes()
        facts.append({'path': '.gitignore', 'sha256': hashlib.sha256(raw).hexdigest(),
                      'bytes': len(raw), 'classification': 'protection'})
    return sorted(facts, key=lambda fact: fact['path'])


def local_store_paths(root, database=None):
    """Validate fixed local destinations before loading any MLflow code."""
    root = Path(root).resolve(strict=True)
    expected = root / 'mlflow_clustering.db'
    if database is not None:
        value = str(database)
        if '://' in value or Path(value) != expected:
            raise ValueError('Only the fixed local database path is supported')
    artifacts = root / 'mlartifacts'
    for path in (expected, artifacts):
        if path.is_symlink() or inside(root, path) != path:
            raise ValueError(f'Store path must not be a symlink or escape root: {path}')
    return expected, artifacts


def open_existing_store(root):
    """Open an existing SQLite store read-only without importing MLflow."""
    database, _ = local_store_paths(root)
    if not database.is_file():
        raise FileNotFoundError(f'Local tracking database does not exist: {database}')
    return sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)


def create_local_store(root):
    """Create an isolated test store; production registration is not implemented."""
    import os
    root = Path(root).resolve(strict=True)
    scratch = (Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode').resolve(strict=True)
    if root.parent != scratch or not root.name.startswith('mlflow-history-tests-'):
        raise ValueError('Store creation is restricted to isolated test roots')
    database, _ = local_store_paths(root)
    from mlflow import MlflowClient
    uri = 'sqlite:///' + database.as_posix()
    return MlflowClient(tracking_uri=uri, registry_uri=uri, workspace_store_uri=uri)


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.table = None
        self.section = ''
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            if self.table is not None:
                raise ValueError('Nested tables are unsupported')
            self.table = {'headers': [], 'rows': []}
        elif self.table is not None:
            if tag in ('thead', 'tbody'):
                self.section = tag
            elif tag == 'tr':
                self.row = []
            elif tag in ('th', 'td') and self.row is not None:
                self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if self.table is None:
            return
        if tag in ('th', 'td') and self.cell is not None:
            self.row.append(''.join(self.cell).strip())
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            if self.section == 'thead':
                # Preserve all header rows; do not infer merged multi-index cells.
                self.table['headers'].append(self.row)
            elif self.row:
                self.table['rows'].append(self.row)
            self.row = None
        elif tag in ('thead', 'tbody'):
            self.section = ''
        elif tag == 'table':
            headers = self.table['headers'][-1] if self.table['headers'] else []
            names = [name or ('index' if i == 0 else f'column_{i}') for i, name in enumerate(headers)]
            if len(set(names)) != len(names):
                self.table['row_dicts_available'] = False
            elif names and all(len(row) == len(names) for row in self.table['rows']):
                self.table['rows'] = [dict(zip(names, row)) for row in self.table['rows']]
                self.table['row_dicts_available'] = True
            else:
                self.table['row_dicts_available'] = False
            self.tables.append(self.table)
            self.table = None


def parse_saved_tables(html):
    parser = TableParser()
    parser.feed(html)
    parser.close()
    return parser.tables


def notebook_inventory(root, path):
    root = Path(root).resolve(strict=True)
    path = inside(root, path)
    rel = path.relative_to(root).as_posix()
    book = json.loads(path.read_bytes())
    historical = rel.startswith('docs/')
    cells = []
    for index, cell in enumerate(book['cells']):
        outputs = cell.get('outputs', [])
        tables = []
        png = 0
        png_bytes = 0
        configs = []
        for output_index, output in enumerate(outputs):
            data = output.get('data', {})
            png += int('image/png' in data)
            if 'image/png' in data:
                image = data['image/png']
                if isinstance(image, list):
                    image = ''.join(image)
                png_bytes += len(base64.b64decode(image, validate=False))
            html = data.get('text/html', '')
            if isinstance(html, list):
                html = ''.join(html)
            for table_index, table in enumerate(parse_saved_tables(html)):
                table_meta = {'output_index': output_index, 'table_index': table_index,
                              'headers': table['headers'], 'row_count': len(table['rows']),
                              'row_dicts_available': table['row_dicts_available']}
                tables.append(table_meta)
                spec = CURRENT.get(cell.get('id')) if rel == '03_clustering_final.ipynb' else None
                if spec and table['row_dicts_available'] and spec[1].issubset(set(table['headers'][-1])):
                    configs.extend({'algorithm': spec[0], 'output_index': output_index,
                                    'table_index': table_index, 'row_index': i, 'values': row}
                                   for i, row in enumerate(table['rows']))
        cells.append({'id': cell.get('id'), 'index': index, 'kind': cell.get('cell_type'),
                      'output_count': len(outputs), 'png_count': png, 'png_bytes': png_bytes,
                      'tables': tables, 'configurations': configs})
    return {'path': rel, 'provenance': 'historical' if historical else 'current', 'cells': cells}


def make_plan(root):
    root = Path(root).resolve(strict=True)
    sources = collect_sources(root)
    encoded = json.dumps({'schema': SCHEMA, 'sources': sources}, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    notebooks = [notebook_inventory(root, s['path']) for s in sources if s['path'].endswith('.ipynb')]
    configurations = [c for nb in notebooks for cell in nb['cells'] for c in cell['configurations']]
    blocked = sum(c['values'].get('status') == 'GUARD_BLOCKED' for c in configurations)
    counts = {name: sum(c['algorithm'] == name for c in configurations) for name in ('kmeans', 'dbscan', 'gmm')}
    required = ('01_limpieza_eda.ipynb', '02_objetivos_preparacion.ipynb',
                '03_clustering_final.ipynb', 'CONCLUSIONES.md', 'docs',
                'data_sets', 'data_sets_transformados', 'resultados_clustering')
    missing = [name for name in required if not inside(root, root / name).exists()]
    return {'schema': SCHEMA, 'import_key': hashlib.sha256(encoded).hexdigest(), 'sources': sources,
            'missing_expected_sources': missing,
            'notebook_count': len(notebooks), 'output_count': sum(c['output_count'] for n in notebooks for c in n['cells']),
            'png_count': sum(c['png_count'] for n in notebooks for c in n['cells']),
            'extracted_png_bytes': sum(c['png_bytes'] for n in notebooks for c in n['cells']),
            'table_count': sum(len(c['tables']) for n in notebooks for c in n['cells']),
            'historical_output_cell_units': sum(bool(c['output_count']) for n in notebooks if n['provenance'] == 'historical' for c in n['cells']),
            'current_configurations': counts, 'guard_blocked': blocked,
            'other_configuration_records': len(configurations) - blocked,
            'source_artifact_bytes': sum(s['bytes'] for s in sources if s['classification'] == 'artifact'),
            'dataset_manifest_source_bytes': sum(s['bytes'] for s in sources if s['classification'] == 'manifest'),
            'notebooks': notebooks}


def check_manifest(root, scope, run_id, digest):
    """Read a tagged manifest and every artifact without following redirects."""
    _, artifacts = local_store_paths(root)
    directory = artifacts / scope / run_id / 'artifacts'
    if directory.resolve() != directory:
        raise ValueError(f'Redirected artifact directory: {directory}')
    path = directory / 'evidence' / 'artifact_manifest.json'
    if path.resolve() != path or not path.is_file():
        raise ValueError(f'Missing artifact manifest: {run_id}')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Artifact manifest hash mismatch: {run_id}')
    entries = json.loads(raw)
    names = set()
    for entry in entries:
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts or entry['path'] in names:
            raise ValueError(f'Unsafe or duplicate artifact: {entry["path"]}')
        names.add(entry['path'])
        artifact = directory / relative
        if artifact.resolve() != artifact or not artifact.is_file():
            raise ValueError(f'Missing or redirected artifact: {artifact}')
        data = artifact.read_bytes()
        if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Artifact hash mismatch: {artifact}')
        if relative.suffix.lower() == '.png' and not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError(f'Invalid PNG signature: {artifact}')
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    if actual != names | {'evidence/artifact_manifest.json'}:
        raise ValueError(f'Unexpected or missing artifacts in unit: {run_id}')
    return entries


def import_history(root, _fail_after_create=None):
    """Register saved evidence locally, resuming incomplete known units."""
    root = Path(root).resolve(strict=True)
    database, artifacts = local_store_paths(root)
    baseline = protect_sources(root)
    plan = make_plan(root)
    from mlflow import MlflowClient
    uri = 'sqlite:///' + database.as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri, workspace_store_uri=uri)
    scratch = (Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode').resolve(strict=True)
    created = reused = artifact_count = 0
    experiments = {}
    for scope, name in [('current', 'current-physical-pipeline'), ('historical', 'historical-evidence')]:
        location = (artifacts / scope).as_uri()
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            eid = client.create_experiment(name, artifact_location=location)
        else:
            if experiment.lifecycle_stage != 'active' or experiment.artifact_location.rstrip('/') != location:
                raise ValueError(f'Unexpected artifact location or deleted experiment: {name}')
            eid = experiment.experiment_id
        experiments[scope] = (eid, location)

    # A finished corrupt unit must stop the whole import before any new run is created.
    for scope, (eid, location) in experiments.items():
        runs = client.search_runs([eid], filter_string=f"tags.collection_key = '{plan['import_key']}'", max_results=10000)
        seen = set()
        for run in runs:
            key = run.data.tags.get('unit_key')
            if not key or key in seen:
                raise ValueError('Duplicate or missing unit key')
            seen.add(key)
            if run.info.status == 'FINISHED' and run.data.tags.get('import_complete') == 'true':
                if run.info.artifact_uri.rstrip('/') != location + '/' + run.info.run_id + '/artifacts':
                    raise ValueError('Unexpected run artifact URI')
                entries = check_manifest(root, scope, run.info.run_id, run.data.tags.get('artifact_manifest_sha256'))
                source_path = run.data.tags.get('source_path')
                if run.data.tags.get('unit_identity', '').startswith('notebook:'):
                    source = next((s for s in plan['sources'] if s['path'] == source_path), None)
                    paths = {entry['path']: entry['sha256'] for entry in entries}
                    if source is None or run.data.tags.get('source_sha256') != source['sha256'] or paths.get('source/' + Path(source_path).name) != source['sha256']:
                        raise ValueError('Existing notebook source evidence mismatch')

    manifests = {}

    def unit(scope, identity, parent=None, tags=None):
        nonlocal created, reused
        eid, location = experiments[scope]
        key = hashlib.sha256((plan['import_key'] + '\n' + scope + '\n' + identity).encode()).hexdigest()
        matches = client.search_runs([eid], filter_string=f"tags.unit_key = '{key}'", max_results=2)
        if len(matches) > 1:
            raise ValueError(f'Duplicate unit: {identity}')
        if matches:
            run = matches[0]
            if (run.info.artifact_uri.rstrip('/') != location + '/' + run.info.run_id + '/artifacts'
                    or run.data.tags.get('collection_key') != plan['import_key']):
                raise ValueError(f'Unexpected existing unit metadata: {identity}')
            if parent and run.data.tags.get('mlflow.parentRunId') != parent:
                raise ValueError(f'Unexpected parent: {identity}')
            reused += 1
            completed = run.info.status == 'FINISHED' and run.data.tags.get('import_complete') == 'true'
            if not completed:
                client.set_tag(run.info.run_id, 'import_complete', 'false')
            return run.info.run_id, not completed
        metadata = {'unit_key': key, 'collection_key': plan['import_key'], 'unit_identity': identity,
                    'imported_retrospectively': 'true', 'original_training_time': 'unknown',
                    'original_run_id': 'unavailable', 'fitted_model': 'unavailable',
                    'import_complete': 'false', 'provenance': scope}
        if parent:
            metadata['mlflow.parentRunId'] = parent
        metadata.update(tags or {})
        run = client.create_run(eid, tags=metadata, run_name=identity[:250])
        expected = location + '/' + run.info.run_id + '/artifacts'
        if run.info.artifact_uri.rstrip('/') != expected:
            raise ValueError(f'Unexpected run artifact URI: {identity}')
        created += 1
        if _fail_after_create == identity:
            client.set_tag(run.info.run_id, 'import_complete', 'false')
            client.set_terminated(run.info.run_id, 'FAILED')
            raise RuntimeError(f'Injected failure after creating {identity}')
        return run.info.run_id, True

    def finish(run_id, complete=True):
        entries = sorted(manifests.get(run_id, []), key=lambda item: item['path'])
        raw = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        upload(run_id, 'evidence/artifact_manifest.json', raw, record=False)
        digest = hashlib.sha256(raw).hexdigest()
        client.set_tag(run_id, 'artifact_manifest_sha256', digest)
        scope = next(scope for scope, (_, location) in experiments.items()
                     if client.get_run(run_id).info.artifact_uri.rstrip('/') == location + '/' + run_id + '/artifacts')
        check_manifest(root, scope, run_id, digest)
        if complete:
            client.set_tag(run_id, 'import_complete', 'true')
            client.set_terminated(run_id, 'FINISHED')

    with tempfile.TemporaryDirectory(prefix='mlflow-history-import-', dir=scratch) as staging:
        staging = Path(staging)
        def upload(run_id, relative, raw, record=True):
            nonlocal artifact_count
            relative = Path(relative)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe artifact path')
            # Reject artifact-root redirection, including links introduced below it.
            local_store_paths(root)
            for scope in ('current', 'historical'):
                target = artifacts / scope / run_id / 'artifacts' / relative
                if target.resolve() != target:
                    raise ValueError(f'Artifact path is redirected: {target}')
            local = staging / relative
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(raw)
            parent = relative.parent.as_posix()
            client.log_artifact(run_id, str(local), None if parent == '.' else parent)
            if record:
                manifests.setdefault(run_id, []).append({'path': relative.as_posix(), 'bytes': len(raw),
                                                        'sha256': hashlib.sha256(raw).hexdigest()})
                artifact_count += 1

        def put_json(run_id, relative, value):
            upload(run_id, relative, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode('utf-8'))

        parents = {}
        try:
            for scope in ('current', 'historical'):
                parents[scope] = unit(scope, 'collection')
            for nb in plan['notebooks']:
                scope = nb['provenance']
                parent = parents[scope][0]
                source = next(s for s in plan['sources'] if s['path'] == nb['path'])
                run_id, fresh = unit(scope, 'notebook:' + nb['path'], parent,
                                     {'source_path': nb['path'], 'source_sha256': source['sha256'],
                                      'model_execution_status': 'imported_evidence',
                                      'geometry': 'physical' if scope == 'current' else 'historical_unknown_or_source_defined'})
                if fresh:
                    try:
                        raw = inside(root, root / nb['path']).read_bytes()
                        if hashlib.sha256(raw).hexdigest() != source['sha256']:
                            raise ValueError('Notebook changed during import')
                        upload(run_id, 'source/' + Path(nb['path']).name, raw)
                        put_json(run_id, 'evidence/cells.json', [
                            {'index': cell['index'], 'cell_id': cell['id'], 'kind': cell['kind'],
                             'output_count': cell['output_count'], 'png_count': cell['png_count'],
                             'table_count': len(cell['tables'])} for cell in nb['cells']])
                        book = json.loads(raw)
                        for index, cell in enumerate(book['cells']):
                            for oi, output in enumerate(cell.get('outputs', [])):
                                data = output.get('data', {})
                                base = f'cells/{index:04d}/output_{oi:04d}'
                                if 'image/png' in data:
                                    image = data['image/png']
                                    upload(run_id, base + '.png', base64.b64decode(''.join(image) if isinstance(image, list) else image))
                                html = data.get('text/html', '')
                                for ti, table in enumerate(parse_saved_tables(''.join(html) if isinstance(html, list) else html)):
                                    import io
                                    text = io.StringIO(newline='')
                                    writer = csv.writer(text, lineterminator='\n')
                                    writer.writerows(table['headers'])
                                    for row in table['rows']:
                                        writer.writerow(list(row.values()) if isinstance(row, dict) else row)
                                    upload(run_id, base + f'_table_{ti:04d}.csv', text.getvalue().encode('utf-8'))
                        finish(run_id)
                    except Exception:
                        client.set_tag(run_id, 'import_complete', 'false')
                        client.set_terminated(run_id, 'FAILED')
                        raise
                for cell in nb['cells']:
                    for config in cell['configurations']:
                        identity = f"config:{nb['path']}:{cell['index']}:{config['output_index']}:{config['table_index']}:{config['row_index']}"
                        row = config['values']
                        status = ('guard_blocked' if row.get('status') == 'GUARD_BLOCKED' else
                                  'unknown' if config['algorithm'] == 'dbscan' and row.get('status') != 'COMPLETED' else
                                  'completed_saved_evidence')
                        rid, fresh = unit(scope, identity, run_id, {'source_path': nb['path'],
                                          'source_cell_id': cell['id'] or '', 'source_sha256': source['sha256'],
                                          'algorithm': config['algorithm'],
                                          'model_execution_status': status})
                        if fresh:
                            try:
                                put_json(rid, 'evidence/row.json', row)
                                for key in ('k', 'seed', 'min_samples', 'quantile', 'eps'):
                                    if key in row:
                                        client.log_param(rid, key, row[key])
                                for key in RESULT_METRICS:
                                    if key in row:
                                        try:
                                            value = float(row[key])
                                        except ValueError:
                                            continue
                                        if math.isfinite(value):
                                            existing = client.get_run(rid).data.metrics.get(key)
                                            if existing is not None and existing != value:
                                                raise ValueError(f'Conflicting existing metric: {key}')
                                            if existing is None:
                                                client.log_metric(rid, key, value)
                                finish(rid)
                            except Exception:
                                client.set_tag(rid, 'import_complete', 'false')
                                client.set_terminated(rid, 'FAILED')
                                raise
            if protect_sources(root) != baseline:
                raise RuntimeError('Protected research sources changed during import')
            for scope, (parent, fresh) in parents.items():
                if fresh:
                    for source in plan['sources']:
                        if source['classification'] != 'artifact' or source['path'].endswith('.ipynb'):
                            continue
                        source_scope = 'historical' if source['path'].startswith(('docs/', 'resultados_clustering/')) else 'current'
                        if source_scope == scope:
                            raw = inside(root, root / source['path']).read_bytes()
                            if hashlib.sha256(raw).hexdigest() != source['sha256']:
                                raise ValueError('Source changed during import')
                            upload(parent, 'sources/' + source['path'], raw)
                    put_json(parent, 'evidence/source_manifest.json', plan['sources'])
                    put_json(parent, 'evidence/coverage.json', {k: v for k, v in plan.items() if k not in ('sources', 'notebooks')})
                    finish(parent, complete=False)
            pending = {parent for parent, fresh in parents.values() if fresh}
            verify_history(root, _allow_pending=pending)
            for parent in pending:
                client.set_tag(parent, 'import_complete', 'true')
                client.set_terminated(parent, 'FINISHED')
            verify_history(root)
        except Exception:
            for parent, fresh in parents.values():
                if fresh:
                    client.set_tag(parent, 'import_complete', 'false')
                    client.set_terminated(parent, 'FAILED')
            raise
        finally:
            if protect_sources(root) != baseline:
                raise RuntimeError('Protected research sources changed during import')
    return {'created': created, 'reused': reused, 'artifacts_written': artifact_count, 'import_key': plan['import_key']}


def verify_history(root, _allow_pending=frozenset()):
    """Verify current evidence using read-only SQLite and local artifact bytes."""
    root = Path(root).resolve(strict=True)
    connection = open_existing_store(root)
    try:
        baseline = protect_sources(root)
        plan = make_plan(root)
        _, artifacts = local_store_paths(root)
        expected = {(scope, 'collection'): None for scope in ('current', 'historical')}
        for nb in plan['notebooks']:
            expected[(nb['provenance'], 'notebook:' + nb['path'])] = nb
            for cell in nb['cells']:
                for config in cell['configurations']:
                    identity = f"config:{nb['path']}:{cell['index']}:{config['output_index']}:{config['table_index']}:{config['row_index']}"
                    expected[(nb['provenance'], identity)] = (nb, cell, config)
        found = {}
        for scope, name in [('current', 'current-physical-pipeline'), ('historical', 'historical-evidence')]:
            rows = connection.execute('SELECT experiment_id,artifact_location,lifecycle_stage FROM experiments WHERE name=?', (name,)).fetchall()
            location = (artifacts / scope).as_uri()
            if len(rows) != 1 or rows[0][1].rstrip('/') != location or rows[0][2] != 'active':
                raise ValueError(f'Unexpected or missing experiment: {name}')
            for rid, status, uri, lifecycle in connection.execute('SELECT run_uuid,status,artifact_uri,lifecycle_stage FROM runs WHERE experiment_id=?', (rows[0][0],)):
                tags = dict(connection.execute('SELECT key,value FROM tags WHERE run_uuid=?', (rid,)))
                if tags.get('collection_key') != plan['import_key']:
                    continue
                identity = tags.get('unit_identity')
                unit = (scope, identity)
                key = hashlib.sha256((plan['import_key'] + '\n' + scope + '\n' + str(identity)).encode()).hexdigest()
                if unit not in expected or unit in found or tags.get('unit_key') != key:
                    raise ValueError(f'Unexpected or duplicate unit: {unit}')
                required = {'import_complete': 'false' if rid in _allow_pending else 'true', 'imported_retrospectively': 'true',
                            'original_training_time': 'unknown', 'original_run_id': 'unavailable',
                            'fitted_model': 'unavailable', 'provenance': scope}
                if (rid not in _allow_pending and status != 'FINISHED') or lifecycle != 'active' or any(tags.get(k) != v for k, v in required.items()):
                    raise ValueError(f'Incomplete unit or incorrect provenance: {unit}')
                if uri.rstrip('/') != location + '/' + rid + '/artifacts':
                    raise ValueError(f'Unexpected artifact URI: {unit}')
                entries = check_manifest(root, scope, rid, tags.get('artifact_manifest_sha256'))
                found[unit] = (rid, tags, entries)
        if set(found) != set(expected):
            raise ValueError(f'Missing expected units: {sorted(set(expected) - set(found))}')
        png_count = table_count = 0
        for unit, value in expected.items():
            scope, identity = unit
            rid, tags, entries = found[unit]
            directory = artifacts / scope / rid / 'artifacts'
            names = {entry['path']: entry for entry in entries}
            if identity == 'collection':
                source_names = {'sources/' + s['path'] for s in plan['sources'] if s['classification'] == 'artifact'
                                and not s['path'].endswith('.ipynb')
                                and ('historical' if s['path'].startswith(('docs/', 'resultados_clustering/')) else 'current') == scope}
                if set(names) != source_names | {'evidence/source_manifest.json', 'evidence/coverage.json'}:
                    raise ValueError(f'Collection artifact coverage mismatch: {scope}')
                if json.loads((directory / 'evidence/source_manifest.json').read_bytes()) != plan['sources']:
                    raise ValueError('Source manifest mismatch')
                if json.loads((directory / 'evidence/coverage.json').read_bytes()) != {k: v for k, v in plan.items() if k not in ('sources', 'notebooks')}:
                    raise ValueError('Coverage manifest mismatch')
                for source in plan['sources']:
                    path = 'sources/' + source['path']
                    if path in names and names[path]['sha256'] != source['sha256']:
                        raise ValueError(f'Source hash mismatch: {source["path"]}')
            elif identity.startswith('notebook:'):
                nb = value
                parent = found[(scope, 'collection')][0]
                source = next(s for s in plan['sources'] if s['path'] == nb['path'])
                source_path = 'source/' + Path(nb['path']).name
                if tags.get('mlflow.parentRunId') != parent or tags.get('source_sha256') != source['sha256'] or tags.get('source_path') != nb['path']:
                    raise ValueError(f'Notebook provenance mismatch: {identity}')
                if source_path not in names or names[source_path]['sha256'] != source['sha256']:
                    raise ValueError(f'Notebook snapshot mismatch: {identity}')
                book = json.loads(inside(root, root / nb['path']).read_bytes())
                expected_names = {source_path, 'evidence/cells.json'}
                cells = [{'index': cell['index'], 'cell_id': cell['id'], 'kind': cell['kind'],
                          'output_count': cell['output_count'], 'png_count': cell['png_count'],
                          'table_count': len(cell['tables'])} for cell in nb['cells']]
                if json.loads((directory / 'evidence/cells.json').read_bytes()) != cells:
                    raise ValueError(f'Cell inventory mismatch: {identity}')
                for i, cell in enumerate(book['cells']):
                    for oi, output in enumerate(cell.get('outputs', [])):
                        data = output.get('data', {})
                        base = f'cells/{i:04d}/output_{oi:04d}'
                        if 'image/png' in data:
                            image = data['image/png']; image = ''.join(image) if isinstance(image, list) else image
                            path = base + '.png'; expected_names.add(path); png_count += 1
                            if path not in names or names[path]['sha256'] != hashlib.sha256(base64.b64decode(image)).hexdigest():
                                raise ValueError(f'PNG evidence mismatch: {identity}/{path}')
                        html = data.get('text/html', '')
                        for ti, table in enumerate(parse_saved_tables(''.join(html) if isinstance(html, list) else html)):
                            import io
                            text = io.StringIO(newline=''); writer = csv.writer(text, lineterminator='\n')
                            writer.writerows(table['headers'])
                            for row in table['rows']:
                                writer.writerow(list(row.values()) if isinstance(row, dict) else row)
                            path = base + f'_table_{ti:04d}.csv'; expected_names.add(path); table_count += 1
                            if path not in names or names[path]['sha256'] != hashlib.sha256(text.getvalue().encode('utf-8')).hexdigest():
                                raise ValueError(f'Table evidence mismatch: {identity}/{path}')
                if set(names) != expected_names:
                    raise ValueError(f'Notebook artifact coverage mismatch: {identity}')
            else:
                nb, cell, config = value; row = config['values']
                parent = found[(scope, 'notebook:' + nb['path'])][0]
                status = ('guard_blocked' if row.get('status') == 'GUARD_BLOCKED' else
                          'unknown' if config['algorithm'] == 'dbscan' and row.get('status') != 'COMPLETED' else 'completed_saved_evidence')
                if tags.get('mlflow.parentRunId') != parent or tags.get('model_execution_status') != status or tags.get('algorithm') != config['algorithm']:
                    raise ValueError(f'Configuration status or parent mismatch: {identity}')
                source = next(s for s in plan['sources'] if s['path'] == nb['path'])
                if tags.get('source_path') != nb['path'] or tags.get('source_sha256') != source['sha256'] or tags.get('source_cell_id') != (cell['id'] or ''):
                    raise ValueError(f'Configuration source mismatch: {identity}')
                if set(names) != {'evidence/row.json'} or json.loads((directory / 'evidence/row.json').read_bytes()) != row:
                    raise ValueError(f'Configuration row mismatch: {identity}')
                params = {k: row[k] for k in ('k', 'seed', 'min_samples', 'quantile', 'eps') if k in row}
                if dict(connection.execute('SELECT key,value FROM params WHERE run_uuid=?', (rid,))) != params:
                    raise ValueError(f'Configuration parameters mismatch: {identity}')
                metrics = {}
                for key in RESULT_METRICS:
                    try:
                        number = float(row[key])
                        if math.isfinite(number): metrics[key] = number
                    except (KeyError, ValueError):
                        pass
                metric_rows = list(connection.execute('SELECT key,value,is_nan FROM latest_metrics WHERE run_uuid=?', (rid,)))
                if any(is_nan for _, _, is_nan in metric_rows):
                    raise ValueError(f'Unexpected NaN metric: {identity}')
                actual = {k: v for k, v, _ in metric_rows}
                if actual != metrics:
                    raise ValueError(f'Configuration metrics mismatch: {identity}')
        if png_count != plan['png_count'] or table_count != plan['table_count']:
            raise ValueError('PNG or table count mismatch')
        if protect_sources(root) != baseline:
            raise ValueError('Research sources changed during verification')
        return {'ok': True, 'import_key': plan['import_key'], 'units': len(found), 'png_count': png_count,
                'table_count': table_count, 'current_configurations': plan['current_configurations'],
                'guard_blocked': plan['guard_blocked']}
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan', action='store_true')
    group.add_argument('--import', dest='do_import', action='store_true')
    group.add_argument('--verify', action='store_true')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = import_history(args.root) if args.do_import else verify_history(args.root) if args.verify else make_plan(args.root)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
