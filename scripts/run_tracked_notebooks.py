"""Run frozen notebook copies in staging; never publish or overwrite root notebooks."""
import argparse
import ast
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

NAMES = ('01_limpieza_eda.ipynb', '02_objetivos_preparacion.ipynb', '03_clustering_final.ipynb')
CODE_COUNTS = (14, 9, 23)
PNG_COUNTS = (7, 1, 49)
BASELINE_HASH = '5c12cb39e5f35ee3c1590542229a81008ceff7e18cb7af2841f59977daac3475'


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(root, value, *, must_exist=True):
    raw = os.fspath(value)
    if raw.startswith(('\\\\', '//')) or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', raw):
        raise ValueError('Remote paths are not allowed')
    path = Path(raw)
    if '..' in path.parts:
        raise ValueError('Path traversal is not allowed')
    path = path if path.is_absolute() else root / path
    if not path.is_relative_to(root):
        raise ValueError('Path is outside the project')
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('Symlink paths are not allowed')
    resolved = path.resolve(strict=must_exist)
    if not resolved.is_relative_to(root):
        raise ValueError('Path escapes project')
    return resolved


def validate_stage(root, value):
    root = Path(root).resolve(strict=True)
    stage = safe_path(root, value)
    boundary = root / 'mlartifacts' / 'native-integration-staging'
    if not stage.is_relative_to(boundary) or stage == boundary or not stage.is_dir():
        raise ValueError('Stage must be a directory within native integration staging')
    return stage


def verify_file(root, entry):
    path = safe_path(root, entry['path'])
    if path.stat().st_size != entry['bytes'] or file_hash(path) != entry['sha256']:
        raise ValueError('Protected file mismatch: ' + entry['path'])


def rows(root, table, run_ids):
    database = safe_path(root, 'mlflow_clustering.db')
    connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        placeholders = ','.join('?' for _ in run_ids)
        return [dict(row) for row in connection.execute(
            f'SELECT * FROM {table} WHERE run_uuid IN ({placeholders})', run_ids)]
    finally:
        connection.close()


def all_run_ids(root):
    database = safe_path(root, 'mlflow_clustering.db')
    connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    try:
        return sorted(row[0] for row in connection.execute('SELECT run_uuid FROM runs'))
    finally:
        connection.close()


def compare_retrospective(root, stage, baseline):
    db = json.loads((stage / 'baseline' / 'db-records.json').read_text(encoding='utf8'))
    run_ids = db['run_ids']
    if len(run_ids) != baseline['run_count'] or not set(run_ids).issubset(all_run_ids(root)):
        raise ValueError('Retrospective run IDs differ')
    key = lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    for table in ('runs', 'params', 'latest_metrics', 'tags'):
        if sorted(map(key, rows(root, table, run_ids))) != sorted(map(key, db['tables'][table])):
            raise ValueError('Retrospective records changed: ' + table)
    artifacts = json.loads((stage / 'baseline' / 'artifact-ledger.json').read_text(encoding='utf8'))
    if len(artifacts) != baseline['artifact_count'] or sum(x['bytes'] for x in artifacts) != baseline['artifact_bytes']:
        raise ValueError('Unexpected retrospective artifact ledger')
    for entry in artifacts:
        verify_file(root, entry)


def read_book(path):
    import nbformat
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    ids = [c.id for c in book.cells]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate notebook cell IDs')
    for cell in book.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
    return book


def source_manifest(book):
    return [(c.id, c.cell_type, c.source) for c in book.cells]


def preflight(root, stage):
    root = Path(root).resolve(strict=True)
    stage = validate_stage(root, stage)
    baseline_dir = safe_path(root, stage / 'baseline')
    baseline_path = safe_path(root, baseline_dir / 'baseline.json')
    if file_hash(baseline_path) != BASELINE_HASH:
        raise ValueError('Baseline identity differs')
    baseline = json.loads(baseline_path.read_text(encoding='utf8'))
    for name, expected in baseline['ledger_sha256'].items():
        if file_hash(safe_path(root, baseline_dir / name)) != expected:
            raise ValueError('Ledger identity differs: ' + name)
    protected = json.loads((baseline_dir / 'protected-files.json').read_text(encoding='utf8'))
    for entry in protected['files']:
        if entry['path'] not in NAMES:
            verify_file(root, entry)
    candidate = json.loads(safe_path(root, stage / 'checks' / 'candidate.json').read_text(encoding='utf8'))
    if set(candidate['source_hashes']) != {'scripts/mlflow_tracking.py', 'tests/test_mlflow_tracking.py',
                                           'scripts/run_tracked_notebooks.py', 'tests/test_run_tracked_notebooks.py'}:
        raise ValueError('Candidate source manifest is incomplete')
    for name, expected in candidate['source_hashes'].items():
        if file_hash(safe_path(root, name)) != expected:
            raise ValueError('Candidate source changed: ' + name)
    for name, code_count in zip(NAMES, CODE_COUNTS):
        original = safe_path(root, name)
        source = safe_path(root, stage / 'sources' / name)
        if file_hash(original) != baseline['original_sha256'][name] or file_hash(source) != baseline['staged_sources_sha256'][name]:
            raise ValueError('Notebook identity differs: ' + name)
        book = read_book(source)
        code = [cell for cell in book.cells if cell.cell_type == 'code']
        if len(code) != code_count or any(c.outputs or c.execution_count is not None for c in code):
            raise ValueError('Staged source is not frozen: ' + name)
    compare_retrospective(root, stage, baseline)
    return {'ok': True, 'run_ids_before': all_run_ids(root), 'baseline': baseline}


def ensure_unused(stage):
    executed = stage / 'executed'
    if not executed.is_dir() or any(executed.iterdir()) or (stage / 'checks' / 'execution.json').exists():
        raise FileExistsError('Execution evidence already exists; do not overwrite or retry')


def execute_notebook(root, stage, name, expected_png, *, launch=None):
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    source = safe_path(root, stage / 'sources' / name)
    destination = safe_path(root, stage / 'executed' / name, must_exist=False)
    if destination.exists():
        raise FileExistsError('Refusing to overwrite staged output')
    book = read_book(source)
    frozen = source_manifest(book)
    kernel = KernelManager(kernel_name='python3')
    kernel.kernel_spec.argv = [sys.executable, '-B', '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(book, km=kernel, timeout=1800, resources={'metadata': {'path': str(root)}})
    env = dict(os.environ, NATIVE_MLFLOW_SOURCE_DIR=str(stage / 'sources'), PYTHONDONTWRITEBYTECODE='1',
               PYTHONIOENCODING='utf-8', PYTHONUTF8='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    start = time.perf_counter()
    try:
        if launch is None:
            client.execute(env=env)
        else:
            launch(client, env)
        if source_manifest(book) != frozen:
            raise ValueError('Notebook source changed during execution')
        code = [c for c in book.cells if c.cell_type == 'code']
        outputs = [o for c in code for o in c.outputs]
        pngs = sum('image/png' in o.get('data', {}) for o in outputs)
        if [c.execution_count for c in code] != list(range(1, len(code) + 1)) or any(o.output_type == 'error' for o in outputs) or pngs != expected_png:
            raise ValueError('Notebook output or execution-count verification failed')
        original = read_book(safe_path(root, stage / 'baseline' / 'originals' / name))
        count_tables = lambda b: sum(str(o.get('data', {}).get('text/html', '')).lower().count('<table') for c in b.cells if c.cell_type == 'code' for o in c.outputs)
        if count_tables(book) < count_tables(original):
            raise ValueError('Notebook has fewer HTML tables than the preserved original')
        nbformat.validate(book)
        return {'name': name, 'seconds': time.perf_counter() - start, 'pngs': pngs,
                'tables': count_tables(book), 'source_sha256': file_hash(source)}
    finally:
        # Exclusive creation preserves partial execution even when the kernel fails.
        with destination.open('x', encoding='utf8') as output:
            nbformat.write(book, output)


def execute(root, stage, checked):
    ensure_unused(stage)
    before = checked['run_ids_before']
    results = []
    report = stage / 'checks' / 'execution.json'
    try:
        for name, pngs in zip(NAMES, PNG_COUNTS):
            result = execute_notebook(root, stage, name, pngs)
            result['executed_sha256'] = file_hash(stage / 'executed' / name)
            results.append(result)
            preflight(root, stage)
        new = sorted(set(all_run_ids(root)) - set(before))
        if len(new) != 55:
            raise ValueError('Unexpected number of new runs')
        outcome = {'status': 'completed', 'stages': results, 'new_run_ids': new,
                   'source_dir': str((stage / 'sources').relative_to(root)), 'independent_verification': 'pending'}
    except BaseException as exc:
        try:
            new_ids = sorted(set(all_run_ids(root)) - set(before))
        except Exception:
            new_ids = None
        outcome = {'status': 'failed', 'stages': results, 'error_type': type(exc).__name__, 'error': str(exc),
                   'new_run_ids': new_ids, 'independent_verification': 'pending'}
        with report.open('x', encoding='utf8') as f:
            json.dump(outcome, f, ensure_ascii=False, indent=2)
        raise
    with report.open('x', encoding='utf8') as f:
        json.dump(outcome, f, ensure_ascii=False, indent=2)
    return outcome


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    root = Path(root or Path(__file__).resolve().parent.parent).resolve(strict=True)
    stage = validate_stage(root, args.stage)
    checked = preflight(root, stage)
    print(json.dumps(execute(root, stage, checked) if args.execute else {'ok': True, 'mode': 'preflight'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
