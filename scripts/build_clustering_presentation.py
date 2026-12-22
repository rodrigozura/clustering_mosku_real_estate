"""Build only the authorized three-slide staged prototype via owned PowerPoint."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'mlartifacts/presentation-staging/pptx-t64a-8c713e'
TEMPLATE_HASH = 'ef48876fd5a939fcd0bc5ad93403d9aa3c3bc8d25b2d663305cc2ae9bb1d2305'


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else 'v1'
    if version not in ('v1', 'v2', 'main-v1', 'complete-v1', 'complete-v2', 'complete-v3', 'compact-v1'):
        raise ValueError('Unsupported presentation version')
    original = ROOT / 'docs/Black and Blue Modern Simple Data Analyst Presentation.pptx'
    copy = STAGE / 'template-copy.pptx'
    for path in (original, copy):
        if hashlib.sha256(path.read_bytes()).hexdigest() != TEMPLATE_HASH:
            raise RuntimeError(f'Template hash mismatch: {path}')
    output = f'{version}.pptx' if version in ('main-v1', 'complete-v1', 'complete-v2', 'complete-v3', 'compact-v1') else f'prototype-{version}.pptx'
    output_dir = STAGE / 'compact' if version == 'compact-v1' else STAGE / 'drafts'
    if (output_dir / output).exists():
        raise FileExistsError('Prototype exists; preserve it and choose a new version.')
    script = STAGE / ({'main-v1': 'main-build-v1.ps1', 'complete-v1': 'complete-build-v1.ps1', 'complete-v2': 'complete-build-v2.ps1', 'complete-v3': 'complete-build-v3.ps1', 'compact-v1': 'compact/build.ps1'}.get(version, 'prototype-build-v1.ps1'))
    command = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script)]
    if version in ('v1', 'v2'):
        command += ['-Version', version]
    subprocess.run(command, check=True)
    for path in (original, copy):
        if hashlib.sha256(path.read_bytes()).hexdigest() != TEMPLATE_HASH:
            raise RuntimeError(f'Template changed during build: {path}')


if __name__ == '__main__':
    main()
