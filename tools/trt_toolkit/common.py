"""Strict manifests, complete inventories and no-overwrite atomic publication."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile
import traceback

import yaml


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError('Invalid/duplicate manifest key: %r' % key)
        result[key] = loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    return yaml.load(Path(path).read_text(), Loader=UniqueLoader)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError('Missing/outside package file: ' + str(relative))
    return path


def seal(root):
    root = Path(root)
    files = sorted(p for p in root.rglob('*') if p.is_file() and p != root/'SHA256SUMS')
    (root/'SHA256SUMS').write_text(''.join(sha256(p) + '  ' + str(p.relative_to(root)) + '\n' for p in files))


def check_inventory(root):
    root = Path(root)
    entries = {}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, relative = line.split('  ', 1)
        if relative in entries or sha256(inside(root, relative)) != digest:
            raise ValueError('Duplicate entry or SHA256 mismatch: ' + relative)
        entries[relative] = digest
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p != root/'SHA256SUMS'}
    if set(entries) != actual:
        raise ValueError('Incomplete/extra package inventory')
    return entries


@contextlib.contextmanager
def publication(output, *, seal_inventory=True):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('Output must not exist: ' + str(output))
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.partial-', dir=str(output.parent)))
    print('Staging:', stage, flush=True)
    try:
        yield stage
        if seal_inventory:
            seal(stage)
            check_inventory(stage)
        if output.exists() or output.is_symlink():
            raise FileExistsError('Output appeared during build: ' + str(output))
        os.rename(stage, output)
        print('Published:', output, flush=True)
    except BaseException:
        write_json(stage/'FAILURE.json', dict(status='failed_not_published', traceback=traceback.format_exc()))
        print('Failure evidence:', stage, flush=True)
        raise
