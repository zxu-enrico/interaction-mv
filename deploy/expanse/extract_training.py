"""Restore the InteractMV training folder from the checksummed tar shards."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024**2), b''):
        value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('download', type=Path, help='Root of the downloaded Hugging Face snapshot')
    parser.add_argument('destination', type=Path, help='New local training data directory')
    args = parser.parse_args()
    root = args.download.resolve(strict=True)
    target = args.destination.resolve()
    target.mkdir(parents=True, exist_ok=True)
    index = json.loads((root/'training/archive_index.json').read_text(encoding='utf-8'))
    for entry in index['shards']:
        archive_path = (root/entry['path']).resolve(strict=True)
        if not archive_path.is_relative_to(root) or archive_path.stat().st_size != entry['bytes']:
            raise ValueError(f"Unexpected archive at {entry['path']}")
        with archive_path.open('rb') as stream:
            if digest(stream) != entry['sha256']:
                raise ValueError(f"Archive SHA-256 mismatch at {entry['path']}")
        with tarfile.open(archive_path, 'r:') as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if (relative.is_absolute() or '..' in relative.parts or not member.isfile()
                        or '\\' in member.name or ':' in member.name):
                    raise ValueError(f'Unexpected archive member {member.name}')
                destination = target.joinpath(*relative.parts)
                if not destination.resolve().is_relative_to(target):
                    raise ValueError('Archive member escapes the destination')
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + '.interactmv-part')
                temporary.unlink(missing_ok=True)
                with archive.extractfile(member) as source, temporary.open('xb') as output:
                    shutil.copyfileobj(source, output, length=1024*1024)
                if temporary.stat().st_size != member.size:
                    raise ValueError(f'Incomplete extracted file {member.name}')
                if destination.is_file():
                    with destination.open('rb') as old, temporary.open('rb') as new:
                        if digest(old) != digest(new):
                            raise ValueError(f'Existing file differs at {member.name}')
                    temporary.unlink()
                else:
                    temporary.replace(destination)
        print(entry['path'], flush=True)


if __name__ == '__main__':
    main()
