"""Prepare a pinned training dataset and the frozen models on Expanse."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

from huggingface_hub import get_token, hf_hub_download, snapshot_download


INDEX = 'training/archive_index.json'
MODELS = (
    ('sdxl-base', 'stabilityai/stable-diffusion-xl-base-1.0', [
        'model_index.json', 'scheduler/*', 'tokenizer/*', 'tokenizer_2/*',
        'text_encoder/config.json', 'text_encoder/model.safetensors',
        'text_encoder_2/config.json', 'text_encoder_2/model.safetensors',
        'unet/config.json', 'unet/diffusion_pytorch_model.safetensors',
    ]),
    ('sdxl-vae-fp16-fix', 'madebyollin/sdxl-vae-fp16-fix', [
        'config.json', 'diffusion_pytorch_model.safetensors',
    ]),
    ('mv-adapter', 'huanngzh/mv-adapter', ['mvadapter_i2mv_sdxl.safetensors']),
)


def check_manifest(data, expected):
    path = data / 'manifest.jsonl'
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('The extracted training manifest differs from the requested release')


def stage_data(root, dataset, revision, manifest):
    data = root / 'data'
    snapshot = root / 'assets' / 'snapshot'
    receipt = root / 'assets' / 'dataset_ready.json'
    identity = {'dataset': dataset, 'revision': revision, 'manifest': manifest}
    if receipt.exists():
        if json.loads(receipt.read_text(encoding='utf-8')) != identity:
            raise ValueError('The project directory already contains a different dataset release')
        check_manifest(data, manifest)
        return
    token = get_token() or False
    index_path = hf_hub_download(
        dataset, INDEX, repo_type='dataset', revision=revision,
        local_dir=snapshot, token=token, endpoint='https://huggingface.co',
    )
    index = json.loads(Path(index_path).read_text(encoding='utf-8'))
    if index['manifest_sha256'] != manifest or not index['shards']:
        raise ValueError('The pinned dataset index is inconsistent')
    shards = []
    for entry in index['shards']:
        name = PurePosixPath(entry['path'])
        if name.is_absolute() or name.parts[0] != 'training' or '..' in name.parts:
            raise ValueError('The dataset index contains an unexpected shard path')
        shards.append(name.as_posix())
    print(f'Downloading {len(shards)} verified-release shards', flush=True)
    snapshot_download(
        dataset, repo_type='dataset', revision=revision, local_dir=snapshot,
        allow_patterns=shards, token=token, endpoint='https://huggingface.co', max_workers=4,
    )
    extractor = Path(__file__).with_name('extract_training.py')
    subprocess.run([sys.executable, str(extractor), str(snapshot), str(data)], check=True)
    check_manifest(data, manifest)
    temporary = receipt.with_suffix('.partial')
    temporary.write_text(json.dumps(identity) + '\n', encoding='utf-8')
    temporary.replace(receipt)
    print('Training data verified', flush=True)


def stage_models(root):
    output = root / 'models'
    for folder, repo, files in MODELS:
        snapshot_download(
            repo, local_dir=output / folder, allow_patterns=files,
            endpoint='https://huggingface.co', max_workers=4,
        )
    subprocess.run(
        ['sha256sum', '-c', str(Path(__file__).with_name('weights.sha256'))],
        cwd=output, check=True,
    )
    print('Frozen model weights verified', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--dataset', required=True, help='Authorized Hugging Face dataset repository')
    parser.add_argument('--revision', required=True, help='Pinned dataset commit')
    parser.add_argument('--manifest-sha256', required=True, help='Expected training manifest digest')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    with (root / 'stage_assets.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage_models(root)
        stage_data(root, args.dataset, args.revision, args.manifest_sha256)


if __name__ == '__main__':
    main()
