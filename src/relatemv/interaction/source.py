"""Reference-image captions, GPT region bindings and native-resolution crops."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch


CATALOG = Path('_records/interaction_conditioning/source_prompts.jsonl.gz')
CROP_CONTEXT = 2.0
CORE_GRID = 4
MAX_CROP_SIZE = 384


def visible_regions(entry):
    return [r for r in entry['regions'] if r['status'] == 'visible'] if entry['interaction_status'] == 'visible' else []


def bind_source_conditions(dataset, data_root=None, *, mask_root=None, default_dataset=None, limit=None):
    """Bind only final, SHA-matched references; new masks are supplied independently."""
    if data_root is None:
        roots = [dataset.root, *dataset.root.parents, *Path(__file__).resolve().parents]
        data_root = next((p for root in roots for p in (root, root/'data') if (p/CATALOG).is_file()), None)
    if data_root is None or not (Path(data_root)/CATALOG).is_file():
        raise FileNotFoundError(f'Pass --conditioning-data pointing to the data directory containing {CATALOG}')
    root = Path(data_root).resolve()
    if limit is not None and limit < 0:
        raise ValueError('Sample limit cannot be negative')
    mask_base = Path(mask_root).resolve() if mask_root is not None else None

    def key(row):
        return (row.get('source_dataset') or row.get('dataset') or default_dataset,
                row.get('uid') or row['scene_id'])
    wanted = {key(row) for row in dataset.rows}
    matches = {}
    with gzip.open(root/CATALOG, 'rt', encoding='utf-8') as stream:
        for line in stream:
            entry = json.loads(line)
            identity = (entry['dataset'], entry['uid'])
            if identity in wanted:
                if identity in matches:
                    raise ValueError(f'Duplicate selected reference for {identity}')
                matches[identity] = entry
    counts = Counter()
    available = []
    matched_gpt = 0
    for row in dataset.rows:
        k = key(row)
        entry = matches.get(k)
        if entry is None:
            counts['asset_not_in_new_scope'] += 1
            continue
        if not entry.get('source_sha256'):
            counts[entry['selection']] += 1
            continue
        if row.get('input_sha256') and row['input_sha256'] != entry['source_sha256']:
            counts['different_reference_image'] += 1
            continue
        if not entry.get('model'):
            counts['pending_gpt_for_selected_image'] += 1
            continue
        matched_gpt += 1
        if mask_base is not None:
            directory = mask_base / entry['dataset'] / entry['uid'] / entry['view_id']
            masks = [directory / f'entity_{role}_mask.png' for role in ('a', 'b')]
        else:
            stated = row.get('new_masks') or {}
            if stated.get('source_sha256', entry['source_sha256']) != entry['source_sha256']:
                counts['masks_for_different_reference'] += 1
                continue
            if not all(stated.get(role) for role in ('a', 'b')):
                counts['new_mask_pair_pending'] += 1
                continue
            masks = [dataset.root / stated[role] for role in ('a', 'b')]
        if not all(path.is_file() for path in masks):
            counts['new_mask_pair_pending'] += 1
            continue
        available.append((row, entry, masks))

    chosen = available[:limit] if limit else available
    print(json.dumps(dict(stage='source_conditioning', matched_gpt=matched_gpt, ready=len(available),
                          selected=len(chosen), excluded=dict(counts))), flush=True)
    if not matched_gpt:
        raise ValueError(f'No final source reference with matching GPT captions: {dict(counts)}')
    if not chosen:
        raise ValueError(f'New A/B masks pending. Supply --mask-root or new_masks.a and new_masks.b '
                         f'for the selected source images: {dict(counts)}')
    bound = []
    for row, entry, masks in chosen:
        mask_record = masks[0].parent / 'annotation.json'
        expected = [hashlib.sha256(path.read_bytes()).hexdigest() for path in masks]
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False).encode())
        annotation_sha = digest.hexdigest()
        digest.update(''.join(expected).encode())
        bound.append(dict(row,input_sha256=entry['source_sha256'],source_condition=entry,source_masks=masks,mask_hashes=expected,
                          mask_record=mask_record if mask_record.is_file() else None,
                          gpt_annotation_sha256=annotation_sha,conditioning_sha256=digest.hexdigest()))
    dataset.rows=bound
    if getattr(dataset,'uses_selected_references',False):
        dataset.root=root
    return dataset


def rgb_tensor(image, size):
    resized = image.resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(resized, dtype=np.float32).copy()).permute(2, 0, 1) / 255


def region_crops(image, boxes, size):
    """Encode a square context window. Each core stays in its own crop coordinate frame."""
    width, height = image.size
    crops, cores = [], []
    for x0, y0, x1, y1 in boxes.tolist():
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError('Invalid normalized source ROI')
        x0, x1, y0, y1 = x0*width, x1*width, y0*height, y1*height
        side = min(max(width, height), max(1, math.ceil(CROP_CONTEXT * max(x1-x0, y1-y0))))
        def start(center, extent):
            return (extent-side)//2 if side > extent else max(0, min(round(center-side/2), extent-side))
        left, top = start((x0+x1)/2, width), start((y0+y1)/2, height)
        # RGB outside a non-square source is white, as in the full reference.
        window = Image.new('RGB', (side, side), 'white')
        ix, iy = max(0, left), max(0, top)
        window.paste(image.crop((ix, iy, min(width, left+side), min(height, top+side))), (ix-left, iy-top))
        crops.append(rgb_tensor(window, size))
        cores.append([(x0-left)/side, (y0-top)/side, (x1-left)/side, (y1-top)/side])
    return (torch.stack(crops) if crops else torch.empty(0, 3, size, size),
            torch.tensor(cores, dtype=torch.float32).reshape(-1, 4))


def read_conditioned_source(image_path, entry, mask_paths, resolution, *, mask_record=None, mask_hashes=None):
    """Read one verified reference and its ordered GPT-prompted instance masks."""
    raw = Path(image_path).read_bytes()
    meta = json.loads(Path(mask_record).read_bytes()) if mask_record is not None else {}
    if (hashlib.sha256(raw).hexdigest() != entry['source_sha256'] or
            any(k in meta and meta[k] != entry[k] for k in ('dataset', 'uid', 'source_sha256', 'view_id'))):
        raise ValueError('GPT annotation, masks and reference must refer to the same source image')
    if entry['model'] != 'gpt-6-sol' or entry['reasoning_effort'] != 'high':
        raise ValueError('Unexpected local caption provenance')
    if (meta.get('boxes_from') and entry.get('box_result') and
            meta['boxes_from'].replace('\\','/') != entry['box_result'].replace('\\','/')):
        raise ValueError('Mask pair was segmented from a different A/B annotation')
    with Image.open(io.BytesIO(raw)) as original:
        rgba = original.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
    if list(image.size) != entry['size'] or ('size' in meta and list(image.size) != meta['size']):
        raise ValueError('Reference dimensions disagree with its annotations')
    reference = rgb_tensor(image, resolution)
    masks = []
    if len(mask_paths)!=2 or (mask_hashes is not None and len(mask_hashes)!=2):
        raise ValueError('Expected the two new masks in GPT A,B order')
    for i,path in enumerate(mask_paths):
        path=Path(path)
        data=path.read_bytes()
        checksum=hashlib.sha256(data).hexdigest()
        published=[v for k,v in meta.get('output_sha256',{}).items()
                   if k.replace('\\','/').split('/')[-1]==path.name]
        if (mask_hashes is not None and checksum!=mask_hashes[i]) or any(v!=checksum for v in published):
            raise ValueError(f'Source mask checksum mismatch for {path.name}')
        with Image.open(io.BytesIO(data)) as mask:
            if mask.size != image.size:
                raise ValueError('Mask and source image dimensions differ')
            arr = np.asarray(mask.convert('L').resize((resolution, resolution), Image.Resampling.NEAREST))
            masks.append(torch.from_numpy((arr > 0).copy())[None].float())
    masks = torch.stack(masks)
    if not masks.flatten(1).any(1).all():
        raise ValueError('Empty visible instance mask')
    regions = visible_regions(entry)
    boxes = torch.tensor([r['bbox'] for r in regions], dtype=torch.float32).reshape(-1, 4)/1000
    crops, cores = region_crops(image, boxes, min(resolution, MAX_CROP_SIZE))
    return dict(reference=reference, instances=reference[None]*masks + .5*(1-masks), masks=masks,
                boxes=boxes, box_mask=torch.ones(len(boxes), dtype=torch.bool), region_crops=crops,
                region_cores=cores, prompt=entry['original_caption'], instance_prompts=entry['instance_prompts'],
                region_prompts=[r['description'] for r in regions], source_sha256=entry['source_sha256'])
