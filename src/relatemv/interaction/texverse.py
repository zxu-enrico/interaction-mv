"""Audited TexVerse front0 references with six calibrated MV-Adapter targets."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .annotation import validate_annotation
from .data import legacy_annotation_fields
from .source import read_conditioned_source
from .split_protocol import validate_reference_splits

TARGET_ANGLES = [0, 90, 180, 270, 45, 315]

def texverse_controls(metadata, size):
    """Encode actual Blender camera direction/position, without relabelling yaw."""
    locations = {str(x['index']): x for x in metadata['locations']}
    result = []
    for index, angle in enumerate(TARGET_ANGLES):
        view = locations[f'{index:04d}']
        if view['projection_type'] != 'ORTHO' or view['canonical_azimuth'] != angle or abs(view['elevation']) > 1e-5:
            raise ValueError('Unexpected TexVerse six-view camera')
        if abs(view['ortho_scale'] - 1.1) > 1e-6:
            raise ValueError('Unexpected orthographic framing')
        matrix = torch.tensor(view['transform_matrix'], dtype=torch.float32)
        if matrix.shape != (4, 4) or not torch.isfinite(matrix).all():
            raise ValueError('Invalid calibrated camera matrix')
        position, direction = matrix[:3, 3], -matrix[:3, 2]
        phi = math.radians(angle)
        expected_position = torch.tensor([math.sin(phi), -math.cos(phi), 0.])
        expected_basis = torch.tensor([[math.cos(phi), 0., math.sin(phi)],
                                       [math.sin(phi), 0., -math.cos(phi)], [0., 1., 0.]])
        if (abs(float(position.norm()) - 1.8) > 1e-5 or
                not torch.allclose(F.normalize(position, dim=0), expected_position, atol=2e-6) or
                not torch.allclose(direction, F.normalize(-position, dim=0), atol=2e-6) or
                not torch.allclose(matrix[:3, :3], expected_basis, atol=2e-6)):
            raise ValueError('Camera labels disagree with rendered extrinsics')
        result.append(torch.cat([direction, F.normalize(position, dim=0)])[:, None, None].expand(6, size, size))
    return ((torch.stack(result) + 1) / 2).clamp(0, 1)

class TexVerseInteractionDataset(Dataset):
    def __init__(self, root, split='train', resolution=512, num_views=6, limit=None, camera_frame='source',
                 use_gpt=False):
        root = Path(root).resolve()
        config = json.loads((root / 'dataset.json').read_text(encoding='utf-8'))
        self.root = Path(config['asset_root']).resolve()
        self.resolution, self.num_views = resolution, num_views
        if num_views != 6 or resolution % 64 or camera_frame not in {'asset', 'source'}:
            raise ValueError('TexVerse front0 requires six views and SDXL-compatible resolution')
        self.camera_frame = camera_frame
        rows = [json.loads(x) for x in (root / 'manifest.jsonl').read_bytes().splitlines() if x.strip()]
        validate_reference_splits(rows)
        group_splits = {}
        for row in rows:
            group = row['selection_group_id']
            if group in group_splits and group_splits[group] != row['split']:
                raise ValueError('Prompt group leakage across splits')
            group_splits[group] = row['split']
        self.rows = []
        self.skipped_missing_annotations = self.skipped_excluded_scenes = 0
        for row in rows:
            if row['split'] != split:
                continue
            if row['reference_angle'] != 0 or row['target_angles'] != TARGET_ANGLES:
                raise ValueError('This phase uses source0 as input and predicted target0')
            if use_gpt:
                self.rows.append(row)
                continue
            path = self._path(row['annotation'])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row['annotation_sha256']:
                raise ValueError('Approved annotation changed')
            annotation = json.loads(raw)
            if annotation['uid'] != row['scene_id'] or annotation['input_sha256'] != row['input_sha256']:
                raise ValueError('Stale or mismatched reference annotation')
            if annotation['status'] != 'complete' or annotation['annotation']['interaction_status'] != 'visible':
                raise ValueError('Only approved visible-interaction references may train')
            validate_annotation(annotation['annotation'])
            self.rows.append(dict(row, annotation_value=annotation['annotation']))
        if limit:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError(f'No approved {split} samples')

    def _path(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('TexVerse data path escapes the asset root')
        return path

    def _image(self, name, mask=False):
        with Image.open(self._path(name)) as source:
            if mask:
                image = source.convert('L').resize((self.resolution, self.resolution), Image.Resampling.NEAREST)
            else:
                rgba = source.convert('RGBA')
                image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                image = image.resize((self.resolution, self.resolution), Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32).copy() / 255
        return torch.from_numpy(array)[None] if mask else torch.from_numpy(array).permute(2, 0, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self._path(row['targets'][0]) != self._path(row['image']):
            raise ValueError('Target0 must be the actual source0 image')
        if 'source_condition' in row:
            source = read_conditioned_source(self._path(row['image']), row['source_condition'],
                                             row['source_masks'], self.resolution, mask_record=row['mask_record'],
                                             mask_hashes=row['mask_hashes'])
        else:
            if hashlib.sha256(self._path(row['image']).read_bytes()).hexdigest() != row['input_sha256']:
                raise ValueError('Reference image changed')
            reference = self._image(row['image'])
            masks = torch.stack([self._image(n, True) for n in row['masks']])
            if (masks.flatten(1).sum(-1) == 0).any():
                raise ValueError('Empty visible instance mask')
            source = dict(reference=reference, masks=masks, instances=reference[None]*masks+.5*(1-masks),
                          **legacy_annotation_fields(row, append_region_descriptions=False))
        rgb = torch.stack([source['reference']] + [self._image(n) for n in row['targets'][1:]])
        metadata = json.loads(self._path(row['cameras']).read_text(encoding='utf-8'))
        controls = texverse_controls(metadata, self.resolution)
        return dict(id=row['id'], scene_id=row['scene_id'], rgb=rgb, **source,
                    target_angles=TARGET_ANGLES.copy(), target_asset_angles=TARGET_ANGLES.copy(),
                    camera_frame=self.camera_frame, reference_angle=0, reference_view_index=0,
                    controls=controls)
