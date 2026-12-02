"""Audited render/mask dataset and camera rays for same-scene multiview training."""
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
from .source import read_conditioned_source, rgb_tensor
from .split_protocol import TEST_COHORTS, validate_reference_splits


def source_child(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Dataset path escapes its root')
    return path


def shard_rows(rows,index=0,count=1):
    """Partition held-out inputs without duplication, preserving deterministic order."""
    if count<1 or not 0<=index<count:raise ValueError('Invalid evaluation shard')
    return rows[index::count]


def legacy_annotation_fields(row, *, append_region_descriptions):
    annotation = row['annotation_value']
    regions = annotation['regions']
    boxes = torch.zeros(3, 4)
    valid = torch.zeros(3, dtype=torch.bool)
    for index, region in enumerate(regions):
        boxes[index] = torch.tensor(region['bbox']) / 1000
        valid[index] = True
    prompt = annotation['interaction_caption']
    if append_region_descriptions:
        prompt += ' ' + ' '.join(region['description'] for region in regions)
    return dict(boxes=boxes, box_mask=valid, prompt=annotation['scene_caption'],
                interaction_prompt=prompt, instance_prompts=[row['subject'], row['object']])


class SelectedInteractionDataset(Dataset):
    """Use the selected reference and the six zero-elevation GT targets for a supplied split."""
    uses_selected_references = True
    # Official MV-Adapter output order. Ground truth is found by camera metadata.
    target_azimuths = (0, 45, 90, 180, 270, 315)

    def __init__(self, root, split='train', resolution=768, num_views=6, limit=None,
                 camera_frame='source', use_gpt=True, *, evaluation_cohort=None):
        self.root = Path(root).resolve()
        self.resolution = resolution
        self.camera_frame = camera_frame
        self.skipped_missing_annotations = self.skipped_excluded_scenes = 0
        if num_views != 6 or resolution < 64 or resolution % 64 or camera_frame not in ('asset', 'source'):
            raise ValueError('Expected six novel views and an SDXL-compatible resolution')
        if evaluation_cohort is not None and (split != 'test' or evaluation_cohort not in TEST_COHORTS):
            raise ValueError('Evaluation cohorts require the test split and a supported cohort name')
        rows = []
        with (self.root / 'manifest.jsonl').open(encoding='utf-8-sig') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ds = row.get('source_dataset') or row['dataset']
                uid = row['uid']
                if any(Path(s).name != s or s in ('', '.', '..') for s in (ds, uid)):
                    raise ValueError('Invalid selected asset identifier')
                rows.append(dict(row, dataset=ds, id=row.get('id', f'{ds}-{uid}'), scene_id=f'{ds}/{uid}',
                                 cameras=f'initial/{ds}/{uid}/target/meta.json'))
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate sample in selected split manifest')
        validate_reference_splits(rows)
        self.rows = [r for r in rows if r['split'] == split]
        if evaluation_cohort is not None:
            self.rows = [r for r in self.rows if r.get('evaluation_cohort') == evaluation_cohort]
            if not self.rows:
                raise ValueError(f'Test cohort {evaluation_cohort} is absent from the selected manifest')
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _azimuth(view):
        if 'canonical_azimuth' in view:
            return float(view['canonical_azimuth']) % 360
        return (float(view['azimuth']) + 90) % 360

    @staticmethod
    def _camera_matrix(view):
        matrix = torch.as_tensor(view['transform_matrix'], dtype=torch.float32)
        if (view['projection_type'] != 'ORTHO' or matrix.shape != (4, 4)
                or not torch.isfinite(matrix).all()
                or not torch.allclose(matrix[:3, :3].T @ matrix[:3, :3], torch.eye(3), atol=2e-4)):
            raise ValueError('Expected a calibrated orthographic camera')
        return matrix

    def __getitem__(self, index):
        row = self.rows[index]
        entry = row['source_condition']
        sample = read_conditioned_source(self.root / entry['reference'], entry, row['source_masks'],
                                         self.resolution, mask_record=row['mask_record'],
                                         mask_hashes=row['mask_hashes'])
        camera_bytes = (self.root / entry['camera_metadata']).read_bytes()
        camera_digest = entry.get('camera_metadata_sha256')
        if camera_digest and hashlib.sha256(camera_bytes).hexdigest() != camera_digest:
            raise ValueError('Selected reference camera metadata changed')
        source_views = json.loads(camera_bytes)['locations']
        source = next(v for v in source_views if int(v['index']) == int(entry['view_id']))
        target_meta = self.root / row['cameras']
        orbit = {}
        for view in json.loads(target_meta.read_bytes())['locations']:
            azimuth = self._azimuth(view)
            angle = round(azimuth) % 360
            off_axis = abs((azimuth - angle + 180) % 360 - 180)
            if angle in self.target_azimuths and off_axis < 1e-4 and abs(float(view['elevation'])) < 1e-4:
                if angle in orbit:
                    raise ValueError(f'Ambiguous target camera at {angle} degrees')
                orbit[angle] = view
        if set(orbit) != set(self.target_azimuths):
            raise ValueError('Missing one of the six calibrated target cameras')

        source_matrix = self._camera_matrix(source)
        rotation = torch.eye(3)
        if self.camera_frame == 'source':
            front = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
            rotation = front @ source_matrix[:3, :3].T
        controls, images, relative = [], [], []
        source_index = None
        for i, angle in enumerate(self.target_azimuths):
            view = orbit[angle]
            matrix = self._camera_matrix(view)
            same_scale = math.isclose(view['ortho_scale'], source['ortho_scale'], abs_tol=1e-6)
            if same_scale and torch.allclose(matrix, source_matrix, atol=1e-5):
                source_index = i
            position = rotation @ F.normalize(matrix[:3, 3], dim=0)
            direction = rotation @ (-matrix[:3, 2])
            relative.append(math.degrees(math.atan2(float(position[0]), -float(position[1]))) % 360)
            control = torch.cat((direction, position))[:, None, None]
            controls.append(control.expand(6, self.resolution, self.resolution))
            stem = target_meta.parent / f"color_{int(view['index']):04d}"
            paths = (stem.with_suffix(ext) for ext in ('.webp', '.png'))
            path = next((p for p in paths if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f'Missing target rendering {stem}')
            with Image.open(path) as image:
                rgba = image.convert('RGBA')
                rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                images.append(rgb_tensor(rgb, self.resolution))
        return dict(sample, id=row['id'], scene_id=row['scene_id'], rgb=torch.stack(images),
                    controls=((torch.stack(controls) + 1) / 2).clamp(0, 1), camera_frame=self.camera_frame,
                    reference_angle=self._azimuth(source), reference_view_index=source_index,
                    target_asset_angles=list(self.target_azimuths), target_angles=relative)


def camera_controls(cameras: dict, reference_angle: float, size: int, camera_frame='asset') -> torch.Tensor:
    if cameras.get('projection')=='ORTHO':
        return orthographic_controls(cameras,reference_angle,size,camera_frame)
    """Direction + camera position, extending MV-Adapter's orthographic encoding.

    Use calibrated perspective rays instead of one direction per orthographic view.
    Rotate the world around Z to make the source yaw zero. Positions are normalized
    by the source camera radius (so relative target distances are preserved).
    This is a perspective-domain extension, not a claim of official camera parity.
    """
    width,height = cameras['resolution']
    k = torch.tensor(cameras['K_opencv'],dtype=torch.float32)
    k[0] *= size/width;k[1] *= size/height
    if k[0,0] <= 0 or k[1,1] <= 0:
        raise ValueError('Invalid camera intrinsics')
    y,x = torch.meshgrid(torch.arange(size)+.5,torch.arange(size)+.5,indexing='ij')
    directions = torch.stack([(x-k[0,2])/k[0,0],-(y-k[1,2])/k[1,1],-torch.ones_like(x)],dim=-1)
    directions = F.normalize(directions,dim=-1)
    angle = math.radians(-reference_angle)
    rotation = torch.tensor([[math.cos(angle),-math.sin(angle),0],
                             [math.sin(angle), math.cos(angle),0],[0,0,1]],dtype=torch.float32)
    reference = next(v for v in cameras['views'] if abs(v['azimuth_degrees']-reference_angle)<1e-5)
    radius = torch.tensor(reference['camera_to_world_blender'],dtype=torch.float32)[:3,3].norm()
    if not torch.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid source camera radius')
    controls = []
    for view in cameras['views']:
        c2w = torch.tensor(view['camera_to_world_blender'],dtype=torch.float32)
        ray = directions @ (rotation @ c2w[:3,:3]).T
        position = rotation @ c2w[:3,3] / radius
        controls.append(torch.cat([ray,position.expand(size,size,3)],-1).permute(2,0,1))
    values = torch.stack(controls)
    # Our render cameras share a radius. Refuse silent clipping on unsupported wider trajectories.
    if values.abs().max() > 1.001:
        raise ValueError('Camera trajectory outside normalized conditioning range')
    return (values + 1) / 2


def sixview_indices(cameras,reference_angle,camera_frame='asset'):
    """Index physical renders in either asset yaw or yaw relative to the source.

    Render metadata stays in the calibrated asset frame. The source mode changes
    both the target ordering and conditioning, never just the displayed angle labels.
    """
    if camera_frame not in ('asset','source'):raise ValueError('Unknown model camera frame')
    angles=[v['azimuth_degrees'] for v in cameras['views']]
    if (cameras.get('protocol')!='mvadapter_ortho_sixview' or cameras.get('projection')!='ORTHO'
            or angles!=[0,60,120,180,240,300] or reference_angle not in (60,300)):
        raise ValueError('Six-view data must be freshly rendered ORTHO 0:60:300 with source 60/300')
    if (cameras.get('elevation_degrees')!=0 or abs(cameras.get('ortho_scale',0)-1.1)>1e-6
            or abs(cameras.get('distance',0)-1.8)>1e-6):
        raise ValueError('Six-view camera settings do not match the rendering contract')
    if cameras.get('camera_frame','asset')!='asset':raise ValueError('Expected fixed asset-frame cameras')
    start=angles.index(reference_angle) if camera_frame=='source' else 0
    return [(start+i)%6 for i in range(6)]


def orthographic_controls(cameras,reference_angle,size,camera_frame='asset'):
    """Official MV-Adapter ortho encoding: constant view direction + unit camera position.

    Same OpenGL/Blender convention as official get_orthogonal_camera(azimuth_deg=angle-90).
    Returns controls in the original render order; the dataset applies sixview_indices
    to both RGB and controls. Source mode rotates the coordinate system by -source yaw.
    """
    sixview_indices(cameras,reference_angle,camera_frame)
    theta=math.radians(-reference_angle if camera_frame=='source' else 0)
    rotation=torch.tensor([[math.cos(theta),-math.sin(theta),0],
                           [math.sin(theta),math.cos(theta),0],[0,0,1]],dtype=torch.float32)
    values=[]
    for view in cameras['views']:
        matrix=torch.tensor(view['camera_to_world_blender'],dtype=torch.float32)
        if matrix.shape!=(4,4) or not torch.isfinite(matrix).all():raise ValueError('Invalid calibrated camera')
        position=matrix[:3,3]
        direction=-matrix[:3,2]
        if (abs(float(matrix[2,3]))>1e-5 or abs(float(position.norm())-1.8)>1e-5
                or not torch.allclose(direction,F.normalize(-position,dim=0),atol=1e-5)):
            raise ValueError('Rendered extrinsics disagree with the orbit contract')
        phi=math.radians(view['azimuth_degrees'])
        expected=torch.tensor([math.sin(phi),-math.cos(phi),0])
        if not torch.allclose(F.normalize(position,dim=0),expected,atol=1e-5):
            raise ValueError('Azimuth labels do not match rendered extrinsics')
        basis=torch.tensor([[math.cos(phi),0,math.sin(phi)],
                            [math.sin(phi),0,-math.cos(phi)],[0,1,0]])
        if not torch.allclose(matrix[:3,:3],basis,atol=1e-5):
            raise ValueError('Camera right/up axes do not match the orthographic convention')
        position=rotation@position
        direction=rotation@direction
        values.append(torch.cat([direction,F.normalize(position,dim=0)])[:,None,None].expand(6,size,size))
    return ((torch.stack(values)+1)/2).clamp(0,1)


class InteractionDataset(Dataset):
    def __init__(self, root, split='train', resolution=768, num_views=6, limit=None, camera_frame='asset',
                 use_gpt=False):
        self.root=Path(root).resolve();self.resolution=resolution;self.num_views=num_views
        if camera_frame not in ('asset','source'):raise ValueError('Unknown model camera frame')
        if num_views!=6 and camera_frame!='asset':raise ValueError('Explicit source-frame selection requires six ORTHO views')
        self.camera_frame=camera_frame
        rows=[json.loads(s) for s in (self.root/'manifest.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        validate_reference_splits(rows)
        self.rows=[]
        self.skipped_missing_annotations=0
        self.skipped_excluded_scenes=0
        exclusions_path=self.root/'training_exclusions.json'
        exclusions=json.loads(exclusions_path.read_text(encoding='utf-8')).get('scenes',{}) if exclusions_path.is_file() else {}
        for row in rows:
            if row['split'] != split:continue
            if row['scene_id'] in exclusions:
                self.skipped_excluded_scenes+=1;continue
            if use_gpt:
                self.rows.append(row)
                continue
            path=source_child(self.root,row['annotation'])
            if not path.is_file():
                self.skipped_missing_annotations+=1;continue
            annotation=json.loads(path.read_text(encoding='utf-8'))
            if annotation['input_sha256'] != row['input_sha256']:
                raise ValueError('Stale interaction annotation')
            if annotation['status'] != 'complete':continue
            validate_annotation(annotation['annotation'])
            if annotation['annotation']['interaction_status']=='absent':continue
            row=dict(row,annotation_value=annotation['annotation'])
            self.rows.append(row)
        if limit:self.rows=self.rows[:limit]
        if not self.rows:raise ValueError(f'No annotated {split} samples')
        if num_views not in (6,8):raise ValueError('This render collection supports six or eight views')
        if resolution % 64:raise ValueError('SDXL resolution must be divisible by 64')

    def __len__(self):return len(self.rows)

    def _image(self,name,mask=False):
        with Image.open(source_child(self.root,name)) as image:
            image=image.convert('L' if mask else 'RGB').resize((self.resolution,self.resolution),
                Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
            array=np.asarray(image,dtype=np.float32).copy()/255
        return torch.from_numpy(array)[None] if mask else torch.from_numpy(array).permute(2,0,1)

    def __getitem__(self,index):
        row=self.rows[index]
        source=source_child(self.root,row['image'])
        if 'source_condition' in row:
            conditioned=read_conditioned_source(source,row['source_condition'],row['source_masks'],self.resolution,
                                                mask_record=row['mask_record'],mask_hashes=row['mask_hashes'])
        else:
            if hashlib.sha256(source.read_bytes()).hexdigest()!=row['input_sha256']:
                raise ValueError('Reference image changed')
            reference=self._image(row['image'])
            masks=torch.stack([self._image(n,True) for n in row['masks']])
            if (masks.flatten(1).sum(-1)==0).any():raise ValueError('Empty visible instance mask')
            conditioned=dict(reference=reference,masks=masks,instances=reference[None]*masks+.5*(1-masks),
                             **legacy_annotation_fields(row, append_region_descriptions=True))
        cameras=json.loads(source_child(self.root,row['cameras']).read_text(encoding='utf-8'))
        target_names={Path(n).name:n for n in row['targets']}
        if self.num_views==6:
            indices=sixview_indices(cameras,row['reference_angle'],self.camera_frame)
        else:
            indices=list(range(8))
            if len(cameras['views'])!=8 or cameras.get('projection')=='ORTHO':
                raise ValueError('Legacy eight-view loading requires eight perspective targets')
        if len(target_names)!=self.num_views:raise ValueError('Target files do not match requested view count')
        rgb=torch.stack([self._image(target_names[cameras['views'][i]['file']]) for i in indices])
        reference_view_index=next(j for j,i in enumerate(indices)
            if abs(cameras['views'][i]['azimuth_degrees']-row['reference_angle'])<1e-5)
        controls=camera_controls(cameras,row['reference_angle'],self.resolution,self.camera_frame)[indices]
        asset_angles=[cameras['views'][i]['azimuth_degrees'] for i in indices]
        target_angles=([(a-row['reference_angle'])%360 for a in asset_angles]
                       if self.num_views==6 and self.camera_frame=='source' else asset_angles)
        if self.num_views==6 and self.camera_frame=='source':
            if reference_view_index!=0 or not torch.equal(rgb[0],conditioned['reference']):
                raise ValueError('Source-relative target zero must be the actual reference image')
        return dict(id=row['id'],scene_id=row['scene_id'],rgb=rgb,**conditioned,
                    target_angles=target_angles,target_asset_angles=asset_angles,
                    camera_frame=self.camera_frame,reference_angle=row['reference_angle'],
                    reference_view_index=reference_view_index,
                    controls=controls)
