import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image
import torch

from relatemv.interaction.data import SelectedInteractionDataset
from relatemv.interaction.source import CATALOG, bind_source_conditions, read_conditioned_source


class SelectedSourceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.image=self.root/'selected.png'
        Image.new('RGB',(96,64),'white').save(self.image)
        self.sha=hashlib.sha256(self.image.read_bytes()).hexdigest()
        self.entry=dict(dataset='Test',uid='sample',selection='replace_reference',view_id='0003',
            reference='selected.png',source_sha256=self.sha,size=[96,64],model='gpt-6-sol',
            camera_metadata='source-camera.json',
            reasoning_effort='high',original_caption='Original asset caption.',instance_prompts=['GPT A','GPT B'],
            interaction_status='visible',regions=[
                dict(bbox=[20,200,390,550],description='first visible',status='visible'),
                dict(bbox=[0,0,900,900],description='uncertain',status='uncertain'),
                dict(bbox=[300,400,520,700],description='second visible',status='visible')])
        path=self.root/CATALOG
        path.parent.mkdir(parents=True)
        with gzip.open(path,'wt',encoding='utf8') as f:
            f.write(json.dumps(self.entry)+'\n')
        self.dataset=SimpleNamespace(root=self.root,rows=[dict(id='sample',dataset='Test',uid='sample')])

    def write_masks(self,root):
        d=root/'Test/sample/0003'
        d.mkdir(parents=True)
        for i,role in enumerate(('a','b')):
            m=Image.new('L',(96,64))
            m.paste(255,(i*48,0,(i+1)*48,64))
            m.save(d/f'entity_{role}_mask.png')

    def test_only_the_supplied_new_mask_collection_is_read(self):
        self.write_masks(self.root/'masks')
        with self.assertRaisesRegex(ValueError,'New A/B masks pending'):
            bind_source_conditions(self.dataset,self.root)
        path=self.root/'new'
        self.write_masks(path)
        bind_source_conditions(self.dataset,self.root,mask_root=path)
        row=self.dataset.rows[0]
        s=read_conditioned_source(self.image,row['source_condition'],row['source_masks'],64,mask_hashes=row['mask_hashes'])
        self.assertEqual(s['prompt'],'Original asset caption.')
        self.assertEqual(s['instance_prompts'],['GPT A','GPT B'])
        self.assertEqual(s['region_prompts'],['first visible','second visible'])
        self.assertEqual(s['region_masks'].shape,(2,1,64,64))
        self.assertEqual(s['masks'][:,0,32,4].tolist(),[1,0])
        torch.testing.assert_close(s['boxes'][1],torch.tensor([.3,.4,.52,.7]))
        self.entry['regions']=[]
        empty=read_conditioned_source(self.image,self.entry,row['source_masks'],64)
        self.assertEqual(empty['region_masks'].shape,(0,1,64,64))
        self.assertEqual(empty['region_prompts'],[])
        Image.new('RGB',(96,64),'red').save(self.image)
        with self.assertRaisesRegex(ValueError,'same source image'):
            read_conditioned_source(self.image,row['source_condition'],row['source_masks'],64)

    def test_prior_view_with_same_uid_cannot_take_selected_view_labels(self):
        self.dataset.rows[0]['input_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'different_reference_image'):
            bind_source_conditions(self.dataset,self.root)

    def test_sample_limit_applies_after_checking_both_new_masks(self):
        pending = dict(self.entry, uid='still_waiting')
        with gzip.open(self.root/CATALOG,'wt',encoding='utf8') as f:
            for entry in (pending,self.entry):
                f.write(json.dumps(entry)+'\n')
        self.dataset.rows.insert(0,dict(id='pending',dataset='Test',uid=pending['uid']))
        self.write_masks(self.root/'new')
        bind_source_conditions(self.dataset,self.root,mask_root=self.root/'new',limit=1)
        self.assertEqual([r['id'] for r in self.dataset.rows],['sample'])

    def test_target_order_matches_official_cameras_and_ground_truth(self):
        # The original render filenames put 45 degrees at index 4.
        storage_order = [0, 90, 180, 270, 45, 315]
        target = self.root / 'initial/Test/sample/target'
        target.mkdir(parents=True)
        views = []
        for index, angle in enumerate(storage_order):
            c = math.cos(math.radians(angle))
            s = math.sin(math.radians(angle))
            matrix = [[c, 0, s, 1.8*s], [s, 0, -c, -1.8*c], [0, 1, 0, 0], [0, 0, 0, 1]]
            views.append(dict(index=index, canonical_azimuth=angle, elevation=0,
                              projection_type='ORTHO', ortho_scale=1.1, transform_matrix=matrix))
            Image.new('RGB', (64, 64), (index * 30, 0, 0)).save(target / f'color_{index:04d}.png')
        (target / 'meta.json').write_text(json.dumps(dict(locations=views)))
        reference = dict(views[4], index='0003')
        (self.root / 'source-camera.json').write_text(json.dumps(dict(locations=[reference])))
        (self.root / 'manifest.jsonl').write_text(json.dumps(dict(dataset='Test', uid='sample', split='test')))
        self.write_masks(self.root / 'new')
        dataset = SelectedInteractionDataset(self.root, 'test', resolution=64)
        bind_source_conditions(dataset, self.root, mask_root=self.root / 'new')
        sample = dataset[0]
        self.assertEqual(sample['target_asset_angles'], [0, 45, 90, 180, 270, 315])
        self.assertEqual(sample['reference_view_index'], 1)
        self.assertEqual([round(a) % 360 for a in sample['target_angles']], [315, 0, 45, 135, 225, 270])
        self.assertEqual((sample['rgb'][:, 0, 0, 0] * 255).round().tolist(), [0, 120, 30, 60, 90, 150])
        yaw = torch.deg2rad(torch.tensor([315., 0., 45., 135., 225., 270.]))
        positions = torch.stack((yaw.sin(), -yaw.cos(), torch.zeros_like(yaw)), dim=1)
        controls = (torch.cat((-positions, positions), dim=1) + 1) / 2
        torch.testing.assert_close(sample['controls'][:, :, 0, 0], controls, atol=1e-6, rtol=0)
