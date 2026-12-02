import copy
import unittest
import torch
from relatemv.interaction.annotation import parse_annotation
from relatemv.interaction.conditioning import masked_reference_bank, make_layer_conditions, region_indices_by_grid
from relatemv.interaction.source import region_masks_from_boxes
from relatemv.interaction.runtime import InteractionRuntime
from relatemv.interaction.spiral_rope import rotate_interaction_qk
from relatemv.interaction.data import camera_controls


class ConditioningTests(unittest.TestCase):
    def test_region_passes_keep_prompts_canvases_and_overlapping_native_cells(self):
        from types import SimpleNamespace
        reference = torch.ones(3,8,8)
        boxes = torch.tensor([[0,0,750,750],[500,500,1000,1000]])
        masks = region_masks_from_boxes(boxes, 8, 8)
        whole = {'fine': torch.zeros(1,64,1), 'coarse': torch.zeros(1,16,1)}
        prompts = ['scene', 'A', 'B', 'left hand', 'right hand']
        seen = []
        def encode(images, text, offset):
            seen.append(text[offset])
            torch.testing.assert_close(images[0], torch.where(masks[offset-3], reference, .5))
            return {k: torch.arange(v.shape[1])[None,:,None] + offset*100 for k,v in whole.items()}
        runtime = SimpleNamespace(_reference_features=encode)
        banks = InteractionRuntime._region_banks(runtime, reference, masks, prompts, whole)
        self.assertEqual(seen, prompts[3:])
        tokens, valid, indices = banks['coarse']
        expected = torch.tensor([[0,1,2,4,5,6,8,9,10, 10,11,14,15]])
        torch.testing.assert_close(indices, expected)
        torch.testing.assert_close(tokens[0,:,0], torch.cat([300+expected[0,:9],400+expected[0,9:]]))
        self.assertTrue(valid.all())
        self.assertEqual(banks['fine'][0].shape, (1,36+16,1))
        empty = InteractionRuntime._region_banks(runtime, reference, masks[:0], prompts, whole)
        self.assertEqual(empty['fine'][0].shape, (1,0,1))
        self.assertEqual(seen, prompts[3:])

    def test_instance_bank_keeps_every_native_token(self):
        features=torch.arange(1600,dtype=torch.float32).reshape(1,1600,1)
        bank,_,_=masked_reference_bank(features,torch.ones(1,1,80,80))
        torch.testing.assert_close(bank,features)

    def test_instance_selection_excludes_unmasked_tokens_and_preserves_index(self):
        features=torch.arange(16,dtype=torch.float32).reshape(1,16,1)
        masks=torch.zeros(1,1,4,4);masks[:,:,0,0]=1
        bank,valid,indices=masked_reference_bank(features,masks)
        self.assertEqual(valid.tolist(),[[True]])
        self.assertEqual(bank[0,0,0].item(),0)
        self.assertEqual(indices.tolist(),[[0]])
        modified=features.clone();modified[:,1:]=999
        torch.testing.assert_close(masked_reference_bank(modified,masks)[0],bank)

    def test_boundary_subcell_and_full_region_at_native_resolution(self):
        boxes = torch.tensor([[999,999,1000,1000],[0,0,500,500],[0,0,1000,1000]])
        masks = region_masks_from_boxes(boxes, 32, 32)
        self.assertEqual(masks[0].sum().item(), 1)
        self.assertFalse(masks[1,0,16,16])
        self.assertTrue(masks[1,0,15,15])
        ids = region_indices_by_grid(masks, {'layer': torch.zeros(1,64,2)})[64]
        self.assertEqual(ids[0].tolist(), [63])
        self.assertEqual(ids[1].tolist(), [r*8+c for r in range(4) for c in range(4)])
        self.assertEqual(ids[2].tolist(), list(range(64)))
        with self.assertRaisesRegex(ValueError, 'Invalid interaction box'):
            region_masks_from_boxes(torch.tensor([[0,500,300,400]]), 32, 32)

    def test_spiral_matches_dense_dit_frequency_map_before_index_selection(self):
        import math
        import torch.nn.functional as F
        # Independent reference using the authors' rotation of dense frequency maps.
        side, width = 6, 64
        t = torch.arange(side).float()
        frequency = 1.5 * 10000 ** (-torch.arange(width//4).float() / (width//4))
        axis = t[:,None] * frequency
        phase = torch.cat([axis[:,None].expand(-1,side,-1), axis[None].expand(side,-1,-1)], -1)
        for i in range(1,4):
            angle = i * math.pi / 8
            theta = torch.tensor([[[math.cos(angle),-math.sin(angle),0.],
                                   [math.sin(angle),math.cos(angle),0.]]])
            bands = (torch.arange(width//2)//2) % 4 == i
            plane = phase[...,bands].permute(2,0,1)[None]
            grid = F.affine_grid(theta, plane.shape, align_corners=True)
            phase[...,bands] = F.grid_sample(plane, grid, padding_mode='border',
                align_corners=True)[0].permute(1,2,0)
        values = torch.randn(2,3,side**2,width)
        indices = torch.tensor([[35,6,6,4],[0,1,13,30]])
        key = values.gather(2,indices[:,None,:,None].expand(-1,3,-1,width))
        q, k = rotate_interaction_qk(values, key, indices, side)
        real, imag = values.unflatten(-1,(-1,2)).unbind(-1)
        phase = phase.flatten(0,1)
        expected = torch.stack([real*phase.cos()-imag*phase.sin(),
                                real*phase.sin()+imag*phase.cos()], -1).flatten(-2)
        torch.testing.assert_close(q, expected, rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(k, expected.gather(2,indices[:,None,:,None].expand_as(k)), rtol=2e-5, atol=3e-6)

    def test_source_batches_pair_A_B_without_mixing_scenes(self):
        # Cache order [A0,A1,B0,B1], while consumers need [scene,instance,token,channel].
        sources=torch.tensor([1.,2.,3.,4.])[:,None,None].expand(-1,4,2)
        whole=torch.tensor([10.,20.])[:,None,None].expand(-1,4,2)
        masks=torch.ones(2,2,1,4,4)
        empty=(whole[:,:0],torch.empty(2,0,dtype=torch.bool),torch.empty(2,0,dtype=torch.long))
        cond=make_layer_conditions({'layer':whole},{'layer':sources},masks,{'layer':empty},3)['layer']
        torch.testing.assert_close(cond.instances[:,:,0,0],torch.tensor([[1.,3.],[2.,4.]]))
        expanded,_=cond.expanded(6)
        torch.testing.assert_close(expanded['instances'][:,0,0,0],torch.tensor([1.,1.,1.,2.,2.,2.]))

    def test_camera_focal_changes_rays_not_scene_grouping(self):
        cam={'resolution':[4,4],'K_opencv':[[4,0,2],[0,4,2],[0,0,1]],
             'views':[{'azimuth_degrees':0,'camera_to_world_blender':
                       [[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]}]}
        control=camera_controls(cam,0,4)
        rays=control[0,:3]*2-1
        torch.testing.assert_close(rays.square().sum(0),torch.ones(4,4))
        other=copy.deepcopy(cam);other['K_opencv'][0][0]=8;other['K_opencv'][1][1]=8
        control2=camera_controls(other,0,4)
        self.assertFalse(torch.equal(control[:,:3],control2[:,:3]))
        torch.testing.assert_close(control[:,3:],control2[:,3:])

    def test_annotation_rejects_invalid_box(self):
        raw='{"scene_caption":"A person holds a chair.","interaction_caption":"A hand grips the frame.","interaction_status":"visible","regions":[{"bbox":[900,0,100,100],"description":"grip","status":"visible"}],"issues":[]}'
        with self.assertRaises(ValueError):parse_annotation(raw)


if __name__=='__main__':unittest.main()
