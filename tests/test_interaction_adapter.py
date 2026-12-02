"""Behavioral invariants for IARA and parallel Interaction Ref-Attention."""
import copy
import math
import tempfile
import unittest
from pathlib import Path

import torch
from diffusers.models.attention import BasicTransformerBlock

from relatemv.interaction.attention import InteractionLayer, LayerCondition, instance_relevance
from relatemv.interaction.integration import install_adapter, adapter_parameters, save_adapter, load_adapter
from relatemv.interaction.spiral_rope import rotate_interaction_qk

try:
    from mvadapter.models.attention_processor import DecoupledMVRowSelfAttnProcessor2_0 as OfficialProcessor
except ImportError:
    OfficialProcessor = None

torch.set_num_threads(2)


def condition(batch=1, views=2, cfg=False):
    return LayerCondition(torch.randn(batch,2,5,32), torch.ones(batch,2,5,dtype=torch.bool),
        torch.randn(batch,3,32), torch.ones(batch,3,dtype=torch.bool),
        torch.tensor([[0,4,8]]).expand(batch,-1), 3, views, cfg)


def make_unet():
    unet=torch.nn.Module()
    unet.block=BasicTransformerBlock(32,4,8,cross_attention_dim=24)
    unet.block.attn1.set_processor(OfficialProcessor(32,32,num_views=2,
        name='block.attn1.processor',use_mv=True,use_ref=True))
    return unet


def run(block,h,text,c=None,**kwargs):
    options=dict(use_mv=False,use_ref=False)
    if c is not None:options['relate_conditions']={'block.attn1.processor':c}
    options.update(kwargs)
    return block(h,encoder_hidden_states=text,cross_attention_kwargs=options)


class LayerTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(7)

    def test_masked_values_and_empty_banks_cannot_inject_output_bias(self):
        layer=InteractionLayer(32,16,4)
        layer.instance_gate.data.fill_(.4);layer.interaction_gate.data.fill_(.3)
        layer.instance_reader.to_out.bias.data.fill_(2)
        layer.interaction_reader.to_out.bias.data.fill_(3)
        c=condition();c.instance_mask[:,:,2:]=False;c.visual_mask[:,1:]=False
        altered=copy.deepcopy(c)
        altered.instances[:,:,2:]=1e6;altered.visual[:,1:]=float('nan')
        h=torch.randn(2,9,32)
        torch.testing.assert_close(layer(h,h,c),layer(h,h,altered))
        c.instance_mask.zero_();c.visual_mask.zero_()
        torch.testing.assert_close(layer(h,h,c),h,rtol=0,atol=0)
        c.instances=c.instances[:,:,:0];c.instance_mask=c.instance_mask[:,:,:0]
        c.visual=c.visual[:,:0];c.visual_mask=c.visual_mask[:,:0]
        c.visual_indices=c.visual_indices[:,:0]
        torch.testing.assert_close(layer(h,h,c),h,rtol=0,atol=0)

    def test_cfg_order_scene_isolation_and_different_view_queries(self):
        layer=InteractionLayer(32,16,4)
        layer.instance_gate.data.fill_(.6);layer.interaction_gate.data.fill_(.4)
        c=condition(batch=2,views=3,cfg=True);h=torch.randn(12,9,32)
        output=layer(h,h,c)
        torch.testing.assert_close(output[:6],h[:6],rtol=0,atol=0)
        self.assertGreater(float((output[6:]-h[6:]).abs().max()),1e-4)
        self.assertFalse(torch.allclose(output[6]-h[6],output[7]-h[7]))
        d=copy.deepcopy(c);d.instances[0]+=3;d.visual[0]+=2
        other=layer(h,h,d)
        torch.testing.assert_close(other[9:],output[9:])
        torch.testing.assert_close(other[:6],output[:6])

    def test_condition_dropout_disables_both_paths(self):
        layer=InteractionLayer(32,16,4)
        layer.instance_gate.data.fill_(.5);layer.interaction_gate.data.fill_(.5)
        c=condition();c.enabled=torch.zeros(1,dtype=torch.bool)
        h=torch.randn(2,9,32)
        torch.testing.assert_close(layer(h,h,c),h,rtol=0,atol=0)

    def test_interaction_query_is_parallel_and_independent_of_instance_output(self):
        layer=InteractionLayer(32,16,4)
        layer.instance_gate.data.fill_(.6);layer.interaction_gate.data.fill_(.7)
        c=condition();h=torch.randn(2,9,32);base=torch.randn_like(h)
        seen=[]
        hook=layer.interaction_reader.register_forward_pre_hook(lambda _,args:seen.append(args[0].clone()))
        both=layer(h,base,c)
        only_a=layer(h,base,c,use_interaction=False)
        only_r=layer(h,base,c,use_instances=False)
        hook.remove()
        torch.testing.assert_close(both-base,(only_a-base)+(only_r-base),rtol=1e-5,atol=1e-6)
        for actual in seen:torch.testing.assert_close(actual,h,rtol=0,atol=0)

    def test_swapping_A_B_preserves_output_without_identity_embeddings(self):
        layer=InteractionLayer(32,16,4)
        layer.instance_gate.data.fill_(.6)
        c=condition();c.instance_mask[:,0,3:]=False
        swapped=copy.deepcopy(c)
        swapped.instances=c.instances.flip(1);swapped.instance_mask=c.instance_mask.flip(1)
        h=torch.randn(2,9,32)
        torch.testing.assert_close(layer(h,h,c),layer(h,h,swapped))
        self.assertFalse(any(any(word in n for word in ('embedding','router','joint','position','text'))
                             for n,_ in layer.instance_reader.named_parameters()))

    def test_spiral_uses_source_cells_and_one_softmax_over_both_regions(self):
        reader = InteractionLayer(64,64,1).interaction_reader
        query, visual = torch.randn(1,9,64), torch.randn(1,5,64)
        indices = torch.tensor([[0,4,3,4,8]])  # two different descriptions of cell 4
        valid = torch.ones_like(indices, dtype=torch.bool)
        def read(ref, cells):
            return reader(query, ref, valid, source_indices=cells, grid_side=3)
        q = reader.heads_of(reader.to_q(query))
        k = reader.heads_of(reader.to_k(visual))
        q, k = rotate_interaction_qk(q, k, indices, 3)
        weights = (q @ k.transpose(-1,-2) / 8).softmax(-1)
        expected = reader.to_out((weights @ reader.heads_of(reader.to_v(visual))).squeeze(1))
        output = read(visual, indices)
        torch.testing.assert_close(output, expected)
        order = torch.tensor([2,3,4,0,1])
        torch.testing.assert_close(output, read(visual[:,order], indices[:,order]))
        self.assertFalse(torch.allclose(output, read(visual, indices[:,order])))
        output.square().mean().backward()
        self.assertGreater(reader.to_k.weight.grad.abs().sum().item(), 0)

    def test_relevance_softmax_is_over_target_positions_and_chunking_is_exact(self):
        q=torch.randn(2,2,3,4,requires_grad=True)
        k=torch.randn(2,2,7,4,requires_grad=True)
        mask=torch.tensor([[1,1,0,1,0,0,1],[0,0,0,0,0,0,0]],dtype=torch.bool)
        probabilities=(k@q.transpose(-1,-2)/math.sqrt(4)).softmax(-1)
        expected=(probabilities*mask[:,None,:,None]).sum(2).mean(1)/mask.sum(-1).clamp_min(1)[:,None]
        actual=instance_relevance(q,k,mask,chunk_size=2)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(actual.sum(-1),torch.tensor([1.,0.]))
        expected_grads=torch.autograd.grad(expected.square().sum(),(q,k),retain_graph=True)
        actual_grads=torch.autograd.grad(actual.square().sum(),(q,k))
        for a,b in zip(actual_grads,expected_grads):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)


@unittest.skipIf(OfficialProcessor is None,'Requires the official MV-Adapter checkout in PYTHONPATH')
class AdapterTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(7)

    def test_zero_gates_preserve_block_and_loaded_ref_initialization(self):
        unet=make_unet();original=copy.deepcopy(unet.block).eval();unet.eval()
        install_adapter(unet)
        h=torch.randn(2,9,32);text=torch.randn(2,4,24)
        torch.testing.assert_close(run(unet.block,h,text,condition()),run(original,h,text),rtol=0,atol=0)
        self.assertTrue(all(not p.requires_grad for n,p in unet.named_parameters() if '.relate_adapter.' not in n))
        source=unet.block.attn1.processor
        adapter=unet.block.relate_adapter
        for reader in (adapter.instance_reader,adapter.interaction_reader):
            torch.testing.assert_close(reader.to_q.weight,source.to_q_ref.weight,rtol=0,atol=0)
            torch.testing.assert_close(reader.to_out.weight,source.to_out_ref[0].weight,rtol=0,atol=0)
            self.assertNotEqual(reader.to_q.weight.data_ptr(),source.to_q_ref.weight.data_ptr())
        self.assertEqual(adapter.instance_reader.heads,unet.block.attn1.heads)

    def test_gradients_open_then_reach_readers_and_matching_without_changing_base(self):
        unet=make_unet();install_adapter(unet)
        frozen={n:p.detach().clone() for n,p in unet.named_parameters() if not p.requires_grad}
        optimizer=torch.optim.AdamW(adapter_parameters(unet),lr=.01)
        h=torch.randn(2,9,32);text=torch.randn(2,4,24);c=condition()
        for step in range(3):
            optimizer.zero_grad()
            run(unet.block,h,text,c).square().mean().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in adapter_parameters(unet)))
            if step==0:
                self.assertGreater(unet.block.relate_adapter.instance_gate.grad.abs().item(),0)
                self.assertGreater(unet.block.relate_adapter.interaction_gate.grad.abs().item(),0)
            optimizer.step()
        adapter=unet.block.relate_adapter
        for p in (adapter.instance_reader.to_q.weight,adapter.interaction_reader.to_q.weight,
                  adapter.match_q.weight,adapter.match_k.weight):
            self.assertGreater(float(p.grad.abs().sum()),0)
        for n,p in unet.named_parameters():
            if n in frozen:torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'adapter.pt';save_adapter(unet,path,{'camera_frame':'source'})
            before=[p.clone() for p in adapter_parameters(unet)]
            for p in adapter_parameters(unet):p.data.zero_()
            load_adapter(unet,path,camera_frame='source')
            for a,b in zip(before,adapter_parameters(unet)):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_source_extraction_bypasses_new_paths_and_preserves_cache(self):
        unet=make_unet();install_adapter(unet)
        block=unet.block;block.relate_adapter.instance_gate.data.fill_(1)
        block.relate_adapter.interaction_gate.data.fill_(1)
        h=torch.randn(1,9,32);text=torch.randn(1,4,24);cache={}
        actual=run(block,h,text,condition(),cache_hidden_states=cache)
        torch.testing.assert_close(actual,run(block,h,text),rtol=0,atol=0)
        torch.testing.assert_close(cache['block.attn1.processor'],block.norm1(h))

    def test_bad_camera_and_old_architecture_fail_before_changing_weights(self):
        unet=make_unet();install_adapter(unet)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'adapter.pt';save_adapter(unet,path,{'camera_frame':'asset'})
            for p in adapter_parameters(unet):p.data.add_(1)
            before=[p.clone() for p in adapter_parameters(unet)]
            with self.assertRaisesRegex(ValueError,'camera frame'):load_adapter(unet,path,camera_frame='source')
            value=torch.load(path,weights_only=True);value['format']='relatemv-iara-interaction-ref-crops-v2'
            torch.save(value,path)
            with self.assertRaisesRegex(ValueError,'format/config'):load_adapter(unet,path)
            for old,new in zip(before,adapter_parameters(unet)):torch.testing.assert_close(old,new,atol=0,rtol=0)

    def test_checkpoint_recomputation_matches_normal_gradients(self):
        from torch.utils.checkpoint import checkpoint
        unet=make_unet();install_adapter(unet,match_chunk_size=2)
        unet.block.relate_adapter.instance_gate.data.fill_(.4)
        unet.block.relate_adapter.interaction_gate.data.fill_(.4)
        h=torch.randn(2,9,32,requires_grad=True);text=torch.randn(2,4,24);c=condition()
        def forward(x):return run(unet.block,x,text,c)
        forward(h).square().mean().backward()
        expected={n:p.grad.clone() for n,p in unet.named_parameters() if p.grad is not None}
        unet.zero_grad(set_to_none=True);h.grad=None
        checkpoint(forward,h,use_reentrant=False).square().mean().backward()
        for n,p in unet.named_parameters():
            if n in expected:torch.testing.assert_close(p.grad,expected[n],rtol=1e-5,atol=1e-6)


if __name__=='__main__':unittest.main()
