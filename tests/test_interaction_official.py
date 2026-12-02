"""Use the real installed MV-Adapter processor when available; never download models."""
import copy
import unittest
import torch
from diffusers.models.attention import BasicTransformerBlock
from relatemv.interaction.integration import install_adapter
from relatemv.interaction.conditioning import make_layer_conditions

try:
    from mvadapter.models.attention_processor import DecoupledMVRowSelfAttnProcessor2_0
except ImportError:
    DecoupledMVRowSelfAttnProcessor2_0=None


@unittest.skipIf(DecoupledMVRowSelfAttnProcessor2_0 is None,'Requires the installed official MV-Adapter checkout')
class OfficialProcessorTests(unittest.TestCase):
    def test_real_mv_and_ref_processor_cache_and_zero_gate_parity(self):
        torch.manual_seed(9);torch.set_num_threads(2)
        block=BasicTransformerBlock(32,4,8,cross_attention_dim=24).eval()
        block.attn1.set_processor(DecoupledMVRowSelfAttnProcessor2_0(32,32,num_views=2,
            name='block.attn1.processor',use_mv=True,use_ref=True))
        baseline=copy.deepcopy(block)
        unet=torch.nn.Module();unet.block=block
        install_adapter(unet)
        source=torch.randn(3,16,32);source_text=torch.randn(3,5,24)
        cache={}
        block(source,encoder_hidden_states=source_text,cross_attention_kwargs={
            'cache_hidden_states':cache,'use_mv':False,'use_ref':False})
        self.assertEqual(set(cache),{'block.attn1.processor'})
        self.assertEqual(tuple(cache['block.attn1.processor'].shape),(3,16,32))
        global_cache={k:v[:1] for k,v in cache.items()};instance_cache={k:v[1:] for k,v in cache.items()}
        regions={k:(torch.randn_like(v),torch.ones(v.shape[:2],dtype=torch.bool),torch.arange(v.shape[1])[None])
                 for k,v in global_cache.items()}
        conditions=make_layer_conditions(global_cache,instance_cache,torch.ones(1,2,1,8,8),regions,2)
        refs={k:v.repeat_interleave(2,0) for k,v in global_cache.items()}
        target=torch.randn(2,16,32);text=torch.randn(2,5,24)
        old=baseline(target,encoder_hidden_states=text,cross_attention_kwargs={'ref_hidden_states':refs,'num_views':2})
        new=block(target,encoder_hidden_states=text,cross_attention_kwargs={
            'ref_hidden_states':refs,'num_views':2,'relate_conditions':conditions})
        torch.testing.assert_close(old,new,rtol=0,atol=0)
        block.relate_adapter.instance_gate.data.fill_(.2)
        block.relate_adapter.interaction_gate.data.fill_(.2)
        changed=block(target,encoder_hidden_states=text,cross_attention_kwargs={
            'ref_hidden_states':refs,'num_views':2,'relate_conditions':conditions})
        self.assertGreater(float((changed-new).abs().max()),.0001)

    def test_real_unet_checkpointed_backward_keeps_base_frozen(self):
        from diffusers import UNet2DConditionModel
        torch.manual_seed(11);torch.set_num_threads(2)
        unet=UNet2DConditionModel(sample_size=8,in_channels=4,out_channels=4,
            down_block_types=('CrossAttnDownBlock2D','CrossAttnDownBlock2D'),
            up_block_types=('CrossAttnUpBlock2D','CrossAttnUpBlock2D'),
            block_out_channels=(32,64),layers_per_block=1,cross_attention_dim=24,
            attention_head_dim=4,norm_num_groups=8)
        for name,block in unet.named_modules():
            if isinstance(block,BasicTransformerBlock):
                block.attn1.set_processor(DecoupledMVRowSelfAttnProcessor2_0(
                    block.attn1.to_q.in_features,block.attn1.to_q.out_features,num_views=2,
                    name=name+'.attn1.processor',use_mv=True,use_ref=True))
        install_adapter(unet,match_chunk_size=8)
        unet.eval();cache={}
        with torch.no_grad():
            unet(torch.randn(3,4,8,8),torch.zeros(3,dtype=torch.long),encoder_hidden_states=torch.randn(3,5,24),
                cross_attention_kwargs={'cache_hidden_states':cache,'use_mv':False,'use_ref':False})
        global_cache={k:v[:1] for k,v in cache.items()};instance_cache={k:v[1:] for k,v in cache.items()}
        regions={k:(torch.randn_like(v),torch.ones(v.shape[:2],dtype=torch.bool),torch.arange(v.shape[1])[None])
                 for k,v in global_cache.items()}
        conditions=make_layer_conditions(global_cache,instance_cache,torch.ones(1,2,1,8,8),regions,2)
        kwargs={'ref_hidden_states':{k:v.repeat_interleave(2,0) for k,v in global_cache.items()},
                'num_views':2,'relate_conditions':conditions}
        unet.enable_gradient_checkpointing();unet.train()
        optimizer=torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad],lr=.01)
        frozen={n:p.clone() for n,p in unet.named_parameters() if not p.requires_grad}
        for _ in range(2):
            optimizer.zero_grad()
            output=unet(torch.randn(2,4,8,8,requires_grad=True),torch.tensor([123,123]),
                        encoder_hidden_states=torch.randn(2,5,24),cross_attention_kwargs=kwargs).sample
            output.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in unet.parameters() if p.grad is not None))
            optimizer.step()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for n,p in unet.named_parameters() if 'interaction_reader.to_q' in n))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for n,p in unet.named_parameters() if 'match_q' in n))
        for n,p in unet.named_parameters():
            if n in frozen:torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
