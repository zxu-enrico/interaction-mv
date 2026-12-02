"""Attach modules at the SDXL block seam without rewriting official MV attention."""
from __future__ import annotations
from pathlib import Path
import types

import torch
from diffusers.models.attention import BasicTransformerBlock, _chunked_feed_forward

from .attention import InteractionLayer
from .spiral_rope import DIRECTIONS, FREQUENCY_SCALE, THETA
from .checkpointing import validate_camera_frame

FORMAT = 'relatemv-iara-interaction-spiral-v3'


def _forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None,
             encoder_attention_mask=None, timestep=None, cross_attention_kwargs=None,
             class_labels=None, added_cond_kwargs=None):
    kwargs = dict(cross_attention_kwargs or {})
    conditions = kwargs.pop('relate_conditions',None)
    ablation = kwargs.pop('relate_ablation',{})
    if conditions is None or kwargs.get('cache_hidden_states') is not None:
        # Reference extraction and ordinary inference go through the original block verbatim.
        return self._relate_original_forward(hidden_states,attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,encoder_attention_mask=encoder_attention_mask,
            timestep=timestep,cross_attention_kwargs=kwargs,class_labels=class_labels,added_cond_kwargs=added_cond_kwargs)
    key = self._relate_cache_key
    if key not in conditions:
        raise KeyError(f'Missing reference conditions for {key}')
    if kwargs.get('gligen') is not None:
        raise ValueError('Combining GLIGEN with this adapter is unsupported')
    normalized = self.norm1(hidden_states)
    # Official processor executes unchanged Self/MV/whole-image Ref branches in parallel.
    delta = self.attn1(normalized,attention_mask=attention_mask,**kwargs)
    hidden_states = hidden_states + delta
    hidden_states = self.relate_adapter(normalized,hidden_states,conditions[key],
        use_instances=ablation.get('instances',True),use_interaction=ablation.get('interaction',True))
    if self.attn2 is not None:
        hidden_states = self.attn2(self.norm2(hidden_states),encoder_hidden_states=encoder_hidden_states,
                                  attention_mask=encoder_attention_mask,**kwargs) + hidden_states
    normalized = self.norm3(hidden_states)
    delta = (self.ff(normalized) if self._chunk_size is None else
             _chunked_feed_forward(self.ff,normalized,self._chunk_dim,self._chunk_size))
    return hidden_states + delta


def install_adapter(unet, *, match_chunk_size=128):
    """Freeze the complete old UNet. Preserve its module names and processor keys.

    Intentionally supports only ordinary SDXL layer-norm transformer blocks.
    Unsupported block variants fail explicitly rather than silently changing semantics.
    """
    blocks = [(name,m) for name,m in unet.named_modules()
              if isinstance(m,BasicTransformerBlock)
              and getattr(m.attn1.processor,'use_ref',False)]
    if not blocks:
        raise ValueError('Install and load the MV-Adapter Ref-Attn before this extension')
    for name,block in blocks:
        if hasattr(block,'relate_adapter'):
            raise ValueError(f'Already installed: {name}')
        if (block.norm_type != 'layer_norm' or block.only_cross_attention or block.pos_embed is not None
                or getattr(block,'double_self_attention',False)):
            raise ValueError(f'Unsupported transformer variant: {name}')
        if block.attn1.residual_connection or block.attn1.rescale_output_factor != 1:
            raise ValueError('Unexpected attention residual convention')
        if block.attn1.group_norm is not None or block.attn1.spatial_norm is not None:
            raise ValueError('Unsupported extra normalization before reference projections')
        processor=block.attn1.processor
        if any(not hasattr(processor,key) for key in ('to_q_ref','to_k_ref','to_v_ref','to_out_ref')):
            raise ValueError(f'Missing original reference projections: {name}')
    unet.requires_grad_(False)
    for name,block in blocks:
        processor=block.attn1.processor
        dim,inner_dim=processor.to_q_ref.in_features,processor.to_q_ref.out_features
        adapter=InteractionLayer(dim,inner_dim,block.attn1.heads,match_chunk_size)
        adapter.copy_reference(processor)
        adapter.to(device=block.attn1.to_q.weight.device)
        block.add_module('relate_adapter',adapter)
        block._relate_cache_key = getattr(block.attn1.processor,'name',None) or name+'.attn1.processor'
        block._relate_original_forward = block.forward
        block.forward = types.MethodType(_forward,block)
    unet._relate_config = dict(architecture=FORMAT,match_chunk_size=match_chunk_size,
        reference_initialization='copy-loaded-mvadapter-ref', roi_tokens='all-touched-native-cells-per-region',
        region_image='full-canvas-gray-0.5', interaction_position='spiral-rope-qk-native-grid',
        spiral_directions=DIRECTIONS, spiral_theta=THETA, spiral_frequency_scale=FREQUENCY_SCALE,
        scene_caption='original-asset', local_captions='gpt-6-sol-high',
        instance_ids=False,interaction_spatial_gate=False)
    return {name:block._relate_cache_key for name,block in blocks}


def adapter_parameters(unet):
    return [p for name,p in unet.named_parameters() if '.relate_adapter.' in name and p.requires_grad]


def adapter_state_dict(unet):
    return {k:v.detach().cpu() for k,v in unet.state_dict().items() if '.relate_adapter.' in k}


def save_adapter(unet, path, metadata=None):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(dict(format=FORMAT,config=unet._relate_config,metadata=metadata or {},state_dict=adapter_state_dict(unet)),temporary)
    temporary.replace(path)


def load_adapter(unet, path, *, camera_frame=None):
    value = torch.load(path,map_location='cpu',weights_only=True)
    if value.get('format') != FORMAT or value['config'] != unet._relate_config:
        raise ValueError(f"Adapter format/config mismatch: checkpoint {value.get('format')!r}, "
                         f"expected {FORMAT!r} with the current grid and attention settings")
    if camera_frame is not None:validate_camera_frame(value['metadata'],camera_frame)
    expected = adapter_state_dict(unet)
    if set(expected) != set(value['state_dict']):
        raise ValueError('Adapter layer/key mismatch')
    for key,tensor in value['state_dict'].items():
        if tensor.shape != expected[key].shape:
            raise ValueError(f'Adapter tensor shape mismatch: {key}')
    unet.load_state_dict(value['state_dict'],strict=False)
    return value['metadata']
