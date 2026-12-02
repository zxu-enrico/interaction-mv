"""Frozen MV-Adapter reference extraction and trainable joint denoising runtime."""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
import sys

import torch
from diffusers import AutoencoderKL, DDPMScheduler

from .conditioning import crop_reference_bank, make_layer_conditions
from .integration import install_adapter
from .source import visible_regions


class InteractionRuntime:
    def __init__(self, upstream, models, num_views=6, resolution=768, match_chunk_size=128,
                 device='cuda', dtype=torch.bfloat16):
        sys.path.insert(0,str(Path(upstream).resolve()))
        from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
        from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
        models=Path(models)
        self.device=torch.device(device);self.dtype=dtype
        self.resolution=resolution;self.num_views=num_views
        vae=AutoencoderKL.from_pretrained(models/'sdxl-vae-fp16-fix',torch_dtype=dtype,local_files_only=True)
        pipe=MVAdapterI2MVSDXLPipeline.from_pretrained(models/'sdxl-base',vae=vae,torch_dtype=dtype,local_files_only=True)
        pipe.init_custom_adapter(num_views=num_views)
        pipe.load_custom_adapter(str(models/'mv-adapter'),weight_name='mvadapter_i2mv_sdxl.safetensors')
        pipe.scheduler=ShiftSNRScheduler.from_scheduler(pipe.scheduler,shift_mode='interpolated',shift_scale=8.0,
                                                       scheduler_class=DDPMScheduler)
        pipe.enable_vae_slicing()
        for module in (pipe.vae,pipe.unet,pipe.text_encoder,pipe.text_encoder_2,pipe.cond_encoder):
            module.requires_grad_(False).eval()
        self.pipe=pipe
        self.match_chunk_size=match_chunk_size
        self.installed=False

    @property
    def unet(self):return self.pipe.unet

    def autocast(self):
        return torch.autocast('cuda',dtype=self.dtype) if self.device.type=='cuda' else nullcontext()

    @torch.no_grad()
    def encode_texts(self,dataset,batch_size=1):
        """Use SDXL's own text path; no auxiliary text bank in interaction attention."""
        pipe=self.pipe
        pipe.text_encoder.to(self.device);pipe.text_encoder_2.to(self.device)
        if batch_size<1:raise ValueError('Text batch size must be positive')
        outputs={}
        def encode(strings):
            hidden,_,pooled,_=pipe.encode_prompt(strings,device=self.device,num_images_per_prompt=1,
                                                 do_classifier_free_guidance=False)
            return hidden.detach().cpu(), pooled.detach().cpu()
        empty, empty_pooled = encode([''])
        for start in range(0,len(dataset.rows),batch_size):
            batch=dataset.rows[start:start+batch_size]
            strings=[]
            for row in batch:
                entry=row['source_condition']
                strings.append([entry['original_caption'], *entry['instance_prompts'],
                                *(region['description'] for region in visible_regions(entry))])
            embeddings, pooled = encode([s for group in strings for s in group])
            offset=0
            for row, group in zip(batch, strings):
                end=offset+len(group)
                outputs[row['id']]=dict(prompts=embeddings[offset:end], pooled=pooled[offset:end],
                    strings=group, source_sha256=row['source_condition']['source_sha256'],
                    scene_prompt=group[0], empty=empty, empty_pooled=empty_pooled)
                offset=end
            if start%128==0 or start+len(batch)==len(dataset.rows):
                import json
                print(json.dumps({'stage':'text_encoding','completed':start+len(batch),'total':len(dataset.rows)}),flush=True)
        pipe.text_encoder.to('cpu');pipe.text_encoder_2.to('cpu')
        if self.device.type=='cuda':torch.cuda.empty_cache()
        return outputs

    def activate(self,checkpointing=True):
        if self.installed:raise ValueError('Runtime already activated')
        for module in (self.pipe.unet,self.pipe.vae,self.pipe.cond_encoder):
            module.to(self.device,dtype=self.dtype)
        self.cache_keys=install_adapter(self.unet,match_chunk_size=self.match_chunk_size)
        if checkpointing:self.unet.enable_gradient_checkpointing()
        self.installed=True

    def _time_ids(self,batch,size=None):
        size=self.resolution if size is None else size
        return torch.tensor([[size,size,0,0,size,size]],
                            device=self.device,dtype=self.dtype).repeat(batch,1)

    @torch.no_grad()
    def encode_images(self,images,sample=False):
        # Slice targets before VAE encoding to bound the encoder workspace.
        result=[]
        for image in images.split(1):
            dist=self.pipe.vae.encode(image.to(self.device,dtype=self.dtype)*2-1).latent_dist
            result.append((dist.sample() if sample else dist.mode())*self.pipe.vae.config.scaling_factor)
        return torch.cat(result)

    def _reference_features(self, images, text, offset):
        count = images.shape[0]
        selection = slice(offset,offset+count)
        cache = {}
        self.unet(self.encode_images(images),torch.zeros(count,device=self.device,dtype=torch.long),
            encoder_hidden_states=text['prompts'][selection].to(self.device),
            added_cond_kwargs={'text_embeds':text['pooled'][selection].to(self.device),
                               'time_ids':self._time_ids(count,images.shape[-1])},
            cross_attention_kwargs={'cache_hidden_states':cache,'use_mv':False,'use_ref':False},return_dict=False)
        wanted=set(self.cache_keys.values())
        if not wanted.issubset(cache):
            raise RuntimeError('Official reference cache is missing installed adapter layers')
        return {key:cache[key].detach() for key in wanted}

    def prepare(self,sample,text,*,cfg=False,condition_enabled=True,encode_targets=True):
        """Batch size one scene; targets are joint V-view batches, never independent denoisers."""
        self.unet.eval()
        with torch.no_grad(),self.autocast():
            prompts=[sample['prompt'], *sample['instance_prompts'], *sample['region_prompts']]
            if text['source_sha256'] != sample['source_sha256'] or text['strings'] != prompts:
                raise ValueError('Text cache and reference image/region captions differ')
            crops, cores, boxes = sample['region_crops'], sample['region_cores'], sample['boxes']
            if len(crops)!=len(prompts)-3 or cores.shape!=boxes.shape or boxes.shape!=(len(crops),4):
                raise ValueError('Expected one crop, core, source box and prompt per region')
            source=torch.cat([sample['reference'][None],sample['instances']],0)
            cache=self._reference_features(source,text,0)
            whole={k:v[:1] for k,v in cache.items()}
            instances={k:v[1:] for k,v in cache.items()}
            crop_tokens={k:[] for k in whole}
            crop_positions={k:[] for k in whole}
            if condition_enabled:
                for index, crop in enumerate(crops):
                    local=self._reference_features(crop[None],text,index+3)
                    for k, features in local.items():
                        tokens, positions=crop_reference_bank(features,cores[index:index+1],boxes[index:index+1])
                        crop_tokens[k].append(tokens)
                        crop_positions[k].append(positions)
                    del local, features
            region_banks={}
            for k, features in whole.items():
                tokens=torch.cat(crop_tokens[k],1) if crop_tokens[k] else features[:,:0]
                positions=(torch.cat(crop_positions[k],1) if crop_positions[k]
                           else features.new_empty((1,0,6),dtype=torch.float32))
                region_banks[k]=(tokens,torch.ones(tokens.shape[:2],device=tokens.device,dtype=torch.bool),positions)
            cond=make_layer_conditions(whole,instances,sample['masks'][None].to(self.device),
                region_banks,self.num_views,cfg=cfg,enabled=torch.tensor([condition_enabled],device=self.device))
            references={k:v.repeat_interleave(self.num_views,0) for k,v in whole.items()}
            if not condition_enabled:references={k:torch.zeros_like(v) for k,v in references.items()}
            if cfg:references={k:torch.cat([torch.zeros_like(v),v]) for k,v in references.items()}
            controls=sample['controls'].to(self.device,dtype=self.dtype)
            if cfg:controls=torch.cat([controls,controls])
            camera_features=self.pipe.cond_encoder(controls)
            target=self.encode_images(sample['rgb'],sample=True) if encode_targets else None
        return dict(conditions=cond,references=references,camera_features=camera_features,target=target)

    def predict(self,noisy,timesteps,prepared,text,*,ablation=None,cfg=False,unconditional=False):
        if unconditional:
            prompts=text['empty'].to(self.device).repeat_interleave(self.num_views,0)
            pooled=text['empty_pooled'].to(self.device).repeat_interleave(self.num_views,0)
        else:
            prompts=text['prompts'][:1].to(self.device).repeat_interleave(self.num_views,0)
            pooled=text['pooled'][:1].to(self.device).repeat_interleave(self.num_views,0)
        if cfg:
            prompts=torch.cat([text['empty'].to(self.device).repeat_interleave(self.num_views,0),prompts])
            pooled=torch.cat([text['empty_pooled'].to(self.device).repeat_interleave(self.num_views,0),pooled])
        with self.autocast():
            return self.unet(noisy,timesteps,encoder_hidden_states=prompts,
                added_cond_kwargs={'text_embeds':pooled,'time_ids':self._time_ids(noisy.shape[0])},
                down_intrablock_additional_residuals=[v.clone() for v in prepared['camera_features']],
                cross_attention_kwargs={'ref_hidden_states':prepared['references'],'num_views':self.num_views,
                    'relate_conditions':prepared['conditions'],'relate_ablation':ablation or {}}).sample
