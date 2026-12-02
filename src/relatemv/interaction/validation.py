"""Reproducible validation monitors; diffusion error is not a contact-quality metric."""
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .inference import generate


def scene_mean(records, key='loss'):
    groups=defaultdict(list)
    for row in records:
        value=float(row[key])
        if not math.isfinite(value):raise FloatingPointError('Nonfinite validation metric')
        groups[row['scene_id']].append(value)
    if not groups:raise ValueError('Empty validation set')
    return sum(sum(values)/len(values) for values in groups.values())/len(groups)


def cohort_metrics(records):
    cohorts=defaultdict(list)
    for row in records:cohorts[row.get('evaluation_cohort','unseen_scene')].append(row)
    return {cohort:dict(loss=scene_mean(items),samples=len(items),scenes=len({r['scene_id'] for r in items}))
            for cohort,items in cohorts.items()}


def atomic_link(source, target):
    """Checkpoint files are replaced, never edited in place; best survives last rotation."""
    source,target=Path(source),Path(target)
    temporary=target.with_suffix(target.suffix+'.linktmp')
    if temporary.exists():raise FileExistsError(temporary)
    os.link(source,temporary)
    temporary.replace(target)


def _seed(seed, identifier):
    return int(hashlib.sha256(f'{seed}:{identifier}'.encode()).hexdigest()[:8],16)


def _cuda_devices(runtime):
    if runtime.device.type!='cuda':return []
    return [runtime.device.index if runtime.device.index is not None else torch.cuda.current_device()]


def _new_views(sample):
    return [i for i in range(len(sample['rgb'])) if i!=sample['reference_view_index']]


@torch.no_grad()
def diffusion_validation(runtime,dataset,texts,*,seed=991,timesteps=(250,750),ablation=None):
    """Evaluate fixed latent samples/noise, excluding the observed source view.

    Preserve training RNG and module mode. Average input angles within each scene
    before averaging scenes. Only validation rows may enter this function.
    """
    if any(row['split']!='val' for row in dataset.rows):
        raise ValueError('Checkpoint selection only uses the validation split')
    scheduler=runtime.pipe.scheduler
    if not timesteps or any(t<0 or t>=scheduler.config.num_train_timesteps for t in timesteps):
        raise ValueError('Invalid validation timesteps')
    was_training=runtime.unet.training
    runtime.unet.eval()
    records=[]
    try:
        for index in range(len(dataset)):
            sample=dataset[index]
            with torch.random.fork_rng(devices=_cuda_devices(runtime)):
                torch.manual_seed(_seed(seed,sample['id']))
                prepared=runtime.prepare(sample,texts[sample['id']])
                latents=prepared['target']
                errors=[]
                for t in timesteps:
                    noise=torch.randn_like(latents)
                    ts=torch.full((runtime.num_views,),t,device=runtime.device,dtype=torch.long)
                    noisy=scheduler.add_noise(latents,noise,ts)
                    target=(noise if scheduler.config.prediction_type=='epsilon' else
                            scheduler.get_velocity(latents,noise,ts))
                    prediction=runtime.predict(noisy,ts,prepared,texts[sample['id']],ablation=ablation)
                    per_view=(prediction.float()-target.float()).square().flatten(1).mean(1)
                    errors.append(float(per_view[_new_views(sample)].mean()))
                records.append(dict(id=sample['id'],scene_id=sample['scene_id'],loss=sum(errors)/len(errors),
                    evaluation_cohort=dataset.rows[index].get('evaluation_cohort','unseen_scene')))
                del prepared,latents,noise,noisy,target,prediction
    finally:
        runtime.unet.train(was_training)
    return dict(loss=scene_mean(records),samples=len(records),scenes=len({r['scene_id'] for r in records}),
                seed=seed,timesteps=list(timesteps),excludes_reference_view=True,per_sample=records,by_cohort=cohort_metrics(records),
                metric='scene-macro fixed-noise diffusion MSE; not a contact/interaction score')


def _pil(tensor):
    return Image.fromarray((tensor.permute(1,2,0).numpy().clip(0,1)*255).round().astype(np.uint8))


@torch.no_grad()
def validation_previews(runtime,dataset,texts,ids,output,step,*,seed=123,steps=30,guidance=3,ablation=None):
    indices={row['id']:i for i,row in enumerate(dataset.rows)}
    if any(identifier not in indices for identifier in ids):raise ValueError('Unknown validation preview id')
    was_training=runtime.unet.training
    records=[]
    try:
        for identifier in ids:
            sample=dataset[indices[identifier]]
            folder=Path(output)/identifier
            label='base' if step==0 else f'step_{step:06d}'
            destination=folder/label
            destination.mkdir(parents=True,exist_ok=False)
            with torch.random.fork_rng(devices=_cuda_devices(runtime)):
                images=generate(runtime,sample,texts[identifier],steps,guidance,seed,ablation)
            reference=_pil(sample['reference'])
            truth=[_pil(t) for t in sample['rgb']]
            if step==0:
                reference.save(folder/'reference.png')
                (folder/'ground_truth').mkdir()
                for i,im in enumerate(truth):im.save(folder/'ground_truth'/f'{i:03d}.png')
            for i,im in enumerate(images):im.save(destination/f'{i:03d}.png')
            rows=[('target',truth)]
            if step!=0:
                base=[]
                for i in range(runtime.num_views):
                    with Image.open(folder/'base'/f'{i:03d}.png') as im:base.append(im.convert('RGB'))
                rows.append(('base',base))
            rows.append((label,images))
            canvas=Image.new('RGB',((runtime.num_views+1)*192,len(rows)*216),'white')
            draw=ImageDraw.Draw(canvas)
            angle_key = 'target_asset_angles' if getattr(dataset, 'uses_selected_references', False) else 'target_angles'
            angles = sample.get(angle_key, list(range(runtime.num_views)))
            for y,(name,views) in enumerate(rows):
                for x,im in enumerate([reference]+views):
                    canvas.paste(im.resize((192,192)),(x*192,y*216+24))
                    draw.text((x*192+3,y*216+4),f'{name}: '+('source' if x==0 else str(angles[x-1])+' deg'),fill='black')
            canvas.save(folder/f'{label}.jpg',quality=92)
            mse=np.mean([np.mean((np.asarray(images[i],np.float32)/255-
                                 np.asarray(truth[i],np.float32)/255)**2) for i in _new_views(sample)])
            records.append(dict(id=identifier,scene_id=sample['scene_id'],novel_view_rgb_mse=float(mse)))
    finally:
        runtime.unet.train(was_training)
    return dict(step=step,seed=seed,sampling_steps=steps,guidance=guidance,per_sample=records,
                ground_truth_supplied_to_denoiser=False,selection_metric=False)
