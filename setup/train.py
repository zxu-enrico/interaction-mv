"""Train IARA and parallel visual Interaction Ref-Attn; freeze the MV-Adapter base."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import hashlib
import importlib.metadata
import inspect
import math
from pathlib import Path
import random
import resource
import time

import torch
import torch.nn.functional as F

from relatemv.interaction.data import InteractionDataset, SelectedInteractionDataset
from relatemv.interaction.integration import FORMAT,adapter_parameters,load_adapter,save_adapter
from relatemv.interaction.runtime import InteractionRuntime
from relatemv.interaction.source import bind_source_conditions
from relatemv.interaction.validation import atomic_link,diffusion_validation,validation_previews
from relatemv.interaction.split_protocol import validate_checkpoint_holdout
from relatemv.interaction.checkpointing import checkpoint_steps
from relatemv.interaction.continuation import save_training_state,read_training_state,restore_training_state,validate_resume_config


def save_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--upstream',default='/u/zxu44/zishuo/MV-Adapter')
    p.add_argument('--models',default='/u/zxu44/zishuo/models')
    p.add_argument('--steps',type=int,default=20);p.add_argument('--limit',type=int,default=12)
    p.add_argument('--resolution',type=int,default=768);p.add_argument('--views',type=int,default=6)
    p.add_argument('--camera-frame',choices=['asset','source'],default='source')
    p.add_argument('--dataset-format',choices=['selected','legacy','texverse-front0'],default='selected')
    p.add_argument('--conditioning-data',type=Path,help='Data root containing original captions and paired GPT-6-SOL reference annotations')
    p.add_argument('--mask-root',type=Path,help='New A/B mask collection, organized as dataset/uid/selected_view_id')
    p.add_argument('--validation-limit',type=int,default=0)
    p.add_argument('--text-batch-size',type=int,default=1)
    p.add_argument('--match-chunk-size',type=int,default=128);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--accumulation',type=int,default=1);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--save-optimizer',action='store_true')
    p.add_argument('--stop-step',type=int,help='End this allocation at a retained checkpoint, keeping full continuation state')
    p.add_argument('--resume-training',type=Path,help='Continue the same run including Adam, RNG, data order and global step')
    p.add_argument('--save-final-continuation',action='store_true',help='Keep full continuation state when the final optimizer step is reached')
    p.add_argument('--consume-resume-state',action='store_true',help='Remove the temporary optimizer state after the first successful resumed update')
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--warmup-steps',type=int,default=0)
    p.add_argument('--validation-every',type=int,default=0)
    p.add_argument('--save-steps',type=int,nargs='+',help='Retain only these optimizer steps; must include final step')
    p.add_argument('--preview-ids',type=Path)
    p.add_argument('--preview-steps',type=int,nargs='+',help='Render previews only at these validation steps')
    p.add_argument('--validation-seed',type=int,default=991)
    p.add_argument('--sampling-steps',type=int,default=30)
    p.add_argument('--max-seconds',type=float,default=0)
    p.add_argument('--disable-instances',action='store_true');p.add_argument('--disable-interaction',action='store_true')
    args=p.parse_args()
    if args.steps<1 or args.accumulation<1 or not 0<=args.dropout<1:raise ValueError('Invalid training settings')
    if args.validation_every<0 or args.warmup_steps<0:raise ValueError('Invalid monitoring interval')
    save_steps=checkpoint_steps(args.steps,args.validation_every,args.save_steps)
    stop_step=args.steps if args.stop_step is None else args.stop_step
    if stop_step not in save_steps:raise ValueError('Stop step must be a retained checkpoint')
    if args.resume_training and args.checkpoint:raise ValueError('Choose full continuation or weights-only initialization')
    if (args.stop_step or args.resume_training) and args.save_optimizer:raise ValueError('Continuation already manages optimizer state')
    if args.consume_resume_state and not args.resume_training:raise ValueError('No continuation file to consume')
    if args.resume_training and (args.resume_training.resolve().parent!=args.output.resolve()
                                 or not (args.output/'config.json').is_file()):
        raise ValueError('Continue in the original run directory')
    validation_steps=({0,args.steps}|set(range(args.validation_every,args.steps+1,args.validation_every))|set(save_steps)
                      if args.validation_every else set())
    if args.preview_steps is not None and not set(args.preview_steps).issubset(validation_steps):
        raise ValueError('Preview steps must be validation steps')
    if args.preview_ids and args.preview_steps and 0 not in args.preview_steps:
        raise ValueError('Include preview step zero to save the unchanged base for comparison')
    if not args.resume_training and args.output.exists() and any(args.output.iterdir()):raise FileExistsError('Choose an empty run directory')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);random.seed(args.seed);torch.set_num_threads(8)
    if not torch.cuda.is_available():raise RuntimeError('Train on an allocated GPU, not the login node')
    dataset_class=SelectedInteractionDataset if args.dataset_format=='selected' else InteractionDataset
    if args.dataset_format=='texverse-front0':
        from relatemv.interaction.texverse import TexVerseInteractionDataset
        dataset_class=TexVerseInteractionDataset
    def load_split(split, limit):
        dataset=dataset_class(args.data,split,args.resolution,args.views,camera_frame=args.camera_frame,use_gpt=True)
        return bind_source_conditions(dataset,args.conditioning_data,mask_root=args.mask_root,limit=limit,
            default_dataset='TexVerse' if args.dataset_format=='texverse-front0' else None)
    dataset=load_split('train', args.limit)
    print(json.dumps({'stage':'load','samples':len(dataset),'missing_annotations':dataset.skipped_missing_annotations}),flush=True)
    runtime=InteractionRuntime(args.upstream,args.models,args.views,args.resolution,args.match_chunk_size)
    text_cache=runtime.encode_texts(dataset,batch_size=args.text_batch_size)
    validation=None;validation_texts={};preview_ids=[]
    if args.validation_every:
        validation=load_split('val',args.validation_limit)
        validate_checkpoint_holdout(validation.rows,dict(scenes=[r['scene_id'] for r in dataset.rows],
                                                        sample_ids=[r['id'] for r in dataset.rows]))
        validation_texts=runtime.encode_texts(validation,batch_size=args.text_batch_size)
        if args.preview_ids:preview_ids=json.loads(args.preview_ids.read_text(encoding='utf-8'))
        if any(i not in validation_texts for i in preview_ids):raise ValueError('Preview is not a validation sample')
    runtime.activate(checkpointing=True)
    if args.checkpoint:load_adapter(runtime.unet,args.checkpoint,camera_frame=args.camera_frame)
    params=adapter_parameters(runtime.unet)
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,foreach=False)
    trainable=sum(p.numel() for p in params)
    frozen=sum(p.numel() for p in runtime.unet.parameters() if not p.requires_grad)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(architecture=FORMAT,trainable_parameters=trainable,frozen_unet_parameters=frozen,
        scenes=sorted({r['scene_id'] for r in dataset.rows}),sample_ids=[r['id'] for r in dataset.rows],
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),started_utc=datetime.now(timezone.utc).isoformat(),
        camera_encoding=(f'calibrated orthographic target poses in {args.camera_frame} frame, selected source from review' if args.dataset_format=='selected' else f'calibrated TexVerse direction + unit position; source0; targets [0,90,180,270,45,315]; target0 predicted and supervised' if args.dataset_format=='texverse-front0' else f'official orthographic direction + unit position; {args.camera_frame} frame; six 60-degree views'
                         if args.views==6 else 'legacy perspective rays; source-relative yaw'),
        retained_checkpoint_steps=list(save_steps),
        supervision='synthetic, geometry not certified; exploratory training',
        resume_semantics='--checkpoint is weights only; --resume-training restores Adam/RNG/order/global step without repeating warmup')
    if args.dataset_format == 'selected':
        config['target_asset_angles'] = list(dataset.target_azimuths)
    config['versions']={name:importlib.metadata.version(name) for name in ('torch','diffusers','transformers')}
    config['source_sha256']={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(inspect.getfile(InteractionRuntime)).resolve().parent.glob('*.py')}
    config['train_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config['manifest_sha256']=hashlib.sha256((args.data/'manifest.jsonl').read_bytes()).hexdigest()
    config['conditioning_sha256']={r['id']:r['conditioning_sha256'] for r in dataset.rows}
    config['split_protocol']=dataset.rows[0].get('split_protocol','scene_disjoint')
    config['annotation_sha256']={r['id']:r['gpt_annotation_sha256'] for r in dataset.rows}
    config['excluded_source_views']=dataset.skipped_excluded_scenes
    if validation is not None:
        config['validation_conditioning_sha256']={r['id']:r['conditioning_sha256'] for r in validation.rows}
        config['validation_ids']=[r['id'] for r in validation.rows]
        config['validation_annotation_sha256']={r['id']:r['gpt_annotation_sha256'] for r in validation.rows}
        config['preview_ids']=preview_ids
        config['checkpoint_selection']='minimum scene-macro fixed-noise validation diffusion MSE among retained checkpoints; not contact quality'
    resume_value=None
    if args.resume_training:
        previous=json.loads((args.output/'config.json').read_text(encoding='utf-8'))
        validate_resume_config(previous,config)
        resume_value=read_training_state(args.resume_training,args.output/'config.json')
        metadata=load_adapter(runtime.unet,args.output/resume_value['checkpoint'],camera_frame=args.camera_frame)
        if metadata['completed_steps']!=resume_value['progress']['completed_micro']//args.accumulation:
            raise ValueError('Weights and optimizer step disagree')
        config=previous  # Preserve the original run and hash referenced by the continuation.
    else:save_json(args.output/'config.json',config)
    print(json.dumps({'stage':'model_ready','trainable':trainable,'frozen':frozen,'parameter_gib_fp32':trainable*4/2**30}),flush=True)
    scheduler=runtime.pipe.scheduler
    ablation={'instances':not args.disable_instances,'interaction':not args.disable_interaction}
    optimizer.zero_grad(set_to_none=True)
    began=time.monotonic();events=[];start_micro=0;previous_seconds=0.;previous_host_peak=0.
    best_loss=math.inf;best_step=None;last_validation_step=None
    saved_steps=[]
    order=list(range(len(dataset)));order_rng=random.Random(args.seed)
    if resume_value is not None:
        progress=resume_value['progress'];start_micro=progress['completed_micro']
        if start_micro%args.accumulation or not 0<start_micro<stop_step*args.accumulation:
            raise ValueError('Invalid continuation boundary')
        events=[json.loads(line) for line in (args.output/'metrics.jsonl').read_text().splitlines() if line]
        if len(events)!=start_micro or events[-1]['microstep']!=start_micro:
            raise ValueError('Existing training log does not end at the continuation boundary')
        order=progress['order']
        if sorted(order)!=list(range(len(dataset))):raise ValueError('Continuation data permutation changed')
        saved_steps=progress['saved_steps'];best_step=progress['best_step']
        best_loss=progress['best_loss'] if progress['best_loss'] is not None else math.inf
        last_validation_step=progress['last_validation_step'];previous_seconds=progress['seconds']
        previous_host_peak=progress['peak_host_rss_gib']
        restore_training_state(resume_value,optimizer,order_rng)
        del resume_value
        save_json(args.output/'continuation.json',dict(from_step=start_micro//args.accumulation,
            optimizer_restored=True,rng_restored=True,data_order_restored=True,gpu=torch.cuda.get_device_name(),
            started_utc=datetime.now(timezone.utc).isoformat(),state_consumed=False))
        print(json.dumps(dict(stage='training_resumed',step=start_micro//args.accumulation,optimizer_restored=True)),flush=True)

    def persist(step):
        path=args.output/(f'checkpoint_{step:06d}.pt' if args.save_steps is not None else 'last.pt')
        if args.save_steps is not None and path.exists():raise FileExistsError(path)
        save_adapter(runtime.unet,path,dict(config,completed_steps=step))
        if path.name!='last.pt':atomic_link(path,args.output/'last.pt')
        saved_steps.append(step)
        print(json.dumps(dict(stage='checkpoint_saved',step=step,path=str(path),bytes=path.stat().st_size)),flush=True)

    def evaluate(step):
        nonlocal best_loss,best_step,last_validation_step
        start=time.monotonic()
        print(json.dumps(dict(stage='validation_start',step=step)),flush=True)
        save_weights=step in save_steps
        if save_weights:persist(step)
        metrics=diffusion_validation(runtime,validation,validation_texts,seed=args.validation_seed,ablation=ablation)
        metrics.update(step=step,seconds=time.monotonic()-start,checkpoint_retained=save_weights,camera_frame=args.camera_frame)
        (args.output/'validation').mkdir(exist_ok=True)
        save_json(args.output/'validation'/f'step_{step:06d}.json',metrics)
        if save_weights and metrics['loss']<best_loss:
            atomic_link(args.output/'last.pt',args.output/'best_loss.pt')
            best_loss=metrics['loss'];best_step=step
            save_json(args.output/'best.json',dict(step=step,validation_loss=best_loss,
                metric=metrics['metric'],note='Candidate checkpoint; interaction quality still needs generated-view review'))
        if preview_ids and (args.preview_steps is None or step in args.preview_steps):
            previews=validation_previews(runtime,validation,validation_texts,preview_ids,args.output/'previews',
                step,seed=args.seed,steps=args.sampling_steps,ablation=ablation)
            save_json(args.output/'validation'/f'previews_{step:06d}.json',previews)
        last_validation_step=step
        print(json.dumps(dict(stage='validation_complete',step=step,loss=metrics['loss'],
            by_cohort=metrics.get('by_cohort',{}),
            best_step=best_step,best_loss=None if best_step is None else best_loss,
            seconds=time.monotonic()-start)),flush=True)

    if validation is not None and not start_micro:evaluate(0)
    for micro in range(start_micro,stop_step*args.accumulation):
        start=time.monotonic()
        if micro%len(dataset)==0:order_rng.shuffle(order)
        sample=dataset[order[micro%len(dataset)]]
        text=text_cache[sample['id']]
        enabled=random.random()>=args.dropout
        # At least the first update must exercise the new paths in a smoke test.
        if micro==0:enabled=True
        torch.cuda.reset_peak_memory_stats()
        prepared=runtime.prepare(sample,text,condition_enabled=enabled)
        runtime.unet.train()
        latents=prepared['target']
        noise=torch.randn_like(latents)
        timestep=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device='cuda').repeat(args.views)
        noisy=scheduler.add_noise(latents,noise,timestep).detach().requires_grad_(True)
        target=(noise if scheduler.config.prediction_type=='epsilon' else scheduler.get_velocity(latents,noise,timestep))
        if micro==0 and not args.checkpoint:
            runtime.unet.eval()
            with torch.no_grad():
                original=runtime.predict(noisy,timestep,prepared,text,ablation={'instances':False,'interaction':False})
                zero_gated=runtime.predict(noisy,timestep,prepared,text)
                error=float((original.float()-zero_gated.float()).abs().max())
                if error!=0:raise RuntimeError(f'Zero-gate base parity failed: {error}')
                save_json(args.output/'parity.json',dict(max_absolute_error=error,exact=True))
                del original,zero_gated
            runtime.unet.train()
        prediction=runtime.predict(noisy,timestep,prepared,text,ablation=ablation,unconditional=not enabled)
        loss=F.mse_loss(prediction.float(),target.float())
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diffusion loss')
        (loss/args.accumulation).backward()
        update=(micro+1)%args.accumulation==0
        grad_norm=None
        if update:
            if args.warmup_steps:
                for group in optimizer.param_groups:
                    group['lr']=args.lr*min(1,((micro+1)//args.accumulation)/args.warmup_steps)
            grad_norm=float(torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
            optimizer.step();optimizer.zero_grad(set_to_none=True)
        if any(p.grad is not None for p in runtime.unet.parameters() if not p.requires_grad):
            raise RuntimeError('Frozen base unexpectedly has gradients')
        torch.cuda.synchronize()
        event=dict(microstep=micro+1,optimizer_step=(micro+1)//args.accumulation,id=sample['id'],
            loss=float(loss.detach()),grad_norm=grad_norm,timestep=int(timestep[0]),condition_enabled=enabled,
            source_view_loss=(float(F.mse_loss(prediction[sample['reference_view_index']].detach().float(),target[sample['reference_view_index']].float()))
                              if sample['reference_view_index'] is not None else None),
            source_view_in_training_loss=sample['reference_view_index'] is not None,
            learning_rate=optimizer.param_groups[0]['lr'],
            seconds=round(time.monotonic()-start,3),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        events.append(event)
        with (args.output/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
        del prediction,loss,prepared,noisy,target,latents,noise
        completed=(micro+1)//args.accumulation
        if update and args.consume_resume_state and completed==start_micro//args.accumulation+1:
            # Loading alone is insufficient: first prove a real Adam update succeeded.
            args.resume_training.unlink()
            receipt=json.loads((args.output/'continuation.json').read_text())
            receipt.update(state_consumed=True,first_resumed_step=completed)
            save_json(args.output/'continuation.json',receipt)
        if update:
            if validation is not None and completed in validation_steps:evaluate(completed)
            elif completed in save_steps:persist(completed)
        if update and args.max_seconds and time.monotonic()-began>=args.max_seconds:break
    # Final weights only by default: no duplicate 6+ GiB frozen SDXL/MV-Adapter weights.
    if validation is not None:
        if last_validation_step!=completed:evaluate(completed)
    if saved_steps:atomic_link(args.output/'last.pt',args.output/'adapter.pt')
    continuation_path=None
    save_continuation=(completed<args.steps and args.stop_step is not None
                       or completed==args.steps and args.save_final_continuation)
    if completed in save_steps and save_continuation:
        continuation_path=args.output/f'resume_{completed:06d}.pt'
        checkpoint=args.output/(f'checkpoint_{completed:06d}.pt' if args.save_steps is not None else 'last.pt')
        progress=dict(completed_micro=micro+1,order=order,saved_steps=saved_steps,best_step=best_step,
            best_loss=None if best_step is None else best_loss,last_validation_step=last_validation_step,
            seconds=previous_seconds+time.monotonic()-began,
            peak_host_rss_gib=max(previous_host_peak,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))
        save_training_state(continuation_path,optimizer,checkpoint,args.output/'config.json',progress,order_rng)
        print(json.dumps(dict(stage='continuation_saved',step=completed,path=str(continuation_path),bytes=continuation_path.stat().st_size)),flush=True)
    if args.save_optimizer:torch.save(dict(optimizer=optimizer.state_dict(),steps=completed),args.output/'optimizer.pt')
    gates=[(n,float(p.detach().float().abs().max())) for n,p in runtime.unet.named_parameters() if n.endswith(('instance_gate','interaction_gate'))]
    summary=dict(status='complete' if completed==args.steps else ('awaiting_continuation' if continuation_path else 'time_budget_reached'),steps=completed,
        requested_steps=args.steps,microsteps=len(events),seconds=previous_seconds+time.monotonic()-began,
        resumed_from_step=start_micro//args.accumulation,continuation_path=str(continuation_path) if continuation_path else None,
        trainable_parameters=trainable,adapter_bytes=(args.output/'adapter.pt').stat().st_size if saved_steps else None,
        saved_checkpoint_steps=saved_steps,adapter_step=saved_steps[-1] if saved_steps else None,camera_frame=args.camera_frame,
        max_allocated_gib=max(e['peak_allocated_gib'] for e in events),max_reserved_gib=max(e['peak_reserved_gib'] for e in events),
        frozen_parameters_received_gradients=False,nonzero_gates=sum(v>0 for _,v in gates),gate_count=len(gates),
        peak_host_rss_gib=max(previous_host_peak,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20),
        best_validation_step=best_step,best_validation_loss=None if best_step is None else best_loss,
        note='Exploratory training; fixed-noise validation error does not establish improved interaction quality.')
    save_json(args.output/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
