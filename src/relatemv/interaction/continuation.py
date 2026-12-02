"""Continue optimizer updates across allocations without restarting their stochastic state."""
from pathlib import Path
import hashlib
import random

import numpy as np
import torch

FORMAT='relatemv-training-continuation-1'


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):result.update(block)
    return result.hexdigest()


def _cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:_cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu(v) for v in value)
    return value


def save_training_state(path,optimizer,checkpoint,config_path,progress,order_rng):
    path,checkpoint,config_path=map(lambda p:Path(p).resolve(),(path,checkpoint,config_path))
    if checkpoint.parent!=path.parent or config_path.parent!=path.parent:
        raise ValueError('Continuation state and its checkpoint/config must belong to one run')
    np_state=np.random.get_state()
    rng=dict(python=random.getstate(),order=order_rng.getstate(),torch=torch.get_rng_state(),
             cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
             numpy=(np_state[0],np_state[1].tolist(),*np_state[2:]))
    value=dict(format=FORMAT,checkpoint=checkpoint.name,checkpoint_sha256=digest(checkpoint),
               config_sha256=digest(config_path),optimizer=_cpu(optimizer.state_dict()),progress=progress,rng=rng)
    if path.exists():raise FileExistsError(path)
    temporary=path.with_suffix('.tmp')
    torch.save(value,temporary);temporary.replace(path)


def read_training_state(path,config_path):
    path=Path(path).resolve();config_path=Path(config_path).resolve()
    value=torch.load(path,map_location='cpu',weights_only=True)
    if (value.get('format')!=FORMAT or config_path.parent!=path.parent
            or value['config_sha256']!=digest(config_path)):
        raise ValueError('Continuation format/config mismatch')
    checkpoint=(path.parent/value['checkpoint']).resolve()
    if checkpoint.parent!=path.parent or digest(checkpoint)!=value['checkpoint_sha256']:
        raise ValueError('Continuation checkpoint is missing or changed')
    return value


def restore_training_state(value,optimizer,order_rng):
    optimizer.load_state_dict(value['optimizer'])
    rng=value['rng']
    random.setstate(rng['python']);order_rng.setstate(rng['order'])
    np_state=rng['numpy'];np.random.set_state((np_state[0],np.asarray(np_state[1],dtype=np.uint32),*np_state[2:]))
    torch.set_rng_state(rng['torch'])
    if rng['cuda']:
        if len(rng['cuda'])!=torch.cuda.device_count():raise ValueError('CUDA device count changed during continuation')
        torch.cuda.set_rng_state_all(rng['cuda'])


def validate_resume_config(old,new):
    keys=('architecture','data','upstream','models','steps','limit','resolution','views','camera_frame','match_chunk_size','lr',
          'accumulation','seed','dropout','warmup_steps','validation_every','save_steps','preview_ids','preview_steps',
          'validation_seed','sampling_steps','disable_instances','disable_interaction','manifest_sha256',
          'source_sha256','train_script_sha256','sample_ids','validation_ids','annotation_sha256','validation_annotation_sha256',
          'conditioning_sha256','validation_conditioning_sha256','versions')
    changed=[k for k in keys if old.get(k)!=new.get(k)]
    if changed:raise ValueError(f'Continuation would change the training contract: {changed}')
