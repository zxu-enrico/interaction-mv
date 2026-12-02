"""Joint camera-conditioned sampling; only source evidence reaches the denoiser."""
import torch


@torch.no_grad()
def generate(runtime,sample,text,steps=30,guidance_scale=3.0,seed=123,ablation=None):
    runtime.unet.eval()
    cfg=guidance_scale>1
    prepared=runtime.prepare(sample,text,cfg=cfg,encode_targets=False)
    scheduler=runtime.pipe.scheduler
    scheduler.set_timesteps(steps,device=runtime.device)
    generator=torch.Generator(device=runtime.device).manual_seed(seed)
    factor=runtime.pipe.vae_scale_factor
    latents=torch.randn((runtime.num_views,4,runtime.resolution//factor,runtime.resolution//factor),
                       device=runtime.device,dtype=runtime.dtype,generator=generator)*scheduler.init_noise_sigma
    for step in scheduler.timesteps:
        model_input=torch.cat([latents,latents]) if cfg else latents
        model_input=scheduler.scale_model_input(model_input,step)
        prediction=runtime.predict(model_input,step,prepared,text,cfg=cfg,ablation=ablation)
        if cfg:
            unconditional,conditional=prediction.chunk(2)
            prediction=unconditional+guidance_scale*(conditional-unconditional)
        latents=scheduler.step(prediction,step,latents,generator=generator).prev_sample
    images=[]
    for latent in latents.split(1):
        decoded=runtime.pipe.vae.decode(latent/runtime.pipe.vae.config.scaling_factor,return_dict=False)[0]
        images.extend(runtime.pipe.image_processor.postprocess(decoded,output_type='pil'))
    return images
