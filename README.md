# Interaction-MV training

RelateMV extends the SDXL image-to-multiview MV-Adapter with instance reference
attention and interaction reference attention. `setup/train.py` is the training
entry point. Each interaction region is encoded on the full reference canvas with
gray pixels outside its box and its own SDXL prompt. The interaction branch
concatenates all covered native cells, retaining each region's features at overlaps.
Spiral RoPE rotates target queries and source keys using their original 2D grid
positions before one attention read over all regions. [Spiral RoPE](https://github.com/huajianduzhuo-code/Spiral_RoPE/tree/main/rope_dit)

Start this architecture in a new run directory. Its checkpoint format is
`relatemv-iara-interaction-spiral-v3`.

## Environment and inputs

Create a Python 3.11 environment on the target cluster. The reference run used
PyTorch 2.5.1 with CUDA 12.4 and torchvision 0.20.1.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-training.txt
python -m pip install -e .
```

Set `MV_ADAPTER_DIR` to the directory where you want to place the
[MV-Adapter](https://github.com/huanngzh/MV-Adapter) checkout, then use the
upstream revision from the reference run.

```bash
git clone https://github.com/huanngzh/MV-Adapter.git "$MV_ADAPTER_DIR"
git -C "$MV_ADAPTER_DIR" checkout --detach 4277e0018232bac82bb2c103caf0893cedb711be
```

Set `TRAIN_DATA` to the extracted training release containing `manifest.jsonl`,
the referenced image and mask files, and the selected-view conditioning records.
Keep the input files at the relative paths recorded in the manifest.

Set `MODELS_DIR` to a directory with these model files or snapshots.

| Local path | Source |
| --- | --- |
| `sdxl-base/` | [Stable Diffusion XL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| `sdxl-vae-fp16-fix/` | [SDXL VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) |
| `mv-adapter/mvadapter_i2mv_sdxl.safetensors` | [MV-Adapter weights](https://huggingface.co/huanngzh/mv-adapter) |

## The 12-epoch configuration

The prepared split used 27,880 training scenes and gradient accumulation of 8,
giving 3,485 optimizer steps per epoch. Run from the repository root, with
`RUN_DIR` set to a new output directory on persistent storage.

```bash
train_args=(
  --data "$TRAIN_DATA" --conditioning-data "$TRAIN_DATA" --output "$RUN_DIR"
  --upstream "$MV_ADAPTER_DIR" --models "$MODELS_DIR" --dataset-format selected
  --steps 41820 --limit 0 --resolution 768 --views 6 --camera-frame source
  --accumulation 8 --text-batch-size 16 --match-chunk-size 128
  --lr 5e-5 --seed 42 --dropout 0.1 --warmup-steps 50 --validation-every 0
  --save-final-continuation
  --save-steps 1 3485 6970 10455 13940 17425 20910 24395 27880 31365 34850 38335 41820
)
python setup/train.py "${train_args[@]}" --stop-step 3485
```

That command stops at the first completed epoch and saves a full continuation
state. For the second epoch, reuse the same arguments and output directory.

```bash
python setup/train.py "${train_args[@]}" --stop-step 6970 \
  --resume-training "$RUN_DIR/resume_003485.pt"
```

Full continuation needs the matching `checkpoint_*.pt`, `resume_*.pt`, original
`config.json`, and `metrics.jsonl` ending at the saved step. The trainer checks
the data and model paths, file hashes, dependency versions, settings, and
visible CUDA device count. `--checkpoint` loads adapter weights for a new run.

## SDSC Expanse

The [Expanse deployment scripts](deploy/expanse/README.md) are included in this
checkout.

Use a job on a compute node for training. Put the data and run directory in the
project storage and add `#SBATCH --constraint=lustre` when the job uses that
filesystem. See the [Expanse user guide](https://www.sdsc.edu/systems/expanse/user_guide.html#storage).

This source snapshot uses one GPU and BF16. The V100 queue requires a validated
FP16 training path. Running on multiple cards requires distributed training
support and a continuation test with the intended device count. Verify those
changes with a short job before using the 12-epoch settings on V100s.
