# Prepare Interaction-MV on Expanse

Clone the repository as the `code` directory under your project directory.
Run `bash code/deploy/expanse/prepare.sh status` from the project directory
to confirm the checkout, Python and the CPU allocation.

Run the environment and asset stages from an appropriate compute allocation.
SDSC directs large transfers to its data movement facilities.
[Expanse data movement](https://www.sdsc.edu/systems/expanse/user_guide.html#data-movement)

```bash
PYTHON_BIN=python3.11 bash code/deploy/expanse/prepare.sh environment
```

For a private release, use `venv/bin/hf auth login` to enter the Hugging Face
credential. Set `TRAINING_REPO`, `TRAINING_REVISION` and `TRAINING_MANIFEST_SHA256`
to the repository ID, pinned commit and manifest digest for your run.

```bash
bash code/deploy/expanse/prepare.sh assets \
  --dataset "$TRAINING_REPO" --revision "$TRAINING_REVISION" \
  --manifest-sha256 "$TRAINING_MANIFEST_SHA256"
```

The asset stage verifies the extracted manifest, shard hashes and frozen model
weights. It sets up the project's `data`, `models` and `MV-Adapter` paths.

```bash
# Run inside an allocation with GPUs and Lustre access.
bash code/deploy/expanse/prepare.sh v100-check
```

The V100 check exercises FP16 in the installed environment. The training
entry point in this snapshot uses a single BF16 GPU. Resuming onto multiple
V100s requires a validated precision and distributed continuation path.
