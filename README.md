# KEMoGen

[Project page](https://telangdeer.github.io/KEMoGen/)

Code-only release of the dual-branch KEMoGen_old backbone used for the main
experiments, its ablations, and AllSpeaker training/inference. Names containing
`old` are retained for checkpoint compatibility, not a different paper method.
Experimental unified/auxiliary models and result-selection tools are excluded.

## Setup

Run commands from the repository root. The source environment uses Python 3.9.
Install CUDA-compatible PyTorch first, then `pip install -r requirements.txt`.
The pinned versions are an environment snapshot, not a newly tested clean install.
FFmpeg and an EGL/OpenGL-capable environment are needed for rendering.
Optional `utils/npz2pose.py` requires PyTorch3D built for your PyTorch/CUDA version.
Qwen KET generation uses a separate environment (`requirements-ket.txt`).

## Assets (not distributed)

Obtain BEAT2 and SMPL-X under their respective licenses. Arrange:

```text
BEAT2/beat_english_v2.0.0/
  wave16k/ smplxflame_30/ footcontact/ textgrid/ csv/
  train_test_split.csv
  weights/mean_vel_smplxflame_30.npy
  weights/AESKConv_240_100.bin
evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz
ckpt/CLIP/                         # Hugging Face CLIP tokenizer/text model
ckpt/motion_classfier_model.pth    # original spelling retained
```

FGD code may also download/cache its encoder; check `evaltools/mertic.py`.
No datasets, generated KET, embeddings, statistics, checkpoints, logs, videos,
participant data, original Git history or credentials are included.

## Preprocessing and KET

```bash
python datasets/0foot_contact.py
python datasets/0process_testdata.py
python datasets/1_builid_text_dataset_all.py
# In the separate Qwen environment (inspect model path/options before running):
python datasets/2_get_ket_emotion_motion_llm.py --help
# Back in the training environment:
python datasets/3_clip_ket_and_visualize.py --help
```

The scripts generate window metadata, descriptions, CLIP global/token features
and metadata CSV. Inspect their CLI/default input/output paths first. Training
expects `datasets/data_json/BEAT2_train.json`,
`datasets/clip_embeddings_global_ket`, `datasets/clip_embeddings_token_ket`, and
`datasets/clip_ket_visualization/clip_ket_metadata.csv`.
Train-only category representatives are selected by `utils/panto_ket.py` as the
nearest real sample to the normalized category centroid; no test KET is used.
The current source generator's region partitions must be checked against the
archived paper-generation protocol before claiming exact KET reproduction.

## Training

```bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline torchrun --nproc_per_node 1 \
  --master-port 29635 train_KEMoGen_old.py \
  --config configs/old_ablations/KEMoGen_old_full.yaml --evaluation --wandb
```

Use the other `configs/old_ablations/*.yaml` for component ablations. The
classifier checkpoint is needed by the auxiliary emotion loss. Config seeds,
step counts and architecture settings are preserved from the current server
snapshot; they are not asserted to be the original paper-run settings.

## Test-set inference and both metric protocols

```bash
GPU=0 SEED=8013 CKPT_PATH=./ckpt/kemogen/pytorch_model.bin \
OUTPUT_DIR=./outputs/test bash run_test_old_panto_centroid_ket_with_metrics.sh
```

Outputs include separate EMAGE and SemTalk metric folders. They are different
protocols; do not mix BC/DIV values without labeling the source.

## Full-audio inference

```bash
CUDA_VISIBLE_DEVICES=0 python infer_audio_emotion_panto_ket.py \
  --audio_path input.wav --emotion neutral \
  --config configs/old_ablations/KEMoGen_old_full.yaml \
  --ckpt_path ckpt/kemogen/pytorch_model.bin --output_dir outputs/infer \
  --seed 8013 --ddim_steps 400 --ddim_eta 0.3 --guidance_scale 1
```

For custom KET text, use `python inference/infer_audio_with_ket_text.py --help`.
Specify checkpoint, audio, text and a licensed template NPZ for body shape.
Rendering: `python inference/visible_npz_folder.py --help`.

## AllSpeaker

Provide window metadata at `all_speaker/data/beat2_s80_l250_all_speakers.json`
using the same row schema as the single-speaker metadata, with relative paths.
Provide all-speaker CLIP features at the paths in `all_speaker/config.yaml`.
Generate metadata from the configured speaker IDs with:
`python datasets/prepare_metadata.py --config all_speaker/config.yaml`.
This uses the original exclusive final-window convention and does not copy data.
Use the Full single-speaker config with `--config` for Speaker2 metadata.

```bash
bash all_speaker/prepare.sh
GPU=0 bash all_speaker/train.sh
GPU=0 CKPT_PATH=./ckpt/allspeaker/step_150000.bin \
  EMOTION_CKPT=./ckpt/allspeaker_classifier/best_model.pth \
  bash all_speaker/run_test_with_metrics.sh
```

AllSpeaker combined evaluation uses EMAGE FGD/BC/DIV/MSE/EmoAcc and SemTalk LVD.
Train its classifier with `all_speaker/train_emotion_classifier.py`.
Speaker embedding indices and rendered body shape are separate controls.

## Release checks and licensing

See `RELEASE_AUDIT.json` for syntax, local imports, paths and excluded assets.
No full training/evaluation was run in this code-only tree because licensed
data/weights are absent. This is a publication preparation snapshot.
The repository's original code is available under the [Apache License 2.0](LICENSE).
Third-party source retains its own terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).
