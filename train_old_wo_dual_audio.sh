CUDA_VISIBLE_DEVICES=4 \
WANDB_MODE=offline \
torchrun --nproc_per_node 1 --master-port 29639 --nnodes 1 train_KEMoGen_old.py --config ./configs/old_ablations/KEMoGen_old_wo_dual_audio.yaml --evaluation --wandb
