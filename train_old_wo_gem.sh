CUDA_VISIBLE_DEVICES=2 \
WANDB_MODE=offline \
torchrun --nproc_per_node 1 --master-port 29638 --nnodes 1 train_KEMoGen_old.py --config ./configs/old_ablations/KEMoGen_old_wo_gem.yaml --evaluation --wandb
