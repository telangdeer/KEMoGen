CUDA_VISIBLE_DEVICES=5 \
WANDB_MODE=offline \
torchrun --nproc_per_node 1 --master-port 29640 --nnodes 1 train_KEMoGen_old.py --config ./configs/old_ablations/KEMoGen_old_null.yaml --evaluation --wandb
