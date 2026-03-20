# LIBERO single-camera commands

## Train

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  -m lerobot_dp.cli.train \
  --dataset.repo_id=zeromidnight/libero_spatial_lerobot_v3.0 \
  --dataset.root=/remote-home/share/chenglong/Workplace/lerobot/data/zeromidnight/libero_spatial_lerobot_v3.0 \
  --dataset.use_imagenet_stats=true \
  --dataset.video_backend=torchcodec \
  --dataset.streaming=false \
  --policy.type=diffusion \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --policy.input_features='{"observation.state":{"type":"STATE","shape":[8]},"observation.images.image":{"type":"VISUAL","shape":[3,256,256]}}' \
  --policy.output_features='{"action":{"type":"ACTION","shape":[7]}}' \
  --batch_size=64 \
  --steps=100000 \
  --num_workers=4 \
  --seed=1000 \
  --cudnn_deterministic=false \
  --save_checkpoint=true \
  --save_freq=20000 \
  --eval_freq=-1 \
  --log_freq=200 \
  --use_policy_training_preset=true \
  --rename_map='{}' \
  --wandb.enable=true \
  --wandb.project=lerobot-dp-single-view \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/lerobot_dp/outputs/train/libero_spatial_single_camera_lerobot_cut3r
```

## Eval

```bash
time CUDA_VISIBLE_DEVICES=3 python -m lerobot_dp.cli.eval \
  --policy.path=/remote-home/share/chenglong/Workplace/lerobot/lerobot_dp/outputs/train/libero_spatial_single_camera/checkpoints/020000/pretrained_model \
  --policy.device=cuda \
  --policy.use_amp=false \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids=[0,1,2,3,4,5,6,7,8,9] \
  --env.camera_name=agentview_image \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.control_mode=relative \
  --env.max_parallel_tasks=2 \
  --eval.batch_size=4 \
  --eval.n_episodes=50 \
  --eval.use_async_envs=false \
  --seed=1000 \
  --rename_map='{}' \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/lerobot_dp/outputs/eval/libero_spatial_single_camera_lerobot_cut3r
```
