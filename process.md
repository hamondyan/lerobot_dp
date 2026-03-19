# `lerobot_dp` Process Notes

## Environment setup

Run these first in every fresh shell:

```bash
unset MUJOCO_EGL_DEVICE_ID
export MUJOCO_GL=egl
source /remote-home/share/chenglong/conda/bin/activate /remote-home/share/chenglong/conda/envs/lerobot
```


The examples below use `python -m ...` so they work even without that install step.

#### note: it's better to use torchcodec rather than pyav for video decoding because it's far more faster. You can switch the backend by passing `--dataset.video_backend=torchcodec` in the training command. 

## Single-card LIBERO train

Recommended when you want a fresh checkpoint whose policy input names match the LIBERO env output names:

```bash
CUDA_VISIBLE_DEVICES=0 python -m lerobot_dp.cli.train \
  --dataset.repo_id=zeromidnight/libero_spatial_lerobot_v3.0 \
  --dataset.root=/remote-home/share/chenglong/Workplace/lerobot/data/zeromidnight/libero_spatial_lerobot_v3.0 \
  --dataset.use_imagenet_stats=true \
  --dataset.video_backend=torchcodec \
  --dataset.streaming=false \
  --policy.type=diffusion \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids=[0] \
  --env.camera_name=agentview_image,robot0_eye_in_hand_image \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.control_mode=relative \
  --env.max_parallel_tasks=1 \
  --batch_size=64 \
  --steps=100000 \
  --num_workers=4 \
  --seed=1000 \
  --cudnn_deterministic=false \
  --save_checkpoint=true \
  --save_freq=20000 \
  --eval_freq=-1 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval.use_async_envs=false \
  --log_freq=200 \
  --use_policy_training_preset=true \
  --rename_map='{"observation.images.wrist_image":"observation.images.image2"}' \
  --wandb.enable=true \
  --wandb.project=lerobot-dp \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/lerobot_dp/outputs/train/libero_spatial_single
```

## Multi-card LIBERO train

Same training path, launched through `accelerate`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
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
  --policy.push_to_hub=false \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids=[0] \
  --env.camera_name=agentview_image,robot0_eye_in_hand_image \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.control_mode=relative \
  --env.max_parallel_tasks=1 \
  --batch_size=64 \
  --steps=100000 \
  --num_workers=4 \
  --seed=1000 \
  --cudnn_deterministic=false \
  --save_checkpoint=true \
  --save_freq=20000 \
  --eval_freq=-1 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval.use_async_envs=false \
  --log_freq=200 \
  --use_policy_training_preset=true \
  --rename_map='{"observation.images.wrist_image":"observation.images.image2"}' \
  --wandb.enable=true \
  --wandb.project=lerobot-dp \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/lerobot_dp/outputs/train/libero_spatial_multi
```


## Resume training

Resume from a saved `train_config.json`. You can still override selected fields such as `steps`, `save_freq`, and `eval_freq`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m lerobot_dp.cli.train \
  --config_path=/remote-home/share/chenglong/Workplace/lerobot/outputs/lerobot_dp/train/libero_spatial_single/checkpoints/010000/pretrained_model/train_config.json \
  --resume=true \
  --steps=120000 \
  --save_freq=5000 \
  --eval_freq=-1 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --log_freq=200
```

## LIBERO eval with an existing original LeRobot checkpoint

Use this when the checkpoint expects `observation.images.wrist_image`:

```bash
CUDA_VISIBLE_DEVICES=0 python -m lerobot_dp.cli.eval \
  --policy.path=/remote-home/share/chenglong/Workplace/lerobot/outputs/train/libero_spatial_diffusion/checkpoints/20000/pretrained_model \
  --policy.device=cuda \
  --policy.use_amp=false \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids=[0] \
  --env.camera_name=agentview_image,robot0_eye_in_hand_image \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.control_mode=relative \
  --env.max_parallel_tasks=1 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval.use_async_envs=false \
  --seed=1000 \
  --rename_map='{"observation.images.image2":"observation.images.wrist_image"}' \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/outputs/lerobot_dp/eval/libero_spatial_original_ckpt_smoke
```

## LIBERO eval with a new `lerobot_dp` checkpoint

If the checkpoint was trained with `wrist_image -> image2`, no eval-time rename is needed:

```bash
CUDA_VISIBLE_DEVICES=1 python -m lerobot_dp.cli.eval \
  --policy.path=/remote-home/share/chenglong/Workplace/lerobot/outputs/lerobot_dp/train/libero_spatial_multi/checkpoints/020000/pretrained_model \
  --policy.device=cuda \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.camera_name=agentview_image,robot0_eye_in_hand_image \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.control_mode=relative \
  --env.max_parallel_tasks=10 \
  --eval.batch_size=50 \
  --eval.n_episodes=50 \
  --eval.use_async_envs=false \
  --seed=1000 \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/outputs/lerobot_dp/eval/libero_spatial_multi_10_50
```





## Mock real eval

```bash
python -m lerobot_dp.cli.eval_real \
  --policy.path=/remote-home/share/chenglong/Workplace/lerobot/outputs/lerobot_dp/train/libero_spatial_single/checkpoints/010000/pretrained_model \
  --policy.device=cpu \
  --policy.use_amp=false \
  --adapter_type=mock \
  --steps=20 \
  --sleep_s=0.0 \
  --seed=1000 \
  --rename_map='{}' \
  --output_dir=/remote-home/share/chenglong/Workplace/lerobot/outputs/lerobot_dp/real_eval/mock
```

## When to force `256x256`, `rename_map`, and `task_ids`

- Pass `--env.observation_height=256 --env.observation_width=256` whenever you are evaluating old LIBERO checkpoints or training/evaluating against the existing LIBERO datasets already stored in this repo.
- Pass `--rename_map='{"observation.images.image2":"observation.images.wrist_image"}'` when the checkpoint expects `wrist_image` but the LIBERO env emits `image2`.
- Pass `--rename_map='{"observation.images.wrist_image":"observation.images.image2"}'` during training if you want the trained checkpoint to line up with the LIBERO env output names directly at eval time.
- Pass `--env.task_ids=[...]` for smoke tests, partial suites, or faster iteration. If omitted, the full LIBERO suite is instantiated.
