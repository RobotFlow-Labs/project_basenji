# BASENJI Operations Playbook

## Failure Modes

### Missing Dataset
- **Symptom**: `FileNotFoundError: Missing split directory`
- **Resolution**: Stage EV-UAV data under `/mnt/forge-data/datasets/ev-uav/` with train/val/test splits
- **Fallback**: Use `--smoke` flag for synthetic data pipeline

### Missing Checkpoint
- **Symptom**: `FileNotFoundError` on `--resume`
- **Resolution**: Check `/mnt/artifacts-datai/checkpoints/project_basenji/`
- **Fallback**: Train from scratch without `--resume`

### CUDA OOM
- **Symptom**: `torch.OutOfMemoryError`
- **Resolution**: Reduce batch size. L4 (23GB) target: 16-18GB usage
- **Fallback**: Use CPU backend for smoke testing

### MLX Not Available
- **Symptom**: `mlx` import fails
- **Resolution**: Only available on Apple Silicon. Falls back to CPU automatically
- **Fallback**: Use `--backend cpu`

## Monitoring

```bash
# GPU usage during training
nvidia-smi -i $GPU_ID --query-gpu=memory.used,memory.total --format=csv,noheader

# Training logs
tail -f /mnt/artifacts-datai/logs/project_basenji/train_*.log

# TensorBoard
tensorboard --logdir /mnt/artifacts-datai/tensorboard/project_basenji/
```

## Recovery

```bash
# Resume from checkpoint
python scripts/train.py --config configs/paper.toml --resume /mnt/artifacts-datai/checkpoints/project_basenji/latest.pth

# Re-export from checkpoint
python -m anima_basenji.export --checkpoint /mnt/artifacts-datai/checkpoints/project_basenji/best.pth
```

## Shenzhen Demo Constraints

- Inference latency: <= 60ms (Phase 1 dense), <= 40ms (sparse CUDA)
- Memory: must fit in single L4 GPU (23GB)
- Input: event camera streams at 10Hz minimum
- Output: targetness heatmap via ROS2 `/basenji/targetness`
- Failover: CPU fallback must produce results (slower, acceptable for demo)
