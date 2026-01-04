# 恢复训练指南 / Resume Training Guide

## 情况说明

训练在第80轮中断，只保留了：
- `last.pt` - 最后一个检查点（推荐使用）
- `epoch80.pt` - 第80轮的检查点

## 恢复训练方法

### 方法1：使用恢复脚本（推荐）

```bash
# 使用last.pt恢复（推荐）
bash resume_train.sh
```

### 方法2：手动恢复

```bash
# 使用last.pt恢复
python scripts/train_camera.py \
    --model camera_train/exp1/weights/last.pt \
    --data configs/camera_dataset.yaml \
    --epochs 250 \
    --imgsz 640 \
    --batch 64 \
    --device 0,1,2,3,4,5,6,7 \
    --workers 16 \
    --optimizer SGD \
    --project camera_train \
    --name exp1 \
    --resume \
    --patience 50 \
    --save_period 10 \
    --plots \
    --verbose
```

### 方法3：使用epoch80.pt恢复

如果last.pt有问题，可以使用epoch80.pt：

```bash
python scripts/train_camera.py \
    --model camera_train/exp1/weights/epoch80.pt \
    --data configs/camera_dataset.yaml \
    --epochs 250 \
    --imgsz 640 \
    --batch 64 \
    --device 0,1,2,3,4,5,6,7 \
    --workers 16 \
    --optimizer SGD \
    --project camera_train \
    --name exp1 \
    --resume \
    --patience 50 \
    --save_period 10 \
    --plots \
    --verbose
```

## 关键参数说明

| 参数 | 说明 | 注意事项 |
|------|------|---------|
| `--model` | 检查点文件路径 | 必须使用last.pt或epoch80.pt |
| `--epochs` | 总训练轮数 | 设置为250，会从80继续到250 |
| `--resume` | 恢复训练标志 | **必须添加此参数** |
| `--project` | 项目名称 | 必须与原训练相同 |
| `--name` | 实验名称 | 必须与原训练相同 |

## 训练进度

- 当前轮数：80
- 目标轮数：250
- 剩余轮数：170

训练会自动从第80轮继续，直到达到250轮或触发早停机制。

## 检查点文件说明

### last.pt（推荐）
- 包含最新的训练状态
- 包含优化器状态
- 包含学习率调度器状态
- 可以无缝恢复训练

### epoch80.pt
- 第80轮的完整检查点
- 如果last.pt损坏可以使用
- 可能缺少部分训练状态

## 验证恢复是否成功

恢复训练后，检查日志输出：

```
Resuming training from camera_train/exp1/weights/last.pt
Epoch: 80/250
```

如果看到上述信息，说明恢复成功。

## 常见问题

### Q1: 恢复后学习率会重置吗？
A: 不会。使用`--resume`参数会保留学习率调度器的状态。

### Q2: 可以修改训练参数吗？
A: 可以，但建议保持关键参数（batch、imgsz、optimizer）不变。

### Q3: 恢复训练会覆盖之前的best.pt吗？
A: 不会。新的best.pt会覆盖旧的，但训练过程中会保留多个检查点。

### Q4: 如果恢复失败怎么办？
A: 尝试使用epoch80.pt代替last.pt，或者检查文件路径是否正确。

## 在服务器上操作

1. 上传检查点文件到服务器
2. 修改resume_train.sh中的路径
3. 运行恢复脚本

```bash
# 在服务器上
bash resume_train.sh
```

## 监控训练

训练过程中可以查看：

```bash
# 查看训练日志
tail -f camera_train/exp1/train.log

# 查看验证结果
ls -lh camera_train/exp1/weights/

# 查看训练曲线
open camera_train/exp1/results.png
```

## 预期输出

训练完成后，模型保存在：
- `camera_train/exp1/weights/best.pt` - 最佳模型
- `camera_train/exp1/weights/last.pt` - 最后检查点
- `camera_train/exp1/weights/epoch250.pt` - 最终模型（如果训练完成）
