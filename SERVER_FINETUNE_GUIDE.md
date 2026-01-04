# 屏幕正面摄像头检测 - 服务器微调指南
# Camera Detection - Server Fine-tuning Guide

## 数据集信息

| 项目 | 数值 |
|------|------|
| 总图片数 | 3598 张 |
| 训练集 | 2878 张 (80%) |
| 验证集 | 539 张 (15%) |
| 测试集 | 181 张 (5%) |
| 类别数 | 1 (前置摄像头) |

## 服务器配置

- **GPU**: 8x NVIDIA V100 (16GB)
- **推荐批次大小**: 64 (每GPU 8)
- **推荐训练轮数**: 100-200
- **初始学习率**: 0.001

## 微调步骤

### 1. 上传文件到服务器

将以下文件上传到服务器：

```bash
# 必需文件
- best.pt                          # 预训练模型
- configs/camera_dataset.yaml        # 数据集配置
- datasets/camera_dataset/          # 数据集目录
  - images/train/                   # 训练集图片
  - images/val/                     # 验证集图片
  - images/test/                    # 测试集图片
  - labels/train/                   # 训练集标注
  - labels/val/                     # 验证集标注
  - labels/test/                    # 测试集标注
  - classes.txt                     # 类别文件
- train_server.sh                   # 训练脚本
```

### 2. 在服务器上执行训练

```bash
# 给脚本执行权限
chmod +x train_server.sh

# 执行训练
./train_server.sh
```

### 3. 或者直接使用命令行训练

```bash
yolo detect train \
    data=configs/camera_dataset.yaml \
    model=best.pt \
    epochs=100 \
    imgsz=640 \
    batch=64 \
    device=0,1,2,3,4,5,6,7 \
    workers=16 \
    lr0=0.001 \
    project=camera_finetune \
    name=exp1 \
    exist_ok=True \
    pretrained=True \
    patience=50 \
    save=True \
    plots=True
```

## 训练参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `data` | 数据集配置文件 | `configs/camera_dataset.yaml` |
| `model` | 预训练模型路径 | `best.pt` |
| `epochs` | 训练轮数 | 100-200 |
| `imgsz` | 输入图像尺寸 | 640 |
| `batch` | 总批次大小 | 64 (8x V100) |
| `device` | GPU设备 | `0,1,2,3,4,5,6,7` |
| `workers` | 数据加载线程 | 16 |
| `lr0` | 初始学习率 | 0.001 |
| `patience` | 早停耐心值 | 50 |
| `pretrained` | 使用预训练权重 | True |

## 监控训练

训练过程中会自动保存以下内容：

- `camera_finetune/exp1/weights/best.pt` - 最佳模型（验证集mAP最高）
- `camera_finetune/exp1/weights/last.pt` - 最后一个epoch的模型
- `camera_finetune/exp1/results.csv` - 训练结果
- `camera_finetune/exp1/results.png` - 训练曲线图

## 验证模型

训练完成后，使用验证集评估模型：

```bash
yolo detect val \
    model=camera_finetune/exp1/weights/best.pt \
    data=configs/camera_dataset.yaml \
    imgsz=640 \
    batch=64 \
    device=0,1,2,3,4,5,6,7 \
    plots=True \
    save_json=True
```

## 推理测试

使用训练好的模型进行推理：

```bash
yolo detect predict \
    model=camera_finetune/exp1/weights/best.pt \
    source=test_images/ \
    conf=0.25 \
    save=True \
    save_crop=True
```

## 性能优化建议

### 如果显存不足

```bash
# 减小批次大小
batch=32  # 每GPU 4

# 或减小图像尺寸
imgsz=512
```

### 如果训练速度慢

```bash
# 增加workers
workers=24

# 使用混合精度训练（自动启用）
# YOLOv11默认使用AMP
```

### 如果过拟合

```bash
# 增加数据增强
mosaic=1.0
mixup=0.1

# 降低学习率
lr0=0.0005

# 使用权重衰减
weight_decay=0.0005
```

## 预期结果

基于3598张图片的微调，预期：

- **mAP@0.5**: 0.85 - 0.95
- **mAP@0.5:0.95**: 0.60 - 0.75
- **训练时间**: 约2-4小时（8x V100）

## 常见问题

**Q: 如何选择训练轮数？**
A: 建议从100轮开始，观察验证集mAP曲线，如果还在上升可以增加到200轮。

**Q: 如何调整学习率？**
A: 如果loss震荡，降低学习率到0.0005；如果收敛太慢，提高到0.002。

**Q: 如何处理类别不平衡？**
A: 当前数据集只有1个类别，不存在类别不平衡问题。

**Q: 如何导出模型？**
A: 训练完成后导出为ONNX格式：
```bash
yolo export model=camera_finetune/exp1/weights/best.pt format=onnx
```
