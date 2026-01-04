# 屏幕正面摄像头检测与漏液分割系统
# Camera Detection and Leak Segmentation System

## 项目概述

这是一个基于 YOLOv11 的工业质检系统，用于检测屏幕正面摄像头并对摄像头区域进行漏液分割。

### 任务特点
- **摄像头检测**: 不同型号的手机，摄像头位置和外观不同
- **漏液分割**: 微小目标(5-50像素)、低像素图像、漏液与摄像头同色(黑色)、不规则形状
- **数据挑战**: 小样本(30张漏液标注)、需要数据集扩充

### 技术方案
1. **阶段1**: 摄像头检测(YOLOv11 Detection)
2. **阶段2**: 裁剪摄像头并转换漏液标注
3. **阶段3**: 漏液分割(YOLOv11 Segmentation) - 小样本训练
4. **阶段4**: 在大数据集中查找潜在漏液样本
5. **阶段5**: 使用扩充数据集微调模型

---

## 项目结构

```
cmaera/
├── main.py                          # 主入口，完整流水线
├── models/                          # 模型定义
│   ├── camera_detector.py          # 摄像头检测模型
│   └── leak_detector.py           # 漏液分割模型
├── scripts/                         # 训练和推理脚本
│   ├── train_camera.py             # 摄像头检测训练
│   ├── inference.py                # 摄像头检测推理
│   ├── train_leak.py               # 漏液分割训练
│   ├── crop_leak_dataset.py        # 裁剪摄像头并转换标注
│   ├── find_potential_leaks.py      # 查找潜在漏液样本
│   ├── fine_tune_leak.py           # 漏液模型微调
│   └── inference_leak.py           # 漏液分割推理
├── configs/                         # 配置文件
│   ├── camera_dataset.yaml         # 摄像头检测数据集配置
│   └── leak_dataset.yaml           # 漏液分割数据集配置
├── datasets/                        # 数据集目录
│   ├── camera_dataset/             # 摄像头检测数据集
│   └── leak_dataset/               # 漏液分割数据集
├── utils/                           # 工具模块
│   ├── camera_crop.py              # 摄像头裁剪工具
│   └── data_processor.py           # 数据处理工具
├── runs/                            # 训练输出目录
│   └── train/                      # 训练结果
├── requirements.txt                 # 依赖包
├── SERVER_FINETUNE_GUIDE.md        # 服务器微调指南
├── LEAK_TRAINING_GUIDE.md          # 漏液训练指南
└── PROJECT_README.md               # 项目说明文档
```

---

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖:
- ultralytics>=8.3.0
- opencv-python>=4.8.0
- numpy>=1.24.0
- torch>=2.0.0
- torchvision>=0.15.0
- albumentations>=1.3.0
- PyYAML>=6.0
- tqdm>=4.66.0

---

## 完整使用流程

### 1. 摄像头检测

#### 1.1 训练摄像头检测模型

```bash
python main.py --task train \
    --data configs/camera_dataset.yaml \
    --model yolo11n.pt \
    --epochs 300 \
    --batch 16 \
    --device 0
```

#### 1.2 评估摄像头检测模型

```bash
python evaluate_model.py \
    --model runs/train/camera_detector/weights/best.pt \
    --data configs/camera_dataset.yaml
```

#### 1.3 摄像头检测推理

```bash
python main.py --task detect \
    --source test_images/ \
    --model runs/train/camera_detector/weights/best.pt \
    --conf 0.5
```

### 2. 漏液分割

#### 2.1 裁剪摄像头并转换漏液标注

使用训练好的摄像头检测模型裁剪摄像头区域，并转换漏液标注坐标:

```bash
python scripts/crop_leak_dataset.py \
    --camera_model runs/train/camera_detector/weights/best.pt \
    --images_dir datasets/original_leak_images \
    --labels_dir datasets/original_leak_labels \
    --output_dir datasets/leak_cropped \
    --conf 0.5 \
    --padding 20 \
    --device 0
```

#### 2.2 小样本训练漏液分割模型 (30张)

使用30张标注好的漏液数据进行初步训练:

```bash
python scripts/train_leak.py \
    --data configs/leak_dataset.yaml \
    --model yolo11n-seg.pt \
    --epochs 500 \
    --batch 8 \
    --imgsz 640 \
    --device 0 \
    --optimizer AdamW \
    --lr0 0.001 \
    --cos_lr \
    --warmup_epochs 10 \
    --mosaic 1.0 \
    --mixup 0.15 \
    --copy_paste 0.5 \
    --mask 2.0 \
    --patience 150 \
    --pretrained
```

**小样本训练关键参数**:
- `--lr0 0.001`: 更小的学习率(标准0.01的1/10)
- `--warmup_epochs 10`: 更长的预热
- `--mosaic 1.0 --mixup 0.15 --copy_paste 0.5`: 强数据增强
- `--epochs 500`: 更多训练轮数
- `--patience 150`: 更大耐心值
- `--pretrained`: 必须使用预训练权重

#### 2.3 在大数据集中查找潜在漏液样本

使用初步模型在大数据集中查找潜在漏液:

```bash
python scripts/find_potential_leaks.py \
    --leak_model runs/train/leak_segmentation/weights/best.pt \
    --images_dir datasets/large_camera_images \
    --output_dir potential_leaks_output \
    --conf 0.3 \
    --min_confidence 0.4 \
    --min_area 5 \
    --device 0 \
    --save_crops \
    --save_annotated \
    --max_samples 200
```

#### 2.4 人工审核与数据集扩充

1. 查看 `potential_leaks_output/annotated/` 中的标注图片
2. 确认为真阳性的样本
3. 对真阳性样本进行精细化标注
4. 将确认的样本添加到训练集

**数据集组织**:
```
datasets/leak_dataset_expanded/
├── images/
│   ├── train/   # 训练集 (原始30张 + 新增真阳性)
│   ├── val/     # 验证集
│   └── test/    # 测试集
└── labels/
    ├── train/   # 训练集标注
    ├── val/     # 验证集标注
    └── test/    # 测试集标注
```

创建配置文件 `configs/leak_dataset_expanded.yaml`:
```yaml
path: ./datasets/leak_dataset_expanded
train: images/train
val: images/val
test: images/test

names:
  0: 漏液

nc: 1
imgsz: 640
batch: 16
```

#### 2.5 使用扩充数据集微调模型

```bash
python scripts/fine_tune_leak.py \
    --data configs/leak_dataset_expanded.yaml \
    --model runs/train/leak_segmentation/weights/best.pt \
    --epochs 300 \
    --batch 16 \
    --imgsz 640 \
    --device 0 \
    --optimizer AdamW \
    --lr0 0.0001 \
    --lrf 0.001 \
    --cos_lr \
    --warmup_epochs 5 \
    --mosaic 0.8 \
    --mixup 0.1 \
    --copy_paste 0.3 \
    --mask 3.0 \
    --patience 100
```

**微调关键参数**:
- `--lr0 0.0001`: 更小的学习率(比初步训练小10倍)
- `--mask 3.0`: 更高的掩码损失权重(提升分割精度)
- `--warmup_epochs 5`: 更短的预热
- `--mosaic 0.8 --mixup 0.1`: 适度数据增强

### 3. 完整流水线

同时进行摄像头检测和漏液检测:

```bash
python main.py --task pipeline \
    --source test_images/ \
    --camera_model runs/train/camera_detector/weights/best.pt \
    --leak_model runs/train/leak_segmentation_finetune/weights/best.pt \
    --detect_leak \
    --camera_conf 0.5 \
    --leak_conf 0.3 \
    --output_dir pipeline_output
```

---

## 关键技术说明

### 摄像头检测

- **模型**: YOLOv11 Detection (yolo11n.pt)
- **图像尺寸**: 640x640
- **批次大小**: 16 (本地), 64 (8x V100服务器)
- **优化器**: SGD
- **学习率**: 0.01
- **数据增强**: Mosaic, HSV变换, 平移缩放

### 漏液分割

- **模型**: YOLOv11 Segmentation (yolo11n-seg.pt)
- **图像尺寸**: 640x640 (裁剪后的摄像头图片较小)
- **批次大小**: 8 (小样本), 16 (微调)
- **优化器**: AdamW (对小样本更稳定)
- **学习率**: 0.001 (小样本), 0.0001 (微调)
- **掩码损失权重**: 2.0 (小样本), 3.0 (微调)
- **最小漏液面积**: 5 像素

### 针对微小漏液的优化

1. **小目标检测**:
   - 使用更小的输入尺寸(640)
   - 强数据增强(Mosaic + MixUp + CopyPaste)
   - 多尺度训练

2. **低像素优化**:
   - 轻微模糊和锐化增强
   - 高斯噪声增强
   - 边缘检测辅助

3. **同色问题(漏液与摄像头都是黑色)**:
   - HSV增强(亮度差异)
   - 对比度增强
   - 色相变化(0.02)

---

## 模型导出与部署

```bash
# 导出为ONNX格式
python -c "
from ultralytics import YOLO

# 摄像头检测模型
model1 = YOLO('runs/train/camera_detector/weights/best.pt')
model1.export(format='onnx', imgsz=640, half=True, simplify=True)

# 漏液分割模型
model2 = YOLO('runs/train/leak_segmentation_finetune/weights/best.pt')
model2.export(format='onnx', imgsz=640, half=True, simplify=True)
"
```

---

## 性能预期

### 摄像头检测
- mAP@0.5: 0.85 - 0.95
- mAP@0.5:0.95: 0.60 - 0.75

### 漏液分割 (小样本)
- mAP@0.5 (Mask): 0.60 - 0.75
- mAP@0.5:0.95 (Mask): 0.40 - 0.60

### 漏液分割 (微调后)
- mAP@0.5 (Mask): 0.75 - 0.90
- mAP@0.5:0.95 (Mask): 0.60 - 0.80

---

## 常见问题

### Q1: 为什么使用 yolo11n 而不是更大的模型?

**A**: 小样本训练更容易过拟合，使用小模型(yolo11n)有以下优势:
- 参数量少，过拟合风险低
- 训练速度快
- 推理速度快，适合部署
- 通过微调可以达到与更大模型相近的性能

### Q2: 为什么漏液分割用 AdamW 而不是 SGD?

**A**: AdamW 对小样本更稳定:
- 自适应学习率
- 权重衰减更有效
- 收敛更稳定
- 对超参数不太敏感

### Q3: 为什么设置这么小的 `min_area` (5像素)?

**A**: 漏液非常微小，可能只有几个像素:
- 检测到更小的漏液
- 避免漏检微小漏液
- 同时过滤掉噪点 (面积<5像素)

### Q4: 如果人工审核后发现模型误检太多怎么办?

**A**: 可以尝试以下策略:
1. 提高 `--min_confidence` (如从0.4提高到0.6)
2. 提高 `--min_area` (如从5提高到10)
3. 人工审核只选置信度非常高的样本
4. 使用误检样本作为负样本，重新训练

---

## 文档说明

- **SERVER_FINETUNE_GUIDE.md**: 服务器微调指南(摄像头检测)
- **LEAK_TRAINING_GUIDE.md**: 漏液训练指南(详细步骤和参数说明)
- **PROJECT_README.md**: 项目总览(本文档)

---

## 联系方式

如有问题，请参考相关文档或联系开发团队。

---

## 许可证

MIT License
