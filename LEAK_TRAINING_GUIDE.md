# 摄像头漏液分割模型训练指南
# Camera Leak Segmentation Model Training Guide

## 项目背景

- **任务**: 检测摄像头区域的微小漏液
- **漏液特征**: 黑色、不规则、突出摄像头、部分较小且不明显
- **挑战**: 小样本(30张)、微小目标、低像素、漏液与摄像头同色
- **解决方案**: 两阶段训练 + 数据集扩充

---

## 完整流程

### 阶段1: 数据准备 (裁剪摄像头并转换标注)

```bash
# 使用训练好的摄像头检测模型裁剪摄像头区域，并转换漏液标注
python scripts/crop_leak_dataset.py \
    --camera_model runs/train/camera_detector/weights/best.pt \
    --images_dir datasets/original_leak_images \
    --labels_dir datasets/original_leak_labels \
    --output_dir datasets/leak_cropped \
    --conf 0.5 \
    --padding 20 \
    --device 0
```

**参数说明**:
- `--camera_model`: 摄像头检测模型路径
- `--images_dir`: 原始漏液图片目录
- `--labels_dir`: 原始漏液标注目录 (YOLO格式)
- `--output_dir`: 输出目录
- `--conf`: 摄像头检测置信度阈值 (0.5)
- `--padding`: 裁剪边界扩展像素 (20，留出更多边界)
- `--device`: 设备

**输出**:
- `datasets/leak_cropped/images/`: 裁剪后的摄像头图片
- `datasets/leak_cropped/labels/`: 转换后的漏液标注
- `datasets/leak_cropped/leak_dataset.yaml`: 数据集配置文件

---

### 阶段2: 小样本初步训练 (30张)

```bash
# 使用小样本训练初步模型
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

**小样本训练策略**:
1. **使用预训练权重**: 必须使用 `--pretrained`
2. **更小的学习率**: `--lr0 0.001` (比标准0.01小10倍)
3. **强数据增强**: `--mosaic 1.0`, `--mixup 0.15`, `--copy_paste 0.5`
4. **更长预热**: `--warmup_epochs 10` (避免初始梯度过大)
5. **更多训练轮数**: `--epochs 500` (小样本需要更多轮次)
6. **更大耐心值**: `--patience 150` (小样本收敛慢)
7. **混合精度训练**: 自动启用AMP

**预期结果**:
- mAP@0.5 (Mask): 0.60 - 0.75
- mAP@0.5:0.95 (Mask): 0.40 - 0.60

---

### 阶段3: 在大数据集中查找潜在漏液样本

```bash
# 使用初步模型在大数据集中查找潜在漏液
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

**参数说明**:
- `--leak_model`: 漏液分割模型路径
- `--images_dir`: 大数据集图片目录
- `--output_dir`: 输出目录
- `--conf`: 推理置信度阈值 (0.3，较低以召回更多)
- `--min_confidence`: 保存样本的最小置信度 (0.4，过滤低质量样本)
- `--min_area`: 最小漏液面积 (5像素，针对微小漏液)
- `--device`: 设备
- `--save_crops`: 保存漏液区域裁剪
- `--save_annotated`: 保存标注图片
- `--max_samples`: 最大样本数 (200)

**输出**:
- `potential_leaks_output/potential_leaks/`: 潜在漏液样本图片
- `potential_leaks_output/crops/`: 漏液区域裁剪
- `potential_leaks_output/annotated/`: 标注图片
- `potential_leaks_output/potential_leaks.json`: 结果JSON文件

---

### 阶段4: 人工审核与数据集扩充

**人工审核步骤**:

1. 查看 `potential_leaks_output/annotated/` 中的标注图片
2. 确认为真阳性的样本
3. 对真阳性样本进行精细化标注 (如果需要)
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

**创建数据集配置文件** (`configs/leak_dataset_expanded.yaml`):
```yaml
path: ./datasets/leak_dataset_expanded
train: images/train
val: images/val
test: images/test

names:
  0: 漏液

nc: 1
imgsz: 640
batch: 16  # 数据集增大后可以增大
```

---

### 阶段5: 使用扩充数据集微调模型

```bash
# 使用扩充后的高质量数据集微调模型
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

**微调策略**:
1. **使用小样本模型作为初始化**: `--model runs/train/leak_segmentation/weights/best.pt`
2. **更小的学习率**: `--lr0 0.0001` (比小样本训练小10倍)
3. **适度数据增强**: 降低增强强度
   - `--mosaic 0.8` (从1.0降低)
   - `--mixup 0.1` (从0.15降低)
4. **更高的掩码损失权重**: `--mask 3.0` (从2.0提高，提升分割精度)
5. **更短的预热**: `--warmup_epochs 5` (微调需要较短预热)
6. **更大批次**: `--batch 16` (数据集增大后可以增大)

**预期结果**:
- mAP@0.5 (Mask): 0.75 - 0.90
- mAP@0.5:0.95 (Mask): 0.60 - 0.80

---

## 针对微小漏液的优化策略

### 1. 小目标检测优化

```bash
# 在训练脚本中使用以下参数
python scripts/train_leak.py \
    --use_small_object_aug \  # 启用微小目标专用增强
    --multi_scale \           # 多尺度训练
    --scale_factors 0.8,1.0,1.2  # 多尺度因子
    ...
```

### 2. 低像素图像增强

针对裁剪后图片像素较低的问题，使用以下增强:

- **轻微模糊**: 模拟不同相机质量
- **锐化**: 增强边缘细节
- **高斯噪声**: 模拟图像噪声

### 3. 漏液与摄像头同色问题

由于漏液和摄像头都是黑色，使用以下策略增强区分度:

- **HSV增强**: 增强 `hsv_v` (亮度) 差异
- **对比度增强**: 突出边缘
- **边缘检测辅助**: 使用Canny等边缘检测

---

## 模型评估

```bash
# 评估模型性能
python -c "
from ultralytics import YOLO

model = YOLO('runs/train/leak_segmentation_finetune/weights/best.pt')
results = model.val(
    data='configs/leak_dataset_expanded.yaml',
    batch=16,
    imgsz=640,
    conf=0.25,
    iou=0.5,
    device=0,
    plots=True,
    save_json=True
)

print('mAP@0.5 (Mask):', results.box.map50)
print('mAP@0.5:0.95 (Mask):', results.box.map)
"
```

---

## 模型导出

```bash
# 导出为ONNX格式用于部署
python -c "
from ultralytics import YOLO

model = YOLO('runs/train/leak_segmentation_finetune/weights/best.pt')
model.export(
    format='onnx',
    imgsz=640,
    half=True,      # FP16
    simplify=True,  # 简化模型
    device=0
)
"
```

---

## 常见问题

### Q1: 为什么使用 yolo11n-seg 而不是更大的模型?

**A**: 小样本训练更容易过拟合，使用小模型(yolo11n)有以下优势:
- 参数量少，过拟合风险低
- 训练速度快
- 推理速度快，适合部署
- 通过微调可以达到与更大模型相近的性能

### Q2: 为什么设置这么小的 `--min_area` (5像素)?

**A**: 漏液非常微小，可能只有几个像素。设置 `min_area=5` 可以:
- 检测到更小的漏液
- 避免漏检微小漏液
- 同时过滤掉噪点 (面积<5像素)

### Q3: 为什么微调时学习率这么小 (0.0001)?

**A**: 微调使用小样本训练的模型作为初始化，需要:
- 小学习率避免破坏已学到的特征
- 在现有基础上微调，而不是从头学习
- 类似于"精调"而不是"重训"

### Q4: 为什么提高掩码损失权重 (mask=3.0)?

**A**: 微调时目标是提升分割精度:
- 掩码损失权重越高，模型越关注分割质量
- 边界框检测已在初步训练中达到较好效果
- 重点优化像素级分割精度

### Q5: 如果人工审核后发现模型误检太多怎么办?

**A**: 可以尝试以下策略:
1. 提高 `--min_confidence` (如从0.4提高到0.6)
2. 提高 `--min_area` (如从5提高到10)
3. 人工审核只选置信度非常高的样本
4. 使用误检样本作为负样本，重新训练

---

## 性能优化建议

### 如果显存不足

```bash
# 减小批次大小
--batch 4

# 或减小图像尺寸
--imgsz 512
```

### 如果训练速度慢

```bash
# 增加workers
--workers 16

# 使用更大的批次
--batch 32
```

### 如果过拟合

```bash
# 降低学习率
--lr0 0.0005

# 增加正则化
--weight_decay 0.001

# 增强数据增强
--mosaic 1.0
--mixup 0.2
--copy_paste 0.6
```

---

## 总结

完整流程:
1. **裁剪并转换标注**: `crop_leak_dataset.py`
2. **小样本训练**: `train_leak.py` (30张, 500 epochs)
3. **查找潜在样本**: `find_potential_leaks.py` (大数据集)
4. **人工审核扩充**: 手工确认真阳性
5. **微调模型**: `fine_tune_leak.py` (扩充数据集, 300 epochs)

关键技术:
- 小样本训练策略 (预训练 + 小学习率 + 强增强)
- 迭代式数据集扩充
- 针对微小目标的增强
- 分割任务优化 (提高掩码损失权重)

预期最终性能:
- mAP@0.5 (Mask): 0.75 - 0.90
- 可以检测到微小漏液 (5像素以上)
- 对低像素图像有较好鲁棒性
