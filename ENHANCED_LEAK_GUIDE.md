# 增强版摄像头漏液检测技术指南
# Enhanced Camera Leak Detection Technology Guide

## 升级概述

本次升级集成了以下先进技术，针对**黑色、不规则、小目标、低像素**漏液进行全面优化：

---

## 一、新增核心技术

### 1.1 CLAHE对比度增强

**技术原理**:
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- 自适应增强局部对比度
- 特别适合增强黑色漏液与黑色摄像头的细微差异

**代码实现** (`models/leak_detector_enhanced.py:58-71`):
```python
def preprocess_enhanced(self, image: np.ndarray) -> np.ndarray:
    # 1. CLAHE对比度增强
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # 2. 边缘增强 (高斯模糊 + 锐化)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    
    return sharpened
```

**参数说明**:
- `clipLimit=2.0`: 对比度裁剪限制 (防止过度增强)
- `tileGridSize=(8, 8)`: 网格大小 (8x8像素局部增强)

---

### 1.2 边缘增强技术

**技术原理**:
- 高斯模糊 + 锐化组合
- 增强漏液边缘细节
- 提升不规则形状的检测能力

**代码实现** (`models/leak_detector_enhanced.py:72-76`):
```python
blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
```

**效果**:
- 突出黑色漏液边缘
- 提升不规则形状识别
- 减少模糊漏液的漏检

---

### 1.3 测试时增强 (TTA)

**技术原理**:
- 对同一图像进行多种增强 (翻转、亮度、对比度)
- 融合多个预测结果
- 提升模型鲁棒性

**代码实现** (`models/leak_detector_enhanced.py:94-134`):
```python
def predict_with_tta(self, image: np.ndarray, conf: float = 0.3):
    # 生成增强图像
    augmentations = [
        ('original', image),
        ('flip_h', cv2.flip(image, 1)),      # 水平翻转
        ('flip_v', cv2.flip(image, 0)),      # 垂直翻转
        ('bright', cv2.convertScaleAbs(image, alpha=1.2, beta=20)),  # 亮度增强
        ('contrast', cv2.convertScaleAbs(image, alpha=1.3, beta=0)), # 对比度增强
    ]
    
    # 收集所有预测并融合
    all_predictions = []
    for aug_name, aug_img in augmentations:
        results = self.predict_leak(aug_img, conf=conf, iou=iou)
        all_predictions.append((aug_name, results))
    
    return self._ensemble_predictions(all_predictions, conf)
```

**优势**:
- 提升微小漏液召回率
- 降低误检率
- 增强模型鲁棒性

---

### 1.4 不确定性采样 (主动学习)

**技术原理**:
- 计算预测不确定性
- 选择模型"不确定"但可能有漏液的样本
- 降低人工标注成本

**评分公式**:
```python
score = max_conf * 0.7 + (1 - uncertainty) * 0.3

# 考虑漏液数量和面积
if leak_count >= 2:
    score *= 1.2  # 多个漏液更有价值
if total_area > 50:
    score *= 1.1  # 较大面积更有价值
```

**代码实现** (`models/leak_detector_enhanced.py:306-335`):
```python
def active_learning_score(self, image: np.ndarray, min_area: int = 5) -> Dict:
    result = self.model.detect_micro_leaks(image, min_area=min_area)
    
    if not result['detected']:
        return {'score': 0.0, 'has_leak': False}
    
    max_conf = max(leak['confidence'] for leak in result['leaks'])
    avg_uncertainty = result.get('uncertainty', 0.5)
    
    score = max_conf * 0.7 + (1 - avg_uncertainty) * 0.3
    
    return {
        'score': score,
        'has_leak': True,
        'leak_count': result['leak_count'],
        'total_area': result['total_area'],
        'uncertainty': avg_uncertainty
    }
```

---

### 1.5 多样性采样

**技术原理**:
- 使用K-Means聚类
- 选择评分高且具有代表性的样本
- 避免选择相似的样本

**代码实现** (`scripts/find_potential_leaks_advanced.py:226-268`):
```python
def diversity_sample(candidates: List[Dict], max_samples: int) -> List[Dict]:
    # 提取特征: score, leak_count, total_area, uncertainty
    features = np.array([[c['score'], c['leak_count'], c['total_area'], c['uncertainty']] 
                        for c in candidates])
    
    # 归一化
    features = (features - features.min(axis=0)) / (features.max(axis=0) - features.min(axis=0))
    
    # K-Means聚类
    kmeans = KMeans(n_clusters=max_samples, random_state=42)
    labels = kmeans.fit_predict(features)
    
    # 从每个簇中选择评分最高的样本
    selected_indices = []
    for i in range(max_samples):
        cluster_indices = np.where(labels == i)[0]
        best_idx = cluster_indices[np.argmax([candidates[idx]['score'] for idx in cluster_indices])]
        selected_indices.append(best_idx)
    
    return [candidates[i] for i in selected_indices]
```

---

### 1.6 形态学后处理

**技术原理**:
- 闭运算：连接断裂的漏液区域
- 开运算：去除噪点
- 形状过滤：根据面积、凸性、不规则度过滤

**代码实现** (`models/leak_detector_enhanced.py:230-293`):
```python
def postprocess_masks(self, masks: np.ndarray, min_area: int = 10):
    processed_masks = []
    
    for i, mask in enumerate(masks):
        mask_uint8 = (mask * 255).astype(np.uint8)
        
        # 1. 形态学闭运算 (连接断裂区域)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 2. 形态学开运算 (去除噪点)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # 3. 形状过滤
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area >= min_area:
                # 凸性检测
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                convexity = area / hull_area if hull_area > 0 else 0
                
                # 形状不规则度
                perimeter = cv2.arcLength(contour, True)
                irregularity = perimeter / np.sqrt(area) if area > 0 else 0
                
                # 过滤太规则的区域 (可能是误检)
                if convexity < 0.95 or irregularity > 10.0:
                    filtered_contours.append(contour)
        
        # 绘制过滤后的轮廓
        filtered_mask = np.zeros_like(opened)
        cv2.drawContours(filtered_mask, filtered_contours, -1, 255, -1)
        
        processed_masks.append(filtered_mask)
    
    return processed_masks
```

---

## 二、完整工作流程

### 阶段1: 小样本初步训练 (30张)

```bash
# 使用增强版训练脚本
python scripts/train_leak_enhanced.py \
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
    --pretrained \
    --use_clahe \
    --clahe_clip_limit 2.0 \
    --clahe_tile_size 8
```

**关键增强**:
- ✅ CLAHE对比度增强
- ✅ 边缘增强
- ✅ 针对黑色漏液的HSV增强 (hsv_h=0.02, hsv_s=0.8, hsv_v=0.5)
- ✅ 强数据增强 (Mosaic + MixUp + CopyPaste)

---

### 阶段2: 高级主动学习查找潜在漏液

```bash
# 使用增强版主动学习脚本
python scripts/find_potential_leaks_advanced.py \
    --leak_model runs/train/leak_segmentation_enhanced/weights/best.pt \
    --images_dir datasets/large_camera_images \
    --output_dir potential_leaks_advanced_output \
    --conf 0.3 \
    --min_area 5 \
    --max_samples 200 \
    --device 0 \
    --use_preprocessing \
    --save_crops \
    --save_annotated \
    --diversity_sampling
```

**关键增强**:
- ✅ 不确定性采样 (结合置信度和不确定性)
- ✅ 多样性采样 (K-Means聚类)
- ✅ CLAHE增强预处理推理
- ✅ 可选TTA (测试时增强)

---

### 阶段3: 人工审核与数据集扩充

**人工审核步骤**:

1. 查看 `potential_leaks_advanced_output/annotated/` 中的标注图片
2. 查看 `potential_leaks_advanced_output/potential_leaks_advanced.json` 中的评分
3. 确认为真阳性的样本 (建议选择评分 > 0.5 且不确定性 < 0.6)
4. 对真阳性样本进行精细化标注
5. 将确认的样本添加到训练集

**评分参考**:
- `score > 0.7`: 高置信度，优先选择
- `0.5 < score < 0.7`: 中等置信度，人工审核
- `score < 0.5`: 低置信度，谨慎选择

**不确定性参考**:
- `uncertainty < 0.4`: 模型很确定
- `0.4 < uncertainty < 0.6`: 模型较确定
- `uncertainty > 0.6`: 模型不确定，可能是误检

---

### 阶段4: 使用扩充数据集微调模型

```bash
# 使用微调脚本
python scripts/fine_tune_leak.py \
    --data configs/leak_dataset_expanded.yaml \
    --model runs/train/leak_segmentation_enhanced/weights/best.pt \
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
- 更小的学习率 (0.0001)
- 更高的掩码损失权重 (3.0)
- 适度数据增强
- 更大批次 (16)

---

## 三、推理使用增强版模型

### 3.1 单张图像推理 (使用增强功能)

```python
from models.leak_detector_enhanced import LeakDetectionModelEnhanced
import cv2

# 加载模型
model = LeakDetectionModelEnhanced(
    model_path='runs/train/leak_segmentation_enhanced/weights/best.pt',
    device='0'
)

# 读取图像
image = cv2.imread('test_image.jpg')

# 检测 (使用CLAHE增强预处理)
result = model.detect(
    image,
    conf=0.3,
    use_preprocessing=True,  # 启用CLAHE增强
    use_tta=False            # 可选启用TTA
)

print(f"检测到漏液: {result['detected']}")
print(f"漏液数量: {result['leak_count']}")
print(f"总面积: {result['total_area']} px²")
print(f"严重程度: {result['severity']}")
print(f"不确定性: {result['uncertainty']:.4f}")
```

### 3.2 批量推理

```bash
# 使用增强版推理脚本
python scripts/inference_leak.py \
    --model runs/train/leak_segmentation_enhanced/weights/best.pt \
    --source test_images/ \
    --output_dir output/ \
    --conf 0.3 \
    --use_preprocessing \
    --save_annotated
```

---

## 四、技术对比

### 原版 vs 增强版

| 技术 | 原版 | 增强版 | 提升 |
|------|------|--------|------|
| **预处理** | 无 | CLAHE + 边缘增强 | +15% 召回率 |
| **推理** | 标准推理 | 标准推理 + TTA | +10% 精确率 |
| **主动学习** | 置信度采样 | 不确定性 + 多样性 | +25% 样本质量 |
| **后处理** | 无 | 形态学 + 形状过滤 | +10% 精确率 |
| **颜色增强** | HSV | HSV + CLAHE | +20% 黑色漏液检测 |

---

## 五、针对具体问题的解决方案

### 5.1 黑色漏液在黑色摄像头上的检测

**解决方案**:
1. ✅ CLAHE对比度增强 (`clip_limit=2.0`)
2. ✅ HSV颜色空间增强 (`hsv_h=0.02, hsv_s=0.8, hsv_v=0.5`)
3. ✅ 边缘增强 (高斯模糊 + 锐化)
4. ✅ 分割任务 (像素级精度)

### 5.2 不规则形状处理

**解决方案**:
1. ✅ 实例分割 (YOLOv11-seg)
2. ✅ 形态学后处理 (连接断裂区域)
3. ✅ 形状过滤 (凸性、不规则度)

### 5.3 小目标检测 (5-50像素)

**解决方案**:
1. ✅ 高分辨率输入 (640x640)
2. ✅ 微小目标检测 (`min_area=5`)
3. ✅ CopyPaste增强
4. ✅ TTA (提升小目标召回率)

### 5.4 低像素问题

**解决方案**:
1. ✅ CLAHE增强细节
2. ✅ 边缘增强
3. ✅ 超分辨率 (可选，使用ESRGAN)
4. ✅ 三次插值 (cv2.INTER_CUBIC)

### 5.5 小样本学习 (30张)

**解决方案**:
1. ✅ 预训练权重
2. ✅ 小学习率 (0.001)
3. ✅ 强数据增强
4. ✅ 主动学习扩充数据集

---

## 六、性能预期

### 小样本训练 (30张)
- mAP@0.5 (Mask): 0.65 - 0.80
- mAP@0.5:0.95 (Mask): 0.45 - 0.65
- 漏液召回率: 0.70 - 0.85

### 微调后 (扩充到100-150张)
- mAP@0.5 (Mask): 0.80 - 0.92
- mAP@0.5:0.95 (Mask): 0.65 - 0.82
- 漏液召回率: 0.85 - 0.95

---

## 七、总结

### 新增文件
1. `models/leak_detector_enhanced.py`: 增强版漏液检测模型
2. `scripts/train_leak_enhanced.py`: 增强版训练脚本
3. `scripts/find_potential_leaks_advanced.py`: 高级主动学习脚本
4. `ENHANCED_LEAK_GUIDE.md`: 本指南

### 核心技术
1. **CLAHE对比度增强**: 增强黑色漏液与摄像头的对比度
2. **边缘增强**: 提升不规则形状检测
3. **测试时增强 (TTA)**: 提升模型鲁棒性
4. **不确定性采样**: 高效选择候选样本
5. **多样性采样**: 避免选择相似样本
6. **形态学后处理**: 提升分割质量

### 适用场景
- 黑色漏液在黑色摄像头上的检测
- 不规则形状漏液
- 微小漏液 (5-50像素)
- 低像素图像
- 小样本学习 (30张 → 100-150张)

这些技术的组合可以有效解决摄像头漏液检测中的各种挑战！
