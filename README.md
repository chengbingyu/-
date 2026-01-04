# 屏幕正面摄像头检测与漏液检测系统
Camera Detection and Leak Detection System

## 项目简介

本项目是一个基于YOLOv11的工业图像检测系统，主要用于检测屏幕正面的前置摄像头，并对摄像头区域进行漏液瑕疵检测。

### 主要功能

1. **前置摄像头检测**：使用YOLOv11检测屏幕正面的前置摄像头位置
2. **摄像头裁剪**：根据检测结果裁剪出摄像头区域
3. **漏液检测**：对裁剪后的摄像头进行漏液分割检测
4. **数据增强**：针对微小目标的CLAHE增强、边缘增强等

## 项目结构

```
cmaera/
├── configs/                    # 配置文件
│   ├── camera_dataset.yaml     # 摄像头检测数据集配置
│   └── leak_dataset.yaml       # 漏液检测数据集配置
├── datasets/                   # 数据集目录
│   ├── camera_dataset/         # 摄像头检测数据集
│   └── leak_dataset/          # 漏液检测数据集
├── models/                     # 模型定义
│   ├── camera_detector.py      # 摄像头检测模型
│   └── leak_detector.py       # 漏液检测模型
├── scripts/                    # 训练和推理脚本
│   ├── train_camera.py         # 摄像头检测训练
│   ├── train_leak_enhanced.py # 漏液检测训练
│   ├── inference.py            # 摄像头检测推理
│   ├── inference_leak.py       # 漏液检测推理
│   └── crop_leak_dataset.py    # 数据集裁剪
├── utils/                      # 工具函数
│   └── camera_crop.py         # 摄像头裁剪工具
├── main.py                    # 主入口
├── evaluate_model.py          # 模型评估
└── train_server.sh            # 服务器训练脚本
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (GPU训练)
- YOLOv11

## 安装

1. 克隆仓库
```bash
git clone https://github.com/chengbingyu/-.git
cd cmaera
```

2. 创建虚拟环境
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate  # Windows
```

3. 安装依赖
```bash
pip install -r requirements.txt
```

## 使用方法

### 摄像头检测训练

```bash
# 本地训练
python scripts/train_camera.py --data configs/camera_dataset.yaml --model yolo11n.pt --epochs 250

# 服务器训练（8x V100）
bash train_server.sh
```

### 漏液检测训练

```bash
python scripts/train_leak_enhanced.py --data configs/leak_dataset.yaml --model yolo11n-seg.pt --epochs 300
```

### 推理

```bash
# 摄像头检测推理
python scripts/inference.py --model weights/best.pt --source images/ --output results/

# 漏液检测推理
python scripts/inference_leak.py --model weights/leak_best.pt --source cropped_cameras/ --output leak_results/
```

### 模型评估

```bash
python evaluate_model.py --model weights/best.pt --data configs/camera_dataset.yaml
```

## 训练参数

### 摄像头检测

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | YOLOv11n | 轻量级模型 |
| 图像尺寸 | 640 | 输入图像大小 |
| 批次大小 | 64 | 8x V100配置 |
| 训练轮数 | 250 | 推荐值 |
| 学习率 | 0.01 | 初始学习率 |
| 优化器 | SGD | 从头训练推荐 |

### 漏液检测

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | YOLOv11n-seg | 分割模型 |
| 图像尺寸 | 640 | 输入图像大小 |
| 训练轮数 | 300-500 | 微小目标需要更多轮数 |
| 数据增强 | CLAHE, 边缘增强 | 针对低像素优化 |

## 数据集准备

### 摄像头检测数据集

数据集格式：YOLO格式
```
datasets/camera_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 漏液检测数据集

数据集格式：YOLO分割格式
```
datasets/leak_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

## 模型性能

### 摄像头检测

- mAP@0.5: > 0.95
- 推理速度: > 100 FPS (V100)

### 漏液检测

- mAP@0.5: > 0.85
- 检测精度: 针对微小漏液优化

## 中文字体支持

项目已配置matplotlib中文字体支持，支持以下平台：

- **macOS**: Hei, STHeiti, PingFang HK
- **Linux**: WenQuanYi Zen Hei, Droid Sans Fallback
- **Windows**: SimHei, Microsoft YaHei

## 常见问题

### Q: 训练时出现中文乱码怎么办？

A: 项目已自动配置中文字体，如果仍有问题，运行测试脚本：
```bash
python test_chinese_font.py
```

### Q: 如何调整训练轮数？

A: 修改train_server.sh中的EPOCHS参数，或使用命令行参数：
```bash
python scripts/train_camera.py --epochs 300
```

### Q: 服务器训练需要什么配置？

A: 推荐8x V100 GPU，每GPU 8 batch大小，总共64。

## 许可证

本项目采用 AGPL-3.0 许可证。

## 联系方式

- 作者: chengbingyu
- 项目地址: https://github.com/chengbingyu/-

## 致谢

- Ultralytics YOLOv11
- PyTorch
- OpenCV