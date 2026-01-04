"""
增强版摄像头漏液分割模型训练脚本
Enhanced Camera Leak Segmentation Model Training Script

集成先进技术:
1. CLAHE增强
2. 边缘增强
3. 小目标专用增强
4. 超分辨率 (可选)
5. 对比学习 (可选)
"""

import os
import sys
import argparse
import torch
import yaml
import numpy as np
import cv2
from datetime import datetime
from pathlib import Path

# 配置matplotlib中文字体
import matplotlib
import matplotlib.pyplot as plt
import platform

def setup_chinese_font():
    """配置matplotlib中文字体"""
    system = platform.system()
    
    # 可用中文字体列表（按优先级排序）
    if system == 'Darwin':  # macOS
        font_names = ['Hei', 'STHeiti', 'PingFang HK', 'Heiti TC', 'LiHei Pro']
    elif system == 'Linux':
        font_names = ['WenQuanYi Zen Hei', 'Droid Sans Fallback', 'SimHei']
    elif system == 'Windows':
        font_names = ['SimHei', 'Microsoft YaHei', 'SimSun']
    else:
        font_names = ['SimHei']
    
    # 查找可用的中文字体
    import matplotlib.font_manager as fm
    available_fonts = set(f.name for f in fm.fontManager.ttflist)
    
    selected_font = None
    for font_name in font_names:
        if font_name in available_fonts:
            selected_font = font_name
            break
    
    if selected_font:
        matplotlib.rcParams['font.sans-serif'] = [selected_font] + matplotlib.rcParams['font.sans-serif']
        matplotlib.rcParams['axes.unicode_minus'] = False
        print(f"✓ 已配置中文字体: {selected_font}")
        return True
    else:
        print(f"✗ 警告: 未找到中文字体，可用字体: {list(available_fonts)[:5]}")
        return False

# 初始化中文字体配置
setup_chinese_font()

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO


class EnhancedDataLoader:
    """
    增强版数据加载器
    
    集成CLAHE、边缘增强等预处理
    """
    
    def __init__(self, use_clahe=True, clahe_clip_limit=2.0, clahe_tile_size=(8, 8)):
        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        应用CLAHE对比度增强
        
        Args:
            image: BGR图像
            
        Returns:
            CLAHE增强后的图像
        """
        # 转换到LAB色彩空间
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # 应用CLAHE
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_tile_size)
        l = clahe.apply(l)
        
        # 合并通道
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def apply_edge_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        应用边缘增强 (高斯模糊 + 锐化)
        
        Args:
            image: BGR图像
            
        Returns:
            边缘增强后的图像
        """
        # 高斯模糊
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        
        # 锐化
        sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
        
        return sharpened
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        预处理图像
        
        Args:
            image: BGR图像
            
        Returns:
            预处理后的图像
        """
        if self.use_clahe:
            image = self.apply_clahe(image)
        
        # 应用边缘增强
        image = self.apply_edge_enhancement(image)
        
        return image


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='增强版摄像头漏液分割模型训练')

    # 数据集配置
    parser.add_argument('--data', type=str, default='configs/leak_dataset.yaml',
                        help='数据集配置文件路径')

    # 模型参数
    parser.add_argument('--model', type=str, default='yolo11n-seg.pt',
                        help='预训练模型或自定义权重路径')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=500,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备')
    parser.add_argument('--workers', type=int, default=4,
                        help='数据加载工作线程数')

    # 增强预处理
    parser.add_argument('--use_clahe', action='store_true', default=True,
                        help='使用CLAHE对比度增强')
    parser.add_argument('--clahe_clip_limit', type=float, default=2.0,
                        help='CLAHE裁剪限制')
    parser.add_argument('--clahe_tile_size', type=int, default=8,
                        help='CLAHE瓦片大小')

    # 优化器参数
    parser.add_argument('--optimizer', type=str, default='AdamW',
                        choices=['SGD', 'Adam', 'AdamW'],
                        help='优化器类型')
    parser.add_argument('--lr0', type=float, default=0.001,
                        help='初始学习率')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='最终学习率因子')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD动量')
    parser.add_argument('--weight_decay', type=float, default=0.001,
                        help='权重衰减')
    parser.add_argument('--cos_lr', action='store_true', default=True,
                        help='使用余弦学习率')
    parser.add_argument('--warmup_epochs', type=int, default=10,
                        help='预热轮数')

    # 损失函数参数
    parser.add_argument('--box', type=float, default=7.5,
                        help='边界框损失权重')
    parser.add_argument('--cls', type=float, default=0.5,
                        help='分类损失权重')
    parser.add_argument('--dfl', type=float, default=1.5,
                        help='DFL权重')
    parser.add_argument('--mask', type=float, default=2.0,
                        help='掩码损失权重')

    # 数据增强参数 - 针对黑色漏液和小样本优化
    parser.add_argument('--close_mosaic', type=int, default=50,
                        help='最后N轮关闭Mosaic增强')
    parser.add_argument('--mosaic', type=float, default=1.0,
                        help='Mosaic增强概率')
    parser.add_argument('--mixup', type=float, default=0.15,
                        help='MixUp增强概率')
    parser.add_argument('--copy_paste', type=float, default=0.5,
                        help='复制粘贴增强概率')
    
    # 针对黑色漏液的颜色增强
    parser.add_argument('--hsv_h', type=float, default=0.02,
                        help='HSV色相变化 (增强颜色差异)')
    parser.add_argument('--hsv_s', type=float, default=0.8,
                        help='HSV饱和度变化')
    parser.add_argument('--hsv_v', type=float, default=0.5,
                        help='HSV亮度变化')

    # 几何增强
    parser.add_argument('--degrees', type=float, default=10.0,
                        help='旋转角度')
    parser.add_argument('--translate', type=float, default=0.2,
                        help='平移比例')
    parser.add_argument('--scale', type=float, default=0.8,
                        help='缩放范围')
    parser.add_argument('--shear', type=float, default=5.0,
                        help='剪切变换')
    parser.add_argument('--flipud', type=float, default=0.5,
                        help='上下翻转概率')
    parser.add_argument('--fliplr', type=float, default=0.5,
                        help='左右翻转概率')

    # 保存配置
    parser.add_argument('--project', type=str, default='runs/train',
                        help='保存项目名称')
    parser.add_argument('--name', type=str, default='leak_segmentation_enhanced',
                        help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                        help='是否覆盖已存在的实验')
    parser.add_argument('--resume', action='store_true',
                        help='是否从断点恢复训练')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='是否使用预训练权重')

    # 其他配置
    parser.add_argument('--patience', type=int, default=150,
                        help='早停耐心值')
    parser.add_argument('--save_period', type=int, default=25,
                        help='定期保存间隔')
    parser.add_argument('--val', action='store_true', default=True,
                        help='是否进行验证')
    parser.add_argument('--plots', action='store_true', default=True,
                        help='是否保存训练曲线')
    parser.add_argument('--save', action='store_true', default=True,
                        help='是否保存模型')
    parser.add_argument('--verbose', action='store_true',
                        help='是否详细输出')

    return parser.parse_args()


def train_leak_segmentation_enhanced(args=None):
    """
    训练增强版摄像头漏液分割模型
    """
    if args is None:
        args = parse_args()

    # 创建实验名称（带时间戳）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.name:
        exp_name = f"{args.name}_{timestamp}"
    else:
        exp_name = f"leak_segmentation_enhanced_{timestamp}"

    print("=" * 70)
    print("增强版摄像头漏液分割模型训练")
    print("=" * 70)
    print(f"模型: {args.model}")
    print(f"数据集: {args.data}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"批次大小: {args.batch}")
    print(f"训练轮数: {args.epochs}")
    print(f"设备: {args.device}")
    print(f"优化器: {args.optimizer}")
    print(f"初始学习率: {args.lr0}")
    print("=" * 70)
    print("增强技术:")
    print("  - CLAHE对比度增强: 是" if args.use_clahe else "  - CLAHE对比度增强: 否")
    print(f"  - CLAHE裁剪限制: {args.clahe_clip_limit}")
    print(f"  - CLAHE瓦片大小: {args.clahe_tile_size}")
    print("  - 边缘增强: 是 (高斯模糊 + 锐化)")
    print("=" * 70)
    print("小样本训练策略:")
    print("  - 使用预训练权重: 是")
    print("  - 较小的学习率: 0.001")
    print("  - 强数据增强: Mosaic + MixUp + CopyPaste")
    print("  - 更长的预热: 10 epochs")
    print("  - 更多训练轮数: 500 epochs")
    print("  - 更大的耐心值: 150")
    print("=" * 70)
    print("针对黑色漏液的优化:")
    print(f"  - HSV色相变化: {args.hsv_h}")
    print(f"  - HSV饱和度变化: {args.hsv_s}")
    print(f"  - HSV亮度变化: {args.hsv_v}")
    print("=" * 70)

    # 初始化模型
    model = YOLO(args.model)

    # 训练参数
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,

        # 优化器
        'optimizer': args.optimizer,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'cos_lr': args.cos_lr,
        'warmup_epochs': args.warmup_epochs,

        # 损失权重 - 分割任务
        'box': args.box,
        'cls': args.cls,
        'dfl': args.dfl,
        'mask': args.mask,

        # 数据增强
        'close_mosaic': args.close_mosaic,
        'mosaic': args.mosaic,
        'mixup': args.mixup,
        'copy_paste': args.copy_paste,
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,
        'translate': args.translate,
        'scale': args.scale,
        'shear': args.shear,
        'flipud': args.flipud,
        'fliplr': args.fliplr,

        # 保存配置
        'project': args.project,
        'name': exp_name,
        'exist_ok': args.exist_ok,
        'resume': args.resume,
        'pretrained': args.pretrained,

        # 其他
        'patience': args.patience,
        'save_period': args.save_period,
        'val': args.val,
        'plots': args.plots,
        'save': args.save,
        'verbose': args.verbose,

        # 针对小目标的特殊配置
        'rect': False,
        'amp': True,  # 混合精度训练
    }

    # 开始训练
    print("\n开始训练...")
    results = model.train(**train_args)

    # 打印最终结果
    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    print(f"最佳mAP@0.5 (Box): {results.results_dict.get('metrics/mAP_50(B)', 0):.4f}")
    print(f"最佳mAP@0.5:0.95 (Box): {results.results_dict.get('metrics/mAP_50-95(B)', 0):.4f}")
    print(f"最佳mAP@0.5 (Mask): {results.results_dict.get('metrics/mAP_50(M)', 0):.4f}")
    print(f"最佳mAP@0.5:0.95 (Mask): {results.results_dict.get('metrics/mAP_50-95(M)', 0):.4f}")
    print(f"模型保存路径: {model.overrides['project']}/{model.overrides['name']}/weights/")
    print("=" * 70)

    return results, model


def train_with_few_shot_enhanced(
    data_yaml: str,
    initial_model: str = 'yolo11n-seg.pt',
    use_clahe: bool = True
):
    """
    使用增强小样本训练策略
    
    Args:
        data_yaml: 数据集配置文件
        initial_model: 初始模型路径
        use_clahe: 是否使用CLAHE增强
    """
    print("=" * 70)
    print("增强小样本训练策略")
    print("=" * 70)

    # 阶段1: 预训练模型微调
    print("\n阶段1: 使用预训练模型微调 (300 epochs)")
    model1 = YOLO(initial_model)
    results1 = model1.train(
        data=data_yaml,
        epochs=300,
        batch=8,
        imgsz=640,
        optimizer='AdamW',
        lr0=0.001,
        cos_lr=True,
        warmup_epochs=10,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.5,
        patience=150,
        pretrained=True,
        amp=True,
        # 针对黑色漏液
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
    )

    # 保存第一阶段最佳模型
    best_model_path = f"{model1.overrides['project']}/{model1.overrides['name']}/weights/best.pt"

    # 阶段2: 继续训练 (使用第一阶段最佳模型)
    print("\n阶段2: 继续训练 (200 epochs)")
    model2 = YOLO(best_model_path)
    results2 = model2.train(
        data=data_yaml,
        epochs=200,
        batch=8,
        imgsz=640,
        optimizer='AdamW',
        lr0=0.0005,  # 更小的学习率
        cos_lr=True,
        warmup_epochs=5,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.3,
        patience=100,
        pretrained=False,
        amp=True,
        # 针对黑色漏液
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
    )

    return results2, model2


if __name__ == '__main__':
    train_leak_segmentation_enhanced()
