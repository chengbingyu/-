"""
屏幕正面摄像头检测训练脚本
Camera Detection Training Script

支持YOLOv11多模型规格训练
"""

import os
import sys
import argparse
import torch
import yaml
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


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='屏幕正面摄像头检测模型训练')
    
    # 数据集配置
    parser.add_argument('--data', type=str, default='configs/camera_dataset.yaml',
                        help='数据集配置文件路径')
    parser.add_argument('--cfg', type=str, default='models/yolo11n.yaml',
                        help='模型配置文件路径')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='yolo11n.pt',
                        help='预训练模型或自定义权重路径（如 best.pt）')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=300,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备 (0, 1, ... 或 cpu)')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载工作线程数')
    
    # 优化器参数
    parser.add_argument('--optimizer', type=str, default='SGD',
                        choices=['SGD', 'Adam', 'AdamW'],
                        help='优化器类型')
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='初始学习率')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='最终学习率因子')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD动量')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                        help='权重衰减')
    parser.add_argument('--cos_lr', action='store_true',
                        help='使用余弦学习率')
    parser.add_argument('--warmup_epochs', type=int, default=3,
                        help='预热轮数')
    
    # 损失函数参数
    parser.add_argument('--box', type=float, default=7.5,
                        help='边界框损失权重')
    parser.add_argument('--cls', type=float, default=0.5,
                        help='分类损失权重')
    parser.add_argument('--dfl', type=float, default=1.5,
                        help='Distribution Focal Loss权重')
    
    # 数据增强参数
    parser.add_argument('--close_mosaic', type=int, default=10,
                        help='最后N轮关闭Mosaic增强')
    parser.add_argument('--mosaic', type=float, default=1.0,
                        help='Mosaic增强概率')
    parser.add_argument('--mixup', type=float, default=0.0,
                        help='MixUp增强概率（建议设为0以避免影响小目标定位）')
    parser.add_argument('--copy_paste', type=float, default=0.0,
                        help='复制粘贴增强概率')
    parser.add_argument('--hsv_h', type=float, default=0.015,
                        help='HSV色相变化')
    parser.add_argument('--hsv_s', type=float, default=0.7,
                        help='HSV饱和度变化')
    parser.add_argument('--hsv_v', type=float, default=0.4,
                        help='HSV亮度变化')
    parser.add_argument('--degrees', type=float, default=0.0,
                        help='旋转角度（建议设为0以保持摄像头方向）')
    parser.add_argument('--translate', type=float, default=0.1,
                        help='平移比例')
    parser.add_argument('--scale', type=float, default=0.5,
                        help='缩放范围')
    parser.add_argument('--shear', type=float, default=0.0,
                        help='剪切变换')
    parser.add_argument('--flipud', type=float, default=0.0,
                        help='上下翻转概率')
    parser.add_argument('--fliplr', type=float, default=0.5,
                        help='左右翻转概率')
    
    # 保存配置
    parser.add_argument('--project', type=str, default='runs/train',
                        help='保存项目名称')
    parser.add_argument('--name', type=str, default='camera_detector',
                        help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                        help='是否覆盖已存在的实验')
    parser.add_argument('--resume', action='store_true',
                        help='是否从断点恢复训练')
    parser.add_argument('--pretrained', action='store_true',
                        help='是否使用预训练权重')
    
    # 其他配置
    parser.add_argument('--patience', type=int, default=100,
                        help='早停耐心值')
    parser.add_argument('--save_period', type=int, default=50,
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


def get_model_size(args):
    """根据模型类型获取模型配置"""
    model_configs = {
        'yolo11n.pt': {'cfg': 'models/yolo11n.yaml', 'depth_mult': 0.33, 'width_mult': 0.25},
        'yolo11s.pt': {'cfg': 'models/yolo11s.yaml', 'depth_mult': 0.33, 'width_mult': 0.50},
        'yolo11m.pt': {'cfg': 'models/yolo11m.yaml', 'depth_mult': 0.67, 'width_mult': 0.75},
        'yolo11l.pt': {'cfg': 'models/yolo11l.yaml', 'depth_mult': 1.0, 'width_mult': 1.0},
        'yolo11x.pt': {'cfg': 'models/yolo11x.yaml', 'depth_mult': 1.0, 'width_mult': 1.25},
    }
    return model_configs.get(args.model, model_configs['yolo11n.pt'])


def train_camera_detector(args=None):
    """
    训练屏幕正面摄像头检测模型
    
    Args:
        args: 命令行参数
        
    Returns:
        训练结果
    """
    if args is None:
        args = parse_args()
    
    # 导入ultralytics
    from ultralytics import YOLO
    
    # 创建实验名称（带时间戳）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.name:
        exp_name = f"{args.name}_{timestamp}"
    else:
        exp_name = f"camera_detector_{timestamp}"
    
    print("=" * 60)
    print("屏幕正面摄像头检测模型训练")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"数据集: {args.data}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"批次大小: {args.batch}")
    print(f"训练轮数: {args.epochs}")
    print(f"设备: {args.device}")
    print("=" * 60)
    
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
        
        # 损失权重
        'box': args.box,
        'cls': args.cls,
        'dfl': args.dfl,
        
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
    results = model.train(**train_args)
    
    # 打印最终结果
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print(f"最佳mAP@0.5: {results.results_dict['metrics/mAP_50(B)']:.4f}")
    print(f"最佳mAP@0.5:0.95: {results.results_dict['metrics/mAP_50-95(B)']:.4f}")
    print(f"模型保存路径: {model.overrides['project']}/{model.overrides['name']}/weights/")
    print("=" * 60)
    
    return results, model


def train_with_custom_config(config_path: str):
    """
    使用自定义配置文件训练
    
    Args:
        config_path: 配置文件路径
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    args = parse_args()
    
    # 从配置文件更新参数
    if 'data' in config:
        args.data = config['data']
    if 'model' in config:
        args.model = config['model']
    if 'epochs' in config:
        args.epochs = config['epochs']
    if 'batch' in config:
        args.batch = config['batch']
    if 'imgsz' in config:
        args.imgsz = config['imgsz']
    if 'lr0' in config:
        args.lr0 = config['lr0']
    if 'optimizer' in config:
        args.optimizer = config['optimizer']
    
    return train_camera_detector(args)


def export_model(model_path: str, format: str = 'onnx', imgsz: int = 640):
    """
    导出训练好的模型
    
    Args:
        model_path: 模型权重路径
        format: 导出格式 (onnx, tensorrt, openvino, coreml, saved_model, pb, tflite, edgetpu, tfjs)
        imgsz: 输入图像尺寸
        
    Returns:
        导出结果
    """
    from ultralytics import YOLO
    
    model = YOLO(model_path)
    results = model.export(
        format=format,
        imgsz=imgsz,
        half=True,  # FP16导出
        device=0 if torch.cuda.is_available() else 'cpu'
    )
    
    return results


if __name__ == '__main__':
    train_camera_detector()
