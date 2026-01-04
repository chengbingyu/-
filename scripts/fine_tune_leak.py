"""
使用扩充后的高质量数据集微调漏液模型
Fine-tune Leak Model with Expanded High-Quality Dataset

功能:
1. 使用小样本初步训练的模型
2. 使用扩充后的高质量数据集进行微调
3. 针对微小目标、低像素优化
"""

import os
import sys
import argparse
import torch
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
    parser = argparse.ArgumentParser(description='漏液分割模型微调')

    # 数据集配置
    parser.add_argument('--data', type=str, required=True,
                        help='扩充后的数据集配置文件路径')

    # 模型参数
    parser.add_argument('--model', type=str, required=True,
                        help='小样本训练的模型路径')
    parser.add_argument('--model_size', type=str, default='yolo11n-seg.pt',
                        help='模型规格')

    # 训练参数 - 微调使用更小的学习率
    parser.add_argument('--epochs', type=int, default=300,
                        help='微调轮数')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小 (数据集增大后可以增大)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载工作线程数')

    # 优化器参数 - 微调使用更保守的学习率
    parser.add_argument('--optimizer', type=str, default='AdamW',
                        choices=['SGD', 'Adam', 'AdamW'])
    parser.add_argument('--lr0', type=float, default=0.0001,
                        help='初始学习率 (微调用更小的学习率)')
    parser.add_argument('--lrf', type=float, default=0.001,
                        help='最终学习率因子')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD动量')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                        help='权重衰减')
    parser.add_argument('--cos_lr', action='store_true', default=True,
                        help='使用余弦学习率')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='预热轮数 (微调需要较短预热)')

    # 损失函数参数
    parser.add_argument('--box', type=float, default=7.5,
                        help='边界框损失权重')
    parser.add_argument('--cls', type=float, default=0.5,
                        help='分类损失权重')
    parser.add_argument('--dfl', type=float, default=1.5,
                        help='Distribution Focal Loss权重')
    parser.add_argument('--mask', type=float, default=3.0,
                        help='掩码损失权重 (微调时提高分割精度)')

    # 数据增强参数 - 微调时适度增强
    parser.add_argument('--close_mosaic', type=int, default=20,
                        help='最后N轮关闭Mosaic增强')
    parser.add_argument('--mosaic', type=float, default=0.8,
                        help='Mosaic增强概率 (微调时适度降低)')
    parser.add_argument('--mixup', type=float, default=0.1,
                        help='MixUp增强概率 (微调时降低)')
    parser.add_argument('--copy_paste', type=float, default=0.3,
                        help='复制粘贴增强概率')
    parser.add_argument('--hsv_h', type=float, default=0.015,
                        help='HSV色相变化')
    parser.add_argument('--hsv_s', type=float, default=0.7,
                        help='HSV饱和度变化')
    parser.add_argument('--hsv_v', type=float, default=0.4,
                        help='HSV亮度变化')
    parser.add_argument('--degrees', type=float, default=5.0,
                        help='旋转角度 (微调时降低)')
    parser.add_argument('--translate', type=float, default=0.1,
                        help='平移比例 (微调时降低)')
    parser.add_argument('--scale', type=float, default=0.5,
                        help='缩放范围 (微调时降低)')
    parser.add_argument('--shear', type=float, type=float, default=2.5,
                        help='剪切变换')
    parser.add_argument('--flipud', type=float, default=0.5,
                        help='上下翻转概率')
    parser.add_argument('--fliplr', type=float, default=0.5,
                        help='左右翻转概率')

    # 微小目标优化
    parser.add_argument('--use_small_object_aug', action='store_true', default=True,
                        help='使用微小目标专用增强')

    # 保存配置
    parser.add_argument('--project', type=str, default='runs/train',
                        help='保存项目名称')
    parser.add_argument('--name', type=str, default='leak_segmentation_finetune',
                        help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                        help='是否覆盖已存在的实验')
    parser.add_argument('--resume', action='store_true',
                        help='是否从断点恢复训练')
    parser.add_argument('--pretrained', action='store_true', default=False,
                        help='是否使用预训练权重 (微调时设为False)')

    # 其他配置
    parser.add_argument('--patience', type=int, default=100,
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


def fine_tune_leak_model(args=None):
    """
    微调漏液分割模型

    Args:
        args: 命令行参数

    Returns:
        训练结果
    """
    if args is None:
        args = parse_args()

    from ultralytics import YOLO

    # 创建实验名称（带时间戳）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.name:
        exp_name = f"{args.name}_{timestamp}"
    else:
        exp_name = f"leak_segmentation_finetune_{timestamp}"

    print("=" * 60)
    print("漏液分割模型微调")
    print("=" * 60)
    print(f"基础模型: {args.model}")
    print(f"数据集: {args.data}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"批次大小: {args.batch}")
    print(f"训练轮数: {args.epochs}")
    print(f"设备: {args.device}")
    print(f"优化器: {args.optimizer}")
    print(f"初始学习率: {args.lr0} (微调使用更小的学习率)")
    print("=" * 60)
    print("微调策略:")
    print("  - 使用小样本训练的模型作为初始化")
    print("  - 更小的学习率 (0.0001)")
    print("  - 适度数据增强")
    print("  - 更高的掩码损失权重 (3.0)")
    print("  - 更短的预热 (5 epochs)")
    print("=" * 60)

    # 加载小样本训练的模型
    model = YOLO(args.model)

    # 训练参数
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,

        # 优化器 - 微调使用更小的学习率
        'optimizer': args.optimizer,
        'lr0': args.lr0,  # 0.0001，更小的学习率
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'cos_lr': args.cos_lr,
        'warmup_epochs': args.warmup_epochs,  # 5，更短的预热

        # 损失权重 - 微调时提高分割精度
        'box': args.box,
        'cls': args.cls,
        'dfl': args.dfl,
        'mask': args.mask,  # 3.0，更高的掩码损失权重

        # 数据增强 - 微调时适度增强
        'close_mosaic': args.close_mosaic,
        'mosaic': args.mosaic,  # 0.8，适度降低
        'mixup': args.mixup,  # 0.1，降低
        'copy_paste': args.copy_paste,
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,  # 5.0，降低
        'translate': args.translate,  # 0.1，降低
        'scale': args.scale,  # 0.5，降低
        'shear': args.shear,
        'flipud': args.flipud,
        'fliplr': args.fliplr,

        # 保存配置
        'project': args.project,
        'name': exp_name,
        'exist_ok': args.exist_ok,
        'resume': args.resume,
        'pretrained': args.pretrained,  # False，微调时不使用预训练

        # 其他
        'patience': args.patience,
        'save_period': args.save_period,
        'val': args.val,
        'plots': args.plots,
        'save': args.save,
        'verbose': args.verbose,

        # 针对小目标的特殊配置
        'rect': False,
        'amp': True,
    }

    # 开始微调
    results = model.train(**train_args)

    # 打印最终结果
    print("\n" + "=" * 60)
    print("微调完成！")
    print("=" * 60)
    print(f"最佳mAP@0.5 (Box): {results.results_dict.get('metrics/mAP_50(B)', 0):.4f}")
    print(f"最佳mAP@0.5:0.95 (Box): {results.results_dict.get('metrics/mAP_50-95(B)', 0):.4f}")
    print(f"最佳mAP@0.5 (Mask): {results.results_dict.get('metrics/mAP_50(M)', 0):.4f}")
    print(f"最佳mAP@0.5:0.95 (Mask): {results.results_dict.get('metrics/mAP_50-95(M)', 0):.4f}")
    print(f"模型保存路径: {model.overrides['project']}/{model.overrides['name']}/weights/")
    print("=" * 60)

    return results, model


def incremental_fine_tune(data_yaml: str, base_model: str, n_rounds: int = 3):
    """
    增量式微调 - 每轮使用更多数据

    Args:
        data_yaml: 数据集配置文件
        base_model: 基础模型路径
        n_rounds: 微调轮数
    """
    from ultralytics import YOLO

    current_model_path = base_model

    print("=" * 60)
    print("增量式微调策略")
    print("=" * 60)

    for round_idx in range(n_rounds):
        print(f"\n第 {round_idx + 1}/{n_rounds} 轮微调")

        # 加载当前模型
        model = YOLO(current_model_path)

        # 逐步降低学习率
        lr = 0.0001 / (2 ** round_idx)

        # 训练
        results = model.train(
            data=data_yaml,
            epochs=200,
            batch=16,
            imgsz=640,
            optimizer='AdamW',
            lr0=lr,
            lrf=0.001,
            cos_lr=True,
            warmup_epochs=5,
            mosaic=0.8,
            mixup=0.1,
            copy_paste=0.3,
            mask=3.0,
            patience=100,
            pretrained=False,
            amp=True
        )

        # 更新模型路径
        current_model_path = f"{model.overrides['project']}/{model.overrides['name']}/weights/best.pt"

        print(f"第 {round_idx + 1} 轮完成，最佳mAP@0.5 (Mask): {results.results_dict.get('metrics/mAP_50(M)', 0):.4f}")

    return model


if __name__ == '__main__':
    fine_tune_leak_model()
