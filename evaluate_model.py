from ultralytics import YOLO
import cv2
import os
from pathlib import Path
import json
import numpy as np
from datetime import datetime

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

def evaluate_model(model_path: str, data_yaml: str):
    """
    评估模型性能
    
    Args:
        model_path: 模型权重路径
        data_yaml: 数据集配置文件
    """
    print("=" * 60)
    print("模型性能评估")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"数据集: {data_yaml}")
    print("=" * 60)
    
    # 加载模型
    model = YOLO(model_path)
    
    # 在验证集上评估
    results = model.val(
        data=data_yaml,
        batch=64,
        imgsz=640,
        conf=0.25,
        iou=0.6,
        device='0',
        plots=True,
        save_json=True,
        verbose=True
    )
    
    # 打印结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"mAP@0.5: {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map:.4f}")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall: {results.box.mr:.4f}")
    print(f"F1-Score: {2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr):.4f}")
    print("=" * 60)
    
    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_file = f"model_evaluation_{timestamp}.json"
    
    evaluation_result = {
        'model_path': model_path,
        'dataset': data_yaml,
        'timestamp': timestamp,
        'metrics': {
            'mAP50': float(results.box.map50),
            'mAP50_95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'f1_score': float(2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr))
        },
        'model_info': {
            'parameters': sum(p.numel() for p in model.model.parameters()),
            'size_mb': os.path.getsize(model_path) / (1024 * 1024)
        }
    }
    
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation_result, f, indent=2, ensure_ascii=False)
    
    print(f"\n评估结果已保存到: {result_file}")
    
    return results, evaluation_result


def test_on_images(model_path: str, test_dir: str, conf: float = 0.25):
    """
    在测试图片上进行推理测试
    
    Args:
        model_path: 模型权重路径
        test_dir: 测试图片目录
        conf: 置信度阈值
    """
    print("\n" + "=" * 60)
    print("推理测试")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"测试目录: {test_dir}")
    print(f"置信度阈值: {conf}")
    print("=" * 60)
    
    # 加载模型
    model = YOLO(model_path)
    
    # 推理
    results = model.predict(
        source=test_dir,
        conf=conf,
        iou=0.6,
        imgsz=640,
        save=True,
        save_crop=True,
        save_txt=True,
        save_conf=True,
        verbose=False
    )
    
    # 统计结果
    total_images = len(results)
    total_detections = sum(len(r.boxes) if r.boxes is not None else 0 for r in results)
    images_with_detections = sum(1 for r in results if r.boxes is not None and len(r.boxes) > 0)
    
    print(f"\n推理统计:")
    print(f"  总图片数: {total_images}")
    print(f"  检测到目标的图片: {images_with_detections}")
    print(f"  检测率: {images_with_detections / total_images * 100:.2f}%")
    print(f"  总检测数: {total_detections}")
    print(f"  平均每张图片检测数: {total_detections / total_images:.2f}")
    print("=" * 60)
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='模型性能评估')
    parser.add_argument('--model', type=str, default='best.pt',
                        help='模型权重路径')
    parser.add_argument('--data', type=str, default='configs/camera_dataset.yaml',
                        help='数据集配置文件')
    parser.add_argument('--test_dir', type=str, default='datasets/camera_dataset/images/test',
                        help='测试图片目录')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值')
    
    args = parser.parse_args()
    
    # 评估模型
    results, metrics = evaluate_model(args.model, args.data)
    
    # 推理测试
    test_on_images(args.model, args.test_dir, args.conf)
