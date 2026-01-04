"""
摄像头检测推理和裁剪脚本
Camera Detection Inference and Cropping Script

支持单张图像、批量图像和目录处理
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import argparse
import json
from datetime import datetime
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.camera_detector import CameraDetectionYOLO, CameraDetectionModel
from utils.camera_crop import CameraCropper, CameraCropPipeline


def draw_chinese_labels(image: np.ndarray, boxes: List, labels: List[str] = None) -> np.ndarray:
    """
    在图像上绘制中文标签
    
    Args:
        image: 输入图像 (BGR格式)
        boxes: 检测框列表，每个框包含 [x1, y1, x2, y2, conf]
        labels: 标签列表，如果为None则使用默认标签
        
    Returns:
        绘制了标签的图像
    """
    if labels is None:
        labels = ['前置摄像头'] * len(boxes)
    
    # 转换为PIL图像
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    # 尝试加载中文字体
    font = None
    font_configs = [
        ('/System/Library/Fonts/STHeiti Medium.ttc', 0),  # macOS 黑体
        ('/System/Library/Fonts/STHeiti Medium.ttc', 1),  # macOS 黑体
        ('/System/Library/Fonts/Hiragino Sans GB.ttc', 0),  # macOS 冬青黑体
        ('/System/Library/Fonts/Hiragino Sans GB.ttc', 1),  # macOS 冬青黑体
        ('/System/Library/Fonts/Supplemental/PingFang.ttc', 0),  # macOS 苹方
        ('/System/Library/Fonts/Supplemental/PingFang.ttc', 1),  # macOS 苹方
        ('usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf', None),  # Linux
        ('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', 0),  # Linux
        ('C:/Windows/Fonts/msyh.ttc', 0),  # Windows 微软雅黑
        ('C:/Windows/Fonts/simhei.ttf', None),  # Windows 黑体
    ]
    
    for font_path, font_index in font_configs:
        if os.path.exists(font_path):
            try:
                if font_index is not None:
                    font = ImageFont.truetype(font_path, 24, index=font_index)
                else:
                    font = ImageFont.truetype(font_path, 24)
                print(f"成功加载字体: {font_path} (索引: {font_index})")
                break
            except Exception as e:
                print(f"加载字体失败 {font_path}: {e}")
                continue
    
    if font is None:
        print("警告: 未找到中文字体，使用默认字体（可能无法显示中文）")
        font = ImageFont.load_default()
    
    # 绘制检测框和标签
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2, conf = box
        color = colors[i % len(colors)]
        
        # 绘制矩形框
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
        # 绘制标签背景
        label_text = f"{labels[i]} {conf:.2f}"
        bbox = draw.textbbox((x1, y1 - 25), label_text, font=font)
        draw.rectangle(bbox, fill=color)
        
        # 绘制标签文字
        draw.text((x1, y1 - 25), label_text, font=font, fill=(0, 0, 0))
    
    # 转换回OpenCV格式
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return img_bgr


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='摄像头检测与裁剪推理')
    
    # 模型配置
    parser.add_argument('--model', type=str, 
                        default='/data/camera_detection_package/runs/train/camera_detector_20251229_075445/weights/best.pt',
                        help='模型权重路径')
    parser.add_argument('--device', type=str, default='0',
                        help='设备 (0, 1, ... 或 cpu)')
    
    # 输入配置
    parser.add_argument('--source', type=str, default=None,
                        help='输入源: 单张图片路径、图片目录、或图片文件列表 (不提供则进入交互模式)')
    parser.add_argument('--input_list', type=str, default=None,
                        help='图片路径列表文件 (每行一个路径)')
    
    # 输出配置
    parser.add_argument('--output_dir', type=str, default='inference_output',
                        help='输出目录')
    parser.add_argument('--save_image', action='store_true', default=True,
                        help='是否保存检测结果图片')
    parser.add_argument('--save_crop', action='store_true', default=True,
                        help='是否保存裁剪的摄像头图片')
    parser.add_argument('--save_annotation', action='store_true', default=True,
                        help='是否保存标注JSON')
    
    # 检测参数
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.7,
                        help='NMS的IoU阈值')
    parser.add_argument('--padding', type=int, default=10,
                        help='裁剪边界扩展像素')
    
    # 其他配置
    parser.add_argument('--show', action='store_true',
                        help='是否显示检测结果')
    parser.add_argument('--verbose', action='store_true',
                        help='是否详细输出')
    
    return parser.parse_args()


class CameraInference:
    """
    摄像头检测推理器
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = '0',
        conf: float = 0.25,
        iou: float = 0.7
    ):
        """
        初始化推理器
        
        Args:
            model_path: 模型权重路径
            device: 设备
            conf: 置信度阈值
            iou: IoU阈值
        """
        self.model = CameraDetectionYOLO(model_path, task='detect')
        self.model.to(device)
        self.conf = conf
        self.iou = iou
        
        self.cropper = CameraCropper(
            padding=10,
            output_dir='cropped_cameras'
        )
        
    def detect_single(
        self,
        image: np.ndarray,
        image_name: str = 'image',
        save_output: bool = True,
        output_dir: str = 'output'
    ) -> Dict:
        """
        单张图像检测
        
        Args:
            image: 输入图像
            image_name: 图像名称
            save_output: 是否保存输出
            output_dir: 输出目录
            
        Returns:
            检测结果
        """
        results = self.model.predict_camera_region(
            image,
            conf=self.conf,
            iou=self.iou,
            show_conf=True
        )
        
        if not results or len(results) == 0:
            return {
                'image_name': image_name,
                'detected': False,
                'cameras': [],
                'crops': []
            }
        
        r = results[0]
        cameras = []
        
        if r.boxes is not None:
            for i, box in enumerate(r.boxes.xyxy):
                x1, y1, x2, y2 = box.cpu().numpy()
                conf = float(r.boxes.conf[i].cpu().numpy())
                
                cam = {
                    'index': i,
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': conf,
                    'class_id': int(r.boxes.cls[i].cpu().numpy())
                }
                cameras.append(cam)
                
                # 裁剪摄像头
                crop = image[int(y1):int(y2), int(x1):int(x2)]
                cam['crop'] = crop
                
                if save_output:
                    os.makedirs(output_dir, exist_ok=True)
                    crop_dir = os.path.join(output_dir, 'crops')
                    os.makedirs(crop_dir, exist_ok=True)
                    
                    crop_path = os.path.join(crop_dir, f'{image_name}_camera_{i}.jpg')
                    cv2.imwrite(crop_path, crop)
        
        # 保存检测结果图片
        if save_output:
            os.makedirs(output_dir, exist_ok=True)
            # 使用自定义中文标签绘制函数
            boxes_with_conf = []
            for cam in cameras:
                x1, y1, x2, y2 = cam['bbox']
                boxes_with_conf.append([x1, y1, x2, y2, cam['confidence']])
            
            annotated = draw_chinese_labels(image.copy(), boxes_with_conf)
            annotated_path = os.path.join(output_dir, f'{image_name}_annotated.jpg')
            cv2.imwrite(annotated_path, annotated)
            
            # 保存标注信息
            cameras_for_json = [
                {
                    'index': cam['index'],
                    'bbox': cam['bbox'],
                    'confidence': cam['confidence'],
                    'class_id': cam['class_id']
                }
                for cam in cameras
            ]
            
            annotation = {
                'image_name': image_name,
                'timestamp': datetime.now().isoformat(),
                'image_size': image.shape[:2],
                'confidence_threshold': self.conf,
                'cameras': cameras_for_json,
                'camera_count': len(cameras)
            }
            
            annot_json_path = os.path.join(output_dir, f'{image_name}_annotation.json')
            with open(annot_json_path, 'w', encoding='utf-8') as f:
                json.dump(annotation, f, indent=2, ensure_ascii=False)
        
        return {
            'image_name': image_name,
            'detected': len(cameras) > 0,
            'cameras': cameras,
            'crops': [cam['crop'] for cam in cameras],
            'camera_count': len(cameras)
        }
    
    def detect_batch(
        self,
        images: List[np.ndarray],
        image_names: Optional[List[str]] = None,
        save_output: bool = True,
        output_dir: str = 'output'
    ) -> List[Dict]:
        """
        批量检测
        
        Args:
            images: 图像列表
            image_names: 图像名称列表
            save_output: 是否保存输出
            output_dir: 输出目录
            
        Returns:
            检测结果列表
        """
        if image_names is None:
            image_names = [f'image_{i}' for i in range(len(images))]
            
        results = []
        
        for image, name in tqdm(zip(images, image_names), total=len(images)):
            result = self.detect_single(image, name, save_output, output_dir)
            results.append(result)
            
        return results
    
    def detect_directory(
        self,
        input_dir: str,
        output_dir: str = 'output',
        extensions: Tuple[str] = ('.jpg', '.jpeg', '.png', '.bmp')
    ) -> Tuple[List[Dict], Dict]:
        """
        处理目录中的所有图像
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            extensions: 支持的文件扩展名
            
        Returns:
            检测结果列表，统计信息
        """
        input_path = Path(input_dir)
        image_files = []
        
        for ext in extensions:
            image_files.extend(input_path.glob(f'*{ext}'))
            image_files.extend(input_path.glob(f'*{ext.upper()}'))
        
        image_files = sorted([f for f in image_files if f.is_file()])
        
        results = []
        stats = {
            'total_images': len(image_files),
            'detected_count': 0,
            'total_cameras': 0,
            'failed_images': []
        }
        
        print(f"处理 {len(image_files)} 张图像...")
        
        for img_path in tqdm(image_files):
            try:
                image = cv2.imread(str(img_path))
                if image is None:
                    stats['failed_images'].append({
                        'path': str(img_path),
                        'error': 'Failed to read image'
                    })
                    continue
                    
                result = self.detect_single(
                    image,
                    img_path.stem,
                    save_output=True,
                    output_dir=output_dir
                )
                results.append(result)
                
                if result['detected']:
                    stats['detected_count'] += 1
                stats['total_cameras'] += result['camera_count']
                
            except Exception as e:
                stats['failed_images'].append({
                    'path': str(img_path),
                    'error': str(e)
                })
        
        return results, stats


def run_inference(args):
    """运行推理"""
    print("=" * 60)
    print("摄像头检测推理")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"输入: {args.source}")
    print(f"置信度阈值: {args.conf}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"错误: 模型文件不存在: {args.model}")
        return
    
    # 初始化推理器
    inferencer = CameraInference(
        model_path=args.model,
        device=args.device,
        conf=args.conf,
        iou=args.iou
    )
    
    # 根据输入类型处理
    input_path = Path(args.source)
    
    if input_path.is_file():
        # 单张图像
        image = cv2.imread(str(input_path))
        if image is None:
            print(f"错误: 无法读取图像: {input_path}")
            return
            
        result = inferencer.detect_single(
            image,
            input_path.stem,
            save_output=True,
            output_dir=args.output_dir
        )
        
        print(f"\n检测结果:")
        print(f"  图像: {input_path.name}")
        print(f"  检测到摄像头: {'是' if result['detected'] else '否'}")
        print(f"  摄像头数量: {result['camera_count']}")
        
        if result['cameras']:
            for i, cam in enumerate(result['cameras']):
                print(f"    摄像头 {i+1}: 置信度={cam['confidence']:.4f}, "
                      f"位置=({cam['bbox'][0]}, {cam['bbox'][1]})")
        
    elif input_path.is_dir():
        # 目录
        results, stats = inferencer.detect_directory(
            str(input_path),
            output_dir=args.output_dir
        )
        
        print(f"\n处理完成:")
        print(f"  总图像数: {stats['total_images']}")
        print(f"  检测到摄像头: {stats['detected_count']}")
        print(f"  总摄像头数: {stats['total_cameras']}")
        print(f"  失败图像数: {len(stats['failed_images'])}")
        
        if stats['failed_images']:
            print(f"\n失败的图像:")
            for fail in stats['failed_images'][:5]:
                print(f"  {fail['path']}: {fail['error']}")
    
    print(f"\n输出保存在: {args.output_dir}")


def batch_inference_from_list(list_file: str, output_dir: str, model_path: str, conf: float = 0.25):
    """
    从文件列表批量推理
    
    Args:
        list_file: 图片路径列表文件
        output_dir: 输出目录
        model_path: 模型路径
        conf: 置信度阈值
    """
    with open(list_file, 'r') as f:
        image_paths = [line.strip() for line in f if line.strip()]
    
    inferencer = CameraInference(model_path=model_path, conf=conf)
    
    all_results = []
    for img_path in tqdm(image_paths, desc="处理中"):
        if not os.path.exists(img_path):
            continue
            
        image = cv2.imread(img_path)
        if image is None:
            continue
            
        result = inferencer.detect_single(
            image,
            Path(img_path).stem,
            save_output=True,
            output_dir=output_dir
        )
        all_results.append(result)
    
    # 保存汇总结果
    summary = {
        'total_images': len(image_paths),
        'processed_images': len(all_results),
        'results': all_results
    }
    
    summary_path = os.path.join(output_dir, 'batch_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    return all_results


def interactive_mode():
    """
    交互式模式选择
    用于服务器环境下的交互式推理
    """
    print("=" * 60)
    print("摄像头检测推理 - 交互模式")
    print("=" * 60)
    
    # 模型路径
    default_model = '/data/camera_detection_package/runs/train/camera_detector_20251229_075445/weights/best.pt'
    model_path = input(f"请输入模型权重路径 (默认: {default_model}): ").strip()
    if not model_path:
        model_path = default_model
    
    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    # 设备选择
    device = input("请输入设备 (默认: 0, 输入 'cpu' 使用CPU): ").strip()
    if not device:
        device = '0'
    
    # 置信度阈值
    conf_input = input("请输入置信度阈值 (默认: 0.25): ").strip()
    conf = float(conf_input) if conf_input else 0.25
    
    # 输出目录
    output_dir = input("请输入输出目录 (默认: inference_output): ").strip()
    if not output_dir:
        output_dir = 'inference_output'
    
    # 模式选择
    print("\n请选择检测模式:")
    print("1. 单张图片检测")
    print("2. 文件夹批量检测")
    
    mode_choice = input("请输入选项 (1 或 2, 默认: 1): ").strip()
    mode = 1 if not mode_choice or mode_choice == '1' else 2
    
    # 初始化推理器
    inferencer = CameraInference(
        model_path=model_path,
        device=device,
        conf=conf,
        iou=0.7
    )
    
    print("\n" + "=" * 60)
    print("配置信息:")
    print(f"  模型: {model_path}")
    print(f"  设备: {device}")
    print(f"  置信度阈值: {conf}")
    print(f"  输出目录: {output_dir}")
    print(f"  检测模式: {'单张图片' if mode == 1 else '文件夹批量'}")
    print("=" * 60 + "\n")
    
    if mode == 1:
        # 单张图片检测
        print("单张图片检测模式")
        image_path = input("请输入图片路径: ").strip()
        
        if not os.path.exists(image_path):
            print(f"错误: 图片文件不存在: {image_path}")
            return
        
        input_path = Path(image_path)
        image = cv2.imread(str(input_path))
        
        if image is None:
            print(f"错误: 无法读取图像: {input_path}")
            return
        
        result = inferencer.detect_single(
            image,
            input_path.stem,
            save_output=True,
            output_dir=output_dir
        )
        
        print(f"\n检测结果:")
        print(f"  图像: {input_path.name}")
        print(f"  检测到摄像头: {'是' if result['detected'] else '否'}")
        print(f"  摄像头数量: {result['camera_count']}")
        
        if result['cameras']:
            for i, cam in enumerate(result['cameras']):
                print(f"    摄像头 {i+1}: 置信度={cam['confidence']:.4f}, "
                      f"位置=({cam['bbox'][0]}, {cam['bbox'][1]})")
    
    else:
        # 文件夹批量检测
        print("文件夹批量检测模式")
        folder_path = input("请输入文件夹路径: ").strip()
        
        if not os.path.isdir(folder_path):
            print(f"错误: 文件夹不存在: {folder_path}")
            return
        
        results, stats = inferencer.detect_directory(
            folder_path,
            output_dir=output_dir
        )
        
        print(f"\n处理完成:")
        print(f"  总图像数: {stats['total_images']}")
        print(f"  检测到摄像头: {stats['detected_count']}")
        print(f"  总摄像头数: {stats['total_cameras']}")
        print(f"  失败图像数: {len(stats['failed_images'])}")
        
        if stats['failed_images']:
            print(f"\n失败的图像:")
            for fail in stats['failed_images'][:5]:
                print(f"  {fail['path']}: {fail['error']}")
    
    print(f"\n输出保存在: {output_dir}")


if __name__ == '__main__':
    args = parse_args()
    
    # 如果没有提供 source 参数，则进入交互模式
    if not args.source or args.source == 'interactive':
        interactive_mode()
    else:
        run_inference(args)
