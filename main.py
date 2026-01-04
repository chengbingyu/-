"""
屏幕正面摄像头检测与裁剪 - 主入口
Camera Detection and Cropping - Main Entry Point

集成检测、裁剪、漏液检测的完整流水线
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path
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

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


class CameraInspectionPipeline:
    """
    屏幕正面摄像头检测与漏液检测完整流水线
    
    集成:
    1. 摄像头检测与裁剪
    2. 漏液检测（第二阶段）
    """
    
    def __init__(
        self,
        camera_detector_path: str = None,
        leak_detector_path: str = None,
        device: str = '0',
        camera_conf: float = 0.25,
        leak_conf: float = 0.3
    ):
        """
        初始化流水线
        
        Args:
            camera_detector_path: 摄像头检测模型路径
            leak_detector_path: 漏液检测模型路径
            device: 设备
            camera_conf: 摄像头检测置信度阈值
            leak_conf: 漏液检测置信度阈值
        """
        self.camera_detector = None
        self.leak_detector = None
        self.device = device
        self.camera_conf = camera_conf
        self.leak_conf = leak_conf
        
        # 延迟加载模型
        self._load_models(camera_detector_path, leak_detector_path)
        
    def _load_models(self, camera_path: str, leak_path: str):
        """加载检测模型"""
        if camera_path and os.path.exists(camera_path):
            from models.camera_detector import CameraDetectionYOLO
            self.camera_detector = CameraDetectionYOLO(camera_path, task='detect')
            self.camera_detector.to(self.device)
            print(f"✓ 摄像头检测模型加载成功: {camera_path}")
        
        if leak_path and os.path.exists(leak_path):
            from models.leak_detector_enhanced import LeakDetectionModelEnhanced
            self.leak_detector = LeakDetectionModelEnhanced(leak_path, device=self.device)
            print(f"✓ 漏液检测模型加载成功: {leak_path}")
    
    def set_camera_detector(self, model_path: str):
        """设置摄像头检测模型"""
        if os.path.exists(model_path):
            from models.camera_detector import CameraDetectionYOLO
            self.camera_detector = CameraDetectionYOLO(model_path, task='detect')
            self.camera_detector.to(self.device)
            print(f"✓ 摄像头检测模型已更新: {model_path}")
    
    def set_leak_detector(self, model_path: str):
        """设置漏液检测模型"""
        if os.path.exists(model_path):
            from models.leak_detector_enhanced import LeakDetectionModelEnhanced
            self.leak_detector = LeakDetectionModelEnhanced(model_path, device=self.device)
            print(f"✓ 漏液检测模型已更新: {model_path}")
    
    def process_single(
        self,
        image,
        image_name: str = 'image',
        save_output: bool = True,
        output_dir: str = 'inspection_output',
        detect_leak: bool = False
    ) -> dict:
        """
        处理单张图像
        
        Args:
            image: 输入图像 (numpy array)
            image_name: 图像名称
            save_output: 是否保存输出
            output_dir: 输出目录
            detect_leak: 是否进行漏液检测
            
        Returns:
            处理结果字典
        """
        result = {
            'image_name': image_name,
            'timestamp': datetime.now().isoformat(),
            'camera_detection': None,
            'leak_detection': None,
            'crops': [],
            'leak_results': []
        }
        
        # 阶段1: 摄像头检测与裁剪
        if self.camera_detector:
            camera_result = self.camera_detector.predict_camera_region(
                image,
                conf=self.camera_conf
            )
            
            if camera_result and len(camera_result) > 0:
                r = camera_result[0]
                cameras = []
                
                if r.boxes is not None:
                    for i, box in enumerate(r.boxes.xyxy):
                        x1, y1, x2, y2 = box.cpu().numpy()
                        conf = float(r.boxes.conf[i].cpu().numpy())
                        
                        # 裁剪摄像头区域
                        crop = image[int(y1):int(y2), int(x1):int(x2)]
                        cameras.append({
                            'index': i,
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': conf,
                            'crop': crop
                        })
                
                result['camera_detection'] = {
                    'detected': len(cameras) > 0,
                    'camera_count': len(cameras),
                    'cameras': cameras
                }
                result['crops'] = [cam['crop'] for cam in cameras]
        
        # 阶段2: 漏液检测（可选）
        if detect_leak and self.leak_detector and result['crops']:
            for i, crop in enumerate(result['crops']):
                leak_result = self.leak_detector.predict(
                    crop,
                    conf=self.leak_conf
                )
                
                result['leak_results'].append({
                    'camera_index': i,
                    'has_leak': leak_result.get('detected', False),
                    'leak_count': leak_result.get('count', 0),
                    'confidence': leak_result.get('avg_confidence', 0.0)
                })
        
        # 保存输出
        if save_output:
            self._save_output(result, image, output_dir)
        
        return result
    
    def process_batch(
        self,
        images,
        image_names: list = None,
        save_output: bool = True,
        output_dir: str = 'inspection_output',
        detect_leak: bool = False
    ) -> list:
        """
        批量处理图像
        
        Args:
            images: 图像列表
            image_names: 图像名称列表
            save_output: 是否保存输出
            output_dir: 输出目录
            detect_leak: 是否进行漏液检测
            
        Returns:
            处理结果列表
        """
        if image_names is None:
            image_names = [f'image_{i}' for i in range(len(images))]
            
        results = []
        for image, name in zip(images, image_names):
            result = self.process_single(
                image, name, save_output, output_dir, detect_leak
            )
            results.append(result)
            
        return results
    
    def _save_output(self, result: dict, original_image: np.ndarray, output_dir: str):
        """保存输出结果"""
        import cv2
        import json
        
        os.makedirs(output_dir, exist_ok=True)
        base_name = result['image_name']
        
        # 保存原图标注
        if result['camera_detection'] and result['camera_detection']['cameras']:
            img_copy = original_image.copy()
            for cam in result['camera_detection']['cameras']:
                x1, y1, x2, y2 = cam['bbox']
                conf = cam['confidence']
                cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    img_copy,
                    f'Camera {cam["index"]+1}: {conf:.2f}',
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
            
            annotated_path = os.path.join(output_dir, f'{base_name}_annotated.jpg')
            cv2.imwrite(annotated_path, img_copy)
        
        # 保存裁剪的摄像头图片
        crop_dir = os.path.join(output_dir, 'camera_crops')
        os.makedirs(crop_dir, exist_ok=True)
        for i, crop in enumerate(result['crops']):
            crop_path = os.path.join(crop_dir, f'{base_name}_camera_{i}.jpg')
            cv2.imwrite(crop_path, crop)
        
        # 保存JSON结果
        json_result = result.copy()
        # 移除numpy数组和图像数据以便于JSON序列化
        if 'crops' in json_result:
            json_result['crops'] = f'{len(json_result["crops"])} crops saved'
        json_result.pop('image', None)
        
        json_path = os.path.join(output_dir, f'{base_name}_result.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_result, f, indent=2, ensure_ascii=False, default=str)


def create_parser():
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description='屏幕正面摄像头检测与漏液检测流水线',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 训练摄像头检测模型
  python main.py --task train --data configs/camera_dataset.yaml --epochs 300 --model yolo11n.pt
  
  # 摄像头检测推理
  python main.py --task detect --source test_images/ --model runs/train/camera_detector/weights/best.pt
  
  # 完整流水线（含漏液检测）
  python main.py --task pipeline --source test_images/ --camera_model best.pt --leak_model leak_best.pt
        """
    )
    
    # 任务类型
    parser.add_argument('--task', type=str, required=True,
                        choices=['train', 'detect', 'pipeline', 'export'],
                        help='任务类型')
    
    # 模型配置
    parser.add_argument('--model', type=str, default='yolo11n.pt',
                        help='预训练模型或模型类型')
    parser.add_argument('--weights', type=str, default=None,
                        help='训练好的权重路径')
    parser.add_argument('--camera_model', type=str, default=None,
                        help='摄像头检测模型路径')
    parser.add_argument('--leak_model', type=str, default=None,
                        help='漏液检测模型路径')
    parser.add_argument('--leak_conf', type=float, default=0.3,
                        help='漏液检测置信度阈值')
    
    # 设备配置
    parser.add_argument('--device', type=str, default='0',
                        help='设备 (0, 1, ... 或 cpu)')
    
    # 输入配置
    parser.add_argument('--source', type=str, default=None,
                        help='输入源')
    parser.add_argument('--data', type=str, default='configs/camera_dataset.yaml',
                        help='数据集配置文件')
    
    # 输出配置
    parser.add_argument('--output_dir', type=str, default='output',
                        help='输出目录')
    
    # 检测参数
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.7,
                        help='NMS IoU阈值')
    parser.add_argument('--padding', type=int, default=10,
                        help='裁剪边界扩展像素')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=300,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸')
    
    # 其他
    parser.add_argument('--detect_leak', action='store_true',
                        help='是否进行漏液检测')
    parser.add_argument('--verbose', action='store_true',
                        help='详细输出')
    
    return parser


def run_task(args):
    """运行指定任务"""
    if args.task == 'train':
        from scripts.train_camera import train_camera_detector
        train_camera_detector()
        
    elif args.task == 'detect':
        from scripts.inference import CameraInference, run_inference
        run_inference(args)
        
    elif args.task == 'pipeline':
        import cv2
        from pathlib import Path
        
        if not args.source:
            print("错误: pipeline任务需要指定 --source")
            return
            
        pipeline = CameraInspectionPipeline(
            camera_detector_path=args.camera_model,
            leak_detector_path=args.leak_model,
            device=args.device,
            camera_conf=args.conf,
            leak_conf=args.leak_conf
        )
        
        source_path = Path(args.source)
        
        if source_path.is_file():
            image = cv2.imread(str(source_path))
            result = pipeline.process_single(
                image,
                source_path.stem,
                save_output=True,
                output_dir=args.output_dir,
                detect_leak=args.detect_leak
            )
            print(f"检测到 {result['camera_detection']['camera_count']} 个摄像头")
            
        elif source_path.is_dir():
            images = []
            names = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                for f in source_path.glob(ext):
                    img = cv2.imread(str(f))
                    if img is not None:
                        images.append(img)
                        names.append(f.stem)
            
            results = pipeline.process_batch(
                images, names,
                save_output=True,
                output_dir=args.output_dir,
                detect_leak=args.detect_leak
            )
            
            detected = sum(1 for r in results if r['camera_detection']['detected'])
            print(f"处理完成: {len(results)} 张图像, {detected} 张检测到摄像头")
            
    elif args.task == 'export':
        from scripts.train_camera import export_model
        
        if not args.weights:
            print("错误: export任务需要指定 --weights")
            return
            
        export_model(args.weights, format='onnx', imgsz=args.imgsz)


def main():
    """主入口函数"""
    parser = create_parser()
    args = parser.parse_args()
    
    print("=" * 60)
    print("屏幕正面摄像头检测与漏液检测系统")
    print("=" * 60)
    print(f"任务: {args.task}")
    print(f"设备: {args.device}")
    print("=" * 60)
    
    run_task(args)


if __name__ == '__main__':
    main()
