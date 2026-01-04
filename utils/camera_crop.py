"""
摄像头裁剪模块
Camera Cropping Module

提供摄像头区域的检测、裁剪、保存功能
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime


class CameraCropper:
    """
    摄像头区域裁剪器
    
    负责将检测到的摄像头区域从原图中裁剪出来
    """
    
    def __init__(
        self, 
        padding: int = 10,
        output_dir: str = 'cropped_cameras',
        keep_aspect_ratio: bool = True
    ):
        """
        初始化裁剪器
        
        Args:
            padding: 边界扩展像素数
            output_dir: 输出目录
            keep_aspect_ratio: 是否保持宽高比
        """
        self.padding = padding
        self.output_dir = output_dir
        self.keep_aspect_ratio = keep_aspect_ratio
        
    def crop_single(
        self, 
        image: np.ndarray, 
        bbox: List[int],
        save: bool = False,
        filename: Optional[str] = None
    ) -> np.ndarray:
        """
        裁剪单个摄像头区域
        
        Args:
            image: 原图
            bbox: 检测框坐标 [x1, y1, x2, y2]
            save: 是否保存
            filename: 文件名
            
        Returns:
            裁剪后的图像
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        # 应用边界扩展
        x1 = max(0, x1 - self.padding)
        y1 = max(0, y1 - self.padding)
        x2 = min(w, x2 + self.padding)
        y2 = min(h, y2 + self.padding)
        
        # 裁剪
        cropped = image[y1:y2, x1:x2]
        
        if save and filename:
            os.makedirs(self.output_dir, exist_ok=True)
            save_path = os.path.join(self.output_dir, filename)
            cv2.imwrite(save_path, cropped)
            
        return cropped
    
    def crop_multiple(
        self,
        image: np.ndarray,
        bboxes: List[List[int]],
        save: bool = False,
        base_filename: str = 'camera'
    ) -> List[np.ndarray]:
        """
        裁剪多个摄像头区域
        
        Args:
            image: 原图
            bboxes: 检测框列表
            save: 是否保存
            base_filename: 基础文件名
            
        Returns:
            裁剪图像列表
        """
        crops = []
        
        for i, bbox in enumerate(bboxes):
            filename = f'{base_filename}_{i}.jpg' if save else None
            crop = self.crop_single(image, bbox, save, filename)
            crops.append(crop)
            
        return crops
    
    def crop_from_detection(
        self,
        image: np.ndarray,
        detection_result: Dict,
        save: bool = False,
        filename: Optional[str] = None
    ) -> List[np.ndarray]:
        """
        从检测结果中裁剪摄像头
        
        Args:
            image: 原图
            detection_result: 检测结果字典
            save: 是否保存
            filename: 文件名
            
        Returns:
            裁剪图像列表
        """
        if not detection_result.get('detected', False):
            return []
            
        crops = []
        base_name = filename or 'camera'
        
        for i, cam in enumerate(detection_result.get('cameras', [])):
            bbox = cam['bbox']
            img_filename = f'{base_name}_{i}.jpg' if save else None
            crop = self.crop_single(image, bbox, save, img_filename)
            crops.append(crop)
            
        return crops
    
    def set_output_dir(self, path: str):
        """
        设置输出目录
        
        Args:
            path: 输出目录路径
        """
        self.output_dir = path
        
    def get_output_dir(self) -> str:
        """
        获取当前输出目录
        
        Returns:
            输出目录路径
        """
        return self.output_dir


class CameraCropPipeline:
    """
    摄像头裁剪处理流水线
    
    整合检测和裁剪流程
    """
    
    def __init__(
        self,
        detector,
        padding: int = 10,
        output_dir: str = 'cropped_cameras',
        confidence_threshold: float = 0.25
    ):
        """
        初始化流水线
        
        Args:
            detector: 检测器实例
            padding: 边界扩展像素数
            output_dir: 输出目录
            confidence_threshold: 置信度阈值
        """
        self.detector = detector
        self.cropper = CameraCropper(
            padding=padding,
            output_dir=output_dir
        )
        self.confidence_threshold = confidence_threshold
        
    def process_single(
        self,
        image: np.ndarray,
        image_name: str = 'image',
        save_output: bool = True,
        output_subdir: Optional[str] = None
    ) -> Dict:
        """
        处理单张图像
        
        Args:
            image: 输入图像
            image_name: 图像名称（用于保存文件）
            save_output: 是否保存输出
            output_subdir: 输出子目录
            
        Returns:
            处理结果字典
        """
        # 检测摄像头
        detection = self.detector.detect(image, conf=self.confidence_threshold)
        
        # 确定输出目录
        if save_output and output_subdir:
            output_path = os.path.join(self.cropper.output_dir, output_subdir)
            self.cropper.set_output_dir(output_path)
        elif save_output:
            output_path = self.cropper.output_dir
        else:
            output_path = None
            
        # 裁剪摄像头
        crops = self.cropper.crop_from_detection(
            image,
            detection,
            save=save_output,
            filename=image_name
        )
        
        # 保存标注信息
        if save_output and detection.get('detected'):
            self._save_annotation(detection, image_name, output_path)
            
        return {
            'image_name': image_name,
            'detection': detection,
            'crops': crops,
            'crop_count': len(crops)
        }
    
    def process_batch(
        self,
        images: List[np.ndarray],
        image_names: Optional[List[str]] = None,
        save_output: bool = True,
        output_subdir: str = 'batch_output'
    ) -> List[Dict]:
        """
        批量处理图像
        
        Args:
            images: 图像列表
            image_names: 图像名称列表
            save_output: 是否保存输出
            output_subdir: 输出子目录
            
        Returns:
            处理结果列表
        """
        if image_names is None:
            image_names = [f'image_{i}' for i in range(len(images))]
            
        results = []
        
        for image, name in zip(images, image_names):
            result = self.process_single(
                image, 
                name, 
                save_output=save_output,
                output_subdir=output_subdir
            )
            results.append(result)
            
        return results
    
    def process_directory(
        self,
        input_dir: str,
        output_subdir: Optional[str] = None,
        extensions: Tuple[str] = ('.jpg', '.jpeg', '.png', '.bmp')
    ) -> Tuple[List[Dict], Dict]:
        """
        处理目录中的所有图像
        
        Args:
            input_dir: 输入目录
            output_subdir: 输出子目录
            extensions: 支持的文件扩展名
            
        Returns:
            处理结果列表，统计信息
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
            'total_crops': 0,
            'failed_images': []
        }
        
        for img_path in image_files:
            try:
                image = cv2.imread(str(img_path))
                if image is None:
                    stats['failed_images'].append(str(img_path))
                    continue
                    
                result = self.process_single(
                    image,
                    img_path.stem,
                    save_output=True,
                    output_subdir=output_subdir
                )
                results.append(result)
                
                if result['detection'].get('detected', False):
                    stats['detected_count'] += 1
                stats['total_crops'] += result['crop_count']
                
            except Exception as e:
                stats['failed_images'].append({
                    'path': str(img_path),
                    'error': str(e)
                })
                
        return results, stats
    
    def _save_annotation(
        self, 
        detection: Dict, 
        image_name: str, 
        output_dir: str
    ):
        """
        保存标注信息到JSON文件
        
        Args:
            detection: 检测结果
            image_name: 图像名称
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        
        annotation = {
            'image_name': image_name,
            'timestamp': datetime.now().isoformat(),
            'detection': detection
        }
        
        annotation_path = os.path.join(
            output_dir, 
            f'{image_name}_annotation.json'
        )
        
        with open(annotation_path, 'w', encoding='utf-8') as f:
            json.dump(annotation, f, indent=2, ensure_ascii=False)
    
    def set_confidence_threshold(self, threshold: float):
        """
        设置置信度阈值
        
        Args:
            threshold: 新的置信度阈值
        """
        self.confidence_threshold = threshold
        
    def get_confidence_threshold(self) -> float:
        """
        获取当前置信度阈值
        
        Returns:
            置信度阈值
        """
        return self.confidence_threshold
