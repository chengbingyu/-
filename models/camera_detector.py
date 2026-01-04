"""
自定义YOLOv11屏幕正面摄像头检测模型
Custom YOLOv11 Front Camera Detection Model

采用继承方式扩展ultralytics功能，不修改原ultralytics文件夹
"""

from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.utils import ops
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
import cv2


class CameraDetectionYOLO(YOLO):
    """
    屏幕正面摄像头检测模型
    
    继承自ultralytics YOLO类，添加摄像头检测特定功能
    """
    
    def __init__(self, model='yolo11n.pt', task=None, verbose=False):
        """
        初始化摄像头检测模型
        
        Args:
            model: 预训练模型路径或模型类型
            task: 任务类型
            verbose: 是否显示详细信息
        """
        super().__init__(model=model, task=task, verbose=verbose)
        self.task = task or 'detect'
        
    def predict_camera_region(
        self, 
        source, 
        conf: float = 0.25, 
        iou: float = 0.7,
        augment: bool = False,
        show_conf: bool = True,
        **kwargs
    ) -> List[Results]:
        """
        专门用于摄像头区域检测的预测方法
        
        Args:
            source: 输入图像（路径、URL、PIL、numpy、tensor）
            conf: 置信度阈值
            iou: NMS的IoU阈值
            augment: 是否使用测试时增强
            show_conf: 是否显示置信度
            
        Returns:
            检测结果列表
        """
        if not hasattr(self, 'overrides'):
            self.overrides = {}
        
        self.overrides.update({
            'conf': conf,
            'iou': iou,
            'augment': augment,
            'show_conf': show_conf,
            **kwargs
        })
        
        return self.predict(source, **self.overrides)
    
    def extract_camera_regions(
        self, 
        source, 
        conf: float = 0.25,
        save_crop: bool = True,
        save_dir: str = 'camera_crops',
        **kwargs
    ) -> Tuple[List[np.ndarray], List[Results]]:
        """
        检测并裁剪摄像头区域
        
        Args:
            source: 输入图像
            conf: 置信度阈值
            save_crop: 是否保存裁剪图片
            save_dir: 裁剪图片保存目录
            
        Returns:
            裁剪的摄像头图像列表，检测结果列表
        """
        results = self.predict_camera_region(source, conf=conf, **kwargs)
        crops = []
        
        for r in results:
            if r.masks is not None:
                for i, mask in enumerate(r.masks.data):
                    if r.boxes.conf[i] >= conf:
                        # 获取检测框
                        box = r.boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = map(int, box)
                        
                        # 裁剪摄像头区域
                        if r.orig_img is not None:
                            crop = r.orig_img[y1:y2, x1:x2]
                            crops.append(crop)
                            
                            if save_crop:
                                import os
                                os.makedirs(save_dir, exist_ok=True)
                                save_path = os.path.join(
                                    save_dir, 
                                    f'camera_{r.path.split("/")[-1].split(".")[0]}_{i}.jpg'
                                )
                                cv2.imwrite(save_path, crop)
        
        return crops, results
    
    def get_camera_position_stats(self, results: List[Results]) -> Dict:
        """
        分析摄像头位置统计信息
        
        Args:
            results: 检测结果列表
            
        Returns:
            位置统计字典
        """
        positions = []
        sizes = []
        
        for r in results:
            if r.boxes is not None:
                for box in r.boxes.xyxy:
                    x1, y1, x2, y2 = box.cpu().numpy()
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    
                    positions.append({
                        'center_x': center_x / r.orig_shape[1],
                        'center_y': center_y / r.orig_shape[0],
                        'relative_width': width / r.orig_shape[1],
                        'relative_height': height / r.orig_shape[0]
                    })
                    sizes.append({'width': width, 'height': height})
        
        if not positions:
            return {}
        
        return {
            'count': len(positions),
            'avg_size': {
                'width': np.mean([s['width'] for s in sizes]),
                'height': np.mean([s['height'] for s in sizes])
            },
            'position_stats': {
                'avg_center_x': np.mean([p['center_x'] for p in positions]),
                'avg_center_y': np.mean([p['center_y'] for p in positions]),
                'std_center_x': np.std([p['center_x'] for p in positions]),
                'std_center_y': np.std([p['center_y'] for p in positions])
            }
        }


class CameraDetectionModel:
    """
    摄像头检测模型包装类
    提供更友好的API接口
    """
    
    def __init__(self, model_path: str = None, device: str = '0'):
        """
        初始化
        
        Args:
            model_path: 模型权重路径，None则使用预训练模型
            device: 设备编号（'0'为GPU，'cpu'为CPU）
        """
        self.device = device
        if model_path:
            self.model = CameraDetectionYOLO(model_path, task='detect', verbose=True)
        else:
            self.model = CameraDetectionYOLO('yolo11n.pt', task='detect', verbose=True)
            
        self.model.to(self.device)
        
    def detect(self, image: np.ndarray, conf: float = 0.25) -> Dict:
        """
        检测摄像头
        
        Args:
            image: 输入图像（numpy数组）
            conf: 置信度阈值
            
        Returns:
            检测结果字典
        """
        results = self.model.predict_camera_region(image, conf=conf)
        
        if not results or len(results) == 0:
            return {'detected': False, 'cameras': []}
        
        r = results[0]
        cameras = []
        
        if r.boxes is not None:
            for i, box in enumerate(r.boxes.xyxy):
                x1, y1, x2, y2 = box.cpu().numpy()
                conf = r.boxes.conf[i].cpu().numpy()
                cls = int(r.boxes.cls[i].cpu().numpy())
                
                cameras.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'class_id': cls,
                    'crop': image[int(y1):int(y2), int(x1):int(x2)]
                })
        
        return {
            'detected': len(cameras) > 0,
            'cameras': cameras,
            'image_size': image.shape[:2]
        }
    
    def detect_and_crop(
        self, 
        image: np.ndarray, 
        conf: float = 0.25,
        padding: int = 10
    ) -> Dict:
        """
        检测并裁剪摄像头区域（带边界扩展）
        
        Args:
            image: 输入图像
            conf: 置信度阈值
            padding: 边界扩展像素数
            
        Returns:
            裁剪结果字典
        """
        result = self.detect(image, conf=conf)
        
        if not result['detected']:
            return result
            
        cropped_cameras = []
        h, w = image.shape[:2]
        
        for cam in result['cameras']:
            x1, y1, x2, y2 = cam['bbox']
            
            # 添加边界扩展
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            
            cropped = image[y1:y2, x1:x2]
            cam_copy = cam.copy()
            cam_copy['crop'] = cropped
            cam_copy['bbox_padded'] = [x1, y1, x2, y2]
            
            cropped_cameras.append(cam_copy)
            
        result['cropped_cameras'] = cropped_cameras
        return result
    
    def batch_detect(self, images: List[np.ndarray], conf: float = 0.25) -> List[Dict]:
        """
        批量检测
        
        Args:
            images: 图像列表
            conf: 置信度阈值
            
        Returns:
            检测结果列表
        """
        results = []
        for image in images:
            results.append(self.detect(image, conf=conf))
        return results
