"""
数据处理和增强模块
Data Processing and Augmentation Module

针对屏幕正面摄像头检测的专用数据处理
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import albumentations as A
from albumentations.core.composition import Compose
import yaml


class CameraDataProcessor:
    """
    摄像头检测数据处理器
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        normalize_mean: List[float] = [0.0, 0.0, 0.0],
        normalize_std: List[float] = [1.0, 1.0, 1.0]
    ):
        """
        初始化数据处理器
        
        Args:
            target_size: 目标图像尺寸 (height, width)
            normalize_mean: 归一化均值
            normalize_std: 归一化标准差
        """
        self.target_size = target_size
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        
    def resize(self, image: np.ndarray) -> np.ndarray:
        """
        调整图像尺寸
        
        Args:
            image: 输入图像
            
        Returns:
            调整后的图像
        """
        return cv2.resize(image, (self.target_size[1], self.target_size[0]))
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        归一化图像
        
        Args:
            image: 输入图像
            
        Returns:
            归一化后的图像
        """
        image = image.astype(np.float32)
        image = (image - np.array(self.normalize_mean)) / np.array(self.normalize_std)
        return image
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        完整预处理流程
        
        Args:
            image: 输入图像
            
        Returns:
            预处理后的图像
        """
        image = self.resize(image)
        image = self.normalize(image)
        return image
    
    def process_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        批量处理图像
        
        Args:
            images: 图像列表
            
        Returns:
            处理后的图像批次 (N, H, W, C)
        """
        processed = [self.preprocess(img) for img in images]
        return np.stack(processed, axis=0)


class CameraAugmentor:
    """
    摄像头检测数据增强器
    
    针对小目标摄像头检测优化的增强策略
    """
    
    def __init__(
        self,
        enabled: bool = True,
        mosaic_prob: float = 0.0,
        mixup_prob: float = 0.0,
        hsv_prob: float = 0.5,
        scale_range: Tuple[float, float] = (0.5, 1.5),
        use_small_target_aug: bool = True
    ):
        """
        初始化增强器
        
        Args:
            enabled: 是否启用增强
            mosaic_prob: Mosaic概率（设为0避免影响小目标定位）
            mixup_prob: MixUp概率
            hsv_prob: HSV增强概率
            scale_range: 缩放范围
            use_small_target_aug: 是否使用小目标专用增强
        """
        self.enabled = enabled
        self.mosaic_prob = mosaic_prob
        self.mixup_prob = mixup_prob
        
        self.transform = self._create_transform(
            hsv_prob=hsv_prob,
            scale_range=scale_range,
            use_small_target_aug=use_small_target_aug
        )
        
    def _create_transform(
        self,
        hsv_prob: float,
        scale_range: Tuple[float, float],
        use_small_target_aug: bool
    ) -> Compose:
        """
        创建增强变换组合
        
        Args:
            hsv_prob: HSV增强概率
            scale_range: 缩放范围
            use_small_target_aug: 是否使用小目标增强
            
        Returns:
            Albumentations变换组合
        """
        transforms = []
        
        # HSV颜色增强 - 帮助处理不同光照条件
        if hsv_prob > 0:
            transforms.append(
                A.OneOf([
                    A.HueSaturationValue(
                        hue_shift_limit=20,
                        sat_shift_limit=30,
                        val_shift_limit=20,
                        p=1.0
                    ),
                    A.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.1,
                        p=1.0
                    )
                ], p=hsv_prob)
            )
        
        # 随机亮度对比度调整
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            )
        )
        
        # 轻微的模糊和锐化 - 模拟不同相机效果
        if use_small_target_aug:
            transforms.append(
                A.OneOf([
                    A.GaussianBlur(blur_limit=3, p=0.3),
                    A.Sharpen(alpha=(0.0, 0.3), p=0.3),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.2)
                ], p=0.5)
            )
        
        # 缩放变换
        transforms.append(
            A.RandomScale(scale_limit=(scale_range[0]-1, scale_range[1]-1), p=0.3)
        )
        
        # 平移变换
        transforms.append(
            A.ShiftScaleRotate(
                shift_limit_x=0.1,
                shift_limit_y=0.1,
                scale_limit=0.0,
                rotate_limit=0,
                p=0.3
            )
        )
        
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels']
            )
        )
    
    def augment(
        self,
        image: np.ndarray,
        bboxes: List[List[float]],
        class_labels: List[int] = None
    ) -> Tuple[np.ndarray, List[List[float]], List[int]]:
        """
        应用数据增强
        
        Args:
            image: 输入图像
            bboxes: YOLO格式边界框 [x_center, y_center, width, height]
            class_labels: 类别标签
            
        Returns:
            增强后的图像、边界框、类别标签
        """
        if not self.enabled or class_labels is None:
            return image, bboxes, class_labels
            
        try:
            result = self.transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
            return result['image'], result['bboxes'], result['class_labels']
        except Exception:
            return image, bboxes, class_labels
    
    def augment_batch(
        self,
        images: List[np.ndarray],
        bboxes_list: List[List[List[float]]],
        class_labels_list: List[List[int]] = None
    ) -> Tuple[List[np.ndarray], List[List[List[float]]], List[List[int]]]:
        """
        批量应用增强
        
        Args:
            images: 图像列表
            bboxes_list: 边界框列表
            class_labels_list: 类别标签列表
            
        Returns:
            增强后的图像、边界框、类别标签
        """
        augmented_images = []
        augmented_bboxes = []
        augmented_labels = []
        
        for i, image in enumerate(images):
            bboxes = bboxes_list[i]
            labels = class_labels_list[i] if class_labels_list else [0] * len(bboxes)
            
            aug_img, aug_bbox, aug_label = self.augment(image, bboxes, labels)
            
            augmented_images.append(aug_img)
            augmented_bboxes.append(aug_bbox)
            augmented_labels.append(aug_label)
            
        return augmented_images, augmented_bboxes, augmented_labels
    
    def set_enabled(self, enabled: bool):
        """
        设置是否启用增强
        
        Args:
            enabled: 是否启用
        """
        self.enabled = enabled
    
    def get_enabled(self) -> bool:
        """
        获取增强启用状态
        
        Returns:
            是否启用
        """
        return self.enabled


class CameraDatasetConverter:
    """
    数据集格式转换器
    支持VOC、COCO、YOLO格式互转
    """
    
    @staticmethod
    def yolo_to_voc(
        bboxes: List[List[float]],
        img_width: int,
        img_height: int
    ) -> List[List[float]]:
        """
        YOLO格式转VOC格式
        
        Args:
            bboxes: YOLO格式 [x_center, y_center, width, height]
            img_width: 图像宽度
            img_height: 图像高度
            
        Returns:
            VOC格式 [x1, y1, x2, y2]
        """
        voc_bboxes = []
        for bbox in bboxes:
            x_center, y_center, width, height = bbox
            x1 = int((x_center - width / 2) * img_width)
            y1 = int((y_center - height / 2) * img_height)
            x2 = int((x_center + width / 2) * img_width)
            y2 = int((y_center + height / 2) * img_height)
            voc_bboxes.append([x1, y1, x2, y2])
        return voc_bboxes
    
    @staticmethod
    def voc_to_yolo(
        bboxes: List[List[float]],
        img_width: int,
        img_height: int
    ) -> List[List[float]]:
        """
        VOC格式转YOLO格式
        
        Args:
            bboxes: VOC格式 [x1, y1, x2, y2]
            img_width: 图像宽度
            img_height: 图像高度
            
        Returns:
            YOLO格式 [x_center, y_center, width, height]
        """
        yolo_bboxes = []
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            x_center = (x1 + x2) / (2 * img_width)
            y_center = (y1 + y2) / (2 * img_height)
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height
            yolo_bboxes.append([x_center, y_center, width, height])
        return yolo_bboxes
    
    @staticmethod
    def coco_to_yolo(
        bboxes: List[List[float]],
        img_width: int,
        img_height: int
    ) -> List[List[float]]:
        """
        COCO格式转YOLO格式
        
        Args:
            bboxes: COCO格式 [x, y, width, height]
            img_width: 图像宽度
            img_height: 图像高度
            
        Returns:
            YOLO格式 [x_center, y_center, width, height]
        """
        yolo_bboxes = []
        for bbox in bboxes:
            x, y, width, height = bbox
            x_center = (x + width / 2) / img_width
            y_center = (y + height / 2) / img_height
            yolo_bboxes.append([x_center, y_center, width / img_width, height / img_height])
        return yolo_bboxes
    
    @staticmethod
    def yolo_to_coco(
        bboxes: List[List[float]],
        img_width: int,
        img_height: int
    ) -> List[List[float]]:
        """
        YOLO格式转COCO格式
        
        Args:
            bboxes: YOLO格式 [x_center, y_center, width, height]
            img_width: 图像宽度
            img_height: 图像高度
            
        Returns:
            COCO格式 [x, y, width, height]
        """
        coco_bboxes = []
        for bbox in bboxes:
            x_center, y_center, width, height = bbox
            x = (x_center - width / 2) * img_width
            y = (y_center - height / 2) * img_height
            coco_bboxes.append([
                x,
                y,
                width * img_width,
                height * img_height
            ])
        return coco_bboxes
    
    @staticmethod
    def convert_dataset_format(
        input_dir: str,
        output_dir: str,
        input_format: str = 'voc',
        output_format: str = 'yolo',
        copy_images: bool = True
    ):
        """
        批量转换数据集格式
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            input_format: 输入格式 (voc/coco/yolo)
            output_format: 输出格式 (voc/coco/yolo)
            copy_images: 是否复制图片
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        # 创建输出目录
        (output_path / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / 'labels').mkdir(parents=True, exist_ok=True)
        
        # 获取所有图片文件
        if input_format in ['voc', 'yolo']:
            img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        elif input_format == 'coco':
            img_extensions = ['*.json']
        else:
            img_extensions = ['*']
        
        # 复制图片
        if copy_images:
            for ext in img_extensions:
                for img_file in input_path.glob(f'images/{ext}'):
                    import shutil
                    shutil.copy(img_file, output_path / 'images' / img_file.name)
        
        # 转换标注文件
        label_files = list(input_path.glob('labels/*.txt'))
        
        for label_file in label_files:
            # 读取原始标注
            with open(label_file, 'r') as f:
                original_bboxes = []
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        bbox = [float(x) for x in parts[1:5]]
                        original_bboxes.append((cls, bbox))
            
            # 假设输入为YOLO格式，获取图片尺寸
            img_name = label_file.stem
            img_extensions = ['jpg', 'jpeg', 'png', 'bmp']
            img_path = None
            for ext in img_extensions:
                test_path = input_path / 'images' / f'{img_name}.{ext}'
                if test_path.exists():
                    img_path = test_path
                    break
            
            if img_path is None:
                continue
                
            img = cv2.imread(str(img_path))
            img_height, img_width = img.shape[:2]
            
            # 根据输入输出格式转换
            bboxes_for_convert = [bbox for _, bbox in original_bboxes]
            
            if input_format == 'voc' and output_format == 'yolo':
                converted = CameraDatasetConverter.voc_to_yolo(bboxes_for_convert, img_width, img_height)
            elif input_format == 'yolo' and output_format == 'voc':
                converted = CameraDatasetConverter.yolo_to_voc(bboxes_for_convert, img_width, img_height)
            elif input_format == 'coco' and output_format == 'yolo':
                converted = CameraDatasetConverter.coco_to_yolo(bboxes_for_convert, img_width, img_height)
            elif input_format == 'yolo' and output_format == 'coco':
                converted = CameraDatasetConverter.yolo_to_coco(bboxes_for_convert, img_width, img_height)
            else:
                converted = bboxes_for_convert
            
            # 保存转换后的标注
            output_label_path = output_path / 'labels' / f'{label_file.name}'
            with open(output_label_path, 'w') as f:
                for (cls, _), bbox in zip(original_bboxes, converted):
                    bbox_str = ' '.join([f'{x:.6f}' for x in bbox])
                    f.write(f'{cls} {bbox_str}\n')
