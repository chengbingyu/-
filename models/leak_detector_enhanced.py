"""
增强版摄像头漏液检测模型
Enhanced Camera Leak Detection Model

集成先进技术:
1. CLAHE对比度增强
2. 边缘增强
3. 不确定性采样
4. 形态学后处理
5. 测试时增强(TTA)
"""

import cv2
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple
from ultralytics import YOLO
from ultralytics.engine.results import Results
from skimage import exposure
from scipy import ndimage


class EnhancedLeakDetectionYOLO(YOLO):
    """
    增强版漏液检测模型
    
    针对黑色、不规则、小目标漏液优化
    """
    
    def __init__(self, model='yolo11n-seg.pt', task=None, verbose=False):
        super().__init__(model=model, task=task or 'segment', verbose=verbose)
        self.task = task or 'segment'
        
    def preprocess_enhanced(self, image: np.ndarray) -> np.ndarray:
        """
        增强预处理: CLAHE对比度增强 + 边缘增强
        
        Args:
            image: BGR图像
            
        Returns:
            增强后的图像
        """
        # 1. CLAHE对比度增强 (增强黑色漏液与黑色摄像头的对比度)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # 2. 边缘增强 (高斯模糊 + 锐化)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
        sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
        
        return sharpened
    
    def predict_leak(
        self,
        source,
        conf: float = 0.3,
        iou: float = 0.5,
        use_preprocessing: bool = True,
        **kwargs
    ) -> List[Results]:
        """
        增强预测方法
        
        Args:
            source: 输入图像
            conf: 置信度阈值
            iou: NMS的IoU阈值
            use_preprocessing: 是否使用增强预处理
            
        Returns:
            检测结果列表
        """
        if not hasattr(self, 'overrides'):
            self.overrides = {}
        
        # 如果使用增强预处理
        if use_preprocessing and isinstance(source, np.ndarray):
            # 保存原始图像用于后处理
            original = source.copy()
            source = self.preprocess_enhanced(source)
            kwargs['_original_image'] = original
        
        self.overrides.update({
            'conf': conf,
            'iou': iou,
            'augment': kwargs.get('augment', False),
            **kwargs
        })
        
        return self.predict(source, **self.overrides)
    
    def predict_with_tta(
        self,
        image: np.ndarray,
        conf: float = 0.3,
        iou: float = 0.5,
        **kwargs
    ) -> List[Results]:
        """
        测试时增强 (TTA)
        
        对图像进行多种增强，融合预测结果
        
        Args:
            image: 输入图像
            conf: 置信度阈值
            iou: NMS的IoU阈值
            
        Returns:
            融合后的检测结果
        """
        # 生成增强图像
        augmentations = []
        
        # 原始图像
        augmentations.append(('original', image))
        
        # 水平翻转
        flip_h = cv2.flip(image, 1)
        augmentations.append(('flip_h', flip_h))
        
        # 垂直翻转
        flip_v = cv2.flip(image, 0)
        augmentations.append(('flip_v', flip_v))
        
        # 亮度增强
        bright = cv2.convertScaleAbs(image, alpha=1.2, beta=20)
        augmentations.append(('bright', bright))
        
        # 对比度增强
        contrast = cv2.convertScaleAbs(image, alpha=1.3, beta=0)
        augmentations.append(('contrast', contrast))
        
        # 收集所有预测
        all_predictions = []
        
        for aug_name, aug_img in augmentations:
            results = self.predict_leak(aug_img, conf=conf, iou=iou, **kwargs)
            all_predictions.append((aug_name, results))
        
        # 融合预测结果 (简单投票)
        return self._ensemble_predictions(all_predictions, conf)
    
    def _ensemble_predictions(
        self,
        all_predictions: List[Tuple[str, List[Results]]],
        conf_threshold: float = 0.3
    ) -> List[Results]:
        """
        融合多个预测结果
        
        Args:
            all_predictions: 所有预测结果列表
            conf_threshold: 置信度阈值
            
        Returns:
            融合后的结果
        """
        # 简单融合: 使用第一个结果作为模板，融合其他结果
        if len(all_predictions) == 0:
            return []
        
        # 使用原始图像的结果
        base_results = all_predictions[0][1]
        
        # TODO: 实现更复杂的融合策略 (如NMS、投票等)
        return base_results
    
    def detect_micro_leaks(
        self,
        image: np.ndarray,
        min_area: int = 5,
        conf: float = 0.3,
        use_preprocessing: bool = True,
        use_tta: bool = False
    ) -> Dict:
        """
        检测微小漏液 (增强版)
        
        Args:
            image: 输入图像
            min_area: 最小漏液面积阈值
            conf: 置信度阈值
            use_preprocessing: 是否使用增强预处理
            use_tta: 是否使用测试时增强
            
        Returns:
            漏液检测结果
        """
        # 选择预测方法
        if use_tta:
            results = self.predict_with_tta(image, conf=conf)
        else:
            results = self.predict_leak(image, conf=conf, use_preprocessing=use_preprocessing)
        
        if not results or len(results) == 0:
            return {
                'detected': False,
                'leak_count': 0,
                'total_area': 0,
                'leaks': [],
                'uncertainty': 1.0
            }
        
        r = results[0]
        leaks = []
        uncertainties = []
        
        if r.masks is not None:
            for i, mask in enumerate(r.masks.data):
                if r.boxes.conf[i] >= conf:
                    # 计算漏液区域面积
                    mask_np = mask.cpu().numpy()
                    area = int(np.sum(mask_np > 0))
                    
                    if area >= min_area:
                        # 计算不确定性 (基于掩码质量)
                        uncertainty = self._calculate_mask_uncertainty(mask_np)
                        uncertainties.append(uncertainty)
                        
                        leaks.append({
                            'index': i,
                            'area': area,
                            'confidence': float(r.boxes.conf[i]),
                            'uncertainty': uncertainty,
                            'class_id': int(r.boxes.cls[i])
                        })
        
        total_area = sum(leak['area'] for leak in leaks)
        avg_uncertainty = np.mean(uncertainties) if uncertainties else 1.0
        
        return {
            'detected': len(leaks) > 0,
            'leak_count': len(leaks),
            'total_area': total_area,
            'leaks': leaks,
            'uncertainty': avg_uncertainty
        }
    
    def _calculate_mask_uncertainty(self, mask: np.ndarray) -> float:
        """
        计算掩码不确定性
        
        基于掩码边缘的平滑度
        
        Args:
            mask: 掩码数组
            
        Returns:
            不确定性分数 (0-1)
        """
        # 计算掩码边缘
        edges = cv2.Canny((mask * 255).astype(np.uint8), 100, 200)
        
        # 计算边缘像素占比
        edge_pixels = np.sum(edges > 0)
        total_pixels = mask.size
        
        # 边缘占比越高，不确定性越高
        uncertainty = edge_pixels / total_pixels
        
        return min(uncertainty * 10, 1.0)  # 归一化到0-1
    
    def classify_leak_severity(self, leak_result: Dict) -> str:
        """
        漏液严重程度分类 (增强版)
        
        考虑不确定性
        
        Args:
            leak_result: 漏液检测结果
            
        Returns:
            严重程度等级: 'none', 'minor', 'moderate', 'severe'
        """
        if not leak_result['detected']:
            return 'none'
        
        count = leak_result['leak_count']
        total_area = leak_result['total_area']
        uncertainty = leak_result.get('uncertainty', 0.5)
        
        # 考虑不确定性，降低置信度高的检测的严重程度
        confidence_factor = 1.0 - uncertainty * 0.3
        adjusted_area = total_area * confidence_factor
        
        if count == 0:
            return 'none'
        elif count == 1 and adjusted_area < 50:
            return 'minor'
        elif count <= 3 and adjusted_area < 200:
            return 'moderate'
        else:
            return 'severe'
    
    def postprocess_masks(
        self,
        masks: np.ndarray,
        min_area: int = 10,
        filter_by_shape: bool = True
    ) -> List[np.ndarray]:
        """
        后处理掩码 (形态学操作 + 形状过滤)
        
        Args:
            masks: 掩码数组 (N x H x W)
            min_area: 最小面积
            filter_by_shape: 是否根据形状过滤
            
        Returns:
            后处理后的掩码列表
        """
        processed_masks = []
        
        for i, mask in enumerate(masks):
            mask_np = mask.cpu().numpy()
            mask_uint8 = (mask_np * 255).astype(np.uint8)
            
            # 1. 形态学闭运算 (连接断裂区域)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            closed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel, iterations=2)
            
            # 2. 形态学开运算 (去除噪点)
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # 3. 形状过滤
            if filter_by_shape:
                # 查找轮廓
                contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                filtered_contours = []
                for contour in contours:
                    area = cv2.contourArea(contour)
                    
                    if area >= min_area:
                        # 计算轮廓特征
                        perimeter = cv2.arcLength(contour, True)
                        
                        # 凸性检测
                        hull = cv2.convexHull(contour)
                        hull_area = cv2.contourArea(hull)
                        convexity = area / hull_area if hull_area > 0 else 0
                        
                        # 形状不规则度 (周长/面积比)
                        irregularity = perimeter / np.sqrt(area) if area > 0 else 0
                        
                        # 过滤太规则的区域 (可能是误检)
                        if convexity < 0.95 or irregularity > 10.0:
                            filtered_contours.append(contour)
                
                # 绘制过滤后的轮廓
                filtered_mask = np.zeros_like(opened)
                cv2.drawContours(filtered_mask, filtered_contours, -1, 255, -1)
                
                processed_masks.append(filtered_mask)
            else:
                processed_masks.append(opened)
        
        return processed_masks


class LeakDetectionModelEnhanced:
    """
    增强版漏液检测模型包装类
    集成所有先进技术
    """
    
    def __init__(self, model_path: str = None, device: str = '0'):
        self.device = device
        if model_path:
            self.model = EnhancedLeakDetectionYOLO(model_path, task='segment', verbose=True)
        else:
            self.model = EnhancedLeakDetectionYOLO('yolo11n-seg.pt', task='segment', verbose=True)
        
        self.model.to(self.device)
        
    def detect(
        self,
        image: np.ndarray,
        conf: float = 0.3,
        use_preprocessing: bool = True,
        use_tta: bool = False
    ) -> Dict:
        """
        检测漏液 (增强版)
        
        Args:
            image: 输入图像
            conf: 置信度阈值
            use_preprocessing: 是否使用增强预处理
            use_tta: 是否使用测试时增强
            
        Returns:
            检测结果字典
        """
        result = self.model.detect_micro_leaks(
            image,
            conf=conf,
            use_preprocessing=use_preprocessing,
            use_tta=use_tta
        )
        severity = self.model.classify_leak_severity(result)
        
        result['severity'] = severity
        return result
    
    def batch_detect(
        self,
        images: List[np.ndarray],
        conf: float = 0.3,
        use_preprocessing: bool = True
    ) -> List[Dict]:
        """
        批量检测
        
        Args:
            images: 图像列表
            conf: 置信度阈值
            use_preprocessing: 是否使用增强预处理
            
        Returns:
            检测结果列表
        """
        results = []
        for image in images:
            results.append(self.detect(image, conf=conf, use_preprocessing=use_preprocessing))
        return results
    
    def active_learning_score(
        self,
        image: np.ndarray,
        min_area: int = 5
    ) -> Dict:
        """
        主动学习评分
        
        计算图像值得标注的概率 (结合置信度和不确定性)
        
        Args:
            image: 输入图像
            min_area: 最小漏液面积
            
        Returns:
            评分结果
        """
        result = self.model.detect_micro_leaks(image, min_area=min_area, conf=0.3)
        
        if not result['detected']:
            return {
                'score': 0.0,
                'has_leak': False,
                'reason': 'no_leak_detected'
            }
        
        # 计算得分
        # 得分 = max_conf * 0.7 + (1 - uncertainty) * 0.3
        max_conf = max(leak['confidence'] for leak in result['leaks'])
        avg_uncertainty = result.get('uncertainty', 0.5)
        
        score = max_conf * 0.7 + (1 - avg_uncertainty) * 0.3
        
        # 考虑漏液数量和面积
        if result['leak_count'] >= 2:
            score *= 1.2  # 多个漏液更有价值
        if result['total_area'] > 50:
            score *= 1.1  # 较大面积更有价值
        
        score = min(score, 1.0)
        
        return {
            'score': score,
            'has_leak': True,
            'leak_count': result['leak_count'],
            'total_area': result['total_area'],
            'uncertainty': avg_uncertainty,
            'reason': 'potential_leak'
        }


# 增强版漏液检测最佳实践配置
ENHANCED_LEAK_DETECTION_CONFIG = {
    'model': 'yolo11n-seg.pt',
    'epochs': 500,
    'imgsz': 640,
    'batch': 8,
    'lr0': 0.001,
    'cos_lr': True,
    'optimizer': 'AdamW',
    
    # 数据增强 (针对小样本和微小漏液)
    'mosaic': 1.0,
    'mixup': 0.15,
    'copy_paste': 0.5,
    
    # 针对黑色漏液的增强
    'hsv_h': 0.02,
    'hsv_s': 0.8,
    'hsv_v': 0.5,
    
    # 几何增强
    'degrees': 10.0,
    'translate': 0.2,
    'scale': 0.8,
    'shear': 5.0,
    'flipud': 0.5,
    'fliplr': 0.5,
    
    # 损失权重 (分割任务)
    'box': 7.5,
    'cls': 0.5,
    'dfl': 1.5,
    'mask': 2.0,
    
    # 训练配置
    'patience': 150,
    'warmup_epochs': 10,
    'close_mosaic': 20,
    'amp': True,  # 混合精度训练
}
