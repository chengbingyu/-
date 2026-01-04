"""
高级主动学习：查找潜在漏液样本
Advanced Active Learning for Finding Potential Leak Samples

集成先进技术:
1. 不确定性采样
2. 置信度采样
3. 多样性采样
4. CLAHE增强推理
"""

import os
import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import argparse
from tqdm import tqdm

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
import sys
sys.path.insert(0, str(PROJECT_ROOT))

from models.leak_detector_enhanced import LeakDetectionModelEnhanced


def find_potential_leaks_advanced(
    leak_model_path: str,
    images_dir: str,
    output_dir: str,
    conf: float = 0.3,
    min_area: int = 5,
    max_samples: int = 200,
    device: str = '0',
    use_preprocessing: bool = True,
    use_tta: bool = False,
    save_crops: bool = True,
    save_annotated: bool = True,
    diversity_sampling: bool = True
):
    """
    使用主动学习查找潜在漏液样本
    
    Args:
        leak_model_path: 漏液分割模型路径
        images_dir: 大数据集图片目录
        output_dir: 输出目录
        conf: 推理置信度阈值
        min_area: 最小漏液面积
        max_samples: 最大样本数
        device: 设备
        use_preprocessing: 是否使用CLAHE增强预处理
        use_tta: 是否使用测试时增强
        save_crops: 是否保存漏液区域裁剪
        save_annotated: 是否保存标注图片
        diversity_sampling: 是否使用多样性采样
    """
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if save_crops:
        crops_dir = output_path / 'crops'
        crops_dir.mkdir(exist_ok=True)
    
    if save_annotated:
        annotated_dir = output_path / 'annotated'
        annotated_dir.mkdir(exist_ok=True)
    
    potential_dir = output_path / 'potential_leaks'
    potential_dir.mkdir(exist_ok=True)
    
    # 加载模型
    print(f"加载模型: {leak_model_path}")
    model = LeakDetectionModelEnhanced(leak_model_path, device=device)
    
    # 获取所有图片
    images_path = Path(images_dir)
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(images_path.rglob(ext))
    
    print(f"找到 {len(image_files)} 张图片")
    
    # 存储所有候选样本及其评分
    candidates = []
    
    # 推理
    print("\n推理中...")
    for image_file in tqdm(image_files):
        # 读取图像
        image = cv2.imread(str(image_file))
        if image is None:
            continue
        
        # 主动学习评分
        score_result = model.active_learning_score(image, min_area=min_area)
        
        if score_result['score'] > 0:
            candidates.append({
                'image_path': str(image_file),
                'score': score_result['score'],
                'has_leak': score_result['has_leak'],
                'leak_count': score_result['leak_count'],
                'total_area': score_result['total_area'],
                'uncertainty': score_result['uncertainty']
            })
    
    print(f"找到 {len(candidates)} 个候选样本")
    
    # 按评分排序
    candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)
    
    # 多样性采样 (聚类)
    if diversity_sampling and len(candidates) > max_samples:
        candidates = diversity_sample(candidates, max_samples)
    else:
        candidates = candidates[:max_samples]
    
    print(f"选择 {len(candidates)} 个样本进行人工审核")
    
    # 保存结果和图片
    results = []
    
    print("\n保存结果...")
    for i, candidate in enumerate(tqdm(candidates)):
        image_path = candidate['image_path']
        image = cv2.imread(image_path)
        
        if image is None:
            continue
        
        # 检测漏液
        result = model.detect(
            image,
            conf=conf,
            use_preprocessing=use_preprocessing,
            use_tta=use_tta
        )
        
        # 保存候选图片
        candidate_name = f"candidate_{i:04d}_{Path(image_path).stem}.jpg"
        candidate_path = potential_dir / candidate_name
        cv2.imwrite(str(candidate_path), image)
        
        result_item = {
            'index': i,
            'candidate_name': candidate_name,
            'original_path': image_path,
            'score': candidate['score'],
            'has_leak': result['detected'],
            'leak_count': result['leak_count'],
            'total_area': result['total_area'],
            'uncertainty': candidate['uncertainty'],
            'severity': result['severity']
        }
        
        if save_annotated and result['detected']:
            # 绘制标注
            annotated = image.copy()
            
            # 使用增强模型获取预测结果
            from models.leak_detector_enhanced import EnhancedLeakDetectionYOLO
            enhanced_model = EnhancedLeakDetectionYOLO(leak_model_path, task='segment')
            pred_results = enhanced_model.predict_leak(image, conf=conf, use_preprocessing=use_preprocessing)
            
            if pred_results and len(pred_results) > 0:
                r = pred_results[0]
                if r.masks is not None:
                    for j, mask in enumerate(r.masks.data):
                        mask_np = mask.cpu().numpy()
                        mask_uint8 = (mask_np * 255).astype(np.uint8)
                        
                        # 找到轮廓
                        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        for contour in contours:
                            # 绘制轮廓
                            cv2.drawContours(annotated, [contour], -1, (0, 0, 255), 2)
                            
                            # 计算面积
                            area = cv2.contourArea(contour)
                            
                            # 获取边界框
                            x, y, w, h = cv2.boundingRect(contour)
                            
                            # 绘制边界框和标签
                            label = f"Leak: {area}px²"
                            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                            cv2.putText(annotated, label, (x, y - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 保存标注图片
            annotated_name = f"annotated_{i:04d}_{Path(image_path).stem}.jpg"
            annotated_path = annotated_dir / annotated_name
            cv2.imwrite(str(annotated_path), annotated)
            
            result_item['annotated_image'] = annotated_name
        
        if save_crops and result['detected']:
            # 保存漏液区域裁剪
            leak_regions = model.model.extract_leak_regions(image, conf=conf)
            
            for j, crop in enumerate(leak_regions):
                crop_name = f"crop_{i:04d}_{j:02d}_{Path(image_path).stem}.jpg"
                crop_path = crops_dir / crop_name
                cv2.imwrite(str(crop_path), crop)
        
        results.append(result_item)
    
    # 保存JSON结果
    json_path = output_path / 'potential_leaks_advanced.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n完成！")
    print(f"  候选样本: {len(candidates)}")
    print(f"  结果JSON: {json_path}")
    print(f"  候选图片: {potential_dir}")
    if save_annotated:
        print(f"  标注图片: {annotated_dir}")
    if save_crops:
        print(f"  裁剪图片: {crops_dir}")
    
    # 统计
    detected_count = sum(1 for r in results if r['has_leak'])
    print(f"\n统计:")
    print(f"  检测到漏液: {detected_count}/{len(results)}")
    print(f"  平均评分: {np.mean([r['score'] for r in results]):.4f}")
    print(f"  平均不确定性: {np.mean([r['uncertainty'] for r in results]):.4f}")
    
    return results


def diversity_sample(candidates: List[Dict], max_samples: int) -> List[Dict]:
    """
    多样性采样 (K-Means聚类)
    
    选择评分高且具有代表性的样本
    
    Args:
        candidates: 候选样本列表
        max_samples: 最大样本数
        
    Returns:
        采样后的样本列表
    """
    if len(candidates) <= max_samples:
        return candidates
    
    from sklearn.cluster import KMeans
    
    # 提取特征
    features = []
    for c in candidates:
        features.append([
            c['score'],
            c['leak_count'],
            c['total_area'],
            c['uncertainty']
        ])
    
    features = np.array(features)
    
    # 归一化
    features = (features - features.min(axis=0)) / (features.max(axis=0) - features.min(axis=0) + 1e-6)
    
    # K-Means聚类
    kmeans = KMeans(n_clusters=max_samples, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    
    # 从每个簇中选择评分最高的样本
    selected_indices = []
    for i in range(max_samples):
        cluster_indices = np.where(labels == i)[0]
        if len(cluster_indices) > 0:
            # 选择评分最高的
            best_idx = cluster_indices[np.argmax([candidates[idx]['score'] for idx in cluster_indices])]
            selected_indices.append(best_idx)
    
    selected_candidates = [candidates[i] for i in selected_indices]
    
    # 按评分重新排序
    selected_candidates = sorted(selected_candidates, key=lambda x: x['score'], reverse=True)
    
    return selected_candidates


def parse_args():
    parser = argparse.ArgumentParser(description='高级主动学习: 查找潜在漏液样本')
    
    parser.add_argument('--leak_model', type=str, required=True,
                        help='漏液分割模型路径')
    parser.add_argument('--images_dir', type=str, required=True,
                        help='大数据集图片目录')
    parser.add_argument('--output_dir', type=str, default='potential_leaks_advanced_output',
                        help='输出目录')
    parser.add_argument('--conf', type=float, default=0.3,
                        help='推理置信度阈值')
    parser.add_argument('--min_area', type=int, default=5,
                        help='最小漏液面积')
    parser.add_argument('--max_samples', type=int, default=200,
                        help='最大样本数')
    parser.add_argument('--device', type=str, default='0',
                        help='设备')
    parser.add_argument('--use_preprocessing', action='store_true', default=True,
                        help='使用CLAHE增强预处理')
    parser.add_argument('--use_tta', action='store_true', default=False,
                        help='使用测试时增强')
    parser.add_argument('--save_crops', action='store_true', default=True,
                        help='保存漏液区域裁剪')
    parser.add_argument('--save_annotated', action='store_true', default=True,
                        help='保存标注图片')
    parser.add_argument('--diversity_sampling', action='store_true', default=True,
                        help='使用多样性采样')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    find_potential_leaks_advanced(
        leak_model_path=args.leak_model,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        conf=args.conf,
        min_area=args.min_area,
        max_samples=args.max_samples,
        device=args.device,
        use_preprocessing=args.use_preprocessing,
        use_tta=args.use_tta,
        save_crops=args.save_crops,
        save_annotated=args.save_annotated,
        diversity_sampling=args.diversity_sampling
    )
