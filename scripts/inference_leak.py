"""
漏液分割推理脚本
Leak Segmentation Inference Script

功能:
1. 使用训练好的漏液分割模型进行推理
2. 支持单张图片、批量图片推理
3. 保存分割结果、可视化、裁剪区域
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import json
from datetime import datetime


class LeakSegmentationInference:
    """
    漏液分割推理器
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.3,
        min_area: int = 5,
        device: str = '0'
    ):
        """
        初始化推理器

        Args:
            model_path: 漏液分割模型路径
            conf_threshold: 置信度阈值
            min_area: 最小漏液面积 (像素)
            device: 设备
        """
        from models.leak_detector_enhanced import LeakDetectionModelEnhanced

        self.model = LeakDetectionModelEnhanced(model_path, device=device)
        self.conf_threshold = conf_threshold
        self.min_area = min_area
        self.device = device

    def predict_single(
        self,
        image: np.ndarray,
        image_name: str = 'image'
    ) -> Dict:
        """
        单张图像预测

        Args:
            image: 输入图像
            image_name: 图像名称

        Returns:
            预测结果
        """
        results = self.model.model.predict_leak(
            image,
            conf=self.conf_threshold,
            iou=0.5
        )

        if not results or len(results) == 0:
            return {
                'image_name': image_name,
                'has_leak': False,
                'leak_count': 0,
                'leaks': [],
                'timestamp': datetime.now().isoformat()
            }

        r = results[0]
        leaks = []

        if r.masks is not None:
            for i, mask in enumerate(r.masks.data):
                conf = float(r.boxes.conf[i].cpu().numpy())
                if conf >= self.conf_threshold:
                    # 计算漏液面积
                    mask_np = mask.cpu().numpy()
                    area = int(np.sum(mask_np > 0))

                    if area >= self.min_area:
                        # 获取边界框
                        bbox = r.boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = [int(x) for x in bbox]

                        leaks.append({
                            'index': i,
                            'area': area,
                            'confidence': conf,
                            'bbox': [x1, y1, x2, y2],
                            'mask': mask_np,
                            'class_id': int(r.boxes.cls[i].cpu().numpy())
                        })

        return {
            'image_name': image_name,
            'has_leak': len(leaks) > 0,
            'leak_count': len(leaks),
            'leaks': leaks,
            'timestamp': datetime.now().isoformat()
        }

    def visualize_results(
        self,
        image: np.ndarray,
        result: Dict,
        show_mask: bool = True,
        show_bbox: bool = True,
        show_label: bool = True
    ) -> np.ndarray:
        """
        可视化预测结果

        Args:
            image: 输入图像
            result: 预测结果
            show_mask: 是否显示掩码
            show_bbox: 是否显示边界框
            show_label: 是否显示标签

        Returns:
            可视化图像
        """
        vis_image = image.copy()

        if not result['has_leak']:
            return vis_image

        colors = [
            (0, 0, 255),    # 红色
            (255, 0, 0),    # 蓝色
            (0, 255, 0),    # 绿色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 品红
        ]

        for leak in result['leaks']:
            color = colors[leak['index'] % len(colors)]
            x1, y1, x2, y2 = leak['bbox']
            conf = leak['confidence']
            area = leak['area']

            # 绘制掩码 (半透明)
            if show_mask and 'mask' in leak:
                mask = leak['mask']
                colored_mask = np.zeros_like(vis_image)
                colored_mask[mask > 0] = color
                vis_image = cv2.addWeighted(vis_image, 0.7, colored_mask, 0.3, 0)

            # 绘制边界框
            if show_bbox:
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            # 绘制标签
            if show_label:
                label_text = f'Leak {conf:.2f} ({area}px²)'
                (text_w, text_h), _ = cv2.getTextSize(
                    label_text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    2
                )

                # 标签背景
                cv2.rectangle(
                    vis_image,
                    (x1, y1 - text_h - 10),
                    (x1 + text_w, y1),
                    color,
                    -1
                )

                # 标签文字
                cv2.putText(
                    vis_image,
                    label_text,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

        return vis_image

    def save_results(
        self,
        image: np.ndarray,
        result: Dict,
        output_dir: str,
        save_image: bool = True,
        save_mask: bool = True,
        save_crop: bool = True
    ):
        """
        保存预测结果

        Args:
            image: 原始图像
            result: 预测结果
            output_dir: 输出目录
            save_image: 是否保存可视化图像
            save_mask: 是否保存掩码
            save_crop: 是否保存裁剪区域
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        image_name = result['image_name']

        # 保存可视化图像
        if save_image:
            vis_image = self.visualize_results(image, result)
            vis_path = output_path / f"{image_name}_visualized.jpg"
            cv2.imwrite(str(vis_path), vis_image)

        # 保存掩码
        if save_mask and result['has_leak']:
            mask_dir = output_path / 'masks'
            mask_dir.mkdir(exist_ok=True)

            for leak in result['leaks']:
                mask = leak['mask']
                mask_path = mask_dir / f"{image_name}_leak_{leak['index']}.png"
                cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))

        # 保存裁剪区域
        if save_crop and result['has_leak']:
            crop_dir = output_path / 'crops'
            crop_dir.mkdir(exist_ok=True)

            for leak in result['leaks']:
                x1, y1, x2, y2 = leak['bbox']
                crop = image[y1:y2, x1:x2]
                crop_path = crop_dir / f"{image_name}_leak_{leak['index']}.jpg"
                cv2.imwrite(str(crop_path), crop)

        # 保存JSON结果
        json_result = {
            'image_name': result['image_name'],
            'has_leak': result['has_leak'],
            'leak_count': result['leak_count'],
            'timestamp': result['timestamp'],
            'leaks': [
                {
                    'index': l['index'],
                    'area': l['area'],
                    'confidence': l['confidence'],
                    'bbox': l['bbox']
                }
                for l in result['leaks']
            ]
        }

        json_path = output_path / f"{image_name}_result.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_result, f, indent=2, ensure_ascii=False)

    def predict_batch(
        self,
        images: List[np.ndarray],
        image_names: List[str],
        output_dir: str,
        save_results: bool = True
    ) -> List[Dict]:
        """
        批量预测

        Args:
            images: 图像列表
            image_names: 图像名称列表
            output_dir: 输出目录
            save_results: 是否保存结果

        Returns:
            预测结果列表
        """
        results = []

        for image, name in tqdm(zip(images, image_names), total=len(images)):
            result = self.predict_single(image, name)

            if save_results:
                img_output_dir = Path(output_dir) / name
                self.save_results(image, result, str(img_output_dir))

            results.append(result)

        return results

    def predict_directory(
        self,
        input_dir: str,
        output_dir: str,
        extensions: Tuple[str] = ('.jpg', '.jpeg', '.png', '.bmp')
    ) -> Tuple[List[Dict], Dict]:
        """
        处理目录中的所有图像

        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            extensions: 支持的文件扩展名

        Returns:
            预测结果列表，统计信息
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)

        # 获取所有图片
        image_files = []
        for ext in extensions:
            image_files.extend(input_path.glob(f'*{ext}'))
            image_files.extend(input_path.glob(f'*{ext.upper()}'))

        image_files = sorted([f for f in image_files if f.is_file()])

        results = []
        stats = {
            'total_images': len(image_files),
            'with_leaks': 0,
            'total_leaks': 0,
            'failed': 0
        }

        print(f"处理 {len(image_files)} 张图片...")

        for img_file in tqdm(image_files):
            try:
                image = cv2.imread(str(img_file))
                if image is None:
                    stats['failed'] += 1
                    continue

                result = self.predict_single(image, img_file.stem)

                img_output_dir = output_path / img_file.stem
                self.save_results(image, result, str(img_output_dir))

                results.append(result)

                if result['has_leak']:
                    stats['with_leaks'] += 1
                    stats['total_leaks'] += result['leak_count']

            except Exception as e:
                print(f"处理 {img_file.name} 时出错: {e}")
                stats['failed'] += 1

        # 保存汇总JSON
        summary = {
            'timestamp': datetime.now().isoformat(),
            'stats': stats,
            'results': results
        }

        summary_path = output_path / 'summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n处理完成:")
        print(f"  总图片数: {stats['total_images']}")
        print(f"  有漏液: {stats['with_leaks']}")
        print(f"  总漏液数: {stats['total_leaks']}")
        print(f"  失败: {stats['failed']}")
        print(f"  输出目录: {output_dir}")

        return results, stats


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='漏液分割推理')

    parser.add_argument('--model', type=str, required=True,
                        help='漏液分割模型路径')
    parser.add_argument('--source', type=str, required=True,
                        help='输入源: 单张图片路径或图片目录')
    parser.add_argument('--output_dir', type=str, default='leak_inference_output',
                        help='输出目录')
    parser.add_argument('--conf', type=float, default=0.3,
                        help='置信度阈值')
    parser.add_argument('--min_area', type=int, default=5,
                        help='最小漏液面积 (像素)')
    parser.add_argument('--device', type=str, default='0',
                        help='设备')
    parser.add_argument('--save_image', action='store_true', default=True,
                        help='保存可视化图像')
    parser.add_argument('--save_mask', action='store_true', default=True,
                        help='保存掩码')
    parser.add_argument('--save_crop', action='store_true', default=True,
                        help='保存裁剪区域')

    args = parser.parse_args()

    print("=" * 60)
    print("漏液分割推理")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"输入: {args.source}")
    print(f"置信度阈值: {args.conf}")
    print(f"最小漏液面积: {args.min_area} 像素")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)

    # 初始化推理器
    inferencer = LeakSegmentationInference(
        model_path=args.model,
        conf_threshold=args.conf,
        min_area=args.min_area,
        device=args.device
    )

    # 根据输入类型处理
    input_path = Path(args.source)

    if input_path.is_file():
        # 单张图像
        image = cv2.imread(str(input_path))
        if image is None:
            print(f"错误: 无法读取图像: {input_path}")
            return

        result = inferencer.predict_single(image, input_path.stem)
        inferencer.save_results(
            image, result,
            Path(args.output_dir) / input_path.stem,
            save_image=args.save_image,
            save_mask=args.save_mask,
            save_crop=args.save_crop
        )

        print(f"\n结果:")
        print(f"  图像: {input_path.name}")
        print(f"  有漏液: {'是' if result['has_leak'] else '否'}")
        print(f"  漏液数: {result['leak_count']}")

        if result['has_leak']:
            for leak in result['leaks']:
                print(f"    漏液 {leak['index']+1}: 面积={leak['area']}px², 置信度={leak['confidence']:.4f}")

    elif input_path.is_dir():
        # 目录
        results, stats = inferencer.predict_directory(
            str(input_path),
            output_dir=args.output_dir
        )

    print(f"\n输出保存在: {args.output_dir}")


if __name__ == '__main__':
    main()
