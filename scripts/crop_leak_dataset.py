"""
裁剪摄像头并转换漏液标注
Crop Camera and Convert Leak Labels

功能:
1. 使用训练好的摄像头检测模型检测摄像头位置
2. 裁剪出摄像头区域
3. 转换漏液标注坐标到裁剪后的图片
4. 生成漏液分割数据集
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import shutil


class LeakDatasetCropper:
    """
    漏液数据集裁剪器
    """

    def __init__(
        self,
        camera_model_path: str,
        conf_threshold: float = 0.5,
        padding: int = 20,
        device: str = '0'
    ):
        """
        初始化裁剪器

        Args:
            camera_model_path: 摄像头检测模型路径
            conf_threshold: 置信度阈值
            padding: 裁剪边界扩展像素 (留出更多边界)
            device: 设备
        """
        from models.camera_detector import CameraDetectionYOLO

        self.camera_model = CameraDetectionYOLO(camera_model_path, task='detect')
        self.camera_model.to(device)
        self.conf_threshold = conf_threshold
        self.padding = padding
        self.device = device

    def detect_camera(self, image: np.ndarray) -> Optional[Dict]:
        """
        检测摄像头位置

        Args:
            image: 输入图像

        Returns:
            摄像头边界框信息
        """
        results = self.camera_model.predict_camera_region(image, conf=self.conf_threshold)

        if not results or len(results) == 0:
            return None

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return None

        # 取置信度最高的一个摄像头
        best_idx = np.argmax(r.boxes.conf.cpu().numpy())
        box = r.boxes.xyxy[best_idx].cpu().numpy()
        conf = float(r.boxes.conf[best_idx].cpu().numpy())

        return {
            'bbox': [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
            'confidence': conf
        }

    def crop_image_with_padding(
        self,
        image: np.ndarray,
        bbox: List[int],
        padding: Optional[int] = None
    ) -> Tuple[np.ndarray, List[int]]:
        """
        带边界的图像裁剪

        Args:
            image: 输入图像
            bbox: 边界框 [x1, y1, x2, y2]
            padding: 边界扩展像素

        Returns:
            裁剪后的图像, 扩展后的边界框
        """
        if padding is None:
            padding = self.padding

        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox

        # 添加边界扩展
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        # 裁剪
        cropped = image[y1:y2, x1:x2]

        return cropped, [x1, y1, x2, y2]

    def convert_leak_labels(
        self,
        original_labels: List[List[float]],
        crop_bbox: List[int],
        original_img_size: Tuple[int, int]
    ) -> List[List[float]]:
        """
        转换漏液标注坐标

        Args:
            original_labels: 原始标注 [[x_center_norm, y_center_norm, width_norm, height_norm], ...]
            crop_bbox: 裁剪边界框 [x1, y1, x2, y2]
            original_img_size: 原始图像尺寸 (height, width)

        Returns:
            转换后的标注 (YOLO格式)
        """
        orig_h, orig_w = original_img_size
        x1_crop, y1_crop, x2_crop, y2_crop = crop_bbox
        crop_w = x2_crop - x1_crop
        crop_h = y2_crop - y1_crop

        converted_labels = []

        for label in original_labels:
            x_center_norm, y_center_norm, w_norm, h_norm = label[1:]

            # 转换为原始图像像素坐标
            x_center = x_center_norm * orig_w
            y_center = y_center_norm * orig_h
            w = w_norm * orig_w
            h = h_norm * orig_h

            # 计算四个角点
            x_min = x_center - w / 2
            y_min = y_center - h / 2
            x_max = x_center + w / 2
            y_max = y_center + h / 2

            # 检查是否在裁剪区域内
            # 允许部分重叠，至少有50%在裁剪区域内
            overlap_x_min = max(x_min, x1_crop)
            overlap_y_min = max(y_min, y1_crop)
            overlap_x_max = min(x_max, x2_crop)
            overlap_y_max = min(y_max, y2_crop)

            overlap_area = max(0, overlap_x_max - overlap_x_min) * max(0, overlap_y_max - overlap_y_min)
            original_area = w * h

            if overlap_area / original_area < 0.5:
                # 重叠度不够，跳过这个标注
                continue

            # 计算裁剪后的坐标
            new_x_min = max(x_min, x1_crop) - x1_crop
            new_y_min = max(y_min, y1_crop) - y1_crop
            new_x_max = min(x_max, x2_crop) - x1_crop
            new_y_max = min(y_max, y2_crop) - y1_crop

            # 转换为裁剪图像的归一化坐标
            new_x_center = (new_x_min + new_x_max) / 2 / crop_w
            new_y_center = (new_y_min + new_y_max) / 2 / crop_h
            new_w = (new_x_max - new_x_min) / crop_w
            new_h = (new_y_max - new_y_min) / crop_h

            # 确保坐标在[0, 1]范围内
            new_x_center = max(0, min(1, new_x_center))
            new_y_center = max(0, min(1, new_y_center))
            new_w = max(0, min(1, new_w))
            new_h = max(0, min(1, new_h))

            converted_labels.append([label[0], new_x_center, new_y_center, new_w, new_h])

        return converted_labels

    def process_dataset(
        self,
        images_dir: str,
        labels_dir: str,
        output_dir: str,
        min_crop_size: Tuple[int, int] = (64, 64)
    ) -> Dict:
        """
        处理整个数据集

        Args:
            images_dir: 图片目录
            labels_dir: 标注目录
            output_dir: 输出目录
            min_crop_size: 最小裁剪尺寸

        Returns:
            处理统计信息
        """
        images_path = Path(images_dir)
        labels_path = Path(labels_dir)
        output_path = Path(output_dir)

        # 创建输出目录
        (output_path / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / 'labels').mkdir(parents=True, exist_ok=True)

        # 获取所有图片
        image_files = list(images_path.glob('*.jpg')) + \
                      list(images_path.glob('*.jpeg')) + \
                      list(images_path.glob('*.png')) + \
                      list(images_path.glob('*.bmp'))

        stats = {
            'total_images': len(image_files),
            'processed': 0,
            'skipped': 0,
            'labels_converted': 0,
            'labels_dropped': 0
        }

        print(f"开始处理 {len(image_files)} 张图片...")

        for img_file in tqdm(image_files):
            # 读取图片
            image = cv2.imread(str(img_file))
            if image is None:
                stats['skipped'] += 1
                continue

            img_h, img_w = image.shape[:2]

            # 检测摄像头
            camera_info = self.detect_camera(image)
            if camera_info is None:
                stats['skipped'] += 1
                continue

            # 裁剪摄像头区域
            cropped_img, crop_bbox = self.crop_image_with_padding(
                image, camera_info['bbox']
            )

            # 检查裁剪尺寸
            crop_h, crop_w = cropped_img.shape[:2]
            if crop_h < min_crop_size[0] or crop_w < min_crop_size[1]:
                stats['skipped'] += 1
                continue

            # 读取标注文件
            label_file = labels_path / f"{img_file.stem}.txt"
            if not label_file.exists():
                # 没有标注文件，只保存图片
                output_img_path = output_path / 'images' / f"{img_file.stem}_cropped.jpg"
                cv2.imwrite(str(output_img_path), cropped_img)
                stats['processed'] += 1
                continue

            # 读取标注
            original_labels = []
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        bbox = [float(x) for x in parts[1:5]]
                        original_labels.append([cls] + bbox)

            # 转换标注
            converted_labels = self.convert_leak_labels(
                original_labels, crop_bbox, (img_h, img_w)
            )

            # 保存裁剪后的图片
            output_img_path = output_path / 'images' / f"{img_file.stem}_cropped.jpg"
            cv2.imwrite(str(output_img_path), cropped_img)

            # 保存转换后的标注
            if len(converted_labels) > 0:
                output_label_path = output_path / 'labels' / f"{img_file.stem}_cropped.txt"
                with open(output_label_path, 'w') as f:
                    for label in converted_labels:
                        label_str = ' '.join([f'{x:.6f}' for x in label])
                        f.write(f'{label_str}\n')
                stats['labels_converted'] += len(converted_labels)
            else:
                # 标注被完全过滤掉了，保存空的标注文件
                output_label_path = output_path / 'labels' / f"{img_file.stem}_cropped.txt"
                with open(output_label_path, 'w') as f:
                    pass

            stats['labels_dropped'] += len(original_labels) - len(converted_labels)
            stats['processed'] += 1

        print(f"\n处理完成!")
        print(f"  总图片数: {stats['total_images']}")
        print(f"  成功处理: {stats['processed']}")
        print(f"  跳过: {stats['skipped']}")
        print(f"  标注转换: {stats['labels_converted']}")
        print(f"  标注丢弃: {stats['labels_dropped']}")
        print(f"  输出目录: {output_dir}")

        return stats

    def create_leak_dataset_yaml(
        self,
        output_dir: str,
        class_name: str = '漏液'
    ):
        """
        创建漏液数据集配置文件

        Args:
            output_dir: 输出目录
            class_name: 类别名称
        """
        yaml_path = Path(output_dir) / 'leak_dataset.yaml'

        yaml_content = f"""# 摄像头漏液分割数据集配置
# Camera Leak Segmentation Dataset Configuration

# 数据集根目录
path: {output_dir}
train: images  # 训练集图片目录
val: images    # 验证集图片目录
test: images   # 测试集图片目录

# 类别名称
names:
  0: {class_name}

# 模型参数
nc: 1  # 类别数量

# 图像参数
imgsz: 640
rect: False
batch: 8

# 数据增强参数 (针对小样本和微小漏液)
mosaic: 1.0
mixup: 0.15
copy_paste: 0.5
hsv_h: 0.02
hsv_s: 0.8
hsv_v: 0.5
degrees: 10.0
translate: 0.2
scale: 0.8
shear: 5.0
flipud: 0.5
fliplr: 0.5
"""

        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)

        print(f"数据集配置文件已保存: {yaml_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='裁剪摄像头并转换漏液标注')

    parser.add_argument('--camera_model', type=str, required=True,
                        help='摄像头检测模型路径')
    parser.add_argument('--images_dir', type=str, required=True,
                        help='原始图片目录')
    parser.add_argument('--labels_dir', type=str, required=True,
                        help='原始标注目录')
    parser.add_argument('--output_dir', type=str, default='datasets/leak_cropped',
                        help='输出目录')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='摄像头检测置信度阈值')
    parser.add_argument('--padding', type=int, default=20,
                        help='裁剪边界扩展像素')
    parser.add_argument('--device', type=str, default='0',
                        help='设备')
    parser.add_argument('--min_crop_size', type=int, nargs=2, default=[64, 64],
                        help='最小裁剪尺寸 (height width)')

    args = parser.parse_args()

    print("=" * 60)
    print("摄像头漏液数据集裁剪与标注转换")
    print("=" * 60)
    print(f"摄像头模型: {args.camera_model}")
    print(f"图片目录: {args.images_dir}")
    print(f"标注目录: {args.labels_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"置信度阈值: {args.conf}")
    print(f"边界扩展: {args.padding} 像素")
    print("=" * 60)

    # 初始化裁剪器
    cropper = LeakDatasetCropper(
        camera_model_path=args.camera_model,
        conf_threshold=args.conf,
        padding=args.padding,
        device=args.device
    )

    # 处理数据集
    stats = cropper.process_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        min_crop_size=tuple(args.min_crop_size)
    )

    # 创建配置文件
    cropper.create_leak_dataset_yaml(args.output_dir, class_name='漏液')

    print("\n" + "=" * 60)
    print("处理完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
