"""
数据集准备脚本
Dataset Preparation Script

帮助用户准备训练数据集
"""

import os
import shutil
from pathlib import Path
import argparse


def prepare_dataset(
    source_dir: str,
    output_dir: str = 'datasets/camera_dataset',
    train_ratio: float = 0.8,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    extensions: tuple = ('.jpg', '.jpeg', '.png', '.bmp')
):
    """
    准备数据集（自动划分训练集、验证集、测试集）
    
    Args:
        source_dir: 原始图片目录
        output_dir: 输出数据集目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        extensions: 支持的图片格式
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # 收集所有图片
    image_files = []
    for ext in extensions:
        image_files.extend(source_path.glob(f'*{ext}'))
        image_files.extend(source_path.glob(f'*{ext.upper()}'))
    
    image_files = sorted([f for f in image_files if f.is_file()])
    
    if not image_files:
        print(f"错误: 在 {source_dir} 中未找到图片文件")
        return
    
    # 检查标注文件
    label_files = list(source_path.glob('labels/*.txt'))
    label_map = {f.stem: f for f in label_files}
    
    valid_images = []
    for img_path in image_files:
        if img_path.stem in label_map:
            valid_images.append(img_path)
        else:
            print(f"警告: 缺少标注文件 {img_path.stem}.txt")
    
    print(f"找到 {len(valid_images)} 张有效图片（带标注）")
    
    # 划分数据集
    total = len(valid_images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_files = valid_images[:train_end]
    val_files = valid_images[train_end:val_end]
    test_files = valid_images[val_end:]
    
    # 创建目录结构
    for split in ['train', 'val', 'test']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    # 复制文件
    def copy_files(files, split):
        count = 0
        for img_path in files:
            # 复制图片
            dst_img = output_path / 'images' / split / img_path.name
            shutil.copy2(img_path, dst_img)
            
            # 复制标注
            label_name = img_path.stem + '.txt'
            src_label = source_path / 'labels' / label_name
            if src_label.exists():
                dst_label = output_path / 'labels' / split / label_name
                shutil.copy2(src_label, dst_label)
            
            count += 1
        return count
    
    train_count = copy_files(train_files, 'train')
    val_count = copy_files(val_files, 'val')
    test_count = copy_files(test_files, 'test')
    
    print(f"数据集划分完成:")
    print(f"  训练集: {train_count} 张")
    print(f"  验证集: {val_count} 张")
    print(f"  测试集: {test_count} 张")
    print(f"  总计: {train_count + val_count + test_count} 张")


def check_dataset(dataset_dir: str) -> dict:
    """
    检查数据集完整性
    
    Args:
        dataset_dir: 数据集目录
        
    Returns:
        检查结果字典
    """
    dataset_path = Path(dataset_dir)
    
    stats = {
        'total_images': 0,
        'total_labels': 0,
        'missing_labels': [],
        'empty_labels': [],
        'class_distribution': {}
    }
    
    for split in ['train', 'val', 'test']:
        img_dir = dataset_path / 'images' / split
        label_dir = dataset_path / 'labels' / split
        
        if not img_dir.exists():
            continue
            
        image_files = list(img_dir.glob('*.jpg')) + \
                     list(img_dir.glob('*.jpeg')) + \
                     list(img_dir.glob('*.png')) + \
                     list(img_dir.glob('*.bmp'))
        
        stats['total_images'] += len(image_files)
        
        for img_path in image_files:
            label_path = label_dir / f'{img_path.stem}.txt'
            
            if not label_path.exists():
                stats['missing_labels'].append(str(img_path))
            else:
                stats['total_labels'] += 1
                
                # 检查标注文件内容
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                    if len(lines) == 0:
                        stats['empty_labels'].append(str(img_path))
                    
                    # 统计类别分布
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(parts[0])
                            stats['class_distribution'][cls] = \
                                stats['class_distribution'].get(cls, 0) + 1
    
    return stats


def visualize_annotations(
    dataset_dir: str,
    output_dir: str = 'annotation_visualization',
    max_samples: int = 20
):
    """
    可视化标注（保存带边界框的图片）
    
    Args:
        dataset_dir: 数据集目录
        output_dir: 输出目录
        max_samples: 最大样本数
    """
    import cv2
    from pathlib import Path
    
    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        img_dir = dataset_path / 'images' / split
        label_dir = dataset_path / 'labels' / split
        
        if not img_dir.exists():
            continue
        
        image_files = list(img_dir.glob('*.jpg'))[:max_samples]
        
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            label_path = label_dir / f'{img_path.stem}.txt'
            if not label_path.exists():
                continue
            
            h, w = img.shape[:2]
            
            # 读取标注
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        x_center = float(parts[1]) * w
                        y_center = float(parts[2]) * h
                        width = float(parts[3]) * w
                        height = float(parts[4]) * h
                        
                        # 绘制边界框
                        x1 = int(x_center - width / 2)
                        y1 = int(y_center - height / 2)
                        x2 = int(x_center + width / 2)
                        y2 = int(y_center + height / 2)
                        
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            img, 'camera', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                        )
            
            # 保存可视化结果
            output_split_dir = output_path / split
            output_split_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(output_split_dir / f'{img_path.name}'),
                img
            )
    
    print(f"标注可视化保存到: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='数据集准备工具')
    parser.add_argument('--source', type=str, required=True,
                        help='原始图片目录')
    parser.add_argument('--output', type=str, 
                        default='datasets/camera_dataset',
                        help='输出数据集目录')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.05,
                        help='测试集比例')
    
    subparsers = parser.add_subparsers(dest='action', help='操作类型')
    
    # 准备数据集
    prepare_parser = subparsers.add_parser('prepare', help='准备数据集')
    prepare_parser.add_argument('--source', type=str, required=True)
    prepare_parser.add_argument('--output', type=str, 
                                default='datasets/camera_dataset')
    
    # 检查数据集
    check_parser = subparsers.add_parser('check', help='检查数据集')
    check_parser.add_argument('--dataset', type=str, required=True)
    
    # 可视化标注
    viz_parser = subparsers.add_parser('visualize', help='可视化标注')
    viz_parser.add_argument('--dataset', type=str, required=True)
    
    args = parser.parse_args()
    
    if args.action == 'prepare':
        prepare_dataset(
            args.source,
            args.output,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio
        )
    elif args.action == 'check':
        stats = check_dataset(args.dataset)
        print("\n数据集检查结果:")
        print(f"  总图片数: {stats['total_images']}")
        print(f"  总标注数: {stats['total_labels']}")
        print(f"  缺失标注: {len(stats['missing_labels'])}")
        print(f"  空标注文件: {len(stats['empty_labels'])}")
        print(f"  类别分布: {stats['class_distribution']}")
    elif args.action == 'visualize':
        visualize_annotations(args.dataset)
    else:
        prepare_dataset(
            args.source,
            args.output,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio
        )


if __name__ == '__main__':
    main()
