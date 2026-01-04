"""
XML标注转换为YOLO格式
Convert XML annotations to YOLO format

从CVAT导出的XML标注转换为YOLO训练所需的txt格式
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
from typing import Dict, List, Tuple
import argparse


class XMLToYOLOConverter:
    """
    XML标注转YOLO格式转换器
    """
    
    def __init__(
        self,
        xml_path: str,
        images_dir: str,
        output_dir: str,
        target_class: str = '前置摄像头',
        class_mapping: Dict[str, int] = None
    ):
        """
        初始化转换器
        
        Args:
            xml_path: XML标注文件路径
            images_dir: 图片目录
            output_dir: 输出目录
            target_class: 目标类别名称
            class_mapping: 类别映射字典 {类别名: 类别ID}
        """
        self.xml_path = xml_path
        self.images_dir = images_dir
        self.output_dir = output_dir
        self.target_class = target_class
        self.class_mapping = class_mapping or {target_class: 0}
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)
        
    def parse_xml(self) -> Dict[str, List[Dict]]:
        """
        解析XML文件
        
        Returns:
            图片标注字典 {图片名: [标注列表]}
        """
        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        
        annotations = {}
        
        # 遍历所有image标签
        for image_elem in root.findall('image'):
            image_name = image_elem.get('name')
            image_width = int(image_elem.get('width'))
            image_height = int(image_elem.get('height'))
            
            boxes = []
            
            # 遍历所有box标签
            for box_elem in image_elem.findall('box'):
                label = box_elem.get('label')
                
                # 只保留目标类别
                if label != self.target_class:
                    continue
                
                # 获取边界框坐标
                xtl = float(box_elem.get('xtl'))
                ytl = float(box_elem.get('ytl'))
                xbr = float(box_elem.get('xbr'))
                ybr = float(box_elem.get('ybr'))
                
                boxes.append({
                    'label': label,
                    'xtl': xtl,
                    'ytl': ytl,
                    'xbr': xbr,
                    'ybr': ybr,
                    'image_width': image_width,
                    'image_height': image_height
                })
            
            if boxes:
                annotations[image_name] = boxes
        
        return annotations
    
    def voc_to_yolo(
        self,
        xtl: float,
        ytl: float,
        xbr: float,
        ybr: float,
        img_width: float,
        img_height: float
    ) -> Tuple[float, float, float, float]:
        """
        VOC格式转YOLO格式
        
        Args:
            xtl, ytl, xbr, ybr: VOC格式边界框
            img_width: 图片宽度
            img_height: 图片高度
            
        Returns:
            YOLO格式 (x_center, y_center, width, height)
        """
        x_center = (xtl + xbr) / 2.0 / img_width
        y_center = (ytl + ybr) / 2.0 / img_height
        width = (xbr - xtl) / img_width
        height = (ybr - ytl) / img_height
        
        return x_center, y_center, width, height
    
    def convert(self):
        """
        执行转换
        """
        print(f"解析XML文件: {self.xml_path}")
        annotations = self.parse_xml()
        
        print(f"找到 {len(annotations)} 张有标注的图片")
        
        converted_count = 0
        missing_images = []
        
        for image_name, boxes in annotations.items():
            # 检查图片是否存在
            image_path = os.path.join(self.images_dir, image_name)
            if not os.path.exists(image_path):
                missing_images.append(image_name)
                print(f"警告: 图片不存在 {image_path}")
                continue
            
            # 复制图片到输出目录
            dst_image_path = os.path.join(self.output_dir, 'images', image_name)
            shutil.copy2(image_path, dst_image_path)
            
            # 创建对应的txt标注文件
            txt_name = os.path.splitext(image_name)[0] + '.txt'
            txt_path = os.path.join(self.output_dir, 'labels', txt_name)
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                for box in boxes:
                    # 转换坐标格式
                    x_center, y_center, width, height = self.voc_to_yolo(
                        box['xtl'],
                        box['ytl'],
                        box['xbr'],
                        box['ybr'],
                        box['image_width'],
                        box['image_height']
                    )
                    
                    # 获取类别ID
                    class_id = self.class_mapping.get(box['label'], 0)
                    
                    # 写入YOLO格式: class_id x_center y_center width height
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            converted_count += 1
        
        print(f"\n转换完成:")
        print(f"  成功转换: {converted_count} 张图片")
        print(f"  缺失图片: {len(missing_images)} 张")
        
        if missing_images:
            print(f"\n缺失的图片列表:")
            for img in missing_images[:10]:
                print(f"  - {img}")
            if len(missing_images) > 10:
                print(f"  ... 还有 {len(missing_images) - 10} 张")
        
        # 生成类别映射文件
        self._save_class_mapping()
    
    def _save_class_mapping(self):
        """保存类别映射"""
        classes_file = os.path.join(self.output_dir, 'classes.txt')
        with open(classes_file, 'w', encoding='utf-8') as f:
            for class_name, class_id in sorted(self.class_mapping.items(), key=lambda x: x[1]):
                f.write(f"{class_name}\n")
        
        print(f"\n类别映射已保存到: {classes_file}")
        print("类别列表:")
        for class_name, class_id in sorted(self.class_mapping.items(), key=lambda x: x[1]):
            print(f"  {class_id}: {class_name}")
    
    def split_dataset(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.15,
        test_ratio: float = 0.05
    ):
        """
        划分数据集为训练集、验证集、测试集
        
        Args:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        """
        images_dir = os.path.join(self.output_dir, 'images')
        labels_dir = os.path.join(self.output_dir, 'labels')
        
        # 获取所有图片
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(images_dir).glob(ext))
        
        image_files = sorted([f for f in image_files if f.is_file()])
        
        if not image_files:
            print("没有找到图片文件")
            return
        
        # 打乱顺序
        import random
        random.seed(42)
        random.shuffle(image_files)
        
        # 划分数据集
        total = len(image_files)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        train_files = image_files[:train_end]
        val_files = image_files[train_end:val_end]
        test_files = image_files[val_end:]
        
        # 创建子目录
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(self.output_dir, 'images', split), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, 'labels', split), exist_ok=True)
        
        # 移动文件
        def move_files(files, split):
            for img_path in files:
                # 移动图片
                dst_img = os.path.join(self.output_dir, 'images', split, img_path.name)
                shutil.move(str(img_path), dst_img)
                
                # 移动标注
                label_name = img_path.stem + '.txt'
                src_label = os.path.join(labels_dir, label_name)
                if os.path.exists(src_label):
                    dst_label = os.path.join(self.output_dir, 'labels', split, label_name)
                    shutil.move(src_label, dst_label)
        
        move_files(train_files, 'train')
        move_files(val_files, 'val')
        move_files(test_files, 'test')
        
        print(f"\n数据集划分完成:")
        print(f"  训练集: {len(train_files)} 张")
        print(f"  验证集: {len(val_files)} 张")
        print(f"  测试集: {len(test_files)} 张")
        print(f"  总计: {total} 张")


def main():
    parser = argparse.ArgumentParser(description='XML标注转YOLO格式')
    parser.add_argument('--xml', type=str, 
                        default='/Users/ag/Documents/trae_projects/cmaera/datasets/image/annotations.xml',
                        help='XML标注文件路径')
    parser.add_argument('--images', type=str,
                        default='/Users/ag/Documents/trae_projects/cmaera/datasets/image/images',
                        help='图片目录')
    parser.add_argument('--output', type=str,
                        default='/Users/ag/Documents/trae_projects/cmaera/datasets/camera_dataset',
                        help='输出目录')
    parser.add_argument('--target_class', type=str, default='前置摄像头',
                        help='目标类别名称')
    parser.add_argument('--split', action='store_true',
                        help='是否划分数据集')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.05,
                        help='测试集比例')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("XML标注转YOLO格式")
    print("=" * 60)
    print(f"XML文件: {args.xml}")
    print(f"图片目录: {args.images}")
    print(f"输出目录: {args.output}")
    print(f"目标类别: {args.target_class}")
    print("=" * 60)
    
    # 创建转换器
    converter = XMLToYOLOConverter(
        xml_path=args.xml,
        images_dir=args.images,
        output_dir=args.output,
        target_class=args.target_class
    )
    
    # 执行转换
    converter.convert()
    
    # 划分数据集
    if args.split:
        converter.split_dataset(
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio
        )
    
    print("\n转换完成！")


if __name__ == '__main__':
    main()
