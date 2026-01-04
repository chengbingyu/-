#!/bin/bash
# 打包服务器训练所需文件
# Package files for server training

echo "============================================================"
echo "打包服务器训练文件"
echo "Packaging files for server training"
echo "============================================================"

# 打包文件名
PACKAGE_NAME="camera_finetune_package.tar.gz"

# 创建临时目录
TEMP_DIR="camera_finetune_temp"
rm -rf $TEMP_DIR
mkdir -p $TEMP_DIR

echo "复制文件..."

# 复制预训练模型
echo "  - best.pt"
cp best.pt $TEMP_DIR/

# 复制配置文件
echo "  - configs/"
mkdir -p $TEMP_DIR/configs
cp configs/camera_dataset.yaml $TEMP_DIR/configs/

# 复制数据集
echo "  - datasets/camera_dataset/"
cp -r datasets/camera_dataset $TEMP_DIR/datasets/

# 复制训练脚本
echo "  - train_server.sh"
cp train_server.sh $TEMP_DIR/

# 复制指南文件
echo "  - SERVER_FINETUNE_GUIDE.md"
cp SERVER_FINETUNE_GUIDE.md $TEMP_DIR/

# 创建README
cat > $TEMP_DIR/README.txt << 'EOF'
============================================================
屏幕正面摄像头检测模型微调包
Camera Detection Model Fine-tuning Package
============================================================

文件说明：
- best.pt                    : 预训练模型权重
- configs/camera_dataset.yaml : 数据集配置文件
- datasets/camera_dataset/   : 训练数据集 (3598张图片)
- train_server.sh            : 训练脚本
- SERVER_FINETUNE_GUIDE.md   : 详细训练指南

数据集统计：
- 总图片数: 3598张
- 训练集: 2878张
- 验证集: 539张
- 测试集: 181张
- 类别数: 1 (前置摄像头)

快速开始：
1. 解压文件: tar -xzf camera_finetune_package.tar.gz
2. 进入目录: cd camera_finetune_temp
3. 执行训练: chmod +x train_server.sh && ./train_server.sh

或直接使用命令：
yolo detect train \
    data=configs/camera_dataset.yaml \
    model=best.pt \
    epochs=100 \
    imgsz=640 \
    batch=64 \
    device=0,1,2,3,4,5,6,7 \
    workers=16 \
    lr0=0.001 \
    project=camera_finetune \
    name=exp1

详细说明请查看: SERVER_FINETUNE_GUIDE.md
============================================================
EOF

echo "  - README.txt"

# 打包
echo ""
echo "打包中..."
tar -czf $PACKAGE_NAME $TEMP_DIR

# 清理临时目录
rm -rf $TEMP_DIR

echo ""
echo "============================================================"
echo "打包完成！"
echo "Package created: $PACKAGE_NAME"
echo "============================================================"
echo ""
echo "文件大小:"
ls -lh $PACKAGE_NAME
echo ""
echo "上传到服务器后执行:"
echo "  1. tar -xzf $PACKAGE_NAME"
echo "  2. cd camera_finetune_temp"
echo "  3. ./train_server.sh"
echo "============================================================"
