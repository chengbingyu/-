#!/bin/bash
# 服务器微调训练脚本 - 8x V100 GPU
# Server Fine-tuning Script for 8x V100 GPUs

echo "============================================================"
echo "屏幕正面摄像头检测模型微调"
echo "Camera Detection Model Fine-tuning"
echo "============================================================"
echo "GPU配置: 8x V100"
echo "数据集: 3598 张图片 (训练: 2878, 验证: 539, 测试: 181)"
echo "============================================================"

# 激活虚拟环境（如果需要）
# 根据服务器上的实际路径修改以下行，取消注释
# source /path/to/your/venv/bin/activate
# 例如：
# source ~/anaconda3/envs/yolo/bin/activate
# 或
# source ~/miniconda3/envs/yolo/bin/activate

# 训练参数
# 从头训练配置（使用YOLOv11n预训练模型）
MODEL="yolo11n.pt"        # 预训练模型路径
DATA="configs/camera_dataset.yaml"  # 数据集配置
EPOCHS=250               # 训练轮数（从头训练推荐200-300）
IMGSZ=640                # 图像尺寸
BATCH=64                 # 批次大小（每GPU 8，8x V100 = 64）
DEVICE="0,1,2,3,4,5,6,7"  # 使用所有8个GPU
WORKERS=16               # 数据加载线程数
LR0=0.01                # 初始学习率（从头训练使用0.01）
PROJECT="camera_train"   # 项目名称
NAME="exp1"              # 实验名称

# 开始训练
echo "开始训练..."
python scripts/train_camera.py \
    --model ${MODEL} \
    --data ${DATA} \
    --epochs ${EPOCHS} \
    --imgsz ${IMGSZ} \
    --batch ${BATCH} \
    --device ${DEVICE} \
    --workers ${WORKERS} \
    --lr0 ${LR0} \
    --optimizer SGD \
    --project ${PROJECT} \
    --name ${NAME} \
    --pretrained \
    --patience 50 \
    --save_period 10 \
    --plots \
    --verbose

echo "============================================================"
echo "训练完成！"
echo "最佳模型保存在: ${PROJECT}/${NAME}/weights/best.pt"
echo "============================================================"
