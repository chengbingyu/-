#!/bin/bash
# 恢复训练脚本 - 从中断点继续训练
# Resume Training Script - Continue from Checkpoint

echo "============================================================"
echo "恢复训练 - 从第80轮继续"
echo "Resume Training - Continue from Epoch 80"
echo "============================================================"

# 激活虚拟环境（如果需要）
# source ~/anaconda3/envs/yolo/bin/activate

# 恢复训练参数
# 方式1：使用last.pt（推荐，包含最新状态）
CHECKPOINT="camera_train/exp1/weights/last.pt"

# 方式2：使用epoch80.pt
# CHECKPOINT="camera_train/exp1/weights/epoch80.pt"

DATA="configs/camera_dataset.yaml"
EPOCHS=250               # 总训练轮数（会自动从80继续到250）
IMGSZ=640
BATCH=64
DEVICE="0,1,2,3,4,5,6,7"
WORKERS=16
PROJECT="camera_train"
NAME="exp1"              # 保持相同的实验名称

echo "检查点文件: ${CHECKPOINT}"
echo "目标轮数: ${EPOCHS}"
echo "============================================================"

# 检查检查点文件是否存在
if [ ! -f "${CHECKPOINT}" ]; then
    echo "错误: 检查点文件不存在: ${CHECKPOINT}"
    echo "请检查路径是否正确"
    exit 1
fi

echo "开始恢复训练..."
python scripts/train_camera.py \
    --model ${CHECKPOINT} \
    --data ${DATA} \
    --epochs ${EPOCHS} \
    --imgsz ${IMGSZ} \
    --batch ${BATCH} \
    --device ${DEVICE} \
    --workers ${WORKERS} \
    --optimizer SGD \
    --project ${PROJECT} \
    --name ${NAME} \
    --resume \
    --patience 50 \
    --save_period 10 \
    --plots \
    --verbose

echo "============================================================"
echo "训练完成！"
echo "最佳模型保存在: ${PROJECT}/${NAME}/weights/best.pt"
echo "============================================================"