from ultralytics import YOLO
import cv2
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

model = YOLO('best.pt')
image_path = '/Users/ag/Documents/trae_projects/cmaera/inference_output/img_v3_02tf_43225f86-08a2-46be-b5e6-e3a91c17cc4g.jpg'
image = cv2.imread(image_path)

results = model.predict(image, conf=0.25)

print('=' * 60)
print('摄像头检测推理结果')
print('=' * 60)
print(f'输入图像: {image_path}')
print(f'图像尺寸: {image.shape}')
print('=' * 60)

if results and len(results) > 0:
    r = results[0]
    if r.boxes is not None and len(r.boxes) > 0:
        print(f'检测到 {len(r.boxes)} 个摄像头')
        print()
        
        # 使用PIL绘制中文标注
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 尝试加载系统字体
        font_paths = [
            '/System/Library/Fonts/PingFang.ttc',
            '/System/Library/Fonts/STHeiti Light.ttc',
            '/System/Library/Fonts/STHeiti Medium.ttc',
            '/Library/Fonts/Arial Unicode MS.ttf'
        ]
        
        font = None
        for font_path in font_paths:
            try:
                font = ImageFont.truetype(font_path, 20)
                break
            except:
                continue
        
        if font is None:
            font = ImageFont.load_default()
        
        class_names = ['前置摄像头']
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]
        
        for i in range(len(r.boxes)):
            box = r.boxes.xyxy[i].cpu().numpy()
            conf = r.boxes.conf[i].cpu().numpy()
            cls = int(r.boxes.cls[i].cpu().numpy())
            print(f'摄像头 {i+1}:')
            print(f'  位置: ({int(box[0])}, {int(box[1])}) - ({int(box[2])}, {int(box[3])})')
            print(f'  置信度: {conf:.4f}')
            print(f'  类别: {cls}')
            
            # 裁剪摄像头
            x1, y1, x2, y2 = map(int, box)
            crop = image[y1:y2, x1:x2]
            crop_path = f'/Users/ag/Documents/trae_projects/cmaera/inference_output/crop_{i}.jpg'
            cv2.imwrite(crop_path, crop)
            print(f'  裁剪保存: {crop_path}')
            
            # 绘制边界框
            color = colors[cls % len(colors)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # 绘制标签
            label = f'{class_names[cls]} {conf:.2f}'
            text_bbox = draw.textbbox((x1, y1 - 25), label, font=font)
            draw.rectangle(text_bbox, fill=color)
            draw.text((x1, y1 - 25), label, font=font, fill=(0, 0, 0))
            print()
        
        # 保存标注图像
        annotated = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        annotated_path = '/Users/ag/Documents/trae_projects/cmaera/inference_output/img_v3_02tf_43225f86-08a2-46be-b5e6-e3a91c17cc4g_annotated.jpg'
        cv2.imwrite(annotated_path, annotated)
        print(f'标注图像保存: {annotated_path}')
    else:
        print('未检测到摄像头')
else:
    print('未检测到摄像头')

print('=' * 60)
