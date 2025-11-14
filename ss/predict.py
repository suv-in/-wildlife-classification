"""
野生动物分类预测脚本 - 测评系统版本
读取data.txt中的图像路径，进行批量预测，结果保存到result.json
"""

import paddle
import paddle.nn as nn
import cv2
import numpy as np
import os
import json
import time
import sys
from pathlib import Path

# 配置参数
class Config:
    # 类别配置
    CLASSES = ["monkey", "panda", "wolf"]  # 数据集包含的三个类别
    NUM_CLASSES = len(CLASSES)
    
    # 图像处理参数
    IMG_SIZE = (224, 224)  # 输入图像尺寸
    
    # 模型路径
    MODEL_DIR = Path("model")
    MODEL_FILE = "best_wildlife_model.pdparams"
    
    # 性能优化参数
    BATCH_SIZE = 32  # 增大批次提高GPU利用率
    WARMUP_ITERATIONS = 10  # 预热迭代次数

class SimpleClassifier(nn.Layer):
    """优化的分类模型 - 针对V100 GPU优化"""
    
    def __init__(self, num_classes):
        super(SimpleClassifier, self).__init__()
        
        # 使用更深的网络结构提高精度
        self.features = nn.Sequential(
            nn.Conv2D(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.Conv2D(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.Conv2D(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.Conv2D(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.AdaptiveAvgPool2D(1)
        )
        
        self.classifier = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = paddle.flatten(x, 1)
        x = self.classifier(x)
        return x

def load_image_paths(data_file):
    """从data.txt加载图像路径列表"""
    
    print(f"正在读取数据文件: {data_file}")
    
    try:
        with open(data_file, 'r', encoding='utf-8') as f:
            image_paths = [line.strip() for line in f if line.strip()]
        
        print(f"✓ 成功加载 {len(image_paths)} 个图像路径")
        return image_paths
    except Exception as e:
        print(f"❌ 读取数据文件失败: {e}")
        return []

def preprocess_image_batch(image_paths):
    """批量预处理图像 - 优化性能"""
    
    batch_images = []
    valid_paths = []
    
    for img_path in image_paths:
        try:
            # 读取图像
            image = cv2.imread(img_path)
            if image is None:
                print(f"警告: 无法读取图像 {img_path}")
                continue
            
            # 转换颜色空间
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 调整尺寸
            image = cv2.resize(image, Config.IMG_SIZE)
            
            # 归一化
            image = image.astype(np.float32) / 255.0
            
            # 转换为paddle tensor格式
            image = paddle.to_tensor(image).transpose([2, 0, 1])
            
            batch_images.append(image)
            valid_paths.append(img_path)
            
        except Exception as e:
            print(f"处理图像 {img_path} 失败: {e}")
    
    return batch_images, valid_paths

def load_model():
    """加载训练好的模型 - 优化GPU使用"""
    
    print("正在加载模型...")
    
    # 设置GPU设备
    if paddle.device.is_compiled_with_cuda():
        paddle.device.set_device('gpu')
        print("✓ 使用GPU进行推理")
    else:
        paddle.device.set_device('cpu')
        print("⚠ 使用CPU进行推理")
    
    # 创建模型实例
    model = SimpleClassifier(Config.NUM_CLASSES)
    
    # 检查模型文件是否存在
    model_path = Config.MODEL_DIR / Config.MODEL_FILE
    if not model_path.exists():
        print("❌ 模型文件不存在")
        return None
    
    try:
        # 加载模型参数
        model_state_dict = paddle.load(str(model_path))
        model.set_state_dict(model_state_dict)
        model.eval()
        
        print("✓ 模型加载成功")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None

def predict_batch_optimized(model, image_paths, result_file):
    """优化的批量预测 - 针对V100 GPU优化"""
    
    print("\n开始批量预测...")
    
    # 预热模型
    print("预热模型...")
    dummy_input = paddle.randn([Config.BATCH_SIZE, 3, *Config.IMG_SIZE])
    for _ in range(Config.WARMUP_ITERATIONS):
        with paddle.no_grad():
            _ = model(dummy_input)
    
    # 批量处理图像
    total_images = len(image_paths)
    results = []
    
    # 记录开始时间
    start_time = time.time()
    
    for batch_start in range(0, total_images, Config.BATCH_SIZE):
        batch_end = min(batch_start + Config.BATCH_SIZE, total_images)
        batch_paths = image_paths[batch_start:batch_end]
        
        # 批量预处理
        batch_images, valid_paths = preprocess_image_batch(batch_paths)
        
        if not batch_images:
            continue
        
        # 堆叠成批次
        batch_tensor = paddle.stack(batch_images)
        
        # 预测
        with paddle.no_grad():
            outputs = model(batch_tensor)
            predictions = paddle.argmax(outputs, axis=1)
            confidences = paddle.nn.functional.softmax(outputs, axis=1)
        
        # 处理结果
        for i, (img_path, pred, conf) in enumerate(zip(valid_paths, predictions.numpy(), confidences.numpy())):
            predicted_class = Config.CLASSES[pred]
            confidence = conf[pred]
            
            result = {
                'image_path': os.path.basename(img_path),
                'predicted_class': predicted_class,
                'confidence': float(confidence),
                'predicted_label': int(pred)
            }
            results.append(result)
        
        # 显示进度
        print(f"已处理 {batch_end}/{total_images} 个样本")
    
    # 计算总时间
    total_time = time.time() - start_time
    fps = len(results) / total_time if total_time > 0 else 0
    
    print(f"\n=== 性能统计 ===")
    print(f"总样本数: {len(results)}")
    print(f"总耗时: {total_time:.3f} 秒")
    print(f"推理速度: {fps:.2f} FPS")
    
    # 保存结果到JSON文件
    output_data = {
        'performance': {
            'total_samples': len(results),
            'total_time': total_time,
            'fps': fps,
            'batch_size': Config.BATCH_SIZE
        },
        'predictions': results
    }
    
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 预测结果已保存到 {result_file}")
    
    return results, fps

def main():
    """主函数 - 适配测评系统接口"""
    
    # 检查命令行参数
    if len(sys.argv) != 3:
        print("用法: python predict.py data.txt result.json")
        print("参数说明:")
        print("  data.txt - 包含图像路径的文件")
        print("  result.json - 保存预测结果的JSON文件")
        sys.exit(1)
    
    data_file = sys.argv[1]
    result_file = sys.argv[2]
    
    print("=== 野生动物分类模型测评 ===")
    print(f"数据文件: {data_file}")
    print(f"结果文件: {result_file}")
    
    # 检查数据文件
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        sys.exit(1)
    
    # 加载模型
    model = load_model()
    if model is None:
        sys.exit(1)
    
    # 加载图像路径
    image_paths = load_image_paths(data_file)
    if not image_paths:
        print("❌ 未找到有效的图像路径")
        sys.exit(1)
    
    # 进行批量预测
    results, fps = predict_batch_optimized(model, image_paths, result_file)
    
    # 检查性能要求
    if fps >= 20:
        print(f"✓ 性能达标: {fps:.2f} FPS >= 20 FPS")
    else:
        print(f"⚠ 性能未达标: {fps:.2f} FPS < 20 FPS")
    
    print("\n✓ 测评完成!")

if __name__ == "__main__":
    main()