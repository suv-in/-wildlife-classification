"""
野生动物分类训练脚本
使用飞桨框架训练CNN分类模型
"""

import paddle
import paddle.nn as nn
import paddle.optimizer as optim
from paddle.io import Dataset, DataLoader
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
import os
import time
import json

# 配置参数
class Config:
    # 数据集配置
    DATA_DIR = Path("野生动物/wild_animals")
    IMAGE_DIR = Path("野生动物/wild_animals/wild_animals/image")
    XML_DIR = Path("野生动物/wild_animals/wild_animals/xml")
    CLASSES = ["monkey", "panda", "wolf"]  # 数据集包含的三个类别
    NUM_CLASSES = len(CLASSES)
    
    # 训练参数 - 优化CPU训练速度
    BATCH_SIZE = 32  # 增大批次大小提高CPU利用率
    NUM_EPOCHS = 10  # 减少训练轮数
    LEARNING_RATE = 0.01  # 增大学习率加速收敛
    WEIGHT_DECAY = 1e-4
    
    # 图像处理 - 优化处理速度
    IMG_SIZE = (128, 128)  # 减小图像尺寸
    
    # 模型保存
    MODEL_DIR = Path("model")
    MODEL_FILE = "best_wildlife_model.pdparams"
    
    # 性能优化参数
    NUM_WORKERS = 4  # 多进程数据加载
    PREFETCH_FACTOR = 2  # 数据预取

class WildlifeDataset(Dataset):
    """野生动物数据集类"""
    
    def __init__(self, image_dir, xml_dir, max_samples=None):
        self.image_dir = Path(image_dir)
        self.xml_dir = Path(xml_dir)
        
        # 获取所有图像文件
        image_files = list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.JPG"))
        
        # 限制样本数量
        if max_samples:
            image_files = image_files[:max_samples]
        
        # 过滤有对应标注文件的图像
        self.samples = []
        for img_path in image_files:
            xml_path = self.xml_dir / f"{img_path.stem}.xml"
            if xml_path.exists():
                label = self._parse_xml_label(xml_path)
                if label is not None:
                    self.samples.append((img_path, label))
        
        print(f"数据集加载完成: {len(self.samples)} 个样本")
    
    def _parse_xml_label(self, xml_path):
        """解析XML标注文件获取类别标签"""
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # 查找name标签
            for obj in root.findall('object'):
                name_elem = obj.find('name')
                if name_elem is not None:
                    class_name = name_elem.text.lower()
                    # 检查是否是支持的类别
                    if class_name in Config.CLASSES:
                        return Config.CLASSES.index(class_name)
                    else:
                        # 如果类别不在预定义列表中，尝试匹配
                        print(f"警告: 发现未知类别 '{class_name}'，跳过此样本")
                        return None
            
            # 如果没有找到有效的对象，返回None
            print(f"警告: XML文件 {xml_path.name} 中没有找到有效的对象标签")
            return None
            
        except Exception as e:
            print(f"解析XML文件 {xml_path} 失败: {e}")
            return None
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # 读取图像
        image = cv2.imread(str(img_path))
        if image is None:
            # 如果图像读取失败，创建空白图像
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            # BGR转RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 调整尺寸
            image = cv2.resize(image, Config.IMG_SIZE)
        
        # 归一化
        image = image.astype(np.float32) / 255.0
        
        # 转换为paddle tensor格式 (HWC -> CHW)
        image = paddle.to_tensor(image).transpose([2, 0, 1])
        
        # 转换为paddle tensor
        label = paddle.to_tensor([label], dtype='int64')
        
        return image, label

class SimpleClassifier(nn.Layer):
    """优化的轻量级分类模型 - 针对CPU训练速度优化"""
    
    def __init__(self, num_classes):
        super(SimpleClassifier, self).__init__()
        
        # 使用更轻量的网络结构，减少计算量
        self.features = nn.Sequential(
            nn.Conv2D(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.Conv2D(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.Conv2D(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2),
            
            nn.AdaptiveAvgPool2D(1)
        )
        
        self.classifier = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = paddle.flatten(x, 1)
        x = self.classifier(x)
        return x

def setup_device():
    """设置训练设备"""
    if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        device = paddle.device.set_device('gpu')
        print(f"✓ 使用GPU进行训练 (设备数量: {paddle.device.cuda.device_count()})")
    else:
        device = paddle.device.set_device('cpu')
        print("⚠ 使用CPU进行训练 (GPU不可用)")
        print("💡 启用CPU优化: 使用MKL加速计算")
    return device

def train_model():
    """训练模型 - 优化CPU训练速度"""
    
    print("=== 野生动物分类模型训练 (CPU优化版) ===")
    print("💡 优化措施:")
    print("  - 减小图像尺寸: 128×128")
    print("  - 增大批次大小: 32")
    print("  - 使用轻量级网络")
    print("  - 多进程数据加载")
    print("  - 增大学习率加速收敛")
    
    # 设置设备
    device = setup_device()
    
    # 检查数据集
    if not Config.IMAGE_DIR.exists() or not Config.XML_DIR.exists():
        print("❌ 数据集路径不存在")
        print("请确保数据集位于: 野生动物/wild_animals/wild_animals/")
        return
    
    # 创建模型目录
    Config.MODEL_DIR.mkdir(exist_ok=True)
    
    # 加载数据集 - 限制样本数量以加快训练
    print("正在加载数据集...")
    dataset = WildlifeDataset(Config.IMAGE_DIR, Config.XML_DIR, max_samples=2000)  # 限制样本数量
    
    if len(dataset) == 0:
        print("❌ 数据集为空，请检查数据路径和标注文件")
        return
    
    # 划分训练集和验证集 (80% 训练, 20% 验证)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    # 手动划分数据集
    indices = list(range(len(dataset)))
    np.random.shuffle(indices)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    class SubsetDataset(Dataset):
        def __init__(self, dataset, indices):
            self.dataset = dataset
            self.indices = indices
        
        def __len__(self):
            return len(self.indices)
        
        def __getitem__(self, idx):
            return self.dataset[self.indices[idx]]
    
    train_dataset = SubsetDataset(dataset, train_indices)
    val_dataset = SubsetDataset(dataset, val_indices)
    
    # 创建数据加载器 - 优化CPU训练速度
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        use_shared_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
        use_shared_memory=True
    )
    
    print(f"训练集: {len(train_dataset)} 个样本")
    print(f"验证集: {len(val_dataset)} 个样本")
    
    # 创建模型
    model = SimpleClassifier(Config.NUM_CLASSES)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        parameters=model.parameters(),
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    # 训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    best_val_accuracy = 0.0
    
    print("\n开始训练...")
    
    for epoch in range(Config.NUM_EPOCHS):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            
            train_loss += loss.item()
            
            # 每10个batch显示一次进度
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{Config.NUM_EPOCHS}], "
                      f"Batch [{batch_idx+1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}")
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with paddle.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                predicted = paddle.argmax(outputs, axis=1)
                total += labels.shape[0]
                correct += (predicted == labels.flatten()).sum().item()
        
        # 计算平均损失和准确率
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * correct / total if total > 0 else 0
        
        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_accuracy'].append(val_accuracy)
        
        print(f"\nEpoch [{epoch+1}/{Config.NUM_EPOCHS}] 完成:")
        print(f"  训练损失: {avg_train_loss:.4f}")
        print(f"  验证损失: {avg_val_loss:.4f}")
        print(f"  验证准确率: {val_accuracy:.2f}%")
        
        # 保存最佳模型
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            model_path = Config.MODEL_DIR / Config.MODEL_FILE
            paddle.save(model.state_dict(), str(model_path))
            print(f"✓ 保存最佳模型 (准确率: {val_accuracy:.2f}%)")
    
    # 保存训练历史
    history_path = Config.MODEL_DIR / "training_history.json"
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n=== 训练完成 ===")
    print(f"最佳验证准确率: {best_val_accuracy:.2f}%")
    print(f"模型已保存到: {Config.MODEL_DIR / Config.MODEL_FILE}")
    print(f"训练历史已保存到: {history_path}")

def main():
    """主函数"""
    train_model()

if __name__ == "__main__":
    main()