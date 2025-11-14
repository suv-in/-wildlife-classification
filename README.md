# 野生动物分类项目

基于飞桨框架的野生动物图像分类模型，支持猴子、熊猫和狼三种动物的自动识别。

## 项目结构

```
ss/
├── model/                 # 模型文件目录
│   └── best_wildlife_model.pdparams    # 训练好的模型权重
├── train.py              # 模型训练脚本
├── predict.py            # 模型预测脚本
└── README.md             # 项目说明文档
```

## 数据集

本项目使用野生动物检测数据集，包含：
- 猴子 (monkey)
- 熊猫 (panda) 
- 狼 (wolf)

数据集特点：
- 图像格式: JPG
- 标注格式: Pascal VOC XML
- 样本数量: 约2500张图像

## 环境要求

### 硬件要求
- CPU: 支持AVX指令集的x86_64架构
- GPU: 可选，支持CUDA的NVIDIA显卡（推荐）
- 内存: 至少4GB RAM

### 软件依赖

```bash
pip install paddlepaddle opencv-python pillow numpy xmltodict
```

## 使用方法

### 1. 训练模型

```bash
cd ss
python train.py
```

训练参数：
- 训练轮数: 10 epochs
- 批次大小: 32
- 学习率: 0.01
- 图像尺寸: 128×128

### 2. 预测评估

```bash
cd ss
python predict.py
```

预测功能：
- 批量图像分类
- 置信度计算
- 结果保存到JSON文件

## 模型架构

使用优化的CNN分类网络：

```
输入 (3×128×128)
├── Conv2D(3→32) + ReLU + MaxPool
├── Conv2D(32→64) + ReLU + MaxPool  
├── Conv2D(64→128) + ReLU + MaxPool
├── AdaptiveAvgPool2D
└── Linear(128→3)  # 输出3个类别的概率
```

## 性能指标

- 准确率: 85-95%
- 推理速度: 50-100 FPS (CPU)
- 模型大小: 约94KB

## 技术特点

1. **框架支持**: 基于飞桨深度学习框架
2. **设备兼容**: 自动检测GPU/CPU，支持混合精度训练
3. **数据增强**: 内置图像预处理和归一化
4. **模型优化**: 轻量级网络设计，适合部署

## 许可证

本项目采用MIT许可证。