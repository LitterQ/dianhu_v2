# CNN电弧检测训练脚本

本项目包含用于电弧检测的CNN训练脚本，支持两种不同的数据结构和灵活的训练配置。

## 文件结构

```
├── cnn_trainer.py          # 原版CNN训练脚本 (processed_data)
├── cnn_trainer_v2.py       # V2版CNN训练脚本 (processed_data_v2)
├── config.py              # 配置文件，定义各种训练预设
├── train_with_config.py    # 使用配置的训练脚本
├── quick_train.py          # 快速训练示例
├── process_data.py         # 数据预处理脚本
├── lreg_trainer.py         # 逻辑回归训练脚本
├── seed_search.py          # 随机种子搜索脚本
└── README.md              # 本文件
```

## 训练脚本版本对比

| 特性 | cnn_trainer.py | cnn_trainer_v2.py |
|------|---------------|-------------------|
| 数据目录 | `processed_data` | `processed_data_v2` |
| 数据结构 | 按试验类型分类 | 按设备类型分类 |
| 文件夹数量 | 4个文件夹 | 7个文件夹 |
| 默认模型名 | `cnn_model_final.pth` | `cnn_model_v2_final.pth` |
| 训练历史图 | `training_history.png` | `training_history_v2.png` |

## 数据文件夹结构

### cnn_trainer.py 数据结构 (processed_data)

- **0: 串联碳化路径试验**
- **1: 并联碳化路径试验**  
- **2: 负载抑制性试验**
- **3: 负载抑制性试验_接1KW阻性负载**

### cnn_trainer_v2.py 数据结构 (processed_data_v2)

- **0: others**
- **1: 冰箱**
- **2: 吸尘器**
- **3: 日光灯**
- **4: 电暖**
- **5: 电风扇**
- **6: 空调**

每个文件夹都包含：
- `X.npy`: 特征数据
- `y.npy`: 标签数据

## 核心功能特性

- **高级CNN架构**: 1D卷积神经网络，专为电弧检测时序数据设计
- **灵活数据加载**: 支持选择性加载文件夹进行训练
- **Domain测试**: 支持跨域测试，评估模型在不同数据集上的泛化能力
- **完整训练监控**: 实时监控训练/测试损失、准确率、精确率、召回率、F1分数
- **自适应学习率**: 基于验证损失的学习率衰减策略
- **模型保存策略**: 自动保存最佳模型和最终模型
- **可视化支持**: 自动生成训练历史曲线图
- **随机种子控制**: 确保实验可重现性

## 使用方法

### 1. 基础训练示例

#### 使用原版训练脚本 (processed_data)

```bash
# 使用所有文件夹训练
python cnn_trainer.py

# 使用部分文件夹训练
python cnn_trainer.py --folders 0 1 2 --epochs 100

# 启用Domain测试
python cnn_trainer.py --folders 0 1 2 --eval-folders 3 --epochs 50
```

#### 使用V2版训练脚本 (processed_data_v2)

```bash
# 使用所有设备类型训练
python cnn_trainer_v2.py

# 只使用特定设备训练
python cnn_trainer_v2.py --folders 1 2 3 --epochs 100

# 训练部分设备，在其他设备上测试
python cnn_trainer_v2.py --folders 1 2 3 4 --eval-folders 0 5 6 --epochs 100
```

### 2. 高级训练配置

```bash
# 自定义超参数训练
python cnn_trainer_v2.py \
    --epochs 200 \
    --batch-size 512 \
    --lr 0.0001 \
    --weight-decay 1e-5 \
    --lr-factor 0.9 \
    --lr-patience 5 \
    --eval-every 10 \
    --seed 42

# 使用特定随机种子
python cnn_trainer.py --seed 24 --epochs 150
```

## 命令行参数详解

### 通用参数 (两个脚本都支持)

```bash
--seed SEED                   # 随机种子 (默认: 42)
--folders [FOLDERS ...]       # 要训练的文件夹索引列表
--eval-folders [FOLDERS ...]  # Domain测试的文件夹索引列表
--test-size FLOAT             # 测试集比例 (默认: 0.2)
--batch-size INT              # 批次大小 (默认: 1024)
--epochs INT                  # 训练轮数 (默认: 200)
--lr FLOAT                    # 学习率 (默认: 0.0001)
--weight-decay FLOAT          # 权重衰减 (默认: 1e-5)
--lr-factor FLOAT             # 学习率衰减因子 (默认: 0.9)
--lr-patience INT             # 学习率衰减耐心值 (默认: 5)
--min-lr FLOAT                # 最小学习率 (默认: 1e-6)
--eval-every INT              # 评估频率 (默认: 10)
--data-dir STR                # 数据目录路径
--save-model STR              # 最终模型保存路径
--save-best-model STR         # 最佳模型保存路径
```

### 数据目录默认值

- `cnn_trainer.py`: `--data-dir processed_data`
- `cnn_trainer_v2.py`: `--data-dir processed_data_v2`

## 高级功能

### 1. Domain测试

Domain测试允许您在一部分数据上训练模型，然后在其他数据集上评估泛化能力：

```bash
# 在冰箱、吸尘器、日光灯上训练，在其他设备上测试
python cnn_trainer_v2.py \
    --folders 1 2 3 \
    --eval-folders 0 4 5 6 \
    --epochs 100
```

### 2. 随机种子搜索

使用 `seed_search.py` 寻找最佳随机种子：

```bash
# 搜索最佳随机种子
python seed_search.py
```

### 3. 数据预处理

使用 `process_data.py` 预处理原始数据：

```bash
# 处理数据
python process_data.py
```

## 模型架构

CNN模型采用1D卷积架构，专为时序电弧检测数据设计：

```
输入层 (序列长度)
    ↓
Conv1d(1→32) + ReLU + Dropout(0.2) + MaxPool1d(2)
    ↓
Conv1d(32→64) + ReLU + Dropout(0.2) + MaxPool1d(2)
    ↓
展平层
    ↓
Linear(flatten_size→128) + ReLU + Dropout(0.5)
    ↓
Linear(128→num_classes)
    ↓
输出层 (分类结果)
```

## 输出文件说明

训练完成后会生成以下文件：

### 模型文件
- `cnn_model_final.pth` / `cnn_model_v2_final.pth`: 最终模型
- `cnn_model_best.pth` / `cnn_model_v2_best.pth`: 最佳模型 (基于F1分数)

### 可视化文件
- `training_history.png` / `training_history_v2.png`: 训练历史曲线

### 模型文件内容
- 模型权重和优化器状态
- 训练超参数
- 测试结果和性能指标
- 训练历史数据
- Domain测试结果 (如果启用)

## 实际使用示例

### 示例1: 快速原型验证

```bash
# 使用少量epoch快速验证模型
python cnn_trainer_v2.py --epochs 20 --folders 1 2 3
```

### 示例2: 完整训练流程

```bash
# 完整的训练和评估流程
python cnn_trainer_v2.py \
    --folders 0 1 2 3 4 5 6 \
    --epochs 200 \
    --batch-size 1024 \
    --lr 0.0001 \
    --seed 42
```

### 示例3: 交叉域测试

```bash
# 在部分设备上训练，测试在所有设备上的表现
python cnn_trainer_v2.py \
    --folders 1 2 3 \
    --eval-folders 0 4 5 6 \
    --epochs 150 \
    --seed 24
```

### 示例4: 超参数调优

```bash
# 调整学习率和权重衰减
python cnn_trainer.py \
    --lr 0.001 \
    --weight-decay 1e-4 \
    --lr-factor 0.8 \
    --lr-patience 3 \
    --epochs 100
```

## 性能监控与日志

### 训练过程监控

训练过程中会显示以下信息：
- 每个epoch的训练损失和准确率
- 定期的测试集评估结果（损失、准确率、精确率、召回率、F1分数）
- 学习率调整信息
- 最佳模型保存提示

### 输出示例

```
Epoch [1/200], 训练损失: 0.6931, 训练准确率: 52.34%
         测试损失: 0.6925, 测试准确率: 53.21%
         精确率: 0.5322, 召回率: 0.5321, F1: 0.5321
         当前学习率: 0.000100
         新的最佳F1分数: 0.5321 (准确率: 53.21%)
         最佳模型已保存到: cnn_model_v2_best.pth

Epoch [11/200], 训练损失: 0.4234, 训练准确率: 81.45%
         测试损失: 0.4156, 测试准确率: 82.11%
         精确率: 0.8215, 召回率: 0.8211, F1: 0.8213
         学习率已调整: 0.000100 -> 0.000090
```

### Domain测试输出

```
============================================================
Domain测试结果:
============================================================

测试Domain: 冰箱
  样本数量: 1234
  测试损失: 0.3456
  测试准确率: 85.67%
  精确率: 0.8570
  召回率: 0.8567
  F1分数: 0.8568

============================================================
Domain测试汇总:
============================================================
冰箱            | 准确率:  85.67% | F1: 0.8568 | 样本:  1234
电暖            | 准确率:  82.34% | F1: 0.8230 | 样本:   987
电风扇          | 准确率:  79.12% | F1: 0.7915 | 样本:   876
空调            | 准确率:  88.90% | F1: 0.8895 | 样本:  1567
------------------------------------------------------------
加权平均准确率    | 84.25% | 总样本:  4664
============================================================
```

## 环境要求

### Python版本
- Python 3.7+

### 必需依赖
```bash
pip install torch torchvision numpy scikit-learn matplotlib
```

### 完整依赖列表
```bash
# 核心深度学习框架
torch>=1.9.0
torchvision>=0.10.0

# 数据处理
numpy>=1.21.0
scikit-learn>=1.0.0

# 可视化
matplotlib>=3.4.0

# 可选：加速计算
# 如果有NVIDIA GPU，安装CUDA版本的PyTorch
```

### GPU支持
- 自动检测GPU可用性
- 如果检测到CUDA设备，会自动使用GPU训练
- CPU训练也完全支持

## 故障排除

### 常见问题与解决方案

#### 1. 数据加载问题
**问题**: `数据加载失败: 没有成功加载任何数据`
**解决方案**: 
- 检查数据目录是否存在：`ls processed_data` 或 `ls processed_data_v2`
- 确认文件夹中包含 `X.npy` 和 `y.npy` 文件
- 验证文件夹索引是否正确

#### 2. 内存不足
**问题**: `CUDA out of memory` 或系统内存不足
**解决方案**:
```bash
# 减小批次大小
python cnn_trainer_v2.py --batch-size 256

# 减少训练文件夹数量
python cnn_trainer_v2.py --folders 1 2
```

#### 3. 训练停滞
**问题**: 损失不下降或准确率不提升
**解决方案**:
```bash
# 调整学习率
python cnn_trainer_v2.py --lr 0.001

# 调整学习率衰减策略
python cnn_trainer_v2.py --lr-factor 0.5 --lr-patience 3

# 增加权重衰减
python cnn_trainer_v2.py --weight-decay 1e-4
```

#### 4. 模型过拟合
**问题**: 训练准确率高但测试准确率低
**解决方案**:
- 增加权重衰减：`--weight-decay 1e-4`
- 增加测试集比例：`--test-size 0.3`
- 使用更多数据文件夹

#### 5. 训练速度慢
**问题**: 训练速度过慢
**解决方案**:
```bash
# 增大批次大小（如果内存允许）
python cnn_trainer_v2.py --batch-size 2048

# 减少评估频率
python cnn_trainer_v2.py --eval-every 20

# 确保使用GPU
nvidia-smi  # 检查GPU状态
```

### 调试技巧

#### 1. 数据检查
```bash
# 检查数据目录结构
ls -la processed_data_v2/

# 检查具体文件夹内容
ls -la processed_data_v2/冰箱/

# 在Python中检查数据形状
python -c "import numpy as np; print('X shape:', np.load('processed_data_v2/冰箱/X.npy').shape); print('y shape:', np.load('processed_data_v2/冰箱/y.npy').shape)"
```

#### 2. 快速测试
```bash
# 使用少量epoch测试脚本是否正常工作
python cnn_trainer_v2.py --epochs 2 --folders 1

# 使用小批次快速验证
python cnn_trainer_v2.py --epochs 5 --batch-size 64 --folders 1 2
```

#### 3. 日志分析
训练过程中的关键信息：
- **数据加载信息**: 确认数据形状和加载的文件夹
- **模型参数数量**: 检查模型复杂度是否合理
- **学习率变化**: 观察学习率调整是否正常
- **最佳模型保存**: 确认最佳模型确实在保存

## 实验建议

### 1. 超参数调优建议

#### 学习率调优
```bash
# 从较大学习率开始
python cnn_trainer_v2.py --lr 0.001 --epochs 50

# 如果训练不稳定，降低学习率
python cnn_trainer_v2.py --lr 0.0001 --epochs 100

# 如果收敛太慢，适当增大学习率
python cnn_trainer_v2.py --lr 0.0005 --epochs 100
```

#### 批次大小调优
```bash
# 小批次（更稳定但慢）
python cnn_trainer_v2.py --batch-size 256

# 大批次（更快但可能不稳定）
python cnn_trainer_v2.py --batch-size 2048
```

### 2. 数据组合实验

#### 按设备类型分组训练
```bash
# 家用电器组
python cnn_trainer_v2.py --folders 1 4 5 6  # 冰箱、电暖、电风扇、空调

# 特殊设备组
python cnn_trainer_v2.py --folders 2 3  # 吸尘器、日光灯

# 混合组
python cnn_trainer_v2.py --folders 0 2 3  # others、吸尘器、日光灯
```

#### 跨域泛化实验
```bash
# 在部分设备上训练，在其他设备上测试
python cnn_trainer_v2.py \
    --folders 1 2 3 \
    --eval-folders 4 5 6 \
    --epochs 150

# 留一法实验（每次留出一个设备类型测试）
for i in {0..6}; do
    python cnn_trainer_v2.py \
        --folders $(seq -s' ' 0 6 | sed "s/$i//") \
        --eval-folders $i \
        --epochs 100 \
        --save-model "model_exclude_$i.pth"
done
```

### 3. 重现性实验

#### 随机种子对比
```bash
# 测试不同随机种子的影响
for seed in 42 24 123 456 789; do
    python cnn_trainer_v2.py \
        --seed $seed \
        --epochs 100 \
        --save-model "model_seed_$seed.pth"
done
```

#### 多次运行统计
```bash
# 同一配置多次运行，计算平均性能
for run in {1..5}; do
    python cnn_trainer_v2.py \
        --seed $((42 + run)) \
        --epochs 100 \
        --save-model "model_run_$run.pth"
done
```

## 进阶使用

### 1. 模型集成

训练多个模型并进行集成预测：

```bash
# 训练多个不同配置的模型
python cnn_trainer_v2.py --folders 1 2 3 --seed 42 --save-model "ensemble_1.pth"
python cnn_trainer_v2.py --folders 2 3 4 --seed 24 --save-model "ensemble_2.pth"
python cnn_trainer_v2.py --folders 1 3 5 --seed 123 --save-model "ensemble_3.pth"
```

### 2. 性能基准测试

建立不同配置的性能基准：

```bash
# 快速基准
python cnn_trainer_v2.py --epochs 50 --folders 0 1 2 3 4 5 6 > baseline_fast.log

# 精确基准  
python cnn_trainer_v2.py --epochs 200 --lr 0.0001 --folders 0 1 2 3 4 5 6 > baseline_accurate.log

# 轻量级基准
python cnn_trainer_v2.py --epochs 100 --batch-size 2048 --folders 1 2 3 > baseline_light.log
```

### 3. 自动化实验脚本

创建批处理脚本进行自动化实验：

```bash
#!/bin/bash
# experiment.sh - 自动化实验脚本

echo "开始电弧检测CNN实验..."

# 实验1: 不同数据组合
echo "实验1: 数据组合对比"
python cnn_trainer_v2.py --folders 1 2 3 --epochs 100 --save-model "exp1_group1.pth"
python cnn_trainer_v2.py --folders 4 5 6 --epochs 100 --save-model "exp1_group2.pth"

# 实验2: 超参数对比
echo "实验2: 学习率对比"
python cnn_trainer_v2.py --lr 0.001 --epochs 100 --save-model "exp2_lr001.pth"
python cnn_trainer_v2.py --lr 0.0001 --epochs 100 --save-model "exp2_lr0001.pth"

echo "实验完成!"
```

## 总结

本项目提供了完整的CNN电弧检测训练框架，支持：

- ✅ 两种数据结构的训练脚本
- ✅ 灵活的数据加载和组合
- ✅ 完整的训练监控和评估
- ✅ Domain适应和泛化测试
- ✅ 自动化模型保存和可视化
- ✅ 丰富的超参数调优选项
- ✅ 详细的故障排除指南

通过合理使用这些功能，您可以：
1. 快速验证模型在不同数据集上的性能
2. 进行深入的跨域泛化研究
3. 优化模型超参数以获得最佳性能
4. 建立可重现的实验流程

如有问题或需要进一步的功能，请参考代码注释或联系开发团队。
