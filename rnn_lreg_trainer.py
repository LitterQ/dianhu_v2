#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RNN/LSTM 训练脚本 - 用于处理电弧检测数据
在 cnn_trainer.py 的基础上，将网络替换为 RNN/LSTM，并通过参数控制选择。
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import argparse
from typing import List, Tuple, Dict
import warnings
import random
warnings.filterwarnings('ignore')


def set_seed(seed: int = 42):
    """
    设置所有随机种子以确保结果可重现
    
    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 确保CUDA操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"已设置随机种子: {seed}")


class RNNClassifier(nn.Module):
    """RNN/LSTM 序列分类模型

    说明：为了和 CNNTrainer 的构造保持兼容，这里的 __init__ 第一个参数接收的是
    序列长度 sequence_length，但对 RNN 来说每步的 feature 维度为 1，我们会忽略该长度参数。
    输入张量形状沿用原项目：(B, 1, L)。模型内部会转换为 (B, L, 1)。
    """

    def __init__(
        self,
        sequence_length: int,
        num_classes: int = 2,
        rnn_type: str = 'lstm',
        hidden_size: int = 128,
        num_layers: int = 2,
        bidirectional: bool = False,
        rnn_dropout: float = 0.2,
        fc_dropout: float = 0.5,
        pooling: str = 'last',  # 'last' | 'mean' | 'max' | 'meanmax' | 'attn'
        fc_hidden_size: int = 128,
        downsample_factor: int = 1,
        downsample_type: str = 'avg',  # 'avg' | 'max'
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.input_dim = 1
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.pooling = pooling.lower()
        self.fc_hidden_size = fc_hidden_size
        self.downsample_factor = max(1, int(downsample_factor))
        self.downsample_type = downsample_type.lower()

        # 选择 RNN 类型
        if self.rnn_type == 'lstm':
            rnn_cls = nn.LSTM
        elif self.rnn_type == 'gru':
            rnn_cls = nn.GRU
        else:
            rnn_cls = nn.RNN

        # 当 num_layers == 1 时，dropout 被忽略（PyTorch 行为）
        self.rnn = rnn_cls(
            input_size=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=rnn_dropout if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
        )

        rnn_out_dim = self.hidden_size * (2 if self.bidirectional else 1)

        # 注意力池化模块（可选）
        if self.pooling == 'attn':
            attn_hidden = max(32, rnn_out_dim // 2)
            self.attn = nn.Sequential(
                nn.Linear(rnn_out_dim, attn_hidden),
                nn.Tanh(),
                nn.Linear(attn_hidden, 1)
            )
        else:
            self.attn = None

        cls_in_dim = rnn_out_dim * (2 if self.pooling == 'meanmax' else 1)

        self.classifier = nn.Sequential(
            nn.Dropout(fc_dropout),
            nn.Linear(cls_in_dim, self.fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(self.fc_hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 可选的时间下采样: (B, 1, L) -> (B, 1, L')
        if self.downsample_factor > 1:
            if self.downsample_type == 'max':
                x = F.max_pool1d(x, kernel_size=self.downsample_factor, stride=self.downsample_factor)
            else:
                x = F.avg_pool1d(x, kernel_size=self.downsample_factor, stride=self.downsample_factor)

        # x: (B, 1, L') -> (B, L', 1)
        x = x.permute(0, 2, 1)
        out, _ = self.rnn(x)

        if self.pooling == 'last':
            feat = out[:, -1, :]
        elif self.pooling == 'mean':
            feat = out.mean(dim=1)
        elif self.pooling == 'max':
            feat = out.max(dim=1).values
        elif self.pooling == 'meanmax':
            feat = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        elif self.pooling == 'attn' and self.attn is not None:
            scores = self.attn(out).squeeze(-1)               # (B, L)
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, L, 1)
            feat = (out * weights).sum(dim=1)                 # (B, H)
        else:
            feat = out[:, -1, :]

        logits = self.classifier(feat)
        return logits, feat


class DataLoader_Custom:
    """自定义数据加载器"""
    
    def __init__(self, data_dir: str = "processed_data"):
        self.data_dir = data_dir
        self.folder_names = [
            "串联碳化路径试验",
            "并联碳化路径试验", 
            "负载抑制性试验",
            "负载抑制性试验_接1KW阻性负载"
        ]
        
    def load_data(self, selected_folders: List[int]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        加载指定文件夹的数据
        
        Args:
            selected_folders: 要加载的文件夹索引列表 (0-3)
            
        Returns:
            X: 特征数据
            y: 标签数据  
            labels: 标签名称列表
        """
        X_list = []
        y_list = []
        labels = []
        
        for idx in selected_folders:
            if idx >= len(self.folder_names):
                print(f"警告: 文件夹索引 {idx} 超出范围，跳过")
                continue
                
            folder_name = self.folder_names[idx]
            folder_path = os.path.join(self.data_dir, folder_name)
            
            if not os.path.exists(folder_path):
                print(f"警告: 文件夹 {folder_path} 不存在，跳过")
                continue
                
            print(f"加载文件夹: {folder_name}")
            
            # 加载数据
            X_path = os.path.join(folder_path, "X.npy")
            y_path = os.path.join(folder_path, "y.npy")
            
            if os.path.exists(X_path) and os.path.exists(y_path):
                X_data = np.load(X_path)
                y_data = np.load(y_path)
                
                print(f"  X shape: {X_data.shape}, y shape: {y_data.shape}")
                
                X_list.append(X_data)
                y_list.append(y_data)
                labels.append(folder_name)
            else:
                print(f"  数据文件不存在，跳过")
        
        if not X_list:
            raise ValueError("没有成功加载任何数据")
            
        # 合并数据
        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        
        print(f"合并后数据形状: X={X.shape}, y={y.shape}")
        
        return X, y, labels


def prepare_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, 
                random_state: int = 42) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    准备训练和测试数据
    """
    # 数据类型转换与缩放
    X = X.astype(np.float32)
    X = (X - 2048) * 40 / 2048

    # 如果y是字符串标签，进行编码
    if y.dtype.kind in ['U', 'S', 'O']:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
        print(f"标签编码映射: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
    
    # 确保标签从0开始
    unique_labels = np.unique(y)
    if unique_labels.min() != 0:
        label_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
        print(f"标签映射: {label_mapping}")
        y = np.array([label_mapping[label] for label in y])
    
    y = y.astype(np.int64)
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"测试集: X={X_test.shape}, y={y_test.shape}")
    print(f"标签范围: {y.min()} 到 {y.max()}")
    print(f"唯一标签: {np.unique(y)}")
    
    # 转换为 PyTorch 张量并添加通道维度 (B, 1, L)
    X_train = torch.FloatTensor(X_train).unsqueeze(1)
    X_test = torch.FloatTensor(X_test).unsqueeze(1)
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)
    
    return X_train, X_test, y_train, y_test


def train_model(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
               criterion: nn.Module, optimizer: optim.Optimizer, scheduler,
               device: torch.device, num_epochs: int = 50, eval_every: int = 10, 
               save_best_path: str = None) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
    """训练模型"""
    model.train()
    train_losses = []
    test_losses = []
    test_accuracies = []
    test_precisions = []
    test_recalls = []
    test_f1s = []
    
    best_accuracy = 0.0
    best_f1 = 0.0
    best_epoch = 0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output, feat = model(data)
            loss = criterion(output, target)

            # 检查基础损失是否正常
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"警告: 基础损失异常 - loss: {loss.item()}")
                print(f"output min/max: {output.min().item():.6f}/{output.max().item():.6f}")
                print(f"feat min/max: {feat.min().item():.6f}/{feat.max().item():.6f}")
                continue

            # 保留原有的L_Reg计算（添加安全检查）
            A = torch.matmul(output.permute(1, 0), feat)
            
            # 检查A矩阵是否正常
            if torch.isnan(A).any() or torch.isinf(A).any():
                print(f"警告: A矩阵包含nan/inf")
                print(f"A min/max: {A.min().item():.6f}/{A.max().item():.6f}")
                L_Reg_original = 0.0
            else:
                A = F.softmax(A, dim=1)
                
                # 更安全的对数计算
                eps = 1e-8  # 增大epsilon
                A_mean = A.mean(0)
                A_mean = torch.clamp(A_mean, min=eps, max=1.0)
                A_clamped = torch.clamp(A, min=eps, max=1.0)
                
                A_p1 = (A_mean * torch.log(A_mean)).sum()
                A_p2 = -(A_clamped * torch.log(A_clamped)).sum(1).mean()
                L_Reg_original = A_p1 + A_p2
                
                # 检查L_Reg_original是否正常
                if torch.isnan(L_Reg_original) or torch.isinf(L_Reg_original):
                    print(f"警告: L_Reg_original异常 - {L_Reg_original.item()}")
                    print(f"A_p1: {A_p1.item():.6f}, A_p2: {A_p2.item():.6f}")
                    L_Reg_original = 0.0

            # 添加改进的原型一致性损失（完全重写以提高数值稳定性）
            batch_size, feat_dim = feat.shape
            num_classes = output.shape[1]
            
            # 计算类别原型
            class_prototypes = []
            valid_classes = []
            for c in range(num_classes):
                mask = (target == c)
                if mask.sum() > 0:
                    prototype = feat[mask].mean(0)
                    # 检查原型是否正常
                    if not (torch.isnan(prototype).any() or torch.isinf(prototype).any()):
                        class_prototypes.append(prototype)
                        valid_classes.append(c)
            
            if len(class_prototypes) > 1:  # 至少需要2个类别
                class_prototypes = torch.stack(class_prototypes)
                
                # 使用更简单和数值稳定的正则化
                # 1. 类内紧凑性：同类特征应该接近其原型
                intra_class_loss = 0.0
                for c_idx, c in enumerate(valid_classes):
                    mask = (target == c)
                    if mask.sum() > 0:
                        class_feat = feat[mask]
                        prototype = class_prototypes[c_idx]
                        # 使用L2距离而不是KL散度
                        distances = torch.norm(class_feat - prototype.unsqueeze(0), dim=1)
                        intra_class_loss += distances.mean()
                
                intra_class_loss = intra_class_loss / len(valid_classes)
                
                # 2. 类间分离性：不同类的原型应该相互远离
                inter_class_loss = 0.0
                if len(class_prototypes) > 1:
                    for i in range(len(class_prototypes)):
                        for j in range(i + 1, len(class_prototypes)):
                            # 使用负的L2距离鼓励原型分离
                            distance = torch.norm(class_prototypes[i] - class_prototypes[j])
                            inter_class_loss += torch.exp(-distance)  # 距离越大，损失越小
                    
                    inter_class_loss = inter_class_loss / (len(class_prototypes) * (len(class_prototypes) - 1) / 2)
                
                # 组合损失
                L_Reg_improved = 0.01 * intra_class_loss + 0.005 * inter_class_loss
                
                # 最终安全检查
                if torch.isnan(L_Reg_improved) or torch.isinf(L_Reg_improved):
                    print(f"警告: L_Reg_improved异常 - {L_Reg_improved.item()}")
                    print(f"intra_class_loss: {intra_class_loss.item():.6f}")
                    print(f"inter_class_loss: {inter_class_loss.item():.6f}")
                    L_Reg_improved = 0.0
            else:
                L_Reg_improved = 0.0

            # 组合损失（添加最终安全检查）
            L_Reg = 0.7 * L_Reg_original + 0.3 * L_Reg_improved
            if torch.isnan(L_Reg) or torch.isinf(L_Reg):
                print(f"警告: 最终L_Reg异常，跳过正则化")
                L_Reg = 0.0
            
            # 降低正则化权重
            reg_weight = 0.1  # 从0.02降低到0.01
            loss += reg_weight * L_Reg
            
            # 最终损失检查
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"警告: 最终损失异常，跳过这个batch")
                print(f"基础损失: {criterion(output, target).item():.6f}")
                print(f"L_Reg: {L_Reg.item():.6f}")
                continue


            loss.backward()
            # 梯度裁剪（可选）
            try:
                clip_val = getattr(optimizer, '_clip_grad_norm', None)
            except Exception:
                clip_val = None
            # 通过闭包传入阈值（训练函数外设置）
            if hasattr(train_model, '_clip_grad_norm') and train_model._clip_grad_norm and train_model._clip_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), train_model._clip_grad_norm)
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        train_losses.append(epoch_loss)
        
        # 定期评估
        if (epoch + 1) % eval_every == 0 or epoch == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], 训练损失: {epoch_loss:.4f}, 训练准确率: {epoch_acc:.2f}%')
            test_loss, test_acc, test_prec, test_rec, test_f1 = test_model(
                model, test_loader, criterion, device, verbose=False
            )
            
            test_losses.append(test_loss)
            test_accuracies.append(test_acc)
            test_precisions.append(test_prec)
            test_recalls.append(test_rec)
            test_f1s.append(test_f1)
            
            print(f'         测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.2f}%')
            print(f'         精确率: {test_prec:.4f}, 召回率: {test_rec:.4f}, F1: {test_f1:.4f}')
            print(f'         当前学习率: {optimizer.param_groups[0]["lr"]:.6f}')
            
            # 学习率调度
            old_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(test_loss)
            new_lr = optimizer.param_groups[0]["lr"]
            if old_lr != new_lr:
                print(f'         学习率已调整: {old_lr:.6f} -> {new_lr:.6f}')
            
            # 保存最佳模型（基于 F1）
            if test_f1 > best_f1:
                best_accuracy = test_acc
                best_f1 = test_f1
                best_epoch = epoch + 1
                print(f'         新的最佳F1分数: {best_f1:.4f} (准确率: {best_accuracy:.2f}%)')
                
                if save_best_path:
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'epoch': epoch + 1,
                        'test_accuracy': test_acc,
                        'test_precision': test_prec,
                        'test_recall': test_rec,
                        'test_f1': test_f1,
                        'test_loss': test_loss
                    }, save_best_path)
                    print(f'         最佳模型已保存到: {save_best_path}')
        
        elif (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], 训练损失: {epoch_loss:.4f}, 训练准确率: {epoch_acc:.2f}%')
    
    print(f'\n训练完成! 最佳F1分数: {best_f1:.4f} (准确率: {best_accuracy:.2f}%) 在第 {best_epoch} 个epoch')
    
    return train_losses, test_losses, test_accuracies, test_precisions, test_recalls, test_f1s


def test_model(model: nn.Module, test_loader: DataLoader, 
              criterion: nn.Module, device: torch.device, verbose: bool = True) -> Tuple[float, float, float, float, float]:
    """测试模型"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output,_ = model(data)
            test_loss += criterion(output, target).item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    test_loss /= len(test_loader)
    accuracy = 100 * correct / total
    
    precision = precision_score(all_targets, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_targets, all_predictions, average='weighted', zero_division=0)
    f1 = f1_score(all_targets, all_predictions, average='weighted', zero_division=0)
    
    if verbose:
        print(f'测试损失: {test_loss:.4f}, 测试准确率: {accuracy:.2f}%')
        print(f'精确率: {precision:.4f}, 召回率: {recall:.4f}, F1分数: {f1:.4f}')
        print("\n分类报告:")
        print(classification_report(all_targets, all_predictions, zero_division=0))
    
    return test_loss, accuracy, precision, recall, f1


def domain_test_model(model: nn.Module, criterion: nn.Module, device: torch.device,
                     data_loader: DataLoader_Custom, eval_folders: List[int]) -> Dict:
    """对指定domain的数据进行测试"""
    model.eval()
    results = {}
    
    print("\n" + "="*60)
    print("Domain测试结果:")
    print("="*60)
    
    for folder_idx in eval_folders:
        if folder_idx >= len(data_loader.folder_names):
            print(f"警告: 文件夹索引 {folder_idx} 超出范围，跳过")
            continue
            
        folder_name = data_loader.folder_names[folder_idx]
        print(f"\n测试Domain: {folder_name}")
        
        try:
            # 加载单个domain的数据
            X_domain, y_domain, _ = data_loader.load_data([folder_idx])
            
            # 数据预处理
            X_domain = X_domain.astype(np.float32)
            X_domain = (X_domain - 2048) * 40 / 2048
            
            unique_labels = np.unique(y_domain)
            if unique_labels.min() != 0:
                label_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
                y_domain = np.array([label_mapping[label] for label in y_domain])
            
            y_domain = y_domain.astype(np.int64)
            
            # 转换为 PyTorch 张量
            X_domain = torch.FloatTensor(X_domain).unsqueeze(1)
            y_domain = torch.LongTensor(y_domain)
            
            # 创建数据加载器
            domain_dataset = TensorDataset(X_domain, y_domain)
            domain_loader = DataLoader(domain_dataset, batch_size=1024, shuffle=False)
            
            # 测试
            test_loss = 0
            correct = 0
            total = 0
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for data, target in domain_loader:
                    data, target = data.to(device), target.to(device)
                    output, _ = model(data)
                    test_loss += criterion(output, target).item()
                    _, predicted = torch.max(output.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
                    
                    all_predictions.extend(predicted.cpu().numpy())
                    all_targets.extend(target.cpu().numpy())
            
            test_loss /= len(domain_loader)
            accuracy = 100 * correct / total
            
            precision = precision_score(all_targets, all_predictions, average='weighted', zero_division=0)
            recall = recall_score(all_targets, all_predictions, average='weighted', zero_division=0)
            f1 = f1_score(all_targets, all_predictions, average='weighted', zero_division=0)
            
            results[folder_name] = {
                'loss': test_loss,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'total_samples': total
            }
            
            print(f"  样本数量: {total}")
            print(f"  测试损失: {test_loss:.4f}")
            print(f"  测试准确率: {accuracy:.2f}%")
            print(f"  精确率: {precision:.4f}")
            print(f"  召回率: {recall:.4f}")
            print(f"  F1分数: {f1:.4f}")
            
            print(f"\n  {folder_name} 分类报告:")
            print(classification_report(all_targets, all_predictions, zero_division=0, target_names=['Class 0', 'Class 1']))
            
        except Exception as e:
            print(f"  测试 {folder_name} 时出错: {e}")
            results[folder_name] = None
    
    # 打印汇总结果
    print("\n" + "="*60)
    print("Domain测试汇总:")
    print("="*60)
    total_samples = 0
    weighted_accuracy = 0
    
    for folder_name, result in results.items():
        if result is not None:
            total_samples += result['total_samples']
            weighted_accuracy += result['accuracy'] * result['total_samples']
            print(f"{folder_name:<30} | 准确率: {result['accuracy']:6.2f}% | F1: {result['f1']:.4f} | 样本: {result['total_samples']:5d}")
    
    if total_samples > 0:
        avg_accuracy = weighted_accuracy / total_samples
        print("-" * 60)
        print(f"{'加权平均准确率':<30} | {avg_accuracy:6.2f}% | 总样本: {total_samples:5d}")
    
    print("="*60)
    
    return results


def load_and_test_model(model_path: str, model_class, sequence_length: int, num_classes: int,
                       test_loader: DataLoader, criterion: nn.Module, device: torch.device,
                       data_loader: DataLoader_Custom = None, eval_folders: List[int] = None,
                       model_name: str = "模型") -> Dict:
    """加载并测试模型"""
    print(f"\n{'='*60}")
    print(f"加载并测试{model_name}")
    print(f"{'='*60}")
    
    try:
        model = model_class(sequence_length, num_classes).to(device)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"成功加载{model_name}: {model_path}")
        if 'epoch' in checkpoint:
            print(f"模型来自第 {checkpoint['epoch']} 个epoch")
        
        print(f"\n{model_name}在测试集上的性能:")
        test_loss, test_accuracy, test_precision, test_recall, test_f1 = test_model(
            model, test_loader, criterion, device, verbose=True
        )
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1
        }
        
        if data_loader is not None and eval_folders is not None:
            print(f"\n{model_name}的Domain测试:")
            domain_results = domain_test_model(model, criterion, device, data_loader, eval_folders)
            results['domain_results'] = domain_results
        
        return results
        
    except Exception as e:
        print(f"加载{model_name}时出错: {e}")
        return None


def plot_training_history(train_losses: List[float], test_losses: List[float] = None, 
                         test_accuracies: List[float] = None, test_precisions: List[float] = None,
                         test_recalls: List[float] = None, test_f1s: List[float] = None,
                         eval_every: int = 10, save_path: str = None):
    """绘制训练历史"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss', color='blue')
    if test_losses:
        eval_epochs = []
        for i in range(len(test_losses)):
            if i == 0:
                eval_epochs.append(1)
            else:
                eval_epochs.append((i * eval_every) + 1)
        
        axes[0, 0].plot(eval_epochs, test_losses, label='Test Loss', color='red', marker='o')
    axes[0, 0].set_title('Loss History')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 准确率曲线
    if test_accuracies:
        eval_epochs = []
        for i in range(len(test_accuracies)):
            if i == 0:
                eval_epochs.append(1)
            else:
                eval_epochs.append((i * eval_every) + 1)
                
        axes[0, 1].plot(eval_epochs, test_accuracies, label='Test Accuracy', color='green', marker='o')
        axes[0, 1].set_title('Accuracy History')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    
    # 精确率和召回率
    if test_precisions and test_recalls:
        eval_epochs = []
        for i in range(len(test_precisions)):
            if i == 0:
                eval_epochs.append(1)
            else:
                eval_epochs.append((i * eval_every) + 1)
                
        axes[1, 0].plot(eval_epochs, test_precisions, label='Precision', color='orange', marker='s')
        axes[1, 0].plot(eval_epochs, test_recalls, label='Recall', color='purple', marker='^')
        axes[1, 0].set_title('Precision & Recall History')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # F1分数
    if test_f1s:
        eval_epochs = []
        for i in range(len(test_f1s)):
            if i == 0:
                eval_epochs.append(1)
            else:
                eval_epochs.append((i * eval_every) + 1)
                
        axes[1, 1].plot(eval_epochs, test_f1s, label='F1 Score', color='brown', marker='d')
        axes[1, 1].set_title('F1 Score History')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1 Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练历史图已保存到: {save_path}")
    
    plt.show()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='RNN/LSTM 训练脚本')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--folders', nargs='+', type=int, default=[0, 1, 2, 3],
                       help='要加载的文件夹索引 (0:串联碳化路径试验, 1:并联碳化路径试验, 2:负载抑制性试验, 3:负载抑制性试验_接1KW阻性负载)')
    parser.add_argument('--eval-folders', nargs='+', type=int, default=None,
                       help='要评估的文件夹索引，用于domain测试 (0:串联碳化路径试验, 1:并联碳化路径试验, 2:负载抑制性试验, 3:负载抑制性试验_接1KW阻性负载)')
    parser.add_argument('--test-size', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--batch-size', type=int, default=1024, help='批次大小')
    parser.add_argument('--epochs', '--epoch', dest='epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.0001, help='学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='权重衰减系数')
    parser.add_argument('--lr-factor', type=float, default=0.9, help='学习率衰减因子')
    parser.add_argument('--lr-patience', type=int, default=5, help='学习率衰减耐心（基于评估次数，不是epoch数）')
    parser.add_argument('--min-lr', type=float, default=1e-6, help='最小学习率')
    parser.add_argument('--eval-every', type=int, default=10, help='每多少个epoch评估一次')
    parser.add_argument('--data-dir', type=str, default='processed_data', help='数据目录')
    parser.add_argument('--save-model', type=str, default='rnn_model_final.pth', help='最终模型保存路径')
    parser.add_argument('--save-best-model', type=str, default='rnn_model_best.pth', help='最佳模型保存路径')

    # RNN/LSTM 特有参数
    parser.add_argument('--rnn-type', type=str, choices=['rnn', 'gru', 'lstm'], default='gru', help='选择使用 RNN/GRU/LSTM')
    parser.add_argument('--hidden-size', type=int, default=96, help='RNN/LSTM 隐藏层维度')
    parser.add_argument('--num-layers', type=int, default=1, help='RNN/LSTM 层数')
    parser.add_argument('--bidirectional', action='store_true', help='是否使用双向 RNN/LSTM')
    parser.add_argument('--rnn-dropout', type=float, default=0.2, help='RNN/LSTM 层间 dropout（num_layers>1 时有效）')
    parser.add_argument('--fc-dropout', type=float, default=0.5, help='分类头 dropout')
    parser.add_argument('--pooling', type=str, choices=['last', 'mean', 'max', 'meanmax', 'attn'], default='mean', help='时间维聚合方式')
    parser.add_argument('--fc-hidden-size', type=int, default=64, help='分类头隐藏维度')
    parser.add_argument('--clip-grad-norm', type=float, default=1.0, help='梯度裁剪阈值（<=0 关闭）')
    parser.add_argument('--downsample', type=int, default=4, help='时间下采样因子（>1 启用，使用池化）')
    parser.add_argument('--downsample-type', type=str, choices=['avg','max'], default='avg', help='时间下采样类型')

    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 超参数打印
    print("="*50)
    print("超参数设置:")
    print(f"随机种子: {args.seed}")
    print(f"选择的文件夹: {args.folders}")
    print(f"评估文件夹: {args.eval_folders}")
    print(f"测试集比例: {args.test_size}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.lr}")
    print(f"权重衰减: {args.weight_decay}")
    print(f"学习率衰减因子: {args.lr_factor}")
    print(f"学习率衰减耐心: {args.lr_patience} (评估次数)")
    print(f"最小学习率: {args.min_lr}")
    print(f"评估频率: 每{args.eval_every}个epoch")
    print(f"RNN类型: {args.rnn_type}")
    print(f"hidden_size: {args.hidden_size}, num_layers: {args.num_layers}, bidirectional: {args.bidirectional}")
    print(f"rnn_dropout: {args.rnn_dropout}, fc_dropout: {args.fc_dropout}")
    print(f"pooling: {args.pooling}, fc_hidden_size: {args.fc_hidden_size}")
    print(f"clip_grad_norm: {args.clip_grad_norm}, downsample: {args.downsample} ({args.downsample_type})")
    print("="*50)
    
    # 检查是否启用domain测试
    enable_domain_test = (args.eval_folders is not None and 
                         set(args.folders) != {0, 1, 2, 3})
    
    if enable_domain_test:
        print(f"Domain测试: 启用 (测试文件夹: {args.eval_folders})")
    else:
        if set(args.folders) == {0, 1, 2, 3}:
            print("Domain测试: 禁用 (使用全部文件夹训练)")
        else:
            print("Domain测试: 禁用 (未指定eval_folders)")
    
    # 加载数据
    data_loader = DataLoader_Custom(args.data_dir)
    try:
        X, y, labels = data_loader.load_data(args.folders)
    except Exception as e:
        print(f"数据加载失败: {e}")
        return
    
    # 准备数据
    X_train, X_test, y_train, y_test = prepare_data(X, y, args.test_size, args.seed)
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 模型配置
    input_shape = X_train.shape[1:]  # (1, L)
    num_classes = len(np.unique(y))
    sequence_length = input_shape[-1]
    eff_seq_len = sequence_length // max(1, args.downsample)

    # 构建 RNN/LSTM 模型
    model = RNNClassifier(
        sequence_length,
        num_classes,
        rnn_type=args.rnn_type,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        bidirectional=args.bidirectional,
        rnn_dropout=args.rnn_dropout,
        fc_dropout=args.fc_dropout,
        pooling=args.pooling,
        fc_hidden_size=args.fc_hidden_size,
        downsample_factor=args.downsample,
        downsample_type=args.downsample_type,
    ).to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.lr_factor, 
        patience=args.lr_patience, min_lr=args.min_lr, verbose=True
    )
    
    print(f"输入形状: {input_shape} -> 有效序列长度(下采样后): {eff_seq_len}")
    print(f"类别数量: {num_classes}")
    print(f"模型参数总数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练
    print("\n开始训练...")
    # 将梯度裁剪阈值传入训练函数（避免修改签名）
    train_model._clip_grad_norm = args.clip_grad_norm if args.clip_grad_norm and args.clip_grad_norm > 0 else 0.0
    train_losses, test_losses, test_accuracies, test_precisions, test_recalls, test_f1s = train_model(
        model, train_loader, test_loader, criterion, optimizer, scheduler, 
        device, args.epochs, args.eval_every, args.save_best_model
    )
    
    # 保存最终模型
    final_save_dict = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'input_shape': input_shape,
        'num_classes': num_classes,
        'sequence_length': sequence_length,
        'labels': labels,
        'args': vars(args),
        'epoch': args.epochs
    }
    
    torch.save(final_save_dict, args.save_model)
    print(f"最终模型已保存到: {args.save_model}")
    
    # 测试最终模型
    print("\n" + "="*80)
    print("最终模型测试")
    print("="*80)
    final_test_loss, final_test_accuracy, final_test_precision, final_test_recall, final_test_f1 = test_model(
        model, test_loader, criterion, device, verbose=True
    )
    
    # Domain 测试（最终模型）
    final_domain_results = None
    if enable_domain_test:
        print("\n最终模型的Domain测试:")
        final_domain_results = domain_test_model(
            model, criterion, device, data_loader, args.eval_folders
        )
    
    # 更新最终模型保存字典
    final_save_dict.update({
        'final_test_accuracy': final_test_accuracy,
        'final_test_precision': final_test_precision,
        'final_test_recall': final_test_recall,
        'final_test_f1': final_test_f1,
        'training_history': {
            'train_losses': train_losses,
            'test_losses': test_losses,
            'test_accuracies': test_accuracies,
            'test_precisions': test_precisions,
            'test_recalls': test_recalls,
            'test_f1s': test_f1s
        }
    })
    
    if final_domain_results is not None:
        final_save_dict['final_domain_results'] = final_domain_results
    
    torch.save(final_save_dict, args.save_model)
    print(f"完整结果已保存到: {args.save_model}")
    
    # 绘制训练历史
    plot_training_history(
        train_losses, test_losses, test_accuracies, 
        test_precisions, test_recalls, test_f1s,
        args.eval_every, 'training_history_rnn.png'
    )


if __name__ == "__main__":
    main()
