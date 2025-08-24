#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RNN/LSTM(L_Reg) 留一测试法 (Leave-One-Domain-Out, LODO) 训练与评估脚本

基于 rnn_lreg_trainer.py 的模型与数据管线：
- 每次留出一个 domain 作为 Out-of-Domain 测试集，其他 domain 合并后进行训练/验证
- 输出 In-Domain（训练域内拆分出的测试集）与 Out-of-Domain（留出域）性能
- 汇总所有折的加权/均值性能
"""

import os
import json
import argparse
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 复用 rnn_lreg_trainer 的实现
from rnn_lreg_trainer import (
    set_seed,
    RNNClassifier,
    DataLoader_Custom,
    prepare_data,
    train_model,
    test_model,
)


def ensure_label_indexed(y: np.ndarray) -> np.ndarray:
    """确保标签从0开始连续编号（与 prepare_data 的行为一致）。"""
    y = np.asarray(y)
    if y.dtype.kind in ['U', 'S', 'O']:
        uniques = np.unique(y)
        mapping = {old: i for i, old in enumerate(uniques)}
        y = np.array([mapping[v] for v in y], dtype=np.int64)
    else:
        uniques = np.unique(y)
        if uniques.min() != 0 or not np.array_equal(uniques, np.arange(len(uniques))):
            mapping = {old: i for i, old in enumerate(uniques)}
            y = np.array([mapping[v] for v in y], dtype=np.int64)
        else:
            y = y.astype(np.int64)
    return y


def scale_X(X: np.ndarray) -> np.ndarray:
    """按 rnn_lreg_trainer.py 的规则缩放输入。"""
    X = X.astype(np.float32)
    return (X - 2048) * 40 / 2048


def tensors_from_numpy(X: np.ndarray, y: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    X = torch.FloatTensor(X).unsqueeze(1)  # (batch, 1, seq_len)
    y = torch.LongTensor(y)
    return X, y


def run_lodo(
    seed: int,
    domains: List[int],
    data_dir: str,
    test_size: float,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    lr_factor: float,
    lr_patience: int,
    min_lr: float,
    eval_every: int,
    save_dir: Optional[str],
    # RNN 特有（与 rnn_lreg_trainer 对齐）
    rnn_type: str,
    hidden_size: int,
    num_layers: int,
    bidirectional: bool,
    rnn_dropout: float,
    fc_dropout: float,
    pooling: str,
    fc_hidden_size: int,
    downsample: int,
    downsample_type: str,
    clip_grad_norm: float,
) -> Dict:
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    dl = DataLoader_Custom(data_dir)

    # 过滤不存在的 domain
    valid_domains = []
    for idx in domains:
        folder_path = os.path.join(data_dir, dl.folder_names[idx]) if idx < len(dl.folder_names) else None
        if idx >= len(dl.folder_names) or not folder_path or not os.path.exists(folder_path):
            print(f"警告: 跳过不存在的 domain 索引 {idx}")
            continue
        valid_domains.append(idx)

    if not valid_domains:
        raise ValueError("没有可用的 domain 用于留一测试")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    all_fold_results = []

    for holdout in valid_domains:
        # 为每个折重置随机种子，保证初始化与数据顺序一致
        set_seed(seed)
        in_domains = sorted([d for d in valid_domains if d != holdout])
        holdout_name = dl.folder_names[holdout]
        in_domain_names = [dl.folder_names[d] for d in in_domains]

        print("\n" + "=" * 80)
        print(f"LODO 折: 留出 '{holdout_name}' 作为 Out-of-Domain 测试")
        print(f"训练域: {in_domain_names}")
        print("=" * 80)

        # 加载训练域数据并拆分出 In-Domain 测试集
        X_in, y_in, _ = dl.load_data(in_domains)
        X_train, X_ind_test, y_train, y_ind_test = prepare_data(
            X_in, y_in, test_size=test_size, random_state=seed
        )

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        ind_test_loader = DataLoader(TensorDataset(X_ind_test, y_ind_test), batch_size=batch_size, shuffle=False)

        seq_len = X_train.shape[-1]
        num_classes = len(np.unique(y_in))

        model = RNNClassifier(
            seq_len,
            num_classes,
            rnn_type=rnn_type,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            rnn_dropout=rnn_dropout,
            fc_dropout=fc_dropout,
            pooling=pooling,
            fc_hidden_size=fc_hidden_size,
            downsample_factor=downsample,
            downsample_type=downsample_type,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=lr_factor, patience=lr_patience, min_lr=min_lr, verbose=True
        )

        print(f"模型参数总数: {sum(p.numel() for p in model.parameters()):,}")

        best_path = None
        final_path = None
        if save_dir:
            safe_name = holdout_name.replace('/', '_')
            best_path = os.path.join(save_dir, f"rnn_lreg_lodo_best_{safe_name}.pth")
            final_path = os.path.join(save_dir, f"rnn_lreg_lodo_final_{safe_name}.pth")

        # 训练
        print("开始训练 (In-Domain)...")
        # 传递梯度裁剪阈值到训练函数
        train_model._clip_grad_norm = clip_grad_norm if clip_grad_norm and clip_grad_norm > 0 else 0.0
        train_losses, test_losses, test_accs, test_precs, test_recs, test_f1s = train_model(
            model, train_loader, ind_test_loader, criterion, optimizer, scheduler,
            device, num_epochs=epochs, eval_every=eval_every, save_best_path=best_path
        )

        # 保存最终模型
        if final_path:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'sequence_length': seq_len,
                'num_classes': num_classes,
                'domains_train': in_domain_names,
                'domain_holdout': holdout_name,
                'epoch': epochs,
                'train_history': {
                    'train_losses': train_losses,
                    'test_losses': test_losses,
                    'test_accuracies': test_accs,
                    'test_precisions': test_precs,
                    'test_recalls': test_recs,
                    'test_f1s': test_f1s,
                }
            }, final_path)
            print(f"最终模型已保存: {final_path}")

        # In-Domain 性能（使用 ind_test_loader）
        ind_loss, ind_acc, ind_prec, ind_rec, ind_f1 = test_model(
            model, ind_test_loader, criterion, device, verbose=True
        )

        # Out-of-Domain: 用留出域全量数据评估
        X_ood, y_ood, _ = dl.load_data([holdout])
        X_ood = scale_X(X_ood)
        y_ood = ensure_label_indexed(y_ood)
        X_ood_t, y_ood_t = tensors_from_numpy(X_ood, y_ood)
        ood_loader = DataLoader(TensorDataset(X_ood_t, y_ood_t), batch_size=batch_size, shuffle=False)

        ood_loss, ood_acc, ood_prec, ood_rec, ood_f1 = test_model(
            model, ood_loader, criterion, device, verbose=True
        )

        fold_result = {
            'holdout_idx': holdout,
            'holdout_name': holdout_name,
            'in_domains_idx': in_domains,
            'in_domains_name': in_domain_names,
            'in_domain': {
                'loss': ind_loss,
                'accuracy': ind_acc,
                'precision': ind_prec,
                'recall': ind_rec,
                'f1': ind_f1,
                'samples': int(X_ind_test.shape[0])
            },
            'out_of_domain': {
                'loss': ood_loss,
                'accuracy': ood_acc,
                'precision': ood_prec,
                'recall': ood_rec,
                'f1': ood_f1,
                'samples': int(X_ood.shape[0])
            }
        }

        all_fold_results.append(fold_result)

    # 汇总
    def agg(key: str, scope: str) -> Tuple[float, float]:
        vals = np.array([fr[scope][key] for fr in all_fold_results], dtype=float)
        return float(vals.mean()), float(vals.std(ddof=0))

    def weighted_avg(key: str, scope: str) -> float:
        weights = np.array([fr[scope]['samples'] for fr in all_fold_results], dtype=float)
        vals = np.array([fr[scope][key] for fr in all_fold_results], dtype=float)
        if weights.sum() == 0:
            return float(vals.mean())
        return float((vals * weights).sum() / weights.sum())

    summary = {
        'folds': all_fold_results,
        'in_domain': {
            'accuracy_mean_std': agg('accuracy', 'in_domain'),
            'f1_mean_std': agg('f1', 'in_domain'),
            'precision_mean_std': agg('precision', 'in_domain'),
            'recall_mean_std': agg('recall', 'in_domain'),
            'accuracy_weighted': weighted_avg('accuracy', 'in_domain'),
            'f1_weighted': weighted_avg('f1', 'in_domain'),
        },
        'out_of_domain': {
            'accuracy_mean_std': agg('accuracy', 'out_of_domain'),
            'f1_mean_std': agg('f1', 'out_of_domain'),
            'precision_mean_std': agg('precision', 'out_of_domain'),
            'recall_mean_std': agg('recall', 'out_of_domain'),
            'accuracy_weighted': weighted_avg('accuracy', 'out_of_domain'),
            'f1_weighted': weighted_avg('f1', 'out_of_domain'),
        },
    }

    print("\n" + "=" * 80)
    print("LODO 汇总 (In-Domain):")
    print(f"  Acc mean±std: {summary['in_domain']['accuracy_mean_std'][0]:.2f} ± {summary['in_domain']['accuracy_mean_std'][1]:.2f}")
    print(f"  F1  mean±std: {summary['in_domain']['f1_mean_std'][0]:.4f} ± {summary['in_domain']['f1_mean_std'][1]:.4f}")
    print(f"  Acc (weighted): {summary['in_domain']['accuracy_weighted']:.2f}")
    print(f"  F1  (weighted): {summary['in_domain']['f1_weighted']:.4f}")

    print("\nLODO 汇总 (Out-of-Domain):")
    print(f"  Acc mean±std: {summary['out_of_domain']['accuracy_mean_std'][0]:.2f} ± {summary['out_of_domain']['accuracy_mean_std'][1]:.2f}")
    print(f"  F1  mean±std: {summary['out_of_domain']['f1_mean_std'][0]:.4f} ± {summary['out_of_domain']['f1_mean_std'][1]:.4f}")
    print(f"  Acc (weighted): {summary['out_of_domain']['accuracy_weighted']:.2f}")
    print(f"  F1  (weighted): {summary['out_of_domain']['f1_weighted']:.4f}")
    print("=" * 80)

    if save_dir:
        out_path = os.path.join(save_dir, 'rnn_lreg_lodo_summary.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"汇总结果已保存: {out_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description='RNN/LSTM(L_Reg) 留一域 (LODO) 训练与评估')
    parser.add_argument('--seed', type=int, default=24, help='随机种子')
    parser.add_argument('--domains', nargs='+', type=int, default=None,
                        help='要参与 LODO 的 domain 索引（默认全体）')
    parser.add_argument('--data-dir', type=str, default='processed_data', help='数据目录')
    parser.add_argument('--test-size', type=float, default=0.2, help='In-Domain 测试集比例')
    parser.add_argument('--batch-size', type=int, default=1024, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='权重衰减')
    parser.add_argument('--lr-factor', type=float, default=0.9, help='学习率衰减因子')
    parser.add_argument('--lr-patience', type=int, default=5, help='学习率衰减耐心（基于评估次数）')
    parser.add_argument('--min-lr', type=float, default=1e-6, help='最小学习率')
    parser.add_argument('--eval-every', type=int, default=10, help='每多少个 epoch 评估一次')
    parser.add_argument('--save-dir', type=str, default='lodo_rnn_lreg_runs', help='保存目录（每折模型与汇总）')

    # RNN(L_Reg) 特有参数（与 rnn_lreg_trainer 保持一致）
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

    # 数据加载器仅用于读取 domain 名称
    dl_tmp = DataLoader_Custom(args.data_dir)
    n_domains = len(dl_tmp.folder_names)
    domains = args.domains if args.domains is not None else list(range(n_domains))

    print("=" * 60)
    print("LODO 配置：")
    print(f"  随机种子: {args.seed}")
    print(f"  参与域索引: {domains}")
    print(f"  数据目录: {args.data_dir}")
    print(f"  In-Domain 测试比例: {args.test_size}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  学习率: {args.lr}")
    print(f"  权重衰减: {args.weight_decay}")
    print(f"  LR 衰减因子: {args.lr_factor}")
    print(f"  LR 耐心(评估次数): {args.lr_patience}")
    print(f"  最小学习率: {args.min_lr}")
    print(f"  评估频率: 每 {args.eval_every} 个 epoch")
    print(f"  保存目录: {args.save_dir}")
    print("  —— RNN(L_Reg) 参数 ——")
    print(f"  rnn_type: {args.rnn_type}, hidden_size: {args.hidden_size}, num_layers: {args.num_layers}, bidirectional: {args.bidirectional}")
    print(f"  rnn_dropout: {args.rnn_dropout}, fc_dropout: {args.fc_dropout}, pooling: {args.pooling}, fc_hidden_size: {args.fc_hidden_size}")
    print(f"  clip_grad_norm: {args.clip_grad_norm}, downsample: {args.downsample} ({args.downsample_type})")
    print("=" * 60)

    run_lodo(
        seed=args.seed,
        domains=domains,
        data_dir=args.data_dir,
        test_size=args.test_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_factor=args.lr_factor,
        lr_patience=args.lr_patience,
        min_lr=args.min_lr,
        eval_every=args.eval_every,
        save_dir=args.save_dir,
        rnn_type=args.rnn_type,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        bidirectional=args.bidirectional,
        rnn_dropout=args.rnn_dropout,
        fc_dropout=args.fc_dropout,
        pooling=args.pooling,
        fc_hidden_size=args.fc_hidden_size,
        downsample=args.downsample,
        downsample_type=args.downsample_type,
        clip_grad_norm=args.clip_grad_norm,
    )


if __name__ == '__main__':
    main()
