#!/usr/bin/env python3


import pandas as pd
import numpy as np
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import os

def get_scaffold(smiles):
    """从 SMILES 获取 Murcko 骨架"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except:
        return None

def split_dataset_5folds(data_path, output_dir, dataset_name, seed=42):
    """
    将数据集分成 5 折，确保骨架不重叠
    """
    print(f"\n{'='*70}")
    print(f"正在划分 {dataset_name} 数据集")
    print(f"{'='*70}\n")
    
    # 加载数据
    df = pd.read_csv(data_path)
    smiles_col = df.columns[0]  # 假设第一列是 SMILES
    smiles_list = df[smiles_col].tolist()
    
    print(f"数据集大小：{len(smiles_list):,} 个分子")
    
    # 提取骨架
    print("正在提取骨架...")
    scaffold_to_molecules = defaultdict(list)
    molecule_to_scaffold = {}
    
    for idx, smiles in enumerate(smiles_list):
        scaffold = get_scaffold(smiles)
        if scaffold:
            scaffold_to_molecules[scaffold].append(idx)
            molecule_to_scaffold[idx] = scaffold
        else:
            # 无法提取骨架的分子，单独处理
            molecule_to_scaffold[idx] = None
    
    scaffolds = list(scaffold_to_molecules.keys())
    num_scaffolds = len(scaffolds)
    
    print(f"唯一骨架数量：{num_scaffolds:,}")
    print(f"无法提取骨架的分子数：{sum(1 for v in molecule_to_scaffold.values() if v is None)}\n")
    
    # 随机打乱骨架
    np.random.seed(seed)
    scaffold_indices = np.random.permutation(num_scaffolds)
    
    # 将骨架分配到 5 折
    fold_scaffolds = [[] for _ in range(5)]
    fold_sizes = [0] * 5
    
    for scaffold_idx in scaffold_indices:
        scaffold = scaffolds[scaffold_idx]
        mol_count = len(scaffold_to_molecules[scaffold])
        
        # 分配到当前最小的折
        min_fold = np.argmin(fold_sizes)
        fold_scaffolds[min_fold].append(scaffold)
        fold_sizes[min_fold] += mol_count
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 为每折生成训练集和测试集
    for fold_idx in range(5):
        print(f"\n{'='*70}")
        print(f"折 {fold_idx + 1}/5")
        print(f"{'='*70}")
        
        # 测试集：当前折的骨架
        test_scaffolds = set(fold_scaffolds[fold_idx])
        test_indices = []
        for scaffold in test_scaffolds:
            test_indices.extend(scaffold_to_molecules[scaffold])
        
        # 训练集：其他 4 折的骨架
        train_scaffolds = set()
        for i in range(5):
            if i != fold_idx:
                train_scaffolds.update(fold_scaffolds[i])
        
        train_indices = []
        for scaffold in train_scaffolds:
            train_indices.extend(scaffold_to_molecules[scaffold])
        
        print(f"\n📊 统计信息:")
        print(f"  训练集骨架数：{len(train_scaffolds):,}")
        print(f"  测试集骨架数：{len(test_scaffolds):,}")
        print(f"  训练集分子数：{len(train_indices):,}")
        print(f"  测试集分子数：{len(test_indices):,}")
        
        train_ratio = len(train_indices) / (len(train_indices) + len(test_indices)) * 100
        test_ratio = len(test_indices) / (len(train_indices) + len(test_indices)) * 100
        print(f"  划分比例：{train_ratio:.1f}% / {test_ratio:.1f}%")
        
        # 创建折目录
        fold_dir = os.path.join(output_dir, f'fold_{fold_idx + 1}')
        os.makedirs(fold_dir, exist_ok=True)
        
        # 保存训练集和测试集
        train_df = df.iloc[train_indices].copy()
        test_df = df.iloc[test_indices].copy()
        
        train_df.to_csv(os.path.join(fold_dir, 'train.csv'), index=False)
        test_df.to_csv(os.path.join(fold_dir, 'test.csv'), index=False)
        
        print(f"\n💾 已保存:")
        print(f"  训练集：{os.path.join(fold_dir, 'train.csv')} ({len(train_df):,} 个分子)")
        print(f"  测试集：{os.path.join(fold_dir, 'test.csv')} ({len(test_df):,} 个分子)")
        
        # 保存骨架列表
        train_scaffold_df = pd.DataFrame({
            'scaffold_smiles': list(train_scaffolds),
            'fold': fold_idx + 1
        })
        train_scaffold_df.to_csv(os.path.join(fold_dir, 'train_scaffolds.csv'), index=False)
        
        test_scaffold_df = pd.DataFrame({
            'scaffold_smiles': list(test_scaffolds),
            'molecule_count': [len(scaffold_to_molecules[s]) for s in test_scaffolds],
            'fold': fold_idx + 1
        })
        test_scaffold_df.to_csv(os.path.join(fold_dir, 'test_scaffolds.csv'), index=False)
        
        print(f"  骨架列表：{os.path.join(fold_dir, 'test_scaffolds.csv')}")
    
    print(f"\n{'='*70}")
    print(f"✅ {dataset_name} 数据集划分完成!")
    print(f"{'='*70}\n")

if __name__ == '__main__':
    print("="*70)
    print("数据集骨架划分 - 5 折交叉验证")
    print("="*70)
    
    datasets = [
        ('/home/linfeng/pretrain-gnns-2/acute_with_gene_expression_filtered.csv', 
         'scaffold_splits/acute_no_overlap', 
         'Acute'),
        ('/home/linfeng/pretrain-gnns-2/heart_data_with_gene_expression_complete_rows.csv', 
         'scaffold_splits/heart_no_overlap', 
         'Heart')
    ]
    
    for data_path, output_dir, dataset_name in datasets:
        if not os.path.exists(data_path):
            print(f"\n⚠️  跳过 {dataset_name}: 文件不存在 {data_path}")
            print(f"提示：请先运行 SMILES 过滤脚本生成 {data_path}")
            continue
            
        split_dataset_5folds(data_path, output_dir, dataset_name, seed=42)
    
    print("\n" + "="*70)
    print("✅ 所有数据集处理完成!")
    print("="*70)
    print("\n📂 输出目录:")
    for _, output_dir, name in datasets:
        if os.path.exists(output_dir):
            print(f"  {name}: {output_dir}/")
    print("\n📁 每折包含:")
    print("  - train.csv: 训练集")
    print("  - test.csv: 测试集")
    print("  - train_scaffolds.csv: 训练集骨架列表")
    print("  - test_scaffolds.csv: 测试集骨架列表")
    print("="*70)
