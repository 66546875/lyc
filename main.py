import os
import matplotlib
matplotlib.use('Agg')  # 必须在导入 pyplot 之前设置
import matplotlib.pyplot as plt
import re
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.autograd import no_grad
import esm
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    confusion_matrix, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
import warnings

warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 520
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# 1. 数据预处理和加载
def clean_sequence(sequence):
    """清理序列，去除非标准氨基酸字符"""
    standard_aas = "ACDEFGHIKLMNPQRSTVWY"
    cleaned = ''.join([aa if aa in standard_aas else '-' for aa in sequence])
    return cleaned


def load_avp_data(fasta_path):
    """加载并处理AVP数据"""
    sequences = []
    labels = []

    with open(fasta_path, 'r') as f:
        content = f.read()

    entries = content.split('>')[1:]

    for entry in entries:
        lines = entry.strip().split('\n')
        if len(lines) < 2:
            continue

        header = lines[0]
        sequence = ''.join(lines[1:]).upper()

        cleaned_seq = clean_sequence(sequence)

        if "AVP" in header and "non-AVP" not in header and "Antibp2" not in header:
            label = 1
        else:
            label = 0

        if len(cleaned_seq.replace('-', '')) > 0:
            sequences.append(cleaned_seq)
            labels.append(label)

    print(f"加载了 {len(sequences)} 个样本")
    print(f"正样本(AVP): {sum(labels)}, 负样本: {len(labels) - sum(labels)}")

    return sequences, np.array(labels)


# 2. 基于ESM-2的特征提取
class ESM2FeatureExtractor:
    def __init__(self, model_name="esm2_t6_8M_UR50D", device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        print(f"加载ESM-2模型: {model_name}, 设备: {self.device}")

        self.model, self.alphabet = esm.pretrained.load_model_and_alphabet_hub(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.batch_converter = self.alphabet.get_batch_converter()

    def extract_features(self, sequences, batch_size=8, pooling_method='mean'):
        all_features = []
        data = [(i, seq) for i, seq in enumerate(sequences)]

        for i in range(0, len(data), batch_size):
            batch_data = data[i:i + batch_size]
            batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_data)
            batch_tokens = batch_tokens.to(self.device)

            with no_grad():
                results = self.model(batch_tokens, repr_layers=[self.model.num_layers])
                token_representations = results["representations"][self.model.num_layers]

                for j in range(len(batch_tokens)):
                    seq_len = (batch_tokens[j] != self.alphabet.padding_idx).sum().item()

                    if seq_len > 0:
                        seq_repr = token_representations[j, 1:seq_len - 1]

                        if pooling_method == 'mean':
                            pooled = seq_repr.mean(dim=0)
                        elif pooling_method == 'max':
                            pooled, _ = seq_repr.max(dim=0)
                        elif pooling_method == 'cls':
                            pooled = token_representations[j, 0]
                        else:
                            pooled = seq_repr.mean(dim=0)

                        all_features.append(pooled.cpu().numpy())

        return np.array(all_features)


# 3. 数据集类
class AVPDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# 4. 分类模型
class AVPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512, 256, 128], dropout_rate=0.3):
        super(AVPClassifier, self).__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 2))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# 5. 训练和评估
class AVPTrainer:
    def __init__(self, model, device=None, class_weights=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model = model.to(self.device)

        # 添加类别权重处理
        if class_weights is not None:
            class_weights = torch.FloatTensor(class_weights).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

    def train_epoch(self, train_loader, optimizer):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (features, labels) in enumerate(train_loader):
            features, labels = features.to(self.device), labels.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        accuracy = 100. * correct / total
        avg_loss = total_loss / len(train_loader)

        return avg_loss, accuracy

    def evaluate(self, data_loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for features, labels in data_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features)
                probs = torch.softmax(outputs, dim=1)

                _, preds = outputs.max(1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        return np.array(all_preds), np.array(all_labels), np.array(all_probs)

    def calculate_metrics(self, preds, labels, probs):
        acc = accuracy_score(labels, preds)
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)

        try:
            mcc = matthews_corrcoef(labels, preds)
        except:
            mcc = 0.0

        try:
            auc = roc_auc_score(labels, probs)
        except:
            auc = 0.0

        try:
            auprc = average_precision_score(labels, probs)
        except:
            auprc = 0.0

        try:
            cm = confusion_matrix(labels, preds)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            elif len(np.unique(labels)) == 1:
                if labels[0] == 0:
                    tn, fp, fn, tp = len(labels), 0, 0, 0
                else:
                    tn, fp, fn, tp = 0, 0, 0, len(labels)
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            else:
                specificity = 0.0
                tn, fp, fn, tp = 0, 0, 0, 0
        except Exception as e:
            print(f"警告: 混淆矩阵计算异常: {e}")
            specificity = 0.0
            tn, fp, fn, tp = 0, 0, 0, 0

        metrics = {
            'Accuracy': acc,
            'Precision': precision,
            'Sensitivity(Recall)': recall,
            'Specificity': specificity,
            'F1-Score': f1,
            'MCC': mcc,
            'AUC': auc,
            'AUPRC': auprc,
            'TN': tn,
            'FP': fp,
            'FN': fn,
            'TP': tp
        }

        return metrics


# 可视化函数
def plot_confusion_matrix(labels, preds, save_path="confusion_matrix.png", title="Confusion Matrix"):
    """绘制混淆矩阵"""
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(title)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵已保存到: {save_path}")


def plot_performance_curves(labels, probs, save_path="performance_curves.png", title="Performance Curves"):
    """绘制ROC和PR曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ROC曲线
    fpr, tpr, _ = roc_curve(labels, probs)
    auc_value = roc_auc_score(labels, probs)
    ax1.plot(fpr, tpr, label=f'AUC = {auc_value:.4f}')
    ax1.plot([0, 1], [0, 1], 'k--')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve')
    ax1.legend()
    ax1.grid(True)

    # PR曲线
    precision, recall, _ = precision_recall_curve(labels, probs)
    auprc = average_precision_score(labels, probs)
    ax2.plot(recall, precision, label=f'AUPRC = {auprc:.4f}')
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve')
    ax2.legend()
    ax2.grid(True)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"性能曲线已保存到: {save_path}")


def compare_with_baselines(your_auc, your_auprc, save_path="baseline_comparison.png"):
    """与传统方法对比"""
    # 示例基线方法（您可以根据实际情况修改）
    baseline_methods = {
        "Random Forest": {"AUC": 0.85, "AUPRC": 0.78},
        "SVM": {"AUC": 0.82, "AUPRC": 0.75},
        "XGBoost": {"AUC": 0.87, "AUPRC": 0.80},
        "CNN": {"AUC": 0.89, "AUPRC": 0.82},
        "您的ESM-2方法": {"AUC": your_auc, "AUPRC": your_auprc}
    }

    methods = list(baseline_methods.keys())
    auc_scores = [baseline_methods[m]["AUC"] for m in methods]
    auprc_scores = [baseline_methods[m]["AUPRC"] for m in methods]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width / 2, auc_scores, width, label='AUC', color='skyblue')
    rects2 = ax.bar(x + width / 2, auprc_scores, width, label='AUPRC', color='lightcoral')

    ax.set_ylabel('Score')
    ax.set_title('Comparison with Baseline Methods')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.0)

    # 添加数值标签
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"基线对比图已保存到: {save_path}")


# 6. 主训练流程
def train_avp_model(sequences, labels, feature_extractor, config, output_dir="results"):
    """主训练函数"""
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 50)
    print("使用ESM-2提取特征...")
    features = feature_extractor.extract_features(
        sequences,
        batch_size=config['batch_size'],
        pooling_method=config['pooling_method']
    )
    print(f"特征形状: {features.shape}")

    if len(features) == 0:
        print("错误: 未能提取到任何特征！")
        return None, {}, None

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels,
        test_size=config['test_size'],
        stratify=labels,
        random_state=SEED
    )

    # 计算类别权重
    if config.get('use_class_weight', True):
        n_samples = len(y_train)
        n_classes = 2
        class_counts = np.bincount(y_train)
        class_weights = n_samples / (n_classes * class_counts)
        print(f"类别权重: {class_weights}")
    else:
        class_weights = None

    # 创建数据加载器
    train_dataset = AVPDataset(X_train, y_train)
    test_dataset = AVPDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False
    )

    # 初始化模型
    input_dim = features.shape[1]
    model = AVPClassifier(
        input_dim,
        hidden_dims=config['hidden_dims'],
        dropout_rate=config['dropout_rate']
    )

    trainer = AVPTrainer(model, device=config['device'], class_weights=class_weights)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # 训练模型
    print("\n开始训练...")
    best_auc = 0
    best_model_state = None
    train_history = []

    for epoch in range(config['epochs']):
        train_loss, train_acc = trainer.train_epoch(train_loader, optimizer)

        val_preds, val_labels, val_probs = trainer.evaluate(test_loader)
        val_metrics = trainer.calculate_metrics(val_preds, val_labels, val_probs)

        train_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_auc': val_metrics['AUC'],
            'val_f1': val_metrics['F1-Score']
        })

        if epoch % 5 == 0:
            print(f"\nEpoch {epoch + 1}/{config['epochs']}:")
            print(f"训练 Loss: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
            print(f"验证 AUC: {val_metrics['AUC']:.4f}, F1: {val_metrics['F1-Score']:.4f}")

        if val_metrics['AUC'] > best_auc:
            best_auc = val_metrics['AUC']
            best_model_state = model.state_dict().copy()

    # 保存训练历史
    history_df = pd.DataFrame(train_history)
    history_df.to_csv(os.path.join(output_dir, "training_history.csv"), index=False)

    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        trainer.model = model

    # 最终评估
    test_preds, test_labels, test_probs = trainer.evaluate(test_loader)
    final_metrics = trainer.calculate_metrics(test_preds, test_labels, test_probs)

    # 绘制可视化图表
    plot_confusion_matrix(test_labels, test_preds,
                          os.path.join(output_dir, "confusion_matrix.png"))
    plot_performance_curves(test_labels, test_probs,
                            os.path.join(output_dir, "performance_curves.png"))

    # 与基线方法对比
    compare_with_baselines(final_metrics['AUC'], final_metrics['AUPRC'],
                           os.path.join(output_dir, "baseline_comparison.png"))

    return model, final_metrics, features, train_history


# 7. 交叉验证（修复版）
def cross_validation(sequences, labels, feature_extractor, config, n_splits=5, output_dir="cv_results"):
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n使用ESM-2提取特征，共{len(sequences)}个样本...")
    features = feature_extractor.extract_features(
        sequences,
        batch_size=config['batch_size'],
        pooling_method=config['pooling_method']
    )
    print(f"特征形状: {features.shape}")

    if len(features) == 0:
        print("错误: 未能提取到特征")
        return {}, [], []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_metrics = []
    fold_info = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(features, labels)):
        print(f"\n{'=' * 60}")
        print(f"第 {fold + 1} 折交叉验证")
        print('=' * 60)

        X_train, X_val = features[train_idx], features[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        train_pos = np.sum(y_train)
        train_neg = len(y_train) - train_pos
        val_pos = np.sum(y_val)
        val_neg = len(y_val) - val_pos

        print(f"训练集: {len(y_train)}个样本 (正:{train_pos}, 负:{train_neg})")
        print(f"验证集: {len(y_val)}个样本 (正:{val_pos}, 负:{val_neg})")

        if len(np.unique(y_val)) < 2:
            print(f"警告: 验证集只有{len(np.unique(y_val))}个类别，跳过此折")
            fold_info.append({
                'fold': fold + 1,
                'status': 'skipped',
                'reason': f'验证集只有{len(np.unique(y_val))}个类别',
                'train_dist': f'正:{train_pos}, 负:{train_neg}',
                'val_dist': f'正:{val_pos}, 负:{val_neg}'
            })
            continue

        if len(np.unique(y_train)) < 2:
            print(f"警告: 训练集只有{len(np.unique(y_train))}个类别，跳过此折")
            fold_info.append({
                'fold': fold + 1,
                'status': 'skipped',
                'reason': f'训练集只有{len(np.unique(y_train))}个类别',
                'train_dist': f'正:{train_pos}, 负:{train_neg}',
                'val_dist': f'正:{val_pos}, 负:{val_neg}'
            })
            continue

        # 计算类别权重
        if config.get('use_class_weight', True):
            n_samples = len(y_train)
            n_classes = 2
            class_counts = np.bincount(y_train)
            class_weights = n_samples / (n_classes * class_counts)
        else:
            class_weights = None

        train_dataset = AVPDataset(X_train, y_train)
        val_dataset = AVPDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

        input_dim = features.shape[1]
        model = AVPClassifier(input_dim, hidden_dims=config['hidden_dims'])
        trainer = AVPTrainer(model, device=config['device'], class_weights=class_weights)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        best_val_auc = 0
        best_val_metrics = None

        for epoch in range(config['epochs']):
            train_loss, train_acc = trainer.train_epoch(train_loader, optimizer)

            if epoch % 10 == 0 or epoch == config['epochs'] - 1:
                val_preds, val_labels, val_probs = trainer.evaluate(val_loader)

                unique_preds = np.unique(val_preds)
                if len(unique_preds) < 2:
                    print(f"  Epoch {epoch + 1}: 预测结果只有{len(unique_preds)}个类别")

                val_metrics = trainer.calculate_metrics(val_preds, val_labels, val_probs)

                if epoch % 20 == 0:
                    print(f"  Epoch {epoch + 1}: 训练 Loss={train_loss:.4f}, AUC={val_metrics['AUC']:.4f}")

                if val_metrics['AUC'] > best_val_auc:
                    best_val_auc = val_metrics['AUC']
                    best_val_metrics = val_metrics.copy()

        if best_val_metrics is not None:
            fold_metrics.append(best_val_metrics)
            fold_info.append({
                'fold': fold + 1,
                'status': 'completed',
                'AUC': best_val_metrics['AUC'],
                'F1': best_val_metrics['F1-Score']
            })
            print(f"第{fold + 1}折完成: AUC={best_val_metrics['AUC']:.4f}, F1={best_val_metrics['F1-Score']:.4f}")
        else:
            print(f"第{fold + 1}折: 训练失败")
            fold_info.append({
                'fold': fold + 1,
                'status': 'failed',
                'reason': '训练过程中未能获得有效结果'
            })

    completed_folds = [info for info in fold_info if info['status'] == 'completed']
    skipped_folds = [info for info in fold_info if info['status'] == 'skipped']
    failed_folds = [info for info in fold_info if info['status'] == 'failed']

    print(f"\n{'=' * 60}")
    print("交叉验证统计:")
    print(f"  完成: {len(completed_folds)}/{n_splits}")
    print(f"  跳过: {len(skipped_folds)}/{n_splits}")
    print(f"  失败: {len(failed_folds)}/{n_splits}")

    if skipped_folds:
        print("\n跳过的折详情:")
        for info in skipped_folds:
            print(f"  第{info['fold']}折: {info['reason']}")

    if len(fold_metrics) > 0:
        avg_metrics = {}
        for key in fold_metrics[0].keys():
            avg_metrics[key] = np.mean([fold[key] for fold in fold_metrics])

        print(f"\n平均性能 ({len(fold_metrics)}折):")
        for key, value in avg_metrics.items():
            if key not in ['TN', 'FP', 'FN', 'TP']:
                print(f"  {key}: {value:.4f}")
    else:
        print("\n警告: 没有完成任何折")
        avg_metrics = {
            'Accuracy': 0.0, 'Precision': 0.0, 'Sensitivity(Recall)': 0.0,
            'Specificity': 0.0, 'F1-Score': 0.0, 'MCC': 0.0,
            'AUC': 0.0, 'AUPRC': 0.0
        }

    # 保存交叉验证结果
    cv_results = {
        'avg_metrics': avg_metrics,
        'fold_metrics': fold_metrics,
        'fold_info': fold_info
    }

    pd.DataFrame(fold_metrics).to_csv(os.path.join(output_dir, "cv_fold_metrics.csv"), index=False)
    pd.DataFrame(fold_info).to_csv(os.path.join(output_dir, "cv_fold_info.csv"), index=False)

    with open(os.path.join(output_dir, "cv_summary.txt"), "w") as f:
        f.write("交叉验证结果汇总\n")
        f.write("=" * 50 + "\n")
        f.write(f"完成折数: {len(completed_folds)}/{n_splits}\n")
        f.write(f"跳过折数: {len(skipped_folds)}/{n_splits}\n")
        f.write(f"失败折数: {len(failed_folds)}/{n_splits}\n\n")

        for key, value in avg_metrics.items():
            if key not in ['TN', 'FP', 'FN', 'TP']:
                f.write(f"{key}: {value:.4f}\n")

    return avg_metrics, fold_metrics, fold_info


# 8. 消融实验（修复版）
def ablation_study(sequences, labels, config, output_dir="ablation_results"):
    os.makedirs(output_dir, exist_ok=True)

    ablation_results = {}

    # 确保有足够的样本
    sample_size = min(2000, len(sequences))
    if sample_size < 500:
        print(f"警告: 样本数量不足 ({sample_size})，消融实验可能不可靠")
        return ablation_results

    # 1. 不同ESM模型大小的比较
    print("\n" + "=" * 60)
    print("消融实验1: 不同ESM模型大小的比较")
    print("=" * 60)

    esm_models = [
        ("esm2_t6_8M_UR50D", "ESM-2 Small (6层)"),
        ("esm2_t12_35M_UR50D", "ESM-2 Medium (12层)"),
        ("esm2_t30_150M_UR50D", "ESM-2 Large (30层)")
    ]

    for model_name, model_desc in esm_models:
        print(f"\n使用{model_desc}...")
        try:
            feature_extractor = ESM2FeatureExtractor(model_name=model_name, device=config['device'])

            # 使用部分数据进行快速测试
            avg_metrics, _, _ = cross_validation(
                sequences[:sample_size],
                labels[:sample_size],
                feature_extractor,
                config,
                n_splits=3
            )
            ablation_results[model_desc] = avg_metrics
            print(f"{model_desc} - AUC: {avg_metrics['AUC']:.4f}")
        except Exception as e:
            print(f"加载{model_name}失败: {e}")
            ablation_results[model_desc] = {"Error": str(e)}

    # 2. 不同池化策略的比较
    print("\n" + "=" * 60)
    print("消融实验2: 不同池化策略的比较")
    print("=" * 60)

    pooling_methods = ['mean', 'max', 'cls']
    feature_extractor = ESM2FeatureExtractor(device=config['device'])

    for method in pooling_methods:
        print(f"\n池化方法: {method}")
        original_pooling = config['pooling_method']
        config['pooling_method'] = method

        avg_metrics, _, _ = cross_validation(
            sequences[:sample_size],
            labels[:sample_size],
            feature_extractor,
            config,
            n_splits=3
        )
        ablation_results[f"Pooling-{method}"] = avg_metrics
        print(f"{method}池化 - AUC: {avg_metrics['AUC']:.4f}")

        config['pooling_method'] = original_pooling

    # 保存消融实验结果
    ablation_df = pd.DataFrame(ablation_results).T
    ablation_df.to_csv(os.path.join(output_dir, "ablation_results.csv"))
    print(f"\n消融实验结果已保存到: {os.path.join(output_dir, 'ablation_results.csv')}")

    return ablation_results


# 9. 主函数
def main():
    """主函数"""

    # 配置文件
    config = {
        'device': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        'batch_size': 16,
        'learning_rate': 1e-4,
        'epochs': 30,
        'test_size': 0.2,
        'hidden_dims': [512, 256, 128],
        'dropout_rate': 0.3,
        'weight_decay': 1e-5,
        'pooling_method': 'mean',
        'esm_model': 'esm2_t12_35M_UR50D',
        'use_class_weight': True  # 启用类别权重
    }

    print("=" * 60)
    print("抗癌肽预测系统 v3.0")
    print("=" * 60)
    print(f"设备: {config['device']}")
    print(f"模型: {config['esm_model']}")
    print(f"批次大小: {config['batch_size']}")
    print(f"学习率: {config['learning_rate']}")
    print(f"训练轮数: {config['epochs']}")

    # 加载数据
    print("\n" + "=" * 60)
    print("加载数据集...")

    fasta_files = [
        "./main dataset/544p+544n.fasta",
        "./main dataset/firstStage.faa",
    ]

    all_sequences = []
    all_labels = []
    dataset_info = []

    for fasta_file in fasta_files:
        if os.path.exists(fasta_file):
            print(f"\n处理文件: {fasta_file}")
            sequences, labels = load_avp_data(fasta_file)
            all_sequences.extend(sequences)
            all_labels.extend(labels)
            dataset_info.append({
                'file': fasta_file,
                'samples': len(sequences),
                'positive': sum(labels),
                'negative': len(labels) - sum(labels)
            })
        else:
            print(f"文件不存在: {fasta_file}")

    print(f"\n总共加载了 {len(all_sequences)} 个样本")

    for info in dataset_info:
        print(f"  {info['file']}: {info['samples']}个样本 "
              f"(正:{info['positive']}, 负:{info['negative']})")

    if len(all_sequences) == 0:
        print("错误: 没有加载到任何数据！")
        return

    labels_array = np.array(all_labels)
    positive_count = np.sum(labels_array)
    negative_count = len(labels_array) - positive_count
    positive_ratio = positive_count / len(labels_array) if len(labels_array) > 0 else 0

    print(f"\n数据集统计:")
    print(f"  总样本数: {len(labels_array)}")
    print(f"  正样本(AVP): {positive_count} ({positive_ratio * 100:.2f}%)")
    print(f"  负样本: {negative_count} ({(1 - positive_ratio) * 100:.2f}%)")

    if len(labels_array) < 100:
        n_splits = 3
        print(f"  注意: 样本较少，使用{n_splits}折交叉验证")
    elif len(labels_array) < 300:
        n_splits = 4
        print(f"  注意: 样本适中，使用{n_splits}折交叉验证")
    else:
        n_splits = 5
        print(f"  使用{n_splits}折交叉验证")

    # 创建输出目录
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    # 初始化特征提取器
    feature_extractor = ESM2FeatureExtractor(
        model_name=config['esm_model'],
        device=config['device']
    )

    # 选项1: 完整训练
    print("\n" + "=" * 60)
    print("选项1: 完整模型训练")
    print("=" * 60)

    model, metrics, features, train_history = train_avp_model(
        all_sequences,
        labels_array,
        feature_extractor,
        config,
        output_dir=os.path.join(output_dir, "full_training")
    )

    if model is not None:
        print("\n测试集性能:")
        for metric_name, value in metrics.items():
            if metric_name not in ['TN', 'FP', 'FN', 'TP']:
                print(f"  {metric_name}: {value:.4f}")

    # 选项2: 交叉验证
    print("\n" + "=" * 60)
    print("选项2: 交叉验证")
    print("=" * 60)

    avg_metrics, fold_metrics, fold_info = cross_validation(
        all_sequences,
        labels_array,
        feature_extractor,
        config,
        n_splits=n_splits,
        output_dir=os.path.join(output_dir, "cross_validation")
    )

    print("\n交叉验证平均性能:")
    for metric_name, value in avg_metrics.items():
        if metric_name not in ['TN', 'FP', 'FN', 'TP']:
            print(f"  {metric_name}: {value:.4f}")

    # 选项3: 消融实验
    if len(all_sequences) >= 1000:
        print("\n" + "=" * 60)
        print("选项3: 消融实验")
        print("=" * 60)

        ablation_results = ablation_study(
            all_sequences[:2000],
            labels_array[:2000],
            config,
            output_dir=os.path.join(output_dir, "ablation_study")
        )

    # 保存模型
    if model is not None:
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'metrics': metrics,
            'features_shape': features.shape if features is not None else None
        }, os.path.join(output_dir, "avp_classifier.pth"))
        print(f"\n模型已保存到: {os.path.join(output_dir, 'avp_classifier.pth')}")

    # 生成结果报告
    report_path = os.path.join(output_dir, "avp_prediction_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("抗癌肽预测结果报告\n")
        f.write("=" * 60 + "\n\n")

        f.write("1. 数据集信息:\n")
        for info in dataset_info:
            f.write(f"   文件: {info['file']}\n")
            f.write(f"     样本数: {info['samples']}\n")
            f.write(f"     正样本: {info['positive']}\n")
            f.write(f"     负样本: {info['negative']}\n")
        f.write(f"\n   总计: {len(labels_array)}个样本\n")
        f.write(f"   正样本(AVP): {positive_count} ({positive_ratio * 100:.2f}%)\n")
        f.write(f"   负样本: {negative_count} ({(1 - positive_ratio) * 100:.2f}%)\n\n")

        f.write("2. 最佳模型性能:\n")
        if model is not None:
            for metric_name, value in metrics.items():
                if metric_name not in ['TN', 'FP', 'FN', 'TP']:
                    f.write(f"   {metric_name}: {value:.4f}\n")
        else:
            f.write("   未能完成模型训练\n")

        f.write("\n3. 交叉验证结果:\n")
        f.write(f"   完成折数: {sum(1 for info in fold_info if info['status'] == 'completed')}/{n_splits}\n")
        for metric_name, value in avg_metrics.items():
            if metric_name not in ['TN', 'FP', 'FN', 'TP']:
                f.write(f"   {metric_name}: {value:.4f}\n")

        f.write("\n4. 交叉验证详情:\n")
        for info in fold_info:
            if info['status'] == 'completed':
                f.write(f"   第{info['fold']}折: 完成, AUC={info.get('AUC', 0):.4f}, F1={info.get('F1', 0):.4f}\n")
            elif info['status'] == 'skipped':
                f.write(f"   第{info['fold']}折: 跳过, 原因: {info.get('reason', 'N/A')}\n")
            elif info['status'] == 'failed':
                f.write(f"   第{info['fold']}折: 失败, 原因: {info.get('reason', 'N/A')}\n")

        f.write(f"\n5. 结果文件位置:\n")
        f.write(f"   所有结果保存在目录: {output_dir}\n")
        f.write(f"   包含文件:\n")
        f.write(f"     - avp_prediction_report.txt (本报告)\n")
        f.write(f"     - avp_classifier.pth (模型文件)\n")
        f.write(f"     - confusion_matrix.png (混淆矩阵)\n")
        f.write(f"     - performance_curves.png (性能曲线)\n")
        f.write(f"     - baseline_comparison.png (基线对比)\n")
        f.write(f"     - cv_fold_metrics.csv (交叉验证详细指标)\n")
        f.write(f"     - cv_fold_info.csv (交叉验证状态信息)\n")
        if len(all_sequences) >= 1000:
            f.write(f"     - ablation_results.csv (消融实验结果)\n")

    print(f"\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)
    print(f"所有结果已保存到目录: {output_dir}")
    print("包含文件:")
    print(f"  - avp_prediction_report.txt (详细报告)")
    if model is not None:
        print(f"  - avp_classifier.pth (模型文件)")
    print(f"  - confusion_matrix.png (混淆矩阵)")
    print(f"  - performance_curves.png (ROC/PR曲线)")
    print(f"  - baseline_comparison.png (基线对比图)")
    print(f"  - cv_fold_metrics.csv (交叉验证指标)")
    print(f"  - cv_fold_info.csv (交叉验证状态)")
    if len(all_sequences) >= 1000:
        print(f"  - ablation_results.csv (消融实验结果)")


if __name__ == "__main__":
    main()