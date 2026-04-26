"""
400bp 增强子活性定量预测脚本

两个板块：
1) train  : 训练模型并保存验证集最优权重
2) predict: 对输入序列进行活性预测并输出 CSV

支持两种模型类型：
- baseline：旧的残差卷积网络（用于对照）
- msdres  ：当前使用的 Basset 风格网络（4层 Conv+MaxPool + 2层全连接）

数据主流程：
DNA 序列 -> 中心裁剪/补齐到固定长度 -> one-hot 编码 -> CNN 前向 -> Sigmoid 输出(0~1)
"""

import argparse
import math
import os
import random
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


# 可选模型类型常量（用于命令行 choices 校验）
MODEL_TYPES = ("baseline", "msdres")


def set_seed(seed: int) -> None:
    """固定随机种子，尽量保证训练过程可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_sep(sep_arg: str) -> str:
    """把命令行字符串 '\\t' 转换为真正的 tab 分隔符。"""
    if sep_arg == r"\t":
        return "\t"
    return sep_arg


def infer_sep(file_path: str, sep_arg: str = "auto") -> str:
    """
    推断输入文件分隔符。
    优先级：
    1) 用户显式传入 --sep
    2) 根据扩展名推断
    3) 读取首行内容做兜底判断
    """
    if sep_arg != "auto":
        return decode_sep(sep_arg)

    ext = os.path.splitext(file_path)[1].lower()
    if ext in {".tsv", ".tab", ".txt"}:
        return "\t"
    if ext == ".csv":
        return ","

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
    if "\t" in header and "," not in header:
        return "\t"
    return ","


def center_pad_or_trim(seq: str, target_len: int = 400) -> str:
    """
    以“序列中心”为基准进行长度统一：
    - 长于目标长度：中心裁剪
    - 短于目标长度：左右补 N
    """
    seq = str(seq).upper()
    # 非 A/C/G/T/N 字符统一转成 N，避免编码阶段报错
    seq = "".join(base if base in {"A", "C", "G", "T", "N"} else "N" for base in seq)

    if target_len <= 0:
        return seq

    current_len = len(seq)
    if current_len == target_len:
        return seq
    if current_len > target_len:
        start = (current_len - target_len) // 2
        return seq[start : start + target_len]

    total_pad = target_len - current_len
    left_pad = total_pad // 2
    right_pad = total_pad - left_pad
    return ("N" * left_pad) + seq + ("N" * right_pad)


_BASE_TABLE = np.full(256, -1, dtype=np.int8)
_BASE_TABLE[ord("A")] = 0
_BASE_TABLE[ord("C")] = 1
_BASE_TABLE[ord("G")] = 2
_BASE_TABLE[ord("T")] = 3


def one_hot_encode_dna(seq: str) -> np.ndarray:
    """
    DNA one-hot 编码，输出形状为 (4, L)。
    行顺序固定为 A/C/G/T，N 位点保持全 0。
    """
    seq_bytes = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    base_ids = _BASE_TABLE[seq_bytes]
    length = base_ids.shape[0]

    encoded = np.zeros((4, length), dtype=np.float32)
    valid_pos = np.where(base_ids >= 0)[0]
    encoded[base_ids[valid_pos], valid_pos] = 1.0
    return encoded


def normalize_h3k27ac_count(counts: np.ndarray, max_count: float) -> np.ndarray:
    """
    标签归一化：
    y = log1p(count) / log1p(max_count)
    作用是压缩长尾分布，让回归训练更稳定。
    """
    counts = np.asarray(counts, dtype=np.float32)
    counts = np.clip(counts, a_min=0.0, a_max=None)
    return np.log1p(counts) / math.log1p(max_count)


class EnhancerDataset(Dataset):
    """
    训练/预测通用数据集。

    主要职责：
    - 从 CSV/TSV 读取序列、标签、ID
    - 在初始化时完成标签归一化（训练模式）
    - 在 __getitem__ 时完成定长化 + one-hot 编码
    """

    def __init__(
        self,
        csv_path: str,
        seq_col: str = "sequence",
        label_col: Optional[str] = "h3k27ac_count",
        id_col: str = "enhancer_id",
        target_len: int = 400,
        max_count: Optional[float] = None,
        sep: str = "auto",
        max_rows: int = 0,
        load_ids: bool = True,
    ) -> None:
        # 自动识别输入文件分隔符，兼容 csv/tsv
        resolved_sep = infer_sep(csv_path, sep)

        header_cols = pd.read_csv(csv_path, sep=resolved_sep, nrows=0).columns.tolist()
        if seq_col not in header_cols:
            raise ValueError(f"Missing sequence column: {seq_col}")

        has_label = label_col is not None and label_col in header_cols
        # 预测模式下 label_col=None，因此仍需要 ID 便于回写结果
        need_id = load_ids or (label_col is None)
        has_id = need_id and (id_col in header_cols)

        usecols = [seq_col]
        if has_id:
            usecols.append(id_col)
        if has_label:
            usecols.append(label_col)

        nrows = int(max_rows) if max_rows and max_rows > 0 else None
        # 只读取必要列，减少内存占用
        df = pd.read_csv(csv_path, sep=resolved_sep, usecols=usecols, nrows=nrows)

        self.seq_col = seq_col
        self.label_col = label_col
        self.id_col = id_col
        self.target_len = target_len
        self.sequences = df[seq_col].astype(str).to_numpy()

        if need_id:
            if has_id:
                self.ids = df[id_col].astype(str).to_numpy()
            else:
                # 如果没有显式 ID 列，则用样本下标兜底
                self.ids = np.arange(len(df))
        else:
            self.ids = None

        self.labels: Optional[np.ndarray] = None
        self.max_count: Optional[float] = None

        if has_label:
            # 训练阶段：根据标签列计算（或复用）max_count，并执行归一化
            raw_counts = df[label_col].astype(np.float32).to_numpy()
            if max_count is None:
                max_count = float(np.nanmax(raw_counts))
            if (not np.isfinite(max_count)) or max_count <= 0:
                max_count = 1.0
            self.max_count = float(max_count)
            self.labels = normalize_h3k27ac_count(raw_counts, self.max_count)
        elif max_count is not None:
            self.max_count = float(max_count)

        del df

    def __len__(self) -> int:
        """样本总数。"""
        return len(self.sequences)

    def __getitem__(self, idx: int):
        """
        取单个样本。
        - 先将序列处理到固定长度
        - 再转成 one-hot 张量
        - 训练返回 (x, y)，预测返回 (x, id)
        """
        seq = center_pad_or_trim(self.sequences[idx], self.target_len)
        x = torch.from_numpy(one_hot_encode_dna(seq))
        if self.labels is None:
            if self.ids is None:
                return x, idx
            return x, self.ids[idx]
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


class ResidualDownBlock(nn.Module):
    """
    baseline 分支使用的残差下采样块。
    主分支提取特征，旁路分支做通道/步幅对齐，然后相加。
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=9,
            stride=stride,
            padding=4 * dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.skip = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        return self.act(out)


class EnhancerActivityCNN(nn.Module):
    """baseline 模型：残差卷积 + 全局池化 + 全连接回归头。"""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=11, stride=1, padding=5, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )

        self.features = nn.Sequential(
            ResidualDownBlock(32, 64, stride=2, dilation=1),
            ResidualDownBlock(64, 128, stride=2, dilation=1),
            ResidualDownBlock(128, 192, stride=2, dilation=2),
            ResidualDownBlock(192, 256, stride=1, dilation=2),
        )

        self.context = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.context(x)
        x = self.head(x)
        return x.squeeze(-1)


class BassetConvPoolBlock(nn.Module):
    """
    Basset 风格基础块：Conv1d + BN + ReLU + MaxPool1d。
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiScaleDilatedEnhancerCNN(nn.Module):
    """
    Basset 风格主干，结构为：
    4x(Conv + MaxPool) -> AdaptiveMaxPool(25) -> FC(256) -> FC(256) -> FC(1) -> Sigmoid
    """

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()

        self.features = nn.Sequential(
            BassetConvPoolBlock(4, 256, kernel_size=7),
 =           BassetConvPoolBlock(256, 60, kernel_size=3),
            BassetConvPoolBlock(60, 60, kernel_size=5),
            BassetConvPoolBlock(60, 120, kernel_size=3),
            nn.AdaptiveMaxPool1d(25),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(120 * 25, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.head(x)
        return x.squeeze(-1)


def build_model(model_type: str, dropout: float) -> nn.Module:
    """根 model_type 构建网络实例。"""
    if model_type == "baseline":
        return EnhancerActivityCNN(dropout=dropout)
    if model_type == "msdres":
        return MultiScaleDilatedEnhancerCNN(dropout=dropout)
    raise ValueError(f"Unsupported model_type: {model_type}")


def _pad_batch_tensors(xs: List[torch.Tensor]) -> torch.Tensor:
    """
    将一个 batch 的 (4, L_i) 张量补齐到统一长度 (4, max(L_i))。
    支持“可变长度输入”场景的动态 batch。
    """
    max_len = max(int(x.shape[1]) for x in xs)
    bsz = len(xs)
    out = torch.zeros((bsz, 4, max_len), dtype=torch.float32)
    for i, x in enumerate(xs):
        cur_len = int(x.shape[1])
        out[i, :, :cur_len] = x
    return out


def train_collate_fn(batch):
    """训练用 collate：打包成 (x_pad, y)。"""
    xs, ys = zip(*batch)
    x_pad = _pad_batch_tensors(list(xs))
    y = torch.stack(list(ys))
    return x_pad, y


def predict_collate_fn(batch):
    """预测用 collate：打包成 (x_pad, ids)。"""
    xs, ids = zip(*batch)
    x_pad = _pad_batch_tensors(list(xs))
    return x_pad, list(ids)


def resolve_device(device_arg: str) -> torch.device:
    """解析运行设备：auto 优先 cuda，否则 cpu。"""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    在验证集上计算平均 MSE 和平均 MAE。
    返回值：(val_loss, val_mae)
    """
    model.eval()
    losses: List[float] = []
    mae_scores: List[float] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            loss = criterion(pred, y)
            mae = torch.mean(torch.abs(pred - y))

            losses.append(float(loss.item()))
            mae_scores.append(float(mae.item()))

    return float(np.mean(losses)), float(np.mean(mae_scores))


def train(args: argparse.Namespace) -> None:
    """
    模型训练主流程：
    - Adam 优化器（默认 lr=0.002）
    - 单头 MSE 回归
    - 最佳验证损失保存
    - EarlyStopping（patience 由 --early_stop 控制）
    """
    set_seed(args.seed)
    device = resolve_device(args.device)

    full_train_dataset = EnhancerDataset(
        csv_path=args.train_csv,
        seq_col=args.seq_col,
        label_col=args.label_col,
        id_col=args.id_col,
        target_len=args.max_len,
        sep=args.sep,
        max_rows=args.max_samples,
        load_ids=False,
    )

    if full_train_dataset.max_count is None:
        raise ValueError(f"Column '{args.label_col}' is required in train CSV/TSV.")
    max_count = float(full_train_dataset.max_count)

    print(f"Loaded train samples: {len(full_train_dataset)}")
    print(f"Target normalization max value: {max_count:.6f}")
    if args.max_len <= 0:
        print("Length mode: dynamic (variable-length sequences)")
    else:
        print(f"Length mode: fixed (center pad/trim to {args.max_len})")

    if args.val_csv:
        # 提供验证集文件时，按文件切分
        train_dataset: Dataset = full_train_dataset
        val_dataset: Dataset = EnhancerDataset(
            csv_path=args.val_csv,
            seq_col=args.seq_col,
            label_col=args.label_col,
            id_col=args.id_col,
            target_len=args.max_len,
            max_count=max_count,
            sep=args.val_sep,
            max_rows=0,
            load_ids=False,
        )
    else:
        # 未提供验证集时，从训练集按比例随机切分
        total = len(full_train_dataset)
        if total < 2:
            raise ValueError("Train CSV/TSV needs at least 2 samples when --val_csv is not provided.")
        val_size = max(1, int(total * args.val_ratio))
        val_size = min(val_size, total - 1)
        indices = np.random.permutation(total)
        val_idx = indices[:val_size].tolist()
        train_idx = indices[val_size:].tolist()
        train_dataset = Subset(full_train_dataset, train_idx)
        val_dataset = Subset(full_train_dataset, val_idx)

    print(f"Train split size: {len(train_dataset)} | Val split size: {len(val_dataset)}")
    print(f"Model type: {args.model_type}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=train_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=train_collate_fn,
    )

    model = build_model(args.model_type, args.dropout).to(device)
    criterion = nn.MSELoss()
    # 采用 Adam(lr=0.002 默认值见 parser)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: List[float] = []
        train_mae: List[float] = []

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                # 前向 + 损失计算
                pred = model(x)
                loss = criterion(pred, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.item()))
            train_mae.append(float(torch.mean(torch.abs(pred - y)).item()))

        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        mean_train_loss = float(np.mean(train_losses))
        mean_train_mae = float(np.mean(train_mae))

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={mean_train_loss:.5f} train_mae={mean_train_mae:.5f} | "
            f"val_loss={val_loss:.5f} val_mae={val_mae:.5f}"
        )

        if val_loss < best_val_loss:
            # 当前轮表现更好：保存 checkpoint
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": args.model_type,
                    "max_count": max_count,
                    "target_len": args.max_len,
                    "dropout": args.dropout,
                    "seq_col": args.seq_col,
                    "label_col": args.label_col,
                    "id_col": args.id_col,
                    "sep": args.sep,
                },
                args.save_path,
            )
            print(f"  -> Best model saved to {args.save_path}")
        else:
            # 未提升则累计 patience
            epochs_no_improve += 1
            if epochs_no_improve >= args.early_stop:
                print(
                    f"Early stopping at epoch {epoch:03d} | "
                    f"patience={args.early_stop} | best_epoch={best_epoch:03d} | "
                    f"best_val_loss={best_val_loss:.5f}"
                )
                break

    print(f"Training done. Best validation MSE: {best_val_loss:.5f} (epoch {best_epoch:03d})")


def _normalize_ids(ids) -> List:
    """把 batch 内各种类型的 id 统一转换为 Python list。"""
    if torch.is_tensor(ids):
        return ids.cpu().tolist()
    if isinstance(ids, np.ndarray):
        return ids.tolist()
    return list(ids)


def predict(args: argparse.Namespace) -> None:
    """
    预测主流程：
    - 读取 checkpoint 和模型结构
    - 按训练时记录的字段（seq_col/id_col/target_len）构建输入
    - 输出 predicted_activity_0_1，保留三位小数
    """
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)

    dropout = float(checkpoint.get("dropout", 0.2))
    target_len = int(checkpoint.get("target_len", args.max_len))
    id_col = str(checkpoint.get("id_col", args.id_col))
    seq_col = str(checkpoint.get("seq_col", args.seq_col))
    input_sep = args.sep if args.sep != "auto" else str(checkpoint.get("sep", "auto"))

    ckpt_model_type = str(checkpoint.get("model_type", "baseline"))
    # 默认优先使用 checkpoint 内记录的模型类型，避免手动传错
    model_type = ckpt_model_type if args.model_type == "auto" else args.model_type
    print(f"Using model type: {model_type}")

    model = build_model(model_type, dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_dataset = EnhancerDataset(
        csv_path=args.input_csv,
        seq_col=seq_col,
        label_col=None,
        id_col=id_col,
        target_len=target_len,
        max_count=checkpoint.get("max_count"),
        sep=input_sep,
        max_rows=args.max_samples,
        load_ids=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=predict_collate_fn,
    )

    all_ids: List = []
    all_preds: List[float] = []

    with torch.no_grad():
        for x, ids in test_loader:
            x = x.to(device, non_blocking=True)
            pred = model(x).detach().cpu().numpy()
            pred = np.clip(pred, 0.0, 1.0)

            all_ids.extend(_normalize_ids(ids))
            all_preds.extend(pred.tolist())

    # 按你的规范输出到小数点后三位
    formatted_preds = [f"{float(p):.3f}" for p in all_preds]
    result_df = pd.DataFrame({id_col: all_ids, "predicted_activity_0_1": formatted_preds})

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    result_df.to_csv(args.output_csv, index=False)
    print(f"Prediction file saved to: {args.output_csv}")
    print(result_df.head(5))


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="CNN model for quantitative enhancer activity prediction from 400bp DNA sequence (baseline or msdres)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    # train 子命令参数
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--train_csv", type=str, required=True)
    train_parser.add_argument("--val_csv", type=str, default="")
    train_parser.add_argument("--save_path", type=str, default="checkpoints/enhancer_cnn_best.pt")
    train_parser.add_argument("--seq_col", type=str, default="sequence")
    train_parser.add_argument("--label_col", type=str, default="h3k27ac_count")
    train_parser.add_argument("--id_col", type=str, default="enhancer_id")
    train_parser.add_argument("--model_type", type=str, default="msdres", choices=MODEL_TYPES)
    train_parser.add_argument("--sep", type=str, default="auto")
    train_parser.add_argument("--val_sep", type=str, default="auto")
    train_parser.add_argument("--max_samples", type=int, default=0)
    train_parser.add_argument("--max_len", type=int, default=400)
    # 训练超参数
    train_parser.add_argument("--batch_size", type=int, default=32)
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--early_stop", type=int, default=10)
    train_parser.add_argument("--lr", type=float, default=2e-3)
    train_parser.add_argument("--weight_decay", type=float, default=1e-4)
    train_parser.add_argument("--dropout", type=float, default=0.2)
    train_parser.add_argument("--num_workers", type=int, default=0)
    train_parser.add_argument("--val_ratio", type=float, default=0.1)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--amp", action="store_true")
    train_parser.add_argument("--device", type=str, default="auto")

    # predict 子命令参数
    predict_parser = subparsers.add_parser("predict", help="Predict enhancer activity")
    predict_parser.add_argument("--checkpoint", type=str, required=True)
    predict_parser.add_argument("--input_csv", type=str, required=True)
    predict_parser.add_argument("--output_csv", type=str, default="predictions.csv")
    predict_parser.add_argument("--seq_col", type=str, default="sequence")
    predict_parser.add_argument("--id_col", type=str, default="enhancer_id")
    predict_parser.add_argument("--model_type", type=str, default="auto", choices=("auto",) + MODEL_TYPES)
    predict_parser.add_argument("--sep", type=str, default="auto")
    predict_parser.add_argument("--max_samples", type=int, default=0)
    predict_parser.add_argument("--max_len", type=int, default=400)
    predict_parser.add_argument("--batch_size", type=int, default=64)
    predict_parser.add_argument("--num_workers", type=int, default=0)
    predict_parser.add_argument("--device", type=str, default="auto")

    return parser


def main() -> None:
    """脚本主入口：根据 command 分发到 train/predict。"""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()


