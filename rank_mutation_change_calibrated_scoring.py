from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def load_module(py_path: Path):
    spec = importlib.util.spec_from_file_location("enhancer_model_module", str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_raw_predict(mod, checkpoint_path: Path, input_path: Path, seq_col: str, id_col: str, batch_size: int = 128) -> pd.DataFrame:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)

    dropout = float(ckpt.get("dropout", 0.2))
    model_type = str(ckpt.get("model_type", "msdres"))
    target_len = int(ckpt.get("target_len", 400))

    model = mod.build_model(model_type, dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = mod.EnhancerDataset(
        csv_path=str(input_path),
        seq_col=seq_col,
        label_col=None,
        id_col=id_col,
        target_len=target_len,
        max_count=ckpt.get("max_count"),
        sep="auto",
        max_rows=0,
        load_ids=True,
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=mod.predict_collate_fn,
    )

    all_ids: List[str] = []
    all_pred: List[float] = []

    with torch.no_grad():
        for x, ids in loader:
            x = x.to(device)
            pred = model(x).detach().cpu().numpy().astype(np.float64)
            pred = np.clip(pred, 0.0, 1.0)
            all_pred.extend(pred.tolist())

            if torch.is_tensor(ids):
                all_ids.extend([str(v) for v in ids.cpu().tolist()])
            elif isinstance(ids, np.ndarray):
                all_ids.extend([str(v) for v in ids.tolist()])
            else:
                all_ids.extend([str(v) for v in list(ids)])

    return pd.DataFrame({id_col: all_ids, "pred_raw_0_1": all_pred})


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    if y_true.size > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = float("nan")

    rank_true = pd.Series(y_true).rank(method="average").to_numpy(dtype=np.float64)
    rank_pred = pd.Series(y_pred).rank(method="average").to_numpy(dtype=np.float64)
    if rank_true.size > 1 and np.std(rank_true) > 0 and np.std(rank_pred) > 0:
        spearman = float(np.corrcoef(rank_true, rank_pred)[0, 1])
    else:
        spearman = float("nan")

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "n": int(y_true.size),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pearson": pearson,
        "spearman": spearman,
        "r2": r2,
    }


@dataclass
class LinearCalibrator:
    a: float
    b: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        y = self.a * x + self.b
        return np.clip(y, 0.0, None)


@dataclass
class IsotonicCalibrator:
    breaks: np.ndarray
    values: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.breaks, x, side="left")
        idx = np.clip(idx, 0, len(self.values) - 1)
        y = self.values[idx]
        return np.clip(y, 0.0, None)


def fit_linear(x: np.ndarray, y: np.ndarray) -> LinearCalibrator:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    var_x = np.var(x)
    if var_x <= 1e-12:
        return LinearCalibrator(a=0.0, b=float(np.mean(y)))

    a, b = np.polyfit(x, y, deg=1)
    return LinearCalibrator(a=float(a), b=float(b))


def fit_isotonic_pava(x: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    # blocks: each as [x_end, weight, y_sum]
    x_end: List[float] = []
    w: List[float] = []
    y_sum: List[float] = []

    for xi, yi in zip(xs, ys):
        x_end.append(float(xi))
        w.append(1.0)
        y_sum.append(float(yi))

        while len(w) >= 2:
            m1 = y_sum[-2] / w[-2]
            m2 = y_sum[-1] / w[-1]
            if m1 <= m2:
                break
            # merge last two blocks
            x_end[-2] = x_end[-1]
            w[-2] = w[-2] + w[-1]
            y_sum[-2] = y_sum[-2] + y_sum[-1]
            x_end.pop()
            w.pop()
            y_sum.pop()

    breaks = np.asarray(x_end, dtype=np.float64)
    values = np.asarray([ys_ / ww for ys_, ww in zip(y_sum, w)], dtype=np.float64)

    return IsotonicCalibrator(breaks=breaks, values=values)


def zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    mu = np.mean(v)
    sd = np.std(v)
    if sd <= 1e-12:
        return np.zeros_like(v)
    return (v - mu) / sd


def detect_id_col(df: pd.DataFrame) -> str:
    for c in ["pair_id", "record_id", "enhancer_id", "id"]:
        if c in df.columns:
            return c
    raise ValueError("No ID column found.")


def build_group_key(df: pd.DataFrame) -> pd.Series:
    if {"chrom", "mutation_pos_1based", "ref"}.issubset(df.columns):
        return df["chrom"].astype(str) + ":" + df["mutation_pos_1based"].astype(str) + "|" + df["ref"].astype(str)

    # fallback parse from mutation_id
    def _parse(mid: str) -> str:
        s = str(mid)
        parts = s.split("|")
        if len(parts) >= 3:
            locus = parts[1]
            ref = parts[2].split(">", 1)[0]
            return f"{locus}|{ref}"
        return s

    if "mutation_id" in df.columns:
        return df["mutation_id"].astype(str).map(_parse)

    raise ValueError("Cannot build group key: missing mutation columns.")


def main() -> None:
    base = Path(r"D:\毕设\COPD")
    model_py = Path(r"D:\毕设\smallersize\final\enhancer_cnn_400bp_msdres_basset.py")
    ckpt = Path(r"D:\毕设\smallersize\final\model_400bp_msdres_basset.pt")

    calib_tsv = Path(r"D:\毕设\smallersize\ENCFF652JPJ_Jcenter_G_splits\1_Histone_ChIP-seq_in_lung_ENCFF652JPJ_center400_byJ_G_train55000.tsv")
    pre_raw_csv = base / "PRE_raw.csv"
    mut_raw_csv = base / "COPDmutation_raw.csv"
    post_meta_tsv = base / "COPD_mutation_post_Jcenter400_variantFirst.tsv"

    out_pair = base / "COPDmutation_calibrated_pair_rank.csv"
    out_group = base / "COPDmutation_calibrated_group_rank.csv"
    out_top10 = base / "COPDmutation_calibrated_group_top10.csv"
    out_calib = base / "COPDmutation_calibration_summary.json"

    for p in [model_py, ckpt, calib_tsv, pre_raw_csv, mut_raw_csv, post_meta_tsv]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    # 1) Calibration: pred -> peak strength
    mod = load_module(model_py)

    calib_df = pd.read_csv(calib_tsv, sep="\t", usecols=["record_id", "sequence", "interaction_strength_G"])
    calib_pred = run_raw_predict(mod, ckpt, calib_tsv, seq_col="sequence", id_col="record_id", batch_size=256)

    calib = calib_df.merge(calib_pred, on="record_id", how="inner")
    x_all = calib["pred_raw_0_1"].to_numpy(dtype=np.float64)
    y_all = calib["interaction_strength_G"].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(42)
    idx = np.arange(len(calib))
    rng.shuffle(idx)
    split = int(len(idx) * 0.8)
    fit_idx = idx[:split]
    val_idx = idx[split:]

    x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    lin_cal = fit_linear(x_fit, y_fit)
    iso_cal = fit_isotonic_pava(x_fit, y_fit)

    lin_val_pred = lin_cal.predict(x_val)
    iso_val_pred = iso_cal.predict(x_val)

    lin_metrics = regression_metrics(y_val, lin_val_pred)
    iso_metrics = regression_metrics(y_val, iso_val_pred)

    if iso_metrics["r2"] >= lin_metrics["r2"]:
        chosen = "isotonic_pava"
        calibrator = iso_cal
        chosen_metrics = iso_metrics
    else:
        chosen = "linear"
        calibrator = lin_cal
        chosen_metrics = lin_metrics

    # 2) Pre/Post calibrated strengths
    pre_df = pd.read_csv(pre_raw_csv)
    mut_df = pd.read_csv(mut_raw_csv)
    meta_df = pd.read_csv(post_meta_tsv, sep="\t")

    pre_id = detect_id_col(pre_df)
    mut_id = detect_id_col(mut_df)

    pre_df = pre_df.rename(columns={pre_id: "pair_id"})
    mut_df = mut_df.rename(columns={mut_id: "pair_id"})

    need_pred_col = "predicted_activity_raw_0_1"
    if need_pred_col not in pre_df.columns or need_pred_col not in mut_df.columns:
        raise ValueError("Raw prediction columns missing in PRE_raw or COPDmutation_raw.")

    merged = pre_df[["pair_id", need_pred_col]].rename(columns={need_pred_col: "pred_pre_raw"}).merge(
        mut_df[["pair_id", need_pred_col]].rename(columns={need_pred_col: "pred_mut_raw"}),
        on="pair_id",
        how="inner",
    ).merge(
        meta_df,
        on="pair_id",
        how="left",
    )

    merged["peak_pre_est"] = calibrator.predict(merged["pred_pre_raw"].to_numpy(dtype=np.float64))
    merged["peak_mut_est"] = calibrator.predict(merged["pred_mut_raw"].to_numpy(dtype=np.float64))

    eps = 1e-6
    merged["delta_peak"] = merged["peak_mut_est"] - merged["peak_pre_est"]
    merged["abs_delta_peak"] = np.abs(merged["delta_peak"])
    merged["log2fc_mut_vs_pre"] = np.log2((merged["peak_mut_est"] + eps) / (merged["peak_pre_est"] + eps))

    merged["group_key"] = build_group_key(merged)

    pair_sorted = merged.sort_values(["abs_delta_peak", "delta_peak"], ascending=[False, False]).reset_index(drop=True)
    pair_sorted.to_csv(out_pair, index=False)

    # 3) Group scoring
    grp = pair_sorted.groupby("group_key", as_index=False).agg(
        n=("pair_id", "size"),
        mean_abs_delta_peak=("abs_delta_peak", "mean"),
        median_abs_delta_peak=("abs_delta_peak", "median"),
        p90_abs_delta_peak=("abs_delta_peak", lambda s: float(np.percentile(np.asarray(s, dtype=np.float64), 90))),
        mean_delta_peak=("delta_peak", "mean"),
        max_abs_delta_peak=("abs_delta_peak", "max"),
        pos_ratio=("delta_peak", lambda s: float(np.mean(np.asarray(s) > 0))),
        neg_ratio=("delta_peak", lambda s: float(np.mean(np.asarray(s) < 0))),
    )

    grp["sign_consistency"] = np.maximum(grp["pos_ratio"], grp["neg_ratio"])

    grp["z_mean_abs"] = zscore(grp["mean_abs_delta_peak"].to_numpy(dtype=np.float64))
    grp["z_p90_abs"] = zscore(grp["p90_abs_delta_peak"].to_numpy(dtype=np.float64))
    grp["z_sign_consistency"] = zscore(grp["sign_consistency"].to_numpy(dtype=np.float64))

    grp["group_score"] = grp["z_mean_abs"] + 0.5 * grp["z_p90_abs"] + 0.5 * grp["z_sign_consistency"]

    grp_sorted = grp.sort_values(
        ["group_score", "mean_abs_delta_peak", "p90_abs_delta_peak", "n"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    grp_sorted.to_csv(out_group, index=False)
    grp_sorted.head(10).to_csv(out_top10, index=False)

    calib_summary = {
        "calibration_source": str(calib_tsv),
        "n_calibration_rows": int(len(calib)),
        "calibrator_candidates": {
            "linear": {
                "params": {"a": lin_cal.a, "b": lin_cal.b},
                "val_metrics": lin_metrics,
            },
            "isotonic_pava": {
                "n_blocks": int(len(iso_cal.values)),
                "val_metrics": iso_metrics,
            },
        },
        "chosen_calibrator": chosen,
        "chosen_val_metrics": chosen_metrics,
        "output_pair_rank": str(out_pair),
        "output_group_rank": str(out_group),
        "output_top10": str(out_top10),
        "top1_group": grp_sorted.iloc[0].to_dict() if len(grp_sorted) > 0 else None,
    }

    with out_calib.open("w", encoding="utf-8") as f:
        json.dump(calib_summary, f, ensure_ascii=False, indent=2)

    print(f"[DONE] calibration_summary: {out_calib}")
    print(f"[DONE] pair_rank: {out_pair}")
    print(f"[DONE] group_rank: {out_group}")
    print(f"[DONE] top10: {out_top10}")


if __name__ == "__main__":
    main()
