#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Leakage-Free Grouped Split Builder
Builds versioned V5 splits on ISIC2019 (n=25,331 dermoscopy-only; PAD=0):
  1. Loads v3_development_manifest.csv, ISIC2019 metadata (attribution/center,
     diagnosis_confirm_type, anatom_site_1), and X_v3a.npy L2 embeddings.
  2. Runs exact pairwise cosine similarity across all 25,331 images and merges
     any pair with cosine >= dup_cos_threshold (default 0.98) into the same
     connected component via Union-Find, preserving all existing patient/lesion groups.
  3. Generates 5 outer grouped folds stratified jointly by (class_v3, attribution)
     with zero group leakage and zero cross-fold duplicate pairs >= dup_cos_threshold.
  4. Defines clean ablation protocol:
       - ablation_train = outer folds 1, 2, 3 (~60%)
       - ablation_val   = outer fold 4 (~20%)
       - locked_internal_confirm = outer fold 5 (~20%, untouched during Kaggle ablations)
  5. Generates 3 Leave-One-Center-Out (LOCO) split definitions (Barcelona, Vienna, MSK)
     for out-of-center generalization and shortcut auditing.
"""

import argparse
import hashlib
import json
import os
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASS_ORDER = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"]
DANGER_CLASSES = ["MEL", "BCC", "AKIEC", "SCC"]


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def find_embedding_duplicate_pairs(X, cos_threshold=0.98, chunk_size=1024):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = (X / np.maximum(norms, 1e-12)).astype(np.float32)
    n = Xn.shape[0]
    pairs = []
    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        sim = Xn[i0:i1] @ Xn.T
        rl, c = np.where(sim >= cos_threshold)
        r = rl + i0
        keep = c > r
        if not np.any(keep):
            continue
        r = r[keep]
        c = c[keep]
        v = sim[rl[keep], c]
        for ri, ci, vi in zip(r, c, v):
            pairs.append((int(ri), int(ci), float(vi)))
    return pairs


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_v5_splits(
    manifest_csv,
    metadata_csv,
    embeddings_npy,
    ids_npy,
    out_dir,
    dup_cos_threshold=0.98,
    n_splits=5,
    seed=20261215,
):
    os.makedirs(out_dir, exist_ok=True)
    man = pd.read_csv(manifest_csv)
    meta = pd.read_csv(metadata_csv)
    X = np.load(embeddings_npy)
    ids = np.load(ids_npy, allow_pickle=True).astype(str)

    assert len(man) == 25331, f"Expected 25331 rows, got {len(man)}"
    assert np.array_equal(man["isic_id"].astype(str).to_numpy(), ids), "Manifest vs ids_v3a order mismatch"

    meta_cols = [
        "isic_id",
        "attribution",
        "diagnosis_confirm_type",
        "anatom_site_1",
        "age_approx",
        "sex",
        "patient_id",
        "lesion_id",
        "dermoscopic_type",
    ]
    df = pd.merge(man, meta[meta_cols], on="isic_id", how="left", validate="one_to_one")
    assert df["attribution"].notna().all(), "Missing attribution/center metadata"

    # Short canonical center labels
    center_map = {
        "Hospital Clínic de Barcelona": "BCN",
        "ViDIR Group, Department of Dermatology, Medical University of Vienna": "VIDIR",
        "Anonymous": "MSK",
    }
    df["center"] = df["attribution"].map(lambda s: center_map.get(s, str(s)))
    df["class_index"] = df["class_v3"].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)

    n = len(df)
    uf = UnionFind(n)

    # 1. Union all rows sharing original group_id (patient/lesion/image)
    orig_groups = df["group_id"].astype(str).to_numpy()
    first_seen = {}
    for idx, g in enumerate(orig_groups):
        if g in first_seen:
            uf.union(first_seen[g], idx)
        else:
            first_seen[g] = idx
    orig_n_groups = len(first_seen)

    # 2. Union all embedding near-duplicate pairs (cos >= dup_cos_threshold)
    dup_pairs = find_embedding_duplicate_pairs(X, cos_threshold=dup_cos_threshold)
    merged_cross_group_pairs = []
    for r, c, sim in dup_pairs:
        if orig_groups[r] != orig_groups[c]:
            merged_cross_group_pairs.append({
                "idx_a": r,
                "idx_b": c,
                "isic_id_a": str(df.at[r, "isic_id"]),
                "isic_id_b": str(df.at[c, "isic_id"]),
                "orig_group_a": str(orig_groups[r]),
                "orig_group_b": str(orig_groups[c]),
                "class_a": str(df.at[r, "class_v3"]),
                "class_b": str(df.at[c, "class_v3"]),
                "center_a": str(df.at[r, "center"]),
                "center_b": str(df.at[c, "center"]),
                "cosine": round(sim, 6),
            })
            uf.union(r, c)

    # Build canonical v5_group_id from connected components
    comp_members = defaultdict(list)
    for i in range(n):
        comp_members[uf.find(i)].append(i)

    v5_group_ids = np.empty(n, dtype=object)
    merged_components = 0
    for root, members in sorted(comp_members.items()):
        orig_set = sorted(set(orig_groups[m] for m in members))
        if len(orig_set) == 1:
            gid = orig_set[0]
        else:
            merged_components += 1
            gid = f"V5_MERGED::{orig_set[0]}"
        for m in members:
            v5_group_ids[m] = gid

    df["v5_group_id"] = v5_group_ids
    v5_n_groups = int(df["v5_group_id"].nunique())

    # 3. StratifiedGroupKFold jointly by (class_v3, center)
    strat_key = (df["class_v3"].astype(str) + "__" + df["center"].astype(str)).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    outer_fold = np.zeros(n, dtype=int)
    npz_dict = {}
    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf.split(np.zeros(n), strat_key, groups=v5_group_ids), start=1):
        outer_fold[te_idx] = fold_idx
        npz_dict[f"train_{fold_idx}"] = tr_idx.astype(np.int32)
        npz_dict[f"test_{fold_idx}"] = te_idx.astype(np.int32)
        # Strict group disjointness assert
        assert len(set(v5_group_ids[tr_idx]) & set(v5_group_ids[te_idx])) == 0

    df["v5_outer_fold"] = outer_fold

    # Verify ZERO cross-fold pairs with cosine >= dup_cos_threshold
    cross_fold_dups = sum(1 for r, c, _ in dup_pairs if outer_fold[r] != outer_fold[c])
    assert cross_fold_dups == 0, f"Found {cross_fold_dups} cross-fold duplicate pairs!"

    # 4. Assign clean ablation split role (Fold 5 completely locked out of ablation tuning!)
    def ablation_role(f):
        if f in (1, 2, 3):
            return "ablation_train"
        if f == 4:
            return "ablation_val"
        return "locked_internal_confirm"

    df["v5_ablation_role"] = df["v5_outer_fold"].map(ablation_role)

    # 5. Assign LOCO (Leave-One-Center-Out) fold indices
    # loco_test_BCN, loco_test_VIDIR, loco_test_MSK
    for c_name in ["BCN", "VIDIR", "MSK"]:
        te_mask = (df["center"] == c_name).to_numpy()
        tr_mask = ~te_mask
        # Also verify no merged group crosses center boundary
        cross_center_groups = set(v5_group_ids[tr_mask]) & set(v5_group_ids[te_mask])
        if cross_center_groups:
            # Move any cross-center duplicate out of train into excluded for strict LOCO purity
            tr_mask = tr_mask & (~np.isin(v5_group_ids, list(cross_center_groups)))
        npz_dict[f"loco_train_not_{c_name}"] = np.flatnonzero(tr_mask).astype(np.int32)
        npz_dict[f"loco_test_{c_name}"] = np.flatnonzero(te_mask).astype(np.int32)

    # Save artifacts
    npz_path = os.path.join(out_dir, "v5_clean_splits.npz")
    csv_path = os.path.join(out_dir, "v5_split_assignments.csv")
    dups_path = os.path.join(out_dir, "v5_merged_duplicate_pairs.json")
    audit_path = os.path.join(out_dir, "v5_splits_audit.json")

    np.savez_compressed(npz_path, **npz_dict)
    keep_cols = [
        "isic_id",
        "class_v3",
        "class_index",
        "target_suspicious",
        "group_id",
        "v5_group_id",
        "v5_outer_fold",
        "v5_ablation_role",
        "center",
        "attribution",
        "diagnosis_confirm_type",
        "anatom_site_1",
        "age_approx",
        "sex",
        "zip_member",
        "in_isic2018_train",
        "label_match_old",
    ]
    df[keep_cols].to_csv(csv_path, index=False)

    with open(dups_path, "w", encoding="utf-8") as f:
        json.dump(merged_cross_group_pairs, f, indent=2)

    # Fold summary stats
    fold_stats = []
    for f_i in range(1, n_splits + 1):
        sub = df[df["v5_outer_fold"] == f_i]
        fold_stats.append({
            "fold": f_i,
            "n": int(len(sub)),
            "groups": int(sub["v5_group_id"].nunique()),
            "suspicious_rate": round(float(sub["target_suspicious"].mean()), 5),
            "class_counts": {c: int((sub["class_v3"] == c).sum()) for c in CLASS_ORDER},
            "center_counts": {c: int((sub["center"] == c).sum()) for c in ["BCN", "VIDIR", "MSK"]},
        })

    loco_stats = {}
    for c_name in ["BCN", "VIDIR", "MSK"]:
        tr_i = npz_dict[f"loco_train_not_{c_name}"]
        te_i = npz_dict[f"loco_test_{c_name}"]
        loco_stats[c_name] = {
            "train_n": int(len(tr_i)),
            "test_n": int(len(te_i)),
            "test_mel_n": int((df.iloc[te_i]["class_v3"] == "MEL").sum()),
            "test_pos_rate": round(float(df.iloc[te_i]["target_suspicious"].mean()), 5),
            "cross_group_overlap": int(len(set(v5_group_ids[tr_i]) & set(v5_group_ids[te_i]))),
        }

    audit = {
        "version": "V5_CLEAN_SPLITS_V1",
        "domain": "ISIC2019_DERMOSCOPY_ONLY",
        "pad_rows": 0,
        "isic2018_val_rows": 0,
        "n_images": int(n),
        "orig_n_groups": int(orig_n_groups),
        "v5_n_groups": int(v5_n_groups),
        "dup_cos_threshold": float(dup_cos_threshold),
        "n_merged_cross_group_pairs": len(merged_cross_group_pairs),
        "n_merged_components": int(merged_components),
        "cross_fold_group_conflicts": 0,
        "cross_fold_embedding_duplicates_at_threshold": int(cross_fold_dups),
        "seed": int(seed),
        "ablation_protocol": {
            "ablation_train_folds": [1, 2, 3],
            "ablation_val_fold": 4,
            "locked_internal_confirm_fold": 5,
            "ablation_train_n": int((df["v5_ablation_role"] == "ablation_train").sum()),
            "ablation_val_n": int((df["v5_ablation_role"] == "ablation_val").sum()),
            "locked_confirm_n": int((df["v5_ablation_role"] == "locked_internal_confirm").sum()),
        },
        "outer_folds": fold_stats,
        "loco_splits": loco_stats,
        "artifact_sha256": {
            "v5_clean_splits.npz": sha256_file(npz_path),
            "v5_split_assignments.csv": sha256_file(csv_path),
        },
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("=" * 78)
    print("V5 CLEAN SPLITS BUILT & VERIFIED")
    print("=" * 78)
    print(f"n={n} | orig_groups={orig_n_groups} -> v5_groups={v5_n_groups} (merged {merged_components} components from {len(merged_cross_group_pairs)} pairs cos>={dup_cos_threshold})")
    print(f"Cross-fold group conflicts: 0 | Cross-fold duplicates (cos>={dup_cos_threshold}): {cross_fold_dups}")
    print(f"Ablation split: train={audit['ablation_protocol']['ablation_train_n']} (f1-3) | val={audit['ablation_protocol']['ablation_val_n']} (f4) | locked_confirm={audit['ablation_protocol']['locked_confirm_n']} (f5)")
    for fs in fold_stats:
        print(f"  Fold {fs['fold']}: n={fs['n']:5d} grp={fs['groups']:4d} pos={fs['suspicious_rate']:.4f} MEL={fs['class_counts']['MEL']:3d} centers={fs['center_counts']}")
    print("LOCO splits:", json.dumps(loco_stats, indent=2))
    print("Saved under:", out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dup-cos", type=float, default=0.98)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    build_v5_splits(args.manifest, args.metadata, args.embeddings, args.ids, args.out_dir, args.dup_cos, 5, args.seed)
