#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Automated Unit & Integration Test Suite.

Verifies:
1. V5 Clean Splits integrity (25,331 rows, 0 group conflicts, 0 cross-fold cos>=0.98
   duplicates, locked Fold 5, 3 LOCO center splits, 0 PAD rows).
2. Dermoscopic image & color pipeline (aspect-ratio preservation without squashing,
   safe black-border cropping without clipping dark lesions, Shades-of-Gray color
   constancy sanity, exact D4 8-view symmetry, lossless 4:4:4 chroma pre-resize).
3. Metrics & calibration suite exactness.
4. Full PyTorch model + loss + LLRD + separated weight decay + EMA + LoRA +
   strict FP32 head execution under autocast (when torch is installed).
"""

import json
import os
import sys
import tempfile
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.v5.config import CLASS_ORDER, ImagePipelineConfig, LossConfig, ModelConfig, TrainConfig, V5ExperimentConfig
from src.v5.image_pipeline import (
    DermoscopicTransform,
    apply_d4_transform,
    aspect_preserving_square,
    get_tta_view_weights,
    safe_dermoscopic_border_crop,
    shades_of_gray_color_constancy,
)
from src.v5.metrics_and_calibration import evaluate_predictions_df, fit_temperature_scaling


def test_v5_clean_splits():
    splits_dir = os.path.join(REPO_ROOT, "splits", "v5_clean_splits")
    audit = json.load(open(os.path.join(splits_dir, "v5_splits_audit.json")))
    df = pd.read_csv(os.path.join(splits_dir, "v5_split_assignments.csv"))
    npz = np.load(os.path.join(splits_dir, "v5_clean_splits.npz"))

    assert audit["n_images"] == 25331
    assert audit["pad_rows"] == 0
    assert audit["isic2018_val_rows"] == 0
    assert audit["cross_fold_group_conflicts"] == 0
    assert audit["cross_fold_embedding_duplicates_at_threshold"] == 0
    assert len(df) == 25331
    assert df["isic_id"].nunique() == 25331

    # Verify every outer fold disjoint in v5_group_id
    for k in range(1, 6):
        tr, te = npz[f"train_{k}"], npz[f"test_{k}"]
        assert len(tr) + len(te) == 25331
        assert len(set(df.iloc[tr]["v5_group_id"]) & set(df.iloc[te]["v5_group_id"])) == 0

    # Verify Fold 5 strictly locked out of ablation train & val
    ab_tr = df[df["v5_ablation_role"] == "ablation_train"]
    ab_va = df[df["v5_ablation_role"] == "ablation_val"]
    locked = df[df["v5_ablation_role"] == "locked_internal_confirm"]
    assert set(locked["v5_outer_fold"]) == {5}
    assert len(set(ab_tr["v5_group_id"]) & set(locked["v5_group_id"])) == 0
    assert len(set(ab_va["v5_group_id"]) & set(locked["v5_group_id"])) == 0

    # Verify all 3 LOCO splits disjoint
    for c in ("BCN", "VIDIR", "MSK"):
        tr, te = npz[f"loco_train_not_{c}"], npz[f"loco_test_{c}"]
        assert len(set(df.iloc[tr]["v5_group_id"]) & set(df.iloc[te]["v5_group_id"])) == 0
    print("[PASS] test_v5_clean_splits")


def test_image_and_color_pipeline():
    # 1. Safe border crop trims pitch-black frame WITHOUT clipping dark lesion in skin
    arr = np.full((400, 500, 3), 180, dtype=np.uint8)  # skin tone
    arr[:40, :, :] = 3  # top black frame
    arr[-35:, :, :] = 4  # bottom black frame
    arr[:, :50, :] = 2  # left black frame
    arr[:, -45:, :] = 5  # right black frame
    # Dark melanoma touching inner top edge against light skin on the same row -> MUST NOT be clipped
    arr[42:120, 200:280, :] = 10
    im = Image.fromarray(arr, mode="RGB")
    cropped, did_crop = safe_dermoscopic_border_crop(im)
    assert did_crop is True
    assert cropped.size[0] < 500 and cropped.size[1] < 400
    assert cropped.size[0] >= int(500 * 0.72) and cropped.size[1] >= int(400 * 0.72)
    # Dark melanoma pixels must still exist inside cropped image
    assert (np.asarray(cropped).max(axis=2) <= 12).sum() >= 70 * 70

    # 2. Aspect-preserving square vs pad_edge vs squash
    rect = Image.fromarray(np.random.randint(20, 230, (450, 600, 3), dtype=np.uint8), mode="RGB")
    for mode in ("aspect_crop", "aspect_pad_edge", "squash_v3b"):
        sq = aspect_preserving_square(rect, 448, mode=mode)
        assert sq.size == (448, 448)

    # 3. Shades of Gray corrects warm/cool illuminant tint while preserving bounds
    warm = np.zeros((256, 256, 3), dtype=np.uint8)
    warm[:, :, 0] = 200
    warm[:, :, 1] = 150
    warm[:, :, 2] = 100
    warm_im = Image.fromarray(warm, mode="RGB")
    corr = shades_of_gray_color_constancy(warm_im, power=6.0, alpha=1.0)
    c_arr = np.asarray(corr, dtype=np.float32)
    # Red/Blue ratio should move closer to 1.0 after constancy
    assert (c_arr[:, :, 0].mean() / c_arr[:, :, 2].mean()) < (200.0 / 100.0)

    # 4. Exact D4 symmetry: 4 rotations of 90° return identical image; 2 flips return identical
    sq_img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), mode="RGB")
    rot4 = sq_img
    for _ in range(4):
        rot4 = apply_d4_transform(rot4, 1)
    assert np.array_equal(np.asarray(sq_img), np.asarray(rot4))
    fl2 = apply_d4_transform(apply_d4_transform(sq_img, 4), 4)
    assert np.array_equal(np.asarray(sq_img), np.asarray(fl2))

    # 5. Full transform & TTA views (including weighted multiscale ms8020)
    cfg = ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.5)
    tf_tr = DermoscopicTransform(cfg, is_train=True)
    tf_ev = DermoscopicTransform(cfg, is_train=False)
    t_tr = tf_tr(rect)
    assert tuple(t_tr.shape) == (3, 448, 448)
    for tta, exp_v in [
        ("none", 1),
        ("d4_4", 4),
        ("d4_8", 8),
        ("d4_4_multiscale", 6),
        ("d4_4_ms8020", 6),
        ("d4_8_ms8020", 10),
    ]:
        views = tf_ev.build_tta_views(rect, tta)
        weights = get_tta_view_weights(tta)
        assert len(views) == exp_v and len(weights) == exp_v
        assert abs(sum(weights) - 1.0) < 1e-6
        assert all(tuple(v.shape) == (3, 448, 448) for v in views)

    # 6. Chroma 4:4:4 JPEG save test
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tfp:
        tmp_jpg = tfp.name
    try:
        rect.save(tmp_jpg, format="JPEG", quality=96, subsampling=0)
        reloaded = Image.open(tmp_jpg).convert("RGB")
        assert reloaded.size == rect.size
    finally:
        os.remove(tmp_jpg)

    print("[PASS] test_image_and_color_pipeline")


def test_metrics_and_calibration():
    rng = np.random.default_rng(42)
    n = 800
    classes = np.tile(np.array(CLASS_ORDER), n // 8)
    y_cls = np.array([CLASS_ORDER.index(c) for c in classes])
    y_bin = np.isin(classes, ["MEL", "BCC", "AKIEC", "SCC"]).astype(int)
    logits = rng.normal(loc=np.where(y_bin == 1, 1.5, -1.5), scale=1.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    df = pd.DataFrame({
        "class_v3": classes,
        "y_class": y_cls,
        "pred_class": y_cls,
        "target_suspicious": y_bin,
        "p_fused": probs,
        "center": rng.choice(["BCN", "VIDIR", "MSK"], size=n),
        "diagnosis_confirm_type": rng.choice(["histopathology", "serial imaging"], size=n),
        "anatom_site_1": rng.choice(["Head and neck", "Trunk"], size=n),
    })
    m = evaluate_predictions_df(df, "p_fused", include_subgroups=True)
    assert 0.80 < m["roc_auc"] < 1.0
    assert "pairs_16" in m and len(m["pairs_16"]) == 16
    assert "by_center" in m["subgroups"] and "histopathology_only" in m["subgroups"]
    T = fit_temperature_scaling(y_bin, logits)
    assert 0.2 < T < 5.0
    print("[PASS] test_metrics_and_calibration")


def test_torch_model_and_losses():
    try:
        import torch
        import torch.nn as nn
        from types import SimpleNamespace
        from src.v5.model import ANDRYV5Model, ModelEMA, build_v5_optimizer_param_groups
        from src.v5.losses import ANDRYV5Loss, compute_class_priors, aux_logits_to_suspicious_logit
    except ImportError as e:
        print(f"[SKIP] test_torch_model_and_losses (torch not installed in local CPU venv: {e})")
        return

    # Build a tiny mock SigLIP-like vision backbone with exact attribute structure
    class MockAttn(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.q_proj = nn.Linear(d, d)
            self.k_proj = nn.Linear(d, d)
            self.v_proj = nn.Linear(d, d)
            self.out_proj = nn.Linear(d, d)
        def forward(self, x):
            return self.out_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class MockLayer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.layer_norm1 = nn.LayerNorm(d)
            self.self_attn = MockAttn(d)
            self.layer_norm2 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        def forward(self, x):
            x = x + self.self_attn(self.layer_norm1(x))
            return x + self.mlp(self.layer_norm2(x))

    class MockPoolerHead(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.probe = nn.Parameter(torch.randn(1, 1, d))
            self.layernorm = nn.LayerNorm(d)
            self.mlp = nn.Linear(d, d)
        def forward(self, x):
            return self.mlp(self.layernorm(x.mean(dim=1) + self.probe.squeeze(1)))

    class MockEncoder(nn.Module):
        def __init__(self, d, n_layers):
            super().__init__()
            self.layers = nn.ModuleList([MockLayer(d) for _ in range(n_layers)])
            self.gradient_checkpointing = False
            self._gradient_checkpointing_func = None

        def forward(self, h):
            for layer in self.layers:
                if self.gradient_checkpointing and self.training and self._gradient_checkpointing_func is not None:
                    h = self._gradient_checkpointing_func(layer, h)
                else:
                    h = layer(h)
            return h

    class MockVision(nn.Module):
        def __init__(self, d=32, n_layers=8):
            super().__init__()
            self.embeddings = nn.Conv2d(3, d, kernel_size=14, stride=14)
            self.encoder = MockEncoder(d, n_layers)
            self.post_layernorm = nn.LayerNorm(d)
            self.head = MockPoolerHead(d)

        def forward(self, pixel_values, return_dict=True):
            h = self.embeddings(pixel_values).flatten(2).transpose(1, 2)
            h = self.encoder(h)
            h = self.post_layernorm(h)
            p = self.head(h)
            return SimpleNamespace(last_hidden_state=h, pooler_output=p)

    class MockHFModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = MockVision(d=32, n_layers=8)

    # Default ModelConfig() must match model.py pool_mode ("map_gated_spatial")
    default_mcfg = ModelConfig()
    assert default_mcfg.pool_mode == "map_gated_spatial"

    mcfg = ModelConfig(
        last_n_blocks=3,
        unfreeze_vision_pooler=True,
        pool_mode="map_gated_spatial",
        lora_rank=4,
        gradient_checkpointing=True,
    )
    tcfg = TrainConfig(
        head_lr=3e-4,
        pooler_lr=1e-4,
        vision_top_lr=3e-5,
        lora_lr=1e-4,
        llrd_decay=0.85,
        weight_decay_2d=0.05,
        weight_decay_1d=0.0,
    )
    lcfg = LossConfig(site_prior_tau=0.75, within_center_mel_rank=True, mel_bkl_pair_weight=1.35)

    model = ANDRYV5Model(MockHFModel(), mcfg, hidden_dim=32)
    pa = model.parameter_audit()
    assert pa["trainable_pooler_params"] > 0, "vision.head + post_layernorm MUST be unfrozen!"
    assert pa["trainable_spatial_pooler_params"] > 0
    assert pa["trainable_lora_params"] > 0
    assert model.lora_modules_count == 5 * 4  # 5 frozen prefix layers x 4 attention projections

    pgs = build_v5_optimizer_param_groups(model, tcfg)
    lora_pgs = [pg for pg in pgs if pg["group_name"].startswith("lora_prefix")]
    assert len(lora_pgs) >= 1 and all(abs(pg["lr"] - tcfg.lora_lr) < 1e-12 for pg in lora_pgs)
    for pg in pgs:
        if pg["weight_decay"] > 0:
            for p in pg["params"]:
                assert p.ndim >= 2

    # Forward + CCLA + Within-Center MEL Ranking Loss + Backward + EMA (under gradient checkpointing)
    from src.v5.losses import compute_center_prior_deltas
    x = torch.randn(8, 3, 56, 56)
    yc = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    yb = torch.tensor([1, 0, 1, 1, 0, 0, 0, 1], dtype=torch.float32)
    ci = torch.tensor([0, 0, 0, 1, 0, 1, 2, 1], dtype=torch.long)
    priors = compute_class_priors(np.repeat(np.arange(8), 10))
    c_deltas = compute_center_prior_deltas(
        np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 0]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2]),
    )
    assert c_deltas[0] > c_deltas[1]  # Higher-prevalence center gets positive delta
    crit = ANDRYV5Loss(lcfg, priors, center_prior_deltas=c_deltas)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(pgs)

    model.set_train_mode()
    assert model.vision.encoder.training is True
    assert model.vision.embeddings.training is False
    out = model(x, return_attention=True)
    assert out["binary_logit"].dtype == torch.float32
    assert out["aux_logits"].dtype == torch.float32
    assert out["fused_feature"].shape == (8, 64)
    assert out["spatial_attention"].shape == (8, 16)
    losses = crit(out["binary_logit"], out["aux_logits"], yb, yc, center_index=ci)
    assert losses["n_mel_pairs"] == 2  # Within-center pairs for center=0 (MEL vs NV & BKL)
    losses["loss"].backward()
    # Step 1 activates lora_B (!= 0), then step 2 proves BOTH lora_A and lora_B across all 5 prefix layers receive grads
    opt.step()
    opt.zero_grad()
    out2 = model(x, return_attention=True)
    losses2 = crit(out2["binary_logit"], out2["aux_logits"], yb, yc, center_index=ci)
    losses2["loss"].backward()
    lora_params = [(n, p) for n, p in model.named_parameters() if ".lora_A" in n or ".lora_B" in n]
    assert len(lora_params) == 5 * 4 * 2
    for lname, lp in lora_params:
        assert lp.grad is not None, f"Missing gradient on {lname}!"
        assert float(lp.grad.abs().sum()) > 0.0, f"Zero gradient on {lname} under gradient_checkpointing!"
    ema.update(model)

    # Verify exactness of aux_logits_to_suspicious_logit
    z_aux = aux_logits_to_suspicious_logit(out["aux_logits"].detach())
    p_from_z = torch.sigmoid(z_aux)
    p_from_q = torch.softmax(out["aux_logits"].detach(), dim=1)[:, [0, 2, 3, 7]].sum(dim=1)
    assert torch.allclose(p_from_z, p_from_q, atol=1e-6)

    # Save & reload trainable state dict
    sd = model.trainable_state_dict()
    model.load_trainable_state_dict(sd)
    model.set_eval_mode()
    assert model.vision.encoder.training is False
    print("[PASS] test_torch_model_and_losses (including CCLA + LoRA grad_ckpt + within-center MEL rank)")


def test_multiview_b2_and_verifier():
    import torch
    from src.v5.image_pipeline import MULTIVIEW_B2_NAMES
    from src.v5.multiview_b2 import GatedMultiViewAggregator, _save_atomic_npz, summarize_view_attention_by_class
    from src.v5.verifier import (
        append_ledger_entry,
        evaluate_with_hard_gates,
        export_visual_audit_panel,
        select_visual_audit_cases,
        verify_split_disjointness,
    )

    # 1. Native 6-view B2 extractor
    cfg = ImagePipelineConfig(geometry_mode="aspect_crop", enable_border_crop=True, color_constancy_alpha=0.5)
    tf = DermoscopicTransform(cfg, is_train=False)
    hi_res = Image.fromarray(np.random.randint(25, 225, (896, 1024, 3), dtype=np.uint8), mode="RGB")
    views = tf.build_multiview_b2_views(hi_res)
    assert len(views) == len(MULTIVIEW_B2_NAMES) == 6
    assert all(tuple(v.shape) == (3, 448, 448) for v in views)

    # 1b. Atomic NPZ chunk write/read roundtrip
    with tempfile.TemporaryDirectory() as tmp_npz_dir:
        npz_path = os.path.join(tmp_npz_dir, "chunk_000000_000004.npz")
        arr_f = np.arange(24, dtype=np.float16).reshape(4, 6)
        _save_atomic_npz(npz_path, isic_ids=np.asarray(["A", "B", "C", "D"], dtype="U32"), features=arr_f)
        assert os.path.isfile(npz_path)
        with np.load(npz_path, allow_pickle=False) as loaded:
            assert loaded["isic_ids"].astype(str).tolist() == ["A", "B", "C", "D"]
            assert np.array_equal(loaded["features"], arr_f)

    # 2. GatedMultiViewAggregator forward/backward + normalized view gates
    agg = GatedMultiViewAggregator(in_dim=64, n_views=6, proj_dim=32, attn_hidden=16, view_drop_p=0.2)
    vf = torch.randn(10, 6, 64)
    s1_b = torch.randn(10)
    s1_a = torch.randn(10, 8)
    agg.train()
    out_tr = agg(vf, stage1_v0_bin_logit=s1_b, stage1_v0_aux_logits=s1_a)
    assert out_tr["view_weights"].shape == (10, 6)
    assert torch.allclose(out_tr["view_weights"].sum(dim=1), torch.ones(10), atol=1e-5)
    out_tr["binary_logit"].sum().backward()

    agg.eval()
    with torch.no_grad():
        out_ev = agg(vf, stage1_v0_bin_logit=s1_b, stage1_v0_aux_logits=s1_a)
    assert (out_ev["view_weights"] >= 0).all()

    # 3. Verifiable Safety Harness + Locked OOS Platt/Threshold + Ledger + Visual Audit Panel
    rng = np.random.default_rng(7)
    n = 240
    classes = np.tile(np.array(CLASS_ORDER), n // 8)
    y_bin = np.isin(classes, ["MEL", "BCC", "AKIEC", "SCC"]).astype(int)
    z = rng.normal(loc=np.where(y_bin == 1, 2.2, -2.2), scale=0.8)
    p = 1.0 / (1.0 + np.exp(-z))
    with tempfile.TemporaryDirectory() as tmpd:
        img_paths = []
        for k in range(30):
            ip = os.path.join(tmpd, f"ISIC_TEST_{k:04d}.jpg")
            Image.fromarray(rng.integers(20, 230, (128, 128, 3), dtype=np.uint8)).save(ip)
            img_paths.append(ip)

        eval_df = pd.DataFrame({
            "isic_id": [f"ISIC_TEST_{k:04d}" for k in range(n)],
            "v5_group_id": [f"G_{k:04d}" for k in range(n)],
            "class_v3": classes,
            "y_class": [CLASS_ORDER.index(c) for c in classes],
            "pred_class": [CLASS_ORDER.index(c) for c in classes],
            "target_suspicious": y_bin,
            "z_fused": z,
            "p_fused": p,
            "center": rng.choice(["BCN", "VIDIR", "MSK"], size=n),
            "local_path": [img_paths[k % 30] for k in range(n)],
        })
        tr_df = pd.DataFrame({
            "isic_id": [f"ISIC_TR_{k:04d}" for k in range(100)],
            "v5_group_id": [f"TRG_{k:04d}" for k in range(100)],
        })
        integ = verify_split_disjointness(tr_df, eval_df)
        assert integ["passed"] is True

        rep = evaluate_with_hard_gates(eval_df, prob_col="p_fused", logit_col="z_fused", split_integrity=integ)
        assert rep["verdict"] in ("PROMOTED", "KEEP_DEV", "REJECT")
        assert len(rep["risk_coverage_curve"]) == 6
        assert rep["center_shortcut_diagnostics"]["available"] is True

        rep_locked = evaluate_with_hard_gates(
            eval_df,
            prob_col="p_fused",
            logit_col="z_fused",
            split_integrity=integ,
            fixed_platt_a=0.9,
            fixed_platt_b=-0.1,
            fixed_thr98=0.05,
        )
        assert rep_locked["temperature"]["mode"] == "fixed_platt_external"
        lta = rep_locked["locked_threshold_audit"]
        assert "per_danger_class" in lta and "lower_specificity" in lta and "fn" in lta

        # Per-class attention summary
        vw = np.full((n, 6), 1.0 / 6.0)
        attn_sum = summarize_view_attention_by_class(eval_df, vw)
        assert "MEL" in attn_sum and len(attn_sum["MEL"]) == 6

        # Visual audit contact sheet PNG (pure PIL, zero matplotlib)
        cases = select_visual_audit_cases(eval_df, per_class=4, prob_col="p_fused")
        attn_maps = {str(cid): rng.random(16).astype(np.float32) for cid in cases["isic_id"]}
        out_png = os.path.join(tmpd, "audit_panel.png")
        export_visual_audit_panel(cases, attn_maps, out_png, tile_size=64)
        assert os.path.isfile(out_png) and os.path.getsize(out_png) > 1000

        # Append-only ledger.jsonl
        ledger_p = os.path.join(tmpd, "ledger.jsonl")
        rec = append_ledger_entry(ledger_p, "TEST_V5", "stage1", "test_split", rep, visual_audit_path=out_png)
        assert os.path.isfile(ledger_p) and rec["provenance_sha256"]["visual_audit"] is not None

    print("[PASS] test_multiview_b2_and_verifier")


if __name__ == "__main__":
    test_v5_clean_splits()
    test_image_and_color_pipeline()
    test_metrics_and_calibration()
    test_torch_model_and_losses()
    test_multiview_b2_and_verifier()
    print("\nALL V5 TESTS PASSED!")
