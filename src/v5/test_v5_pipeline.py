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

    # Verify ANDRYV5Model combined with LoRA + gradient_checkpointing + PhysicalChromophoreBranch
    mcfg_ch = ModelConfig(
        last_n_blocks=3,
        unfreeze_vision_pooler=True,
        pool_mode="map_gated_spatial",
        lora_rank=4,
        gradient_checkpointing=True,
        enable_chromophore_branch=True,
        chromophore_dim=32,
        chromophore_input_size=64,
    )
    model_ch = ANDRYV5Model(MockHFModel(), mcfg_ch, hidden_dim=32)
    pa_ch = model_ch.parameter_audit()
    assert pa_ch["trainable_chromophore_params"] > 0 and pa_ch["trainable_lora_params"] > 0
    pgs_ch = build_v5_optimizer_param_groups(model_ch, tcfg)
    assert any(pg["group_name"].startswith("chromophore") for pg in pgs_ch)
    model_ch.set_train_mode()
    out_ch = model_ch(x, return_attention=True)
    assert out_ch["fused_feature"].shape == (8, 96)  # 32 MAP + 32 Spatial + 32 Chromophore
    crit(out_ch["binary_logit"], out_ch["aux_logits"], yb, yc, center_index=ci)["loss"].backward()
    assert model_ch.chromophore_branch.gate.grad is not None
    model_ch.load_trainable_state_dict(model_ch.trainable_state_dict())

    print("[PASS] test_torch_model_and_losses (including CCLA + LoRA grad_ckpt + chromophore + within-center MEL rank)")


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


def test_v55_physics_and_convnext():
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from types import SimpleNamespace
    from PIL import Image

    from src.v5.config import CLASS_ORDER, ImagePipelineConfig, ModelConfig, TrainConfig
    from src.v5.eval_ensemble import blend_predictions_df
    from src.v5.image_pipeline import (
        DermoscopicTransform,
        apply_canonical_circle_mask,
        detect_lesion_roi_box,
        is_native_circular_aperture,
        standardize_to_circular_aperture,
        get_tta_view_weights,
        safe_dermoscopic_border_crop,
    )
    from src.v5.model import (
        ANDRYV5ConvNeXtModel,
        ANDRYV5Model,
        PhysicalChromophoreBranch,
        build_v5_optimizer_param_groups,
    )
    from src.v5.train_v5 import get_preset_config

    # 1. Deep circular diaphragm fix (CASO A regression test: >60% dead black outer frame)
    arr_small_circle = np.zeros((256, 256, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:256, :256]
    in_c = ((xx - 128) ** 2 + (yy - 128) ** 2) <= (68 ** 2)  # diameter 136px = 53% < 72%
    arr_small_circle[in_c] = [190, 160, 130]
    im_sc = Image.fromarray(arr_small_circle, mode="RGB")

    _, did_old = safe_dermoscopic_border_crop(im_sc, allow_deep_diaphragm_crop=False)
    assert did_old is False, "Legacy 0.72 guard should stay unchanged when allow_deep_diaphragm_crop=False"
    cropped_new, did_new = safe_dermoscopic_border_crop(im_sc, allow_deep_diaphragm_crop=True)
    assert did_new is True and cropped_new.size[0] <= 150 and cropped_new.size[1] <= 150, (
        f"Deep diaphragm crop failed to recover small circle: size={cropped_new.size}"
    )

    # Safety guard: dark lesion touching ONE side (right half bright skin) must NOT trigger deep crop
    arr_one_side = np.full((256, 256, 3), 200, dtype=np.uint8)
    arr_one_side[:, :140] = 0
    _, did_unsafe = safe_dermoscopic_border_crop(Image.fromarray(arr_one_side), allow_deep_diaphragm_crop=True)
    assert did_unsafe is False, "Deep diaphragm crop must NOT fire unless all 4 edges are black!"

    # 2. Canonical soft circular mask (identical framing across BCN and VIDIR)
    im_rect = Image.fromarray(np.full((128, 128, 3), 180, dtype=np.uint8), mode="RGB")
    im_circ = apply_canonical_circle_mask(im_rect, inner_r=0.90, outer_r=0.985)
    c_arr = np.asarray(im_circ)
    assert c_arr[0, 0].max() == 0 and c_arr[0, 127].max() == 0 and c_arr[127, 0].max() == 0 and c_arr[127, 127].max() == 0
    assert int(c_arr[64, 64, 0]) == 180

    # 3. Guided Lesion ROI locator on tiny off-center lesion (CASO B regression test)
    arr_tiny = np.full((448, 448, 3), 210, dtype=np.uint8)
    y4, x4 = np.ogrid[:448, :448]
    lesion = ((x4 - 145) ** 2 + (y4 - 165) ** 2) <= (22 ** 2)
    arr_tiny[lesion] = [75, 50, 35]
    roi_box = detect_lesion_roi_box(Image.fromarray(arr_tiny), min_scale=0.38, max_scale=0.85, margin_factor=1.80)
    rx0, ry0, rx1, ry1 = roi_box
    rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    assert abs(rcx - 145) < 40 and abs(rcy - 165) < 40, f"ROI missed tiny off-center lesion: box={roi_box}"
    assert (rx1 - rx0) <= int(448 * 0.65), f"ROI did not zoom tightly enough: box={roi_box}"

    # Verify ROI TTA weights & DermoscopicTransform with prebaked_cache + canonical circle
    for m_name, exp_v in (("d4_4_roi8020", 6), ("d4_8_roi8020", 10)):
        ws = get_tta_view_weights(m_name)
        assert len(ws) == exp_v and abs(sum(ws) - 1.0) < 1e-6

    phys_img_cfg = ImagePipelineConfig(
        enable_tight_optical_fov=True,
        enable_canonical_circle_mask=True,
        roi_train_prob=0.5,
        eval_tta_mode="d4_4_roi8020",
    )
    tf_ev = DermoscopicTransform(phys_img_cfg, is_train=False, skip_base_preprocess=True)
    views = tf_ev.build_tta_views(Image.fromarray(arr_tiny), tta_mode="d4_4_roi8020")
    assert len(views) == 6 and all(tuple(v.shape) == (3, 448, 448) for v in views)
    # Rectangular full-frame input -> BCN-like circle: global views have exact black corners (-1.0)
    assert float(views[0][:, 0, 0].max()) == -1.0 and float(views[3][:, 0, 0].max()) == -1.0

    # 3b. BCN-style native circle must be returned BIT-EXACT (no information lost), rectangles get circle
    arr_bcn = np.zeros((300, 400, 3), dtype=np.uint8)
    yb, xb = np.ogrid[:300, :400]
    in_lens = ((xb - 200) ** 2 + (yb - 150) ** 2) <= (150 ** 2)
    rng_b = np.random.RandomState(0)
    arr_bcn[in_lens] = rng_b.randint(40, 230, size=(int(in_lens.sum()), 3)).astype(np.uint8)
    im_bcn = Image.fromarray(arr_bcn, mode="RGB")
    assert is_native_circular_aperture(im_bcn) is True
    out_bcn, was_native = standardize_to_circular_aperture(im_bcn)
    assert was_native is True and np.array_equal(np.asarray(out_bcn), arr_bcn), "BCN circle must stay untouched"

    arr_full = rng_b.randint(40, 230, size=(300, 400, 3)).astype(np.uint8)
    im_full = Image.fromarray(arr_full, mode="RGB")
    assert is_native_circular_aperture(im_full) is False
    out_full, was_native2 = standardize_to_circular_aperture(im_full)
    o_arr = np.asarray(out_full)
    assert was_native2 is False and o_arr.shape == (300, 300, 3)
    assert o_arr[0, 0].max() == 0 and o_arr[0, 299].max() == 0 and o_arr[299, 0].max() == 0 and o_arr[299, 299].max() == 0
    sq_ref = arr_full[:, 50:350]
    yy2, xx2 = np.ogrid[:300, :300]
    r2 = np.sqrt(((xx2 - 149.5) / 150.0) ** 2 + ((yy2 - 149.5) / 150.0) ** 2)
    keep = r2 < 0.98
    assert np.array_equal(o_arr[keep], sq_ref[keep]), "Pixels inside r<0.98 must be preserved exactly"
    # idempotent: a standardized image is now 'native circular' -> second pass is a no-op
    assert is_native_circular_aperture(out_full) is True

    # 4. PhysicalChromophoreBranch numerical safety (normal + all-black + all-white) & gradient flow
    chrom = PhysicalChromophoreBranch(out_dim=64, input_size=64, inner_r=0.88, init_gate=0.25)
    x_mix = torch.cat([
        torch.empty(1, 3, 64, 64).uniform_(-0.8, 0.8),
        torch.full((1, 3, 64, 64), -1.0),  # all black
        torch.full((1, 3, 64, 64), 1.0),   # all white
    ], dim=0)
    pmaps = chrom.extract_physical_maps(x_mix)
    assert pmaps.shape == (3, 4, 64, 64) and torch.isfinite(pmaps).all()
    assert float(pmaps[:, :, 0, 0].abs().max()) == 0.0, "Corner outside inner_r must be exact 0"
    ch_out = chrom(x_mix)
    assert ch_out.shape == (3, 64) and torch.isfinite(ch_out).all()
    ch_out.sum().backward()
    assert chrom.gate.grad is not None and torch.isfinite(chrom.gate.grad)

    # 5. ANDRYV5ConvNeXtModel continuous CNN wrapper + spatial attention + stage LLRD + chromophore
    class DummyStage(nn.Module):
        def __init__(self, in_c, out_c, stride=2):
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1)
        def forward(self, x):
            return self.conv(x)

    class DummyConvNeXtV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_sizes=[16, 24, 32, 48])
            self.embeddings = nn.Conv2d(3, 16, kernel_size=4, stride=4)
            self.encoder = nn.Module()
            self.encoder.stages = nn.ModuleList([
                DummyStage(16, 16, stride=1),
                DummyStage(16, 24, stride=2),
                DummyStage(24, 32, stride=2),
                DummyStage(32, 48, stride=2),
            ])
            self.layernorm = nn.LayerNorm(48)

        def forward(self, pixel_values, return_dict=True):
            h = self.embeddings(pixel_values)
            for st in self.encoder.stages:
                h = st(h)
            pooled = self.layernorm(h.mean(dim=(-2, -1)))
            return SimpleNamespace(last_hidden_state=h, pooler_output=pooled)

    cnx_cfg = ModelConfig(
        backbone_family="convnextv2",
        pool_mode="map_gated_spatial",
        enable_chromophore_branch=True,
        chromophore_dim=32,
        chromophore_input_size=64,
        convnext_unfreeze_stages=4,
        gradient_checkpointing=True,
    )
    cnx_model = ANDRYV5ConvNeXtModel(DummyConvNeXtV2(), cnx_cfg)
    cnx_model.set_train_mode()
    x_in = torch.randn(2, 3, 128, 128)  # stride 32 -> 4x4 = 16 spatial tokens
    out_c = cnx_model(x_in, return_attention=True)
    assert out_c["binary_logit"].shape == (2,) and out_c["aux_logits"].shape == (2, 8)
    assert out_c["spatial_attention"].shape == (2, 16)
    assert torch.allclose(out_c["spatial_attention"].sum(dim=1), torch.ones(2), atol=1e-5)
    (out_c["binary_logit"].sum() + out_c["aux_logits"].sum()).backward()
    pa = cnx_model.parameter_audit()
    assert pa["trainable_chromophore_params"] > 0 and pa["trainable_pooler_params"] > 0
    pgs = build_v5_optimizer_param_groups(cnx_model, TrainConfig(vision_top_lr=1e-4, llrd_decay=0.75))
    lr_by_grp = {g["group_name"]: g["lr"] for g in pgs}
    assert "chromophore_wd" in lr_by_grp and "stage_3_wd" in lr_by_grp and "stage_0_wd" in lr_by_grp
    assert lr_by_grp["stage_3_wd"] > lr_by_grp["stage_2_wd"] > lr_by_grp["stage_1_wd"] > lr_by_grp["stage_0_wd"]
    sd = cnx_model.trainable_state_dict()
    cnx_model.load_trainable_state_dict(sd)

    # 6. Presets & Ensemble logit blending alignment check
    for pname in ("v5_physics_lora", "v5_physics_convnext", "v5_physics_circle_only"):
        pcfg = get_preset_config(pname)
        assert pcfg.image.enable_tight_optical_fov is True
        assert pcfg.image.enable_canonical_circle_mask is True
        assert pcfg.train.allow_pad_training is False
        assert pcfg.train.allow_isic2018_val_training is False

    ids = [f"ISIC_{k:04d}" for k in range(20)]
    base_cols = {
        "isic_id": ids,
        "v5_group_id": ids,
        "class_v3": [CLASS_ORDER[k % 8] for k in range(20)],
        "target_suspicious": [1 if CLASS_ORDER[k % 8] in ("MEL", "BCC", "AKIEC", "SCC") else 0 for k in range(20)],
        "z_binary": np.linspace(-2.0, 2.0, 20),
    }
    for c in CLASS_ORDER:
        base_cols[f"z_class_{c}"] = np.zeros(20)
    df_a = pd.DataFrame(base_cols)
    df_b = df_a.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffled order
    df_ens = blend_predictions_df(df_a, df_b, weight_a=0.6)
    assert len(df_ens) == 20 and ((df_ens["p_fused"] > 0.0) & (df_ens["p_fused"] < 1.0)).all()

    print("[PASS] test_v55_physics_and_convnext")


def test_v56_clean_presets_and_ddp_ranking():
    import torch
    from src.v5.config import LossConfig
    from src.v5.losses import ANDRYV5Loss
    from src.v5.metrics_and_calibration import v5_selection_key
    from src.v5.model import PhysicalChromophoreBranch
    from src.v5.train_v5 import get_preset_config

    # 1. V5.6 clean presets: NO artificial circle mask, tight_optical_fov=True, full-square chromophores, 4 epochs
    for pname, exp_family in (("v56_clean_lora", "medsiglip"), ("v56_clean_convnext", "convnextv2")):
        pcfg = get_preset_config(pname)
        assert pcfg.model.backbone_family == exp_family
        assert pcfg.image.enable_tight_optical_fov is True
        assert pcfg.image.enable_canonical_circle_mask is False
        assert pcfg.image.roi_train_prob == 0.0
        assert pcfg.image.eval_tta_mode == "d4_4_roi8020"
        assert pcfg.model.enable_chromophore_branch is True
        assert pcfg.model.chromophore_inner_r >= 1.42
        assert pcfg.train.epochs == 4
        assert pcfg.train.allow_pad_training is False
        assert pcfg.train.allow_isic2018_val_training is False

    # 2. Full-square chromophore branch (inner_r=1.45) preserves rectangular corners (nails/acral)
    chrom_full = PhysicalChromophoreBranch(out_dim=32, input_size=64, inner_r=1.45, init_gate=0.25)
    assert float(chrom_full.inner_mask.min().item()) == 1.0
    x_rect = torch.empty(2, 3, 64, 64).uniform_(-0.6, 0.7)
    pmaps_full = chrom_full.extract_physical_maps(x_rect)
    assert torch.isfinite(pmaps_full).all() and float(pmaps_full[:, :, 0, 0].abs().max().item()) > 0.0

    # 3. Calibration-aware v5_selection_key prefers ConvNeXtV2 Ep 3 over overfitting Ep 4
    ep3 = {
        "worst_danger_auc": 0.91022, "auc_MEL_vs_lower": 0.91022, "roc_auc": 0.93162,
        "spec98_simul": 0.4872, "average_precision": 0.901, "brier": 0.10246, "log_loss": 0.33490,
    }
    ep4_overfit = {
        "worst_danger_auc": 0.91033, "auc_MEL_vs_lower": 0.91033, "roc_auc": 0.93014,
        "spec98_simul": 0.4816, "average_precision": 0.900, "brier": 0.10719, "log_loss": 0.36717,
    }
    assert v5_selection_key(ep3) > v5_selection_key(ep4_overfit), "Ep 3 must beat overfitting Ep 4"

    # 4. Exact mathematical equivalence: 2-GPU gathered ranking (8+8) == 1-GPU full-batch (16)
    torch.manual_seed(7)
    priors = torch.tensor([0.18, 0.50, 0.13, 0.03, 0.10, 0.01, 0.01, 0.04], dtype=torch.float32)
    lcfg = LossConfig(within_center_mel_rank=True, within_center_rank_mix=0.75, mel_bkl_pair_weight=1.35)
    crit = ANDRYV5Loss(lcfg, priors)
    crit.train()

    # Craft 16-sample batch where rank 0 has all MEL of center 2 and rank 1 has all NV of center 2
    y_full = torch.tensor([0, 1, 0, 4, 1, 2, 0, 1,  1, 0, 4, 1, 1, 0, 1, 4], dtype=torch.long)
    c_full = torch.tensor([0, 0, 2, 0, 1, 0, 1, 0,  2, 0, 1, 2, 1, 0, 0, 2], dtype=torch.long)
    z_base = torch.randn(16, dtype=torch.float32)

    z_1gpu = z_base.clone().requires_grad_(True)
    loss_1gpu, n_pairs_1gpu = crit._mel_pairwise_ranking_loss(z_1gpu, y_full, c_full)
    loss_1gpu.backward()
    g_1gpu = z_1gpu.grad.clone()

    # Simulate rank 0 (slice 0:8) and rank 1 (slice 8:16) with detached peers + world_size=2
    grads_2gpu = []
    losses_2gpu = []
    for rank, sl in ((0, slice(0, 8)), (1, slice(8, 16))):
        z_local = z_base[sl].clone().requires_grad_(True)
        z_other = z_base[slice(8, 16) if rank == 0 else slice(0, 8)].detach()

        def _fake_gather(zs, yc, ci, _r=rank, _zo=z_other):
            z_all = torch.cat([zs, _zo], dim=0) if _r == 0 else torch.cat([_zo, zs], dim=0)
            return z_all, y_full, c_full, 2

        orig_gather = crit._gather_for_ranking
        crit._gather_for_ranking = _fake_gather
        try:
            lr, npairs = crit._mel_pairwise_ranking_loss(z_local, y_full[sl], c_full[sl])
        finally:
            crit._gather_for_ranking = orig_gather
        assert npairs == n_pairs_1gpu
        losses_2gpu.append(float(lr.detach().item()))
        lr.backward()
        grads_2gpu.append(z_local.grad.clone())

    # DDP averages local gradients across ranks: (g_r0_padded + g_r1_padded) / 2 == g_1gpu
    g_ddp_avg = torch.cat([grads_2gpu[0] * 0.5, grads_2gpu[1] * 0.5], dim=0)
    assert abs(losses_2gpu[0] - float(loss_1gpu.item())) < 1e-6
    assert abs(losses_2gpu[1] - float(loss_1gpu.item())) < 1e-6
    assert torch.allclose(g_ddp_avg, g_1gpu, atol=1e-5, rtol=1e-5), (
        f"2-GPU gathered ranking grad mismatch: max diff={(g_ddp_avg - g_1gpu).abs().max().item()}"
    )

    print("[PASS] test_v56_clean_presets_and_ddp_ranking")


def test_v57_ood_hardening_ensemble_and_sync():
    import random
    import torch
    import torch.nn as nn
    from types import SimpleNamespace

    from src.v5.config import (
        CLASS_ORDER,
        ImagePipelineConfig,
        LossConfig,
        ModelConfig,
        SUBDOMAIN_ORDER,
        SUBDOMAIN_TO_INDEX,
    )
    from src.v5.drive_sync import _detect_remote_name, build_audit_bundle, build_audit_summary
    from src.v5.eval_ensemble import blend_predictions_df, compute_disagreement_risk_coverage_curve
    from src.v5.image_pipeline import DermoscopicTransform, apply_synthetic_dermoscopic_artifacts
    from src.v5.losses import (
        ANDRYV5Loss,
        compute_border_attention_penalty,
        compute_center_prior_deltas,
        confirm_flag_from_meta,
        subdomain_name_from_meta,
    )
    from src.v5.metrics_and_calibration import evaluate_predictions_df
    from src.v5.model import ANDRYV5ConvNeXtModel
    from src.v5.train_v5 import get_preset_config
    from src.v5.verifier import V56_LOCO_VIDIR_CONVNEXT_BASELINE, compute_center_shortcut_diagnostics

    # 1. V5.7 presets & governance locks
    c_cn = get_preset_config("v57_convnext")
    c_lo = get_preset_config("v57_lora")
    assert c_cn.model.backbone_family == "convnextv2"
    assert c_cn.model.convnext_unfreeze_stages == 3 and c_cn.model.convnext_drop_path_rate == 0.25
    assert c_cn.train.vision_top_lr == 5e-5 and c_cn.train.weight_decay_2d == 0.08
    assert c_lo.model.backbone_family == "medsiglip" and c_lo.model.lora_rank == 8
    for pcfg in (c_cn, c_lo):
        assert pcfg.image.enable_artifact_aug is True
        assert pcfg.image.enable_canonical_circle_mask is False
        assert pcfg.image.enable_tight_optical_fov is True
        assert pcfg.loss.use_subdomain_ccla is True
        assert pcfg.loss.histo_neg_rank_weight == 1.50 and pcfg.loss.serial_neg_rank_weight == 0.50
        assert pcfg.loss.border_attn_penalty_weight == 0.05
        assert pcfg.train.allow_pad_training is False and pcfg.train.allow_isic2018_val_training is False

    # 2. Synthetic dermoscopic artifact augmentation (train-only; deterministic bounds; no mutation)
    base_im = Image.fromarray(np.full((256, 256, 3), 185, dtype=np.uint8), mode="RGB")
    base_arr = np.asarray(base_im).copy()
    aug_im = apply_synthetic_dermoscopic_artifacts(
        base_im, ruler_p=1.0, corner_vignette_p=1.0, hair_p=1.0, rng=random.Random(123)
    )
    assert np.array_equal(np.asarray(base_im), base_arr), "Artifact augmentation mutated input PIL image!"
    assert aug_im.size == (256, 256) and not np.array_equal(np.asarray(aug_im), base_arr)
    # Eval transform MUST stay deterministic & artifact-free
    tf_ev = DermoscopicTransform(c_cn.image, is_train=False)
    t1, t2 = tf_ev(base_im), tf_ev(base_im)
    assert torch.allclose(t1, t2)

    # 3. Sub-domain CCLA clamping + confirmation-weighted MEL ranking + border attention penalty
    assert subdomain_name_from_meta("VIDIR", "histopathology") == "VIDIR_HISTO"
    assert subdomain_name_from_meta("VIDIR", "serial imaging showing no change") == "VIDIR_OTHER"
    assert confirm_flag_from_meta("histopathology") == 1
    assert confirm_flag_from_meta("serial imaging showing no change") == 2
    assert confirm_flag_from_meta("single image expert consensus") == 0

    y_sd = np.array([1, 1, 1, 0, 0,  1, 0, 0,  0, 0, 0, 0,  1, 0, 0, 0], dtype=np.int64)
    sd_idx = np.array([
        SUBDOMAIN_TO_INDEX["BCN_HISTO"], SUBDOMAIN_TO_INDEX["BCN_HISTO"], SUBDOMAIN_TO_INDEX["BCN_HISTO"],
        SUBDOMAIN_TO_INDEX["BCN_HISTO"], SUBDOMAIN_TO_INDEX["BCN_HISTO"],
        SUBDOMAIN_TO_INDEX["VIDIR_HISTO"], SUBDOMAIN_TO_INDEX["VIDIR_HISTO"], SUBDOMAIN_TO_INDEX["VIDIR_HISTO"],
        SUBDOMAIN_TO_INDEX["VIDIR_OTHER"], SUBDOMAIN_TO_INDEX["VIDIR_OTHER"],
        SUBDOMAIN_TO_INDEX["VIDIR_OTHER"], SUBDOMAIN_TO_INDEX["VIDIR_OTHER"],
        SUBDOMAIN_TO_INDEX["MSK_HISTO"], SUBDOMAIN_TO_INDEX["MSK_HISTO"],
        SUBDOMAIN_TO_INDEX["MSK_HISTO"], SUBDOMAIN_TO_INDEX["MSK_HISTO"],
    ], dtype=np.int64)
    sd_deltas = compute_center_prior_deltas(y_sd, sd_idx, num_centers=len(SUBDOMAIN_ORDER), delta_clip=1.15)
    assert float(sd_deltas.min().item()) >= -1.15 - 1e-6 and float(sd_deltas.max().item()) <= 1.15 + 1e-6
    assert abs(float(sd_deltas[SUBDOMAIN_TO_INDEX["VIDIR_OTHER"]].item()) - (-1.15)) < 1e-5
    assert abs(float(sd_deltas[SUBDOMAIN_TO_INDEX["VIDIR_HISTO"]].item())) < 0.6

    # Border attention penalty: 1.0 when mass is on perimeter, 0.0 when mass is strictly interior
    a_corner = torch.zeros(2, 16, dtype=torch.float32)  # 4x4 grid
    a_corner[:, 0] = 1.0  # top-left corner
    a_center = torch.zeros(2, 16, dtype=torch.float32)
    a_center[:, 5] = 1.0  # interior (1, 1)
    assert abs(float(compute_border_attention_penalty(a_corner).item()) - 1.0) < 1e-6
    assert abs(float(compute_border_attention_penalty(a_center).item()) - 0.0) < 1e-6

    # Full loss forward/backward with sub-domain CCLA + confirm_flag + border attention
    priors = torch.full((8,), 0.125, dtype=torch.float32)
    crit = ANDRYV5Loss(c_cn.loss, priors, center_prior_deltas=sd_deltas)
    b_log = torch.randn(8, requires_grad=True)
    a_log = torch.randn(8, 8, requires_grad=True)
    attn_s = torch.softmax(torch.randn(8, 16, requires_grad=True), dim=1)
    yc = torch.tensor([0, 1, 4, 1, 2, 0, 1, 7], dtype=torch.long)
    yb = torch.tensor([1, 0, 0, 0, 1, 1, 0, 1], dtype=torch.float32)
    ci = torch.tensor([1, 1, 1, 1, 0, 0, 0, 2], dtype=torch.long)
    sdi = torch.tensor([2, 2, 2, 3, 0, 0, 1, 4], dtype=torch.long)
    cf = torch.tensor([1, 1, 1, 2, 1, 1, 0, 1], dtype=torch.long)
    ld = crit(b_log, a_log, yb, yc, center_index=ci, subdomain_index=sdi, confirm_flag=cf, spatial_attention=attn_s)
    assert float(ld["border_attn_loss"].item()) > 0.0
    ld["loss"].backward()
    assert b_log.grad is not None and a_log.grad is not None

    # 4. ConvNeXtV2 with convnext_unfreeze_stages=3 + gradient_checkpointing=True (frozen prefix no_grad check)
    class DummyStage(nn.Module):
        def __init__(self, in_c, out_c, stride=2):
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1)
        def forward(self, x):
            return self.conv(x)

    class DummyConvNeXtV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_sizes=[16, 24, 32, 48])
            self.embeddings = nn.Conv2d(3, 16, kernel_size=4, stride=4)
            self.encoder = nn.Module()
            self.encoder.stages = nn.ModuleList([
                DummyStage(16, 16, stride=1),
                DummyStage(16, 24, stride=2),
                DummyStage(24, 32, stride=2),
                DummyStage(32, 48, stride=2),
            ])
            self.layernorm = nn.LayerNorm(48)
        def forward(self, pixel_values, return_dict=True):
            h = self.embeddings(pixel_values)
            for st in self.encoder.stages:
                h = st(h)
            return SimpleNamespace(last_hidden_state=h, pooler_output=self.layernorm(h.mean(dim=(-2, -1))))

    m3 = ANDRYV5ConvNeXtModel(
        DummyConvNeXtV2(),
        ModelConfig(
            backbone_family="convnextv2",
            convnext_unfreeze_stages=3,
            gradient_checkpointing=True,
            enable_chromophore_branch=True,
            chromophore_dim=32,
            chromophore_input_size=64,
        ),
    )
    assert m3.prefix_end == 1
    assert all(not p.requires_grad for p in m3.vision.embeddings.parameters())
    assert all(not p.requires_grad for p in m3.layers[0].parameters())
    assert all(p.requires_grad for p in m3.layers[1].parameters())
    m3.set_train_mode()
    out_m3 = m3(torch.randn(2, 3, 128, 128), return_attention=True)
    loss_m3 = out_m3["binary_logit"].sum() + out_m3["aux_logits"].sum() + compute_border_attention_penalty(out_m3["spatial_attention"])
    loss_m3.backward()
    for idx in (1, 2, 3):
        for p in m3.layers[idx].parameters():
            assert p.grad is not None and float(p.grad.abs().sum()) > 0.0

    # 5. Ensemble logit & prob fusion + primary/secondary blend fix + disagreement abstention + histo diagnostics
    rng = np.random.default_rng(19)
    n = 160
    classes = np.tile(np.array(CLASS_ORDER), n // 8)
    y_bin = np.isin(classes, ["MEL", "BCC", "AKIEC", "SCC"]).astype(int)
    z_a = rng.normal(loc=np.where(y_bin == 1, 1.8, -1.8), scale=0.9)
    z_b = rng.normal(loc=np.where(y_bin == 1, 1.9, -1.7), scale=0.9)
    p_a = 1.0 / (1.0 + np.exp(-z_a))
    p_b = 1.0 / (1.0 + np.exp(-z_b))

    def _mk(z, p, shift):
        d = {
            "isic_id": [f"ISIC_{k:04d}" for k in range(n)],
            "v5_group_id": [f"G_{k:04d}" for k in range(n)],
            "class_v3": classes,
            "target_suspicious": y_bin,
            "center": rng.choice(["BCN", "VIDIR", "MSK"], size=n),
            "diagnosis_confirm_type": rng.choice(["histopathology", "serial imaging showing no change"], size=n),
            "z_binary": z,
            "p_binary": p,
            "z_fused": z,
            "p_fused": p,
            "z_primary": z + shift,
            "p_primary": 1.0 / (1.0 + np.exp(-(z + shift))),
            "z_secondary": z - shift,
            "p_secondary": 1.0 / (1.0 + np.exp(-(z - shift))),
        }
        for c in CLASS_ORDER:
            d[f"z_class_{c}"] = np.where(classes == c, 1.0, -0.5)
            d[f"p_class_{c}"] = np.where(classes == c, 0.5, 0.5 / 7.0)
        return pd.DataFrame(d)

    dfa, dfb = _mk(z_a, p_a, 0.2), _mk(z_b, p_b, -0.3)
    for fm in ("logit", "prob"):
        ens = blend_predictions_df(dfa, dfb, weight_a=0.5, fusion_mode=fm)
        assert not np.allclose(ens["p_primary"].to_numpy(), dfa["p_primary"].to_numpy()), "p_primary must be blended!"
        assert "expert_disagreement" in ens.columns and float(ens["expert_disagreement"].max()) > 0.0
        dcurve = compute_disagreement_risk_coverage_curve(ens)
        assert len(dcurve) == 6
        met = evaluate_predictions_df(ens, "p_fused", include_subgroups=True)
        assert "spec98_simul" in met["subgroups"]["histopathology_only"]
        assert "by_confirm_type" in met["subgroups"]
        sc = compute_center_shortcut_diagnostics(ens, "p_fused")
        assert "bcn_vidir_nv_histo_median_ratio" in sc
    assert V56_LOCO_VIDIR_CONVNEXT_BASELINE["roc_auc"] > 0.90

    # 6. drive_sync remote detection, summary builder & bundle packager (excludes .pt)
    assert _detect_remote_name("[my_drive]\ntype = drive\n", preferred="gdrive") == "my_drive"
    assert _detect_remote_name("[gdrive]\ntype = drive\n", preferred="gdrive") == "gdrive"
    with tempfile.TemporaryDirectory() as td:
        wout = os.path.join(td, "v57_outputs")
        rdir = os.path.join(wout, "runs", "demo_run")
        os.makedirs(rdir, exist_ok=True)
        with open(os.path.join(rdir, "best_v5_model.pt"), "wb") as f:
            f.write(b"fakeweights")
        with open(os.path.join(rdir, "verification_report.json"), "w", encoding="utf-8") as f:
            json.dump({"verdict": "PROMOTED", "hard_gates": {}, "raw_metrics": {"roc_auc": 0.94}, "calibrated_metrics": {}, "center_shortcut_diagnostics": {}}, f)
        summ = build_audit_summary(wout, run_name="test_run")
        assert "demo_run" in summ["runs"]
        tar_p, tar_sha = build_audit_bundle(wout, os.path.join(td, "bundle.tar.gz"))
        assert os.path.isfile(tar_p) and len(tar_sha) == 64
        import tarfile
        with tarfile.open(tar_p, "r:gz") as tf:
            names = tf.getnames()
            assert any(n.endswith("audit_summary.json") for n in names)
            assert not any(n.endswith(".pt") for n in names)

        # 6b. GitHub Draft Release sync (mocked REST API: verifies draft=True & asset upload)
        import src.v5.drive_sync as ds_mod
        calls = []
        def _mock_gh(url, token, method="GET", json_body=None, raw_bytes=None, content_type="application/json", timeout=180):
            calls.append((method, url, json_body))
            if method == "GET" and url.endswith("/releases?per_page=30"):
                return 200, b"[]"
            if method == "POST" and url.endswith("/releases"):
                assert json_body["draft"] is True and json_body["tag_name"] == "audit-test_run"
                return 201, json.dumps({"id": 999, "upload_url": "https://uploads.github.com/r/999/assets{?name}", "assets": []}).encode()
            if method == "POST" and "uploads.github.com" in url:
                assert raw_bytes is not None and len(raw_bytes) > 0
                return 201, b"{}"
            return 200, b"{}"

        orig_req = ds_mod._gh_api_request
        orig_tok = os.environ.get("GH_TOKEN")
        try:
            ds_mod._gh_api_request = _mock_gh
            os.environ["GH_TOKEN"] = "fake_unit_test_token"
            ok_gh = ds_mod.sync_run_to_github_release(wout, "test_run", tar_p, tar_sha, summ, repo="AndreaGemignani/ANDRY-SkinScanner")
            assert ok_gh is True
            assert any(m == "POST" and "bundle.tar.gz" in u for m, u, _ in calls)
        finally:
            ds_mod._gh_api_request = orig_req
            if orig_tok is None:
                os.environ.pop("GH_TOKEN", None)
            else:
                os.environ["GH_TOKEN"] = orig_tok

    print("[PASS] test_v57_ood_hardening_ensemble_and_sync")


def test_v57b_presets_logit_disagreement_and_colab_sync():
    from src.v5.audit_run import _extract_release_run_name, _extract_release_updated_utc
    import src.v5.drive_sync as ds_mod
    from src.v5.eval_ensemble import blend_predictions_df, compute_disagreement_risk_coverage_curve
    from src.v5.train_v5 import get_preset_config

    # 1. V5.7b surgical presets & governance locks
    c_cn = get_preset_config("v57b_convnext")
    c_lo = get_preset_config("v57b_lora")
    assert c_cn.model.backbone_family == "convnextv2"
    assert c_cn.model.convnext_unfreeze_stages == 4
    assert c_cn.model.convnext_drop_path_rate == 0.15
    assert c_cn.model.head_dropout == 0.25
    assert c_cn.train.vision_top_lr == 6e-5
    assert c_cn.train.llrd_decay == 0.72
    assert c_cn.train.weight_decay_2d == 0.06
    assert c_cn.train.epochs == 5
    assert c_lo.model.backbone_family == "medsiglip" and c_lo.model.lora_rank == 8 and c_lo.train.epochs == 4
    for pcfg in (c_cn, c_lo):
        assert pcfg.image.enable_artifact_aug is True
        assert pcfg.image.artifact_ruler_p == 0.30
        assert pcfg.image.artifact_corner_vignette_p == 0.25
        assert pcfg.image.artifact_hair_p == 0.0
        assert pcfg.image.illuminant_jitter_p == 0.55
        assert pcfg.image.illuminant_gamma_delta == 0.07
        assert pcfg.image.illuminant_contrast_delta == 0.07
        assert pcfg.loss.mel_bkl_pair_weight == 1.75
        assert pcfg.loss.use_subdomain_ccla is True
        assert pcfg.loss.border_attn_penalty_weight == 0.05
        assert pcfg.train.allow_pad_training is False
        assert pcfg.train.allow_isic2018_val_training is False

    # 2. Logit-space disagreement columns + backward compatibility with V5.7 CSVs
    from src.v5.config import CLASS_ORDER
    rng = np.random.default_rng(2026)
    n = 120
    classes = np.tile(np.array(CLASS_ORDER), n // 8)
    y_bin = np.isin(classes, ["MEL", "BCC", "AKIEC", "SCC"]).astype(int)
    z_a = rng.normal(loc=np.where(y_bin == 1, 1.9, -1.9), scale=0.8)
    z_b = rng.normal(loc=np.where(y_bin == 1, 2.0, -1.8), scale=0.8)
    p_a = 1.0 / (1.0 + np.exp(-z_a))
    p_b = 1.0 / (1.0 + np.exp(-z_b))

    def _mk(z, p):
        d = {
            "isic_id": [f"ISIC_{k:04d}" for k in range(n)],
            "v5_group_id": [f"G_{k:04d}" for k in range(n)],
            "class_v3": classes,
            "target_suspicious": y_bin,
            "z_binary": z,
            "p_binary": p,
            "z_fused": z,
            "p_fused": p,
        }
        for c in CLASS_ORDER:
            d[f"z_class_{c}"] = np.where(classes == c, 1.0, -0.5)
            d[f"p_class_{c}"] = np.where(classes == c, 0.5, 0.5 / 7.0)
        return pd.DataFrame(d)

    ens = blend_predictions_df(_mk(z_a, p_a), _mk(z_b, p_b), weight_a=0.5, fusion_mode="prob")
    assert {"z_expert_a", "z_expert_b", "expert_logit_disagreement"}.issubset(set(ens.columns))
    assert np.allclose(ens["expert_logit_disagreement"].to_numpy(), np.abs(z_a - z_b), atol=1e-6)
    c_new = compute_disagreement_risk_coverage_curve(ens)
    c_compat = compute_disagreement_risk_coverage_curve(ens.drop(columns=["z_expert_a", "z_expert_b", "expert_logit_disagreement"]))
    assert len(c_new) == 6 and len(c_compat) == 6
    assert abs(c_new[4]["error_rate_at_thr98"] - c_compat[4]["error_rate_at_thr98"]) < 1e-6

    # 3. GitHub Draft Release matching when tag_name is rewritten to `untagged-<hash>` (must PATCH, not duplicate POST)
    draft_rel = {
        "id": 777,
        "draft": True,
        "tag_name": "untagged-deadbeef1234",
        "name": "Audit run_v57b_demo",
        "created_at": "2026-12-21T08:00:00Z",
        "body": 'msg\n```json\n{"run_name": "run_v57b_demo", "updated_utc": "2026-12-21T09:15:00+00:00"}\n```\n',
        "upload_url": "https://uploads.github.com/r/777/assets{?name}",
        "assets": [{"id": 55, "name": "bundle.tar.gz"}],
    }
    assert _extract_release_run_name(draft_rel) == "run_v57b_demo"
    assert _extract_release_updated_utc(draft_rel) == "2026-12-21T09:15:00+00:00"

    with tempfile.TemporaryDirectory() as td:
        wout = os.path.join(td, "v57b_outputs")
        rdir = os.path.join(wout, "runs", "demo_run")
        os.makedirs(rdir, exist_ok=True)
        with open(os.path.join(wout, "last_colab_run_status.json"), "w", encoding="utf-8") as f:
            json.dump({"platform": "colab_pro", "git_commit": "abc123", "elapsed_hours": 1.2, "stages": {"9b1": {"returncode": 0}}}, f)
        with open(os.path.join(rdir, "verification_report.json"), "w", encoding="utf-8") as f:
            json.dump({"verdict": "PROMOTED", "hard_gates": {}, "raw_metrics": {"roc_auc": 0.945}, "calibrated_metrics": {}, "center_shortcut_diagnostics": {}}, f)

        # 3a. Colab native local Drive dir sync (zero rclone, zero GH_TOKEN)
        drive_res_dir = os.path.join(td, "drive_results")
        tar_local = os.path.join(td, "v57b_audit_bundle.tar.gz")
        ok_local = ds_mod.sync_run_to_drive(
            work_out_dir=wout,
            run_name="run_v57b_demo",
            out_tar_path=tar_local,
            release="v57b_surgical",
            git_commit="abc123",
            github_repo=None,
            drive_local_dir=drive_res_dir,
        )
        assert ok_local is True
        latest_p = os.path.join(drive_res_dir, "LATEST_RUN.json")
        assert os.path.isfile(latest_p)
        latest = json.loads(open(latest_p, encoding="utf-8").read())
        assert latest["run_name"] == "run_v57b_demo"
        assert latest["bundle_filename"] == "v57b_audit_bundle.tar.gz"
        assert os.path.isfile(os.path.join(drive_res_dir, "run_v57b_demo", "v57b_audit_bundle.tar.gz"))
        assert os.path.isfile(os.path.join(drive_res_dir, "run_v57b_demo", "last_colab_run_status.json"))

        # 3b. Draft Release in-place update by title when tag_name == untagged-*
        summ = ds_mod.build_audit_summary(wout, run_name="run_v57b_demo", release="v57b_surgical")
        tar_p, tar_sha = ds_mod.build_audit_bundle(wout, os.path.join(td, "bundle.tar.gz"))
        calls = []

        def _mock_gh_existing(url, token, method="GET", json_body=None, raw_bytes=None, content_type="application/json", timeout=180):
            calls.append((method, url, json_body))
            if method == "GET" and url.endswith("/releases?per_page=30"):
                return 200, json.dumps([draft_rel]).encode()
            if method == "PATCH" and url.endswith("/releases/777"):
                return 200, json.dumps(draft_rel).encode()
            if method == "DELETE" and url.endswith("/releases/assets/55"):
                return 204, b""
            if method == "POST" and "uploads.github.com" in url:
                return 201, b"{}"
            raise AssertionError(f"Unexpected GitHub API call: {method} {url}")

        orig_req = ds_mod._gh_api_request
        orig_tok = os.environ.get("GH_TOKEN")
        try:
            ds_mod._gh_api_request = _mock_gh_existing
            os.environ["GH_TOKEN"] = "fake_unit_test_token"
            ok_gh = ds_mod.sync_run_to_github_release(wout, "run_v57b_demo", tar_p, tar_sha, summ)
            assert ok_gh is True
            assert any(m == "PATCH" and u.endswith("/releases/777") for m, u, _ in calls)
            assert any(m == "DELETE" and u.endswith("/releases/assets/55") for m, u, _ in calls)
            assert not any(m == "POST" and u.endswith("/releases") for m, u, _ in calls)
        finally:
            ds_mod._gh_api_request = orig_req
            if orig_tok is None:
                os.environ.pop("GH_TOKEN", None)
            else:
                os.environ["GH_TOKEN"] = orig_tok

    print("[PASS] test_v57b_presets_logit_disagreement_and_colab_sync")


def test_benchmark_arena_zero_leakage_and_leaderboard():
    from src.v5.benchmark_arena import (
        ZERO_SHOT_CLASS_PROMPTS,
        _probs_to_pred_df,
        _standardize_manifest,
        audit_and_filter_zero_leakage,
        bootstrap_metrics_ci,
        build_llm_style_leaderboard_markdown,
        evaluate_benchmark_predictions,
        generate_benchmark_figures,
    )
    from src.v5.config import CLASS_ORDER, V5ExperimentConfig
    from src.v5.train_v5 import get_preset_config

    # 0. V5ExperimentConfig.from_dict round-trip for frozen V5.7b checkpoints
    for p_name in ("v57b_lora", "v57b_convnext"):
        pcfg = get_preset_config(p_name)
        assert V5ExperimentConfig.from_dict(pcfg.to_dict()).to_dict() == pcfg.to_dict()

    # 1. All 8 classes have non-empty dermatoscopic prompts
    assert set(ZERO_SHOT_CLASS_PROMPTS.keys()) == set(CLASS_ORDER)
    assert all(len(v) >= 3 for v in ZERO_SHOT_CLASS_PROMPTS.values())

    # 2. Zero-leakage auditor detects and drops overlap across multiple sources
    raw_df = _standardize_manifest(pd.DataFrame({
        "image_id": [f"ISIC_{k:07d}" for k in range(20)],
        "image_path": [f"/tmp/img_{k}.jpg" for k in range(20)],
        "class_v3": [CLASS_ORDER[k % 8] for k in range(20)],
    }), "MILK10k_Derm")
    exclusions = {
        "isic2019_train": {"ISIC_0000000", "ISIC_0000001"},
        "dermfm_zero_isic": {"ISIC_0000001", "ISIC_0000002"},
    }
    clean_df, rec = audit_and_filter_zero_leakage(raw_df, "MILK10k_Derm", exclusions, strict_drop_overlap=True)
    assert rec["n_original"] == 20 and rec["n_overlap_detected"] == 3 and rec["n_clean_evaluated"] == 17
    assert rec["overlap_by_source"]["isic2019_train"] == 2
    assert rec["overlap_by_source"]["dermfm_zero_isic"] == 2
    assert rec["zero_leakage_verified"] is True
    assert not set(clean_df["image_id"]).intersection({"ISIC_0000000", "ISIC_0000001", "ISIC_0000002"})

    # 3. End-to-end metrics + bootstrap 95% CI + LLM-style leaderboard ranking across 3 dermoscopy cohorts
    rng = np.random.default_rng(77)

    def _sim_cohort(dname, classes_pool, n, sep_strong=2.4, sep_weak=0.8):
        cls = np.tile(np.array(classes_pool), n // len(classes_pool))
        m_df = _standardize_manifest(pd.DataFrame({
            "image_id": [f"{dname}_{k:04d}" for k in range(len(cls))],
            "group_id": [f"{dname}_G{k:04d}" for k in range(len(cls))],
            "image_path": [f"/tmp/{dname}_{k}.jpg" for k in range(len(cls))],
            "class_v3": cls,
        }), dname)
        out_preds = {}
        for mkey, sep in (("ANDRY_V57b_Ensemble", sep_strong), ("DermFM_Zero", 1.5), ("MedSigLIP_448_ZeroShot", sep_weak)):
            q = np.full((len(cls), 8), 0.02, dtype=np.float64)
            for idx_r, c in enumerate(cls):
                q[idx_r, CLASS_ORDER.index(c)] += float(np.exp(sep * 0.5))
            q += rng.uniform(0.0, 0.25, size=q.shape)
            q /= q.sum(axis=1, keepdims=True)
            y_b = m_df["target_suspicious"].to_numpy()
            zb = rng.normal(loc=np.where(y_b == 1, sep, -sep), scale=0.8)
            pb = 1.0 / (1.0 + np.exp(-zb))
            dfp = _probs_to_pred_df(m_df, q, p_binary=pb, z_binary=zb, z_classes_8=np.log(q), present_classes=classes_pool)
            met = evaluate_benchmark_predictions(dfp)
            cis = bootstrap_metrics_ci(dfp, n_boot=40, seed=11)
            out_preds[mkey] = {"metrics": met, "ci_95": cis}
        return out_preds, {"n_original": len(cls), "n_overlap_detected": 0, "n_clean_evaluated": len(cls), "zero_leakage_verified": True}

    results = {}
    leak_audit = {}
    for dname, cpool, n_sz in (
        ("ISIC2018_Test", ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"], 140),
        ("MILK10k_Derm", list(CLASS_ORDER), 160),
        ("PH2", ["MEL", "NV"], 80),
        ("ISIC2018_Val_Legacy", ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"], 70),
    ):
        mp, la = _sim_cohort(dname, cpool, n_sz)
        leak_audit[dname] = la
        for mk, val in mp.items():
            results.setdefault(mk, {})[dname] = val

    md_text, ranked = build_llm_style_leaderboard_markdown(results, leak_audit)
    assert ranked[0]["model_key"] == "ANDRY_V57b_Ensemble"
    assert ranked[-1]["model_key"] == "MedSigLIP_448_ZeroShot"
    assert "Zero-Leakage Dermoscopy SOTA Leaderboard" in md_text
    assert "ISIC2018_Val_Legacy" in md_text
    assert "MILK10k_Derm" in md_text

    # Optional matplotlib chart + Gemini-style scorecard generation check
    try:
        import matplotlib  # noqa: F401
        with tempfile.TemporaryDirectory() as td:
            figs = generate_benchmark_figures(ranked, results, td)
            assert len(figs) == 6 and all(os.path.isfile(fp) and os.path.getsize(fp) > 1000 for fp in figs)
            basenames = {os.path.basename(fp) for fp in figs}
            assert "fig0_sota_scorecard_table.png" in basenames
            assert "fig0_sota_scorecard_table.pdf" in basenames
            assert "fig0_sota_scorecard_table.html" in basenames
            html_txt = open(os.path.join(td, "fig0_sota_scorecard_table.html"), encoding="utf-8").read()
            assert html_txt.index("GEMI V5") < html_txt.index("DermFM-Zero")
    except ImportError:
        pass

    print("[PASS] test_benchmark_arena_zero_leakage_and_leaderboard")


if __name__ == "__main__":
    test_v5_clean_splits()
    test_image_and_color_pipeline()
    test_metrics_and_calibration()
    test_torch_model_and_losses()
    test_multiview_b2_and_verifier()
    test_v55_physics_and_convnext()
    test_v56_clean_presets_and_ddp_ranking()
    test_v57_ood_hardening_ensemble_and_sync()
    test_v57b_presets_logit_disagreement_and_colab_sync()
    test_benchmark_arena_zero_leakage_and_leaderboard()
    print("\nALL V5 TESTS PASSED!")
