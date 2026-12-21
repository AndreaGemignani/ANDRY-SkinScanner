#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5.7 — Zero-Friction Remote Audit CLI (Stdlib + optional PIL).

Research only. Not clinically validated. Not a medical device.

One-command inspection of any Kaggle run uploaded to Google Drive `skinscanner/results/`:
  python3 -m src.v5.audit_run --latest
  python3 -m src.v5.audit_run --run-name run_v57_20261221
  python3 -m src.v5.audit_run --local-tar /tmp/v57_audit_bundle.tar.gz

Automatically:
  1. Fetches `LATEST_RUN.json` & audit bundle from Drive via `gdrive readonly` (verifying SHA-256).
  2. Unpacks into `/tmp/skinscanner_audit/<run_name>/`.
  3. Prints full mechanistic audit:
     - Per-run headline metrics (AUC, MEL/BCC/AKIEC/SCC, Sp95S/Sp98S, Cal NLL/Brier/ECE, SHA256)
     - Epoch trajectory & overfitting check
     - Histopathology-only vs serial-imaging breakdown (MoleMax shortcut check)
     - Per-class 98%-sensitivity bottleneck
     - Cross-model FN MEL overlap (CNN vs ViT diversity)
     - Ensemble logit vs prob-space comparison + disagreement abstention curve
  4. Crops readable high-res slices (rows 1-6 & 16-21) of every 30-case visual attention audit PNG.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import tarfile
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

DRIVE_RESULTS_FOLDER_ID = "1LbBbTvLxWT0M44BS2U7IGsoMC4pPvTlc"
DANGER_CLASSES = ("MEL", "BCC", "AKIEC", "SCC")
LOWER_CLASSES = ("NV", "BKL", "DF", "VASC")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gdrive_ls(folder_id: str) -> List[Dict[str, str]]:
    out = subprocess.check_output(["gdrive", "readonly", "ls", folder_id], text=True)
    items: List[Dict[str, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("ID") or line.startswith("---"):
            continue
        parts = re.split(r"\s{2,}", line)
        if len(parts) >= 3:
            items.append({"id": parts[0], "name": parts[1], "type": parts[2]})
    return items


def gdrive_download(file_id: str, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subprocess.run(["gdrive", "readonly", "download", file_id, "--out", out_path], check=True)
    return out_path


def fetch_bundle_from_drive(
    folder_id: str,
    run_name: Optional[str],
    work_root: pathlib.Path,
) -> Tuple[pathlib.Path, Optional[Dict[str, Any]]]:
    entries = gdrive_ls(folder_id)
    by_name = {e["name"]: e for e in entries}
    latest_meta: Optional[Dict[str, Any]] = None

    if run_name is None:
        if "LATEST_RUN.json" in by_name:
            lp = work_root / "LATEST_RUN.json"
            gdrive_download(by_name["LATEST_RUN.json"]["id"], str(lp))
            latest_meta = json.loads(lp.read_text(encoding="utf-8"))
            run_name = str(latest_meta["run_name"])
            print(f"[DRIVE] LATEST_RUN.json -> run_name={run_name} | commit={latest_meta.get('git_commit')} | updated={latest_meta.get('updated_utc')}")
        else:
            # Fallback: pick lexicographically latest folder or tar.gz
            folders = sorted([e for e in entries if e["type"] == "folder"], key=lambda e: e["name"])
            tars = sorted([e for e in entries if e["name"].endswith(".tar.gz")], key=lambda e: e["name"])
            if folders:
                run_name = folders[-1]["name"]
            elif tars:
                tar_entry = tars[-1]
                run_dir = work_root / pathlib.Path(tar_entry["name"]).stem.replace(".tar", "")
                tar_local = run_dir / tar_entry["name"]
                gdrive_download(tar_entry["id"], str(tar_local))
                return tar_local, None
            else:
                raise FileNotFoundError(f"No runs or bundles found in Drive folder {folder_id}")

    if run_name not in by_name:
        raise FileNotFoundError(f"Run '{run_name}' not found in Drive results folder. Available: {sorted(by_name.keys())}")

    entry = by_name[run_name]
    run_dir = work_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if entry["type"] == "folder":
        sub = gdrive_ls(entry["id"])
        tar_candidates = [e for e in sub if e["name"].endswith(".tar.gz")]
        if not tar_candidates:
            raise FileNotFoundError(f"No .tar.gz bundle inside Drive folder {run_name}")
        preferred = latest_meta.get("bundle_filename") if latest_meta else None
        chosen = next((e for e in tar_candidates if e["name"] == preferred), tar_candidates[-1])
        tar_local = run_dir / chosen["name"]
        gdrive_download(chosen["id"], str(tar_local))
        if latest_meta and latest_meta.get("bundle_sha256"):
            got = sha256_file(str(tar_local))
            exp = str(latest_meta["bundle_sha256"])
            assert got == exp, f"Bundle SHA-256 mismatch! got={got} expected={exp}"
            print(f"[VERIFIED] Bundle SHA-256 matched: {got[:16]}...")
        return tar_local, latest_meta
    else:
        tar_local = run_dir / entry["name"]
        gdrive_download(entry["id"], str(tar_local))
        return tar_local, latest_meta


def per_class_thr98(rows: List[Dict[str, str]], prob_col: str = "p_fused") -> Dict[str, Tuple[int, int, float, float]]:
    lowers = [float(r[prob_col]) for r in rows if int(float(r["target_suspicious"])) == 0]
    out: Dict[str, Tuple[int, int, float, float]] = {}
    for cls in DANGER_CLASSES:
        sc = sorted([float(r[prob_col]) for r in rows if r["class_v3"] == cls])
        if not sc or not lowers:
            continue
        mm = int(math.floor(0.02 * len(sc) + 1e-12))
        thr = sc[min(mm, len(sc) - 1)]
        spec = sum(1 for x in lowers if x < thr) / len(lowers)
        out[cls] = (len(sc), mm, thr, spec)
    return out


def crop_visual_audits(runs_dir: pathlib.Path, crops_dir: pathlib.Path) -> List[str]:
    saved: List[str] = []
    try:
        from PIL import Image
    except ImportError:
        return saved
    crops_dir.mkdir(parents=True, exist_ok=True)
    for rdir in sorted(runs_dir.iterdir()):
        png = rdir / "visual_attention_audit_30cases.png"
        if not png.is_file():
            continue
        im = Image.open(png)
        w, h = im.size
        row_h = h / 30.0
        p1 = crops_dir / f"{rdir.name}__rows1_6.png"
        p2 = crops_dir / f"{rdir.name}__rows16_21.png"
        im.crop((0, 0, w, int(row_h * 6))).save(p1)
        im.crop((0, int(row_h * 15), w, int(row_h * 21))).save(p2)
        saved.extend([str(p1), str(p2)])
    return saved


def audit_unpacked_dir(root_dir: pathlib.Path) -> None:
    # Locate runs directory (e.g. root_dir/v57_outputs/runs or root_dir/runs)
    runs_dirs = list(root_dir.glob("**/runs"))
    if not runs_dirs:
        raise FileNotFoundError(f"Could not locate 'runs/' inside {root_dir}")
    runs_dir = runs_dirs[0]
    work_out = runs_dir.parent

    status_p = None
    for cand_fn in ("last_colab_run_status.json", "last_kaggle_run_status.json"):
        p_cand = work_out / cand_fn
        if p_cand.is_file():
            status_p = p_cand
            break
    if status_p is not None:
        st = json.loads(status_p.read_text(encoding="utf-8"))
        print(
            f"\n=== RUN STATUS ({status_p.name}) ===\n"
            f"platform={st.get('platform', 'unknown')} | release={st.get('release')} | commit={st.get('git_commit')} | "
            f"gpu={st.get('n_gpus', 1)}x {st.get('gpu')} | elapsed={st.get('elapsed_hours')}h | error={st.get('error')}"
        )
        for sname, sinfo in st.get("stages", {}).items():
            print(f"  stage {sname:35s}: rc={sinfo.get('returncode')} ({sinfo.get('elapsed_sec')}s)")

    print("\n=== SINGLE MODEL & ENSEMBLE SUMMARY ===")
    hdr = f"{'Run':48s} | {'Verdict':8s} | {'AUC':7s} | {'MEL':7s} | {'Sp95S':6s} | {'Sp98S':6s} | {'CalNLL':6s} | {'ECE':6s} | {'HistoMEL':8s} | {'HistoSp98':9s}"
    print(hdr)
    print("-" * len(hdr))

    missed_mels_by_run: Dict[str, set] = {}

    for rdir in sorted(runs_dir.iterdir()):
        if not rdir.is_dir():
            continue
        vr_p = rdir / "verification_report.json"
        er_p = rdir / "ensemble_verification_report.json"
        if vr_p.is_file():
            vr = json.loads(vr_p.read_text(encoding="utf-8"))
            rm = vr["raw_metrics"]
            cm = vr["calibrated_metrics"]
            hp = rm.get("subgroups", {}).get("histopathology_only", {})
            hp_mel = hp.get("auc_MEL", float("nan"))
            hp_s98 = hp.get("spec98_simul", float("nan"))
            print(
                f"{rdir.name[:48]:48s} | {vr['verdict']:8s} | {rm['roc_auc']:7.5f} | {rm['auc_MEL_vs_lower']:7.5f} | "
                f"{rm['spec95_simul']*100:5.2f}% | {rm['spec98_simul']*100:5.2f}% | {cm['log_loss']:6.4f} | "
                f"{cm['ece_15_bins']:6.4f} | {hp_mel:8.5f} | {hp_s98*100 if math.isfinite(hp_s98) else float('nan'):8.2f}%"
            )

            # Epoch history check
            eh_p = rdir / "epoch_history.csv"
            if eh_p.is_file():
                with open(eh_p, newline="") as f:
                    eh = list(csv.DictReader(f))
                ep_str = " -> ".join(
                    f"Ep{r['epoch']}(MEL={float(r['val_auc_MEL']):.4f},NLL={float(r['val_nll']):.4f},Sp98={float(r['val_spec98_sim'])*100:.1f}%)"
                    for r in eh
                )
                print(f"    epochs: {ep_str}")

            # Confirm-type & per-class 98% bottleneck from prediction CSV
            pred_csvs = sorted(rdir.glob("best_val_predictions_*.csv"))
            tta_csv = next((p for p in pred_csvs if "1view" not in p.name), pred_csvs[0] if pred_csvs else None)
            if tta_csv is not None:
                with open(tta_csv, newline="") as f:
                    rows = list(csv.DictReader(f))
                pct = per_class_thr98(rows)
                bn_str = " | ".join(f"{c}={v[3]*100:.1f}%" for c, v in pct.items())
                print(f"    per-class Spec@98%: {bn_str}")
                thr98 = rm["thr98_simul"]
                missed_mels_by_run[rdir.name] = {
                    r["isic_id"] for r in rows if r["class_v3"] == "MEL" and float(r["p_fused"]) < thr98
                }
                # Histo-only BCN/VIDIR NV ratio + serial imaging check
                by_ct = rm.get("subgroups", {}).get("by_confirm_type", {})
                if by_ct:
                    ct_str = " | ".join(
                        f"{k[:16]}:nv_med={v['nv_median_score']:.4f},tn98={v['lower_tn_rate_at_thr98']*100:.1f}%"
                        for k, v in sorted(by_ct.items())
                        if math.isfinite(v.get("nv_median_score", float("nan")))
                    )
                    print(f"    confirm_type: {ct_str}")
                sc = vr.get("center_shortcut_diagnostics", {})
                print(
                    f"    BCN/VIDIR NV ratio: all={sc.get('bcn_vidir_nv_median_ratio', float('nan')):.2f}x | "
                    f"histo_only={sc.get('bcn_vidir_nv_histo_median_ratio', float('nan')):.2f}x"
                )
        elif er_p.is_file():
            er = json.loads(er_p.read_text(encoding="utf-8"))
            bvr = er["best_verification_report"]
            rm = bvr["raw_metrics"]
            cm = bvr["calibrated_metrics"]
            hp = rm.get("subgroups", {}).get("histopathology_only", {})
            hp_mel = hp.get("auc_MEL", float("nan"))
            hp_s98 = hp.get("spec98_simul", float("nan"))
            tag = f"{rdir.name[:36]}[{er.get('best_fusion_mode','logit')}:{er.get('best_weight_a',0):.2f}]"
            print(
                f"{tag[:48]:48s} | {bvr['verdict']:8s} | {rm['roc_auc']:7.5f} | {rm['auc_MEL_vs_lower']:7.5f} | "
                f"{rm['spec95_simul']*100:5.2f}% | {rm['spec98_simul']*100:5.2f}% | {cm['log_loss']:6.4f} | "
                f"{cm['ece_15_bins']:6.4f} | {hp_mel:8.5f} | {hp_s98*100 if math.isfinite(hp_s98) else float('nan'):8.2f}%"
            )
            ba = er.get("bootstrap_vs_expert_a", {}).get("delta_auc_MEL", {})
            bb = er.get("bootstrap_vs_expert_b", {}).get("delta_auc_MEL", {})
            print(
                f"    corr={er.get('logit_correlation', float('nan')):.4f} | "
                f"dMEL vs A={ba.get('mean', float('nan')):+.5f} (P>0={ba.get('prob_gt_0', float('nan')):.3f}) | "
                f"vs B={bb.get('mean', float('nan')):+.5f} (P>0={bb.get('prob_gt_0', float('nan')):.3f})"
            )
            for fm, fm_info in er.get("best_by_fusion_mode", {}).items():
                print(
                    f"    fusion[{fm:5s}] best w_A={fm_info['weight_a']:.2f}: "
                    f"AUC={fm_info['roc_auc']:.5f} MEL={fm_info['auc_MEL_vs_lower']:.5f} "
                    f"Sp95S={fm_info['spec95_simul']*100:.2f}% Sp98S={fm_info['spec98_simul']*100:.2f}% NLL={fm_info['log_loss']:.4f}"
                )
            for label, key in (("boundary_abstention", "risk_coverage_curve"), ("disagreement_abstention", "disagreement_risk_coverage_curve")):
                curve = bvr.get(key) or []
                c80 = next((c for c in curve if abs(c["coverage"] - 0.80) < 1e-6), None)
                c70 = next((c for c in curve if abs(c["coverage"] - 0.70) < 1e-6), None)
                if c80 and c70:
                    print(
                        f"    {label:23s}: cov80 MEL_miss={c80['mel_miss_rate_at_thr98']*100:.2f}% | "
                        f"cov70 MEL_miss={c70['mel_miss_rate_at_thr98']*100:.2f}%"
                    )

    # Missed MEL overlap across runs sharing the same split
    names = sorted(missed_mels_by_run.keys())
    if len(names) >= 2:
        print("\n=== MISSED MEL OVERLAP (at thr98_simul) ===")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                s1, s2 = missed_mels_by_run[names[i]], missed_mels_by_run[names[j]]
                shared = s1 & s2
                if shared or (names[i].split("__")[1:2] == names[j].split("__")[1:2]):
                    print(f"  {names[i]} ({len(s1)}) vs {names[j]} ({len(s2)}) -> shared={len(shared)} {sorted(shared)[:8]}")

    crops = crop_visual_audits(runs_dir, work_out / "visual_crops")
    if crops:
        print(f"\n=== VISUAL ATTENTION CROPS READY ({len(crops)} files) ===")
        for c in crops:
            print(f"  {c}")


DEFAULT_GITHUB_REPO = "AndreaGemignani/ANDRY-SkinScanner"


def _parse_release_body_meta(rel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    body = str(rel.get("body") or "")
    m = re.search(r"```json\s*(\{.*?\})\s*```", body, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None


def _extract_release_run_name(rel: Dict[str, Any]) -> Optional[str]:
    """
    Extracts the canonical run_name from a GitHub Release or Draft Release.
    GitHub rewrites Draft Release `tag_name` to `untagged-<hash>`, so we inspect:
      1) `name` starting with `Audit `
      2) `tag_name` starting with `audit-`
      3) embedded JSON metadata block `run_name`
    """
    name = str(rel.get("name") or "").strip()
    if name.startswith("Audit ") and len(name) > len("Audit "):
        return name[len("Audit "):].strip()
    tag = str(rel.get("tag_name") or "").strip()
    if tag.startswith("audit-") and len(tag) > len("audit-"):
        return tag[len("audit-"):].strip()
    meta = _parse_release_body_meta(rel)
    if meta and meta.get("run_name"):
        return str(meta["run_name"]).strip()
    return None


def _extract_release_updated_utc(rel: Dict[str, Any]) -> str:
    meta = _parse_release_body_meta(rel)
    if meta and meta.get("updated_utc"):
        return str(meta["updated_utc"])
    return str(rel.get("published_at") or rel.get("created_at") or "")


def _parse_iso_ts(ts: Optional[str]) -> float:
    if not ts:
        return -1.0
    import datetime as _dt

    try:
        s = str(ts).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return _dt.datetime.fromisoformat(s).timestamp()
    except Exception:
        return -1.0


def _list_github_audit_releases(repo: str) -> List[Dict[str, Any]]:
    raw = subprocess.check_output(["gh", "api", f"repos/{repo}/releases?per_page=30"], text=True)
    releases = json.loads(raw)
    out: List[Dict[str, Any]] = []
    for r in releases:
        rname = _extract_release_run_name(r)
        if not rname:
            continue
        has_tar = any(str(a.get("name", "")).endswith(".tar.gz") for a in r.get("assets", []))
        if not has_tar:
            continue
        out.append(r)
    out.sort(key=lambda r: (_parse_iso_ts(_extract_release_updated_utc(r)), int(r.get("id", 0))), reverse=True)
    return out


def fetch_bundle_from_github(
    repo: str,
    run_name: Optional[str],
    work_root: pathlib.Path,
) -> Tuple[pathlib.Path, Optional[Dict[str, Any]]]:
    """Fetches the latest (or named) `Audit <run_name>` / `audit-*` GitHub Draft/Published Release bundle via `gh api`."""
    audit_rels = _list_github_audit_releases(repo)
    if not audit_rels:
        raise FileNotFoundError(f"No audit releases with .tar.gz assets found in GitHub repo {repo}")

    if run_name is not None:
        clean_req = run_name[len("audit-"):] if run_name.startswith("audit-") else run_name
        chosen_rel = next((r for r in audit_rels if _extract_release_run_name(r) == clean_req), None)
        if chosen_rel is None:
            avail = [_extract_release_run_name(r) for r in audit_rels]
            raise FileNotFoundError(
                f"GitHub audit release '{clean_req}' not found. Available: {avail}"
            )
    else:
        chosen_rel = audit_rels[0]

    rname = _extract_release_run_name(chosen_rel) or str(chosen_rel.get("tag_name", "unknown"))
    assets = chosen_rel.get("assets", [])
    tar_asset = next((a for a in assets if str(a.get("name", "")).endswith(".tar.gz")), None)
    if tar_asset is None:
        raise FileNotFoundError(f"No .tar.gz asset attached to GitHub release '{rname}'")

    run_dir = work_root / rname
    run_dir.mkdir(parents=True, exist_ok=True)
    tar_local = run_dir / str(tar_asset["name"])

    print(
        f"[GITHUB] Release '{chosen_rel.get('name') or chosen_rel.get('tag_name')}' "
        f"(id={chosen_rel.get('id')}, draft={chosen_rel.get('draft')}, updated={_extract_release_updated_utc(chosen_rel)}) "
        f"-> downloading {tar_asset['name']} ({int(tar_asset.get('size', 0))/1024**2:.2f} MiB)..."
    )
    with open(tar_local, "wb") as out_f:
        subprocess.run(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/octet-stream",
                f"repos/{repo}/releases/assets/{tar_asset['id']}",
            ],
            stdout=out_f,
            check=True,
        )

    # Verify SHA-256 if embedded in release body JSON block
    meta = _parse_release_body_meta(chosen_rel)
    if meta:
        try:
            exp_sha = meta.get("bundle_sha256")
            if exp_sha:
                got_sha = sha256_file(str(tar_local))
                assert got_sha == exp_sha, f"GitHub bundle SHA-256 mismatch! got={got_sha} exp={exp_sha}"
                print(f"[VERIFIED] GitHub bundle SHA-256 matched: {got_sha[:16]}...")
        except Exception as exc:
            print(f"[WARN] Could not verify release body metadata: {exc}")
    return tar_local, meta


def _choose_freshest_backend(
    repo: str,
    folder_id: str,
    work_root: pathlib.Path,
) -> str:
    """Compares timestamps of latest GitHub Draft Release vs Drive LATEST_RUN.json and returns 'github' or 'drive'."""
    gh_ts = -1.0
    gh_name = None
    try:
        rels = _list_github_audit_releases(repo)
        if rels:
            gh_ts = _parse_iso_ts(_extract_release_updated_utc(rels[0]))
            gh_name = _extract_release_run_name(rels[0])
    except Exception:
        pass

    dr_ts = -1.0
    dr_name = None
    try:
        entries = gdrive_ls(folder_id)
        by_name = {e["name"]: e for e in entries}
        if "LATEST_RUN.json" in by_name:
            lp = work_root / "LATEST_RUN_peek.json"
            gdrive_download(by_name["LATEST_RUN.json"]["id"], str(lp))
            meta = json.loads(lp.read_text(encoding="utf-8"))
            dr_ts = _parse_iso_ts(meta.get("updated_utc"))
            dr_name = str(meta.get("run_name") or "")
    except Exception:
        pass

    if dr_ts > gh_ts and dr_ts > 0:
        print(f"[AUTO] Drive LATEST_RUN ({dr_name}) is newer than GitHub ({gh_name}) -> using Drive.")
        return "drive"
    if gh_ts >= dr_ts and gh_ts > 0:
        print(f"[AUTO] GitHub Draft Release ({gh_name}) is newest (Drive={dr_name}) -> using GitHub.")
        return "github"
    return "drive" if dr_name else "github"


def main():
    p = argparse.ArgumentParser(description="ANDRY V5.7b One-Command Remote Audit CLI (GitHub Releases + Google Drive)")
    p.add_argument("--latest", action="store_true", help="Fetch latest run automatically")
    p.add_argument("--source", default="auto", choices=["auto", "github", "drive"],
                   help="Remote backend to inspect (auto compares Drive LATEST_RUN.json vs GitHub Draft Release timestamps)")
    p.add_argument("--run-name", default=None, help="Specific run name (e.g. run_v57b_20261221_1200)")
    p.add_argument("--local-tar", default=None, help="Inspect an already-downloaded local .tar.gz bundle")
    p.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO)
    p.add_argument("--folder-id", default=DRIVE_RESULTS_FOLDER_ID)
    p.add_argument("--work-root", default="/tmp/skinscanner_audit")
    args = p.parse_args()

    work_root = pathlib.Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    req_name = None if (args.latest or not args.run_name) else args.run_name

    if args.local_tar:
        tar_path = pathlib.Path(args.local_tar)
        unpack_dir = work_root / tar_path.stem.replace(".tar", "")
    elif args.source == "github":
        tar_path, _ = fetch_bundle_from_github(args.github_repo, req_name, work_root)
        unpack_dir = tar_path.parent / "unpacked"
    elif args.source == "drive":
        tar_path, _ = fetch_bundle_from_drive(args.folder_id, req_name, work_root)
        unpack_dir = tar_path.parent / "unpacked"
    else:
        if req_name is None:
            preferred = _choose_freshest_backend(args.github_repo, args.folder_id, work_root)
        else:
            preferred = "drive"
        first_fn = fetch_bundle_from_drive if preferred == "drive" else fetch_bundle_from_github
        second_fn = fetch_bundle_from_github if preferred == "drive" else fetch_bundle_from_drive
        first_arg = args.folder_id if preferred == "drive" else args.github_repo
        second_arg = args.github_repo if preferred == "drive" else args.folder_id
        try:
            tar_path, _ = first_fn(first_arg, req_name, work_root)
        except Exception as exc1:
            print(f"[AUTO] Primary backend '{preferred}' skipped ({exc1}) -> trying fallback...")
            tar_path, _ = second_fn(second_arg, req_name, work_root)
        unpack_dir = tar_path.parent / "unpacked"

    unpack_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        try:
            tf.extractall(unpack_dir, filter="data")
        except TypeError:
            tf.extractall(unpack_dir)
    audit_unpacked_dir(unpack_dir)


if __name__ == "__main__":
    main()
