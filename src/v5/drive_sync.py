#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5.7 — Automated Kaggle -> Google Drive Audit Bundle Sync.

Research only. Not clinically validated. Not a medical device.

Runs inside Kaggle notebooks (including headless Save & Run All) to automatically:
  1. Generate a compact `audit_summary.json` across all completed runs & ensembles.
  2. Pack lightweight `vXX_audit_bundle.tar.gz` (all JSON/CSV/PNG/logs, zero `.pt` weights)
     with exact SHA-256 digest.
  3. Configure `rclone` from Kaggle Secret `RCLONE_CONF` (or env var `RCLONE_CONF`),
     auto-detecting the remote section name, and upload both the bundle and live summary
     into Google Drive `skinscanner/results/<run_name>/` + update `LATEST_RUN.json`.
"""

import argparse
import configparser
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Andrea's connected Google Drive `skinscanner/results/` folder ID
DRIVE_RESULTS_FOLDER_ID = "1LbBbTvLxWT0M44BS2U7IGsoMC4pPvTlc"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_audit_summary(
    work_out_dir: str,
    run_name: str,
    release: str = "v57",
    git_commit: Optional[str] = None,
    status_json_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds a compact (<20 KB) machine-readable audit summary across all runs in work_out_dir."""
    runs_dir = os.path.join(work_out_dir, "runs")
    status_data: Dict[str, Any] = {}
    candidates = (
        [status_json_path]
        if status_json_path
        else [
            os.path.join(work_out_dir, "last_colab_run_status.json"),
            os.path.join(work_out_dir, "last_kaggle_run_status.json"),
        ]
    )
    for sp in candidates:
        if sp and os.path.isfile(sp):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                break
            except Exception:
                pass

    runs_summary: Dict[str, Any] = {}
    if os.path.isdir(runs_dir):
        for name in sorted(os.listdir(runs_dir)):
            rdir = os.path.join(runs_dir, name)
            if not os.path.isdir(rdir):
                continue
            vr_p = os.path.join(rdir, "verification_report.json")
            er_p = os.path.join(rdir, "ensemble_verification_report.json")
            if os.path.isfile(vr_p):
                with open(vr_p, "r", encoding="utf-8") as f:
                    vr = json.load(f)
                rm = vr.get("raw_metrics", {})
                cm = vr.get("calibrated_metrics", {})
                sc = vr.get("center_shortcut_diagnostics", {})
                sub = rm.get("subgroups", {})
                runs_summary[name] = {
                    "type": "single_model",
                    "verdict": vr.get("verdict"),
                    "hard_gates": vr.get("hard_gates"),
                    "roc_auc": rm.get("roc_auc"),
                    "auc_MEL": rm.get("auc_MEL_vs_lower"),
                    "auc_BCC": rm.get("auc_BCC_vs_lower"),
                    "auc_AKIEC": rm.get("auc_AKIEC_vs_lower"),
                    "auc_SCC": rm.get("auc_SCC_vs_lower"),
                    "spec95_simul": rm.get("spec95_simul"),
                    "spec98_simul": rm.get("spec98_simul"),
                    "raw_nll": rm.get("log_loss"),
                    "cal_nll": cm.get("log_loss"),
                    "cal_brier": cm.get("brier"),
                    "cal_ece": cm.get("ece_15_bins"),
                    "bcn_vidir_nv_ratio": sc.get("bcn_vidir_nv_median_ratio"),
                    "bcn_vidir_nv_histo_ratio": sc.get("bcn_vidir_nv_histo_median_ratio"),
                    "histopathology_only": sub.get("histopathology_only"),
                    "by_confirm_type": sub.get("by_confirm_type"),
                }
            elif os.path.isfile(er_p):
                with open(er_p, "r", encoding="utf-8") as f:
                    er = json.load(f)
                bvr = er.get("best_verification_report", {})
                rm = bvr.get("raw_metrics", {})
                cm = bvr.get("calibrated_metrics", {})
                runs_summary[name] = {
                    "type": "ensemble",
                    "verdict": bvr.get("verdict"),
                    "best_fusion_mode": er.get("best_fusion_mode", "logit"),
                    "best_weight_a": er.get("best_weight_a"),
                    "logit_correlation": er.get("logit_correlation"),
                    "roc_auc": rm.get("roc_auc"),
                    "auc_MEL": rm.get("auc_MEL_vs_lower"),
                    "spec95_simul": rm.get("spec95_simul"),
                    "spec98_simul": rm.get("spec98_simul"),
                    "cal_nll": cm.get("log_loss"),
                    "cal_brier": cm.get("brier"),
                    "best_by_fusion_mode": {
                        k: {kk: vv for kk, vv in v.items() if kk != "disagreement_risk_coverage_curve"}
                        for k, v in er.get("best_by_fusion_mode", {}).items()
                    },
                    "bootstrap_vs_a_mel": er.get("bootstrap_vs_expert_a", {}).get("delta_auc_MEL"),
                    "bootstrap_vs_b_mel": er.get("bootstrap_vs_expert_b", {}).get("delta_auc_MEL"),
                    "histopathology_only": rm.get("subgroups", {}).get("histopathology_only"),
                }

    summary = {
        "schema_version": "v57_audit_summary_v1",
        "research_only": True,
        "clinical_validation_claim": False,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_name": run_name,
        "release": release,
        "git_commit": git_commit or status_data.get("git_commit"),
        "elapsed_hours": status_data.get("elapsed_hours"),
        "stages": status_data.get("stages", {}),
        "error": status_data.get("error"),
        "runs": runs_summary,
    }
    out_path = os.path.join(work_out_dir, "audit_summary.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, out_path)
    return summary


def build_audit_bundle(work_out_dir: str, out_tar_path: str) -> Tuple[str, str]:
    """Packs lightweight audit tar.gz (excluding .pt and .tmp files) and returns (path, sha256)."""
    base_parent = os.path.dirname(os.path.abspath(work_out_dir))
    tmp_tar = out_tar_path + ".tmp"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for root, _, files in os.walk(work_out_dir):
            for fn in sorted(files):
                if fn.endswith(".pt") or fn.endswith(".tmp"):
                    continue
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, base_parent)
                tf.add(full, arcname=arc)
    os.replace(tmp_tar, out_tar_path)
    return out_tar_path, sha256_file(out_tar_path)


def _read_rclone_conf_text(secret_name: str = "RCLONE_CONF") -> Optional[str]:
    if os.environ.get(secret_name):
        return os.environ[secret_name]
    try:
        from kaggle_secrets import UserSecretsClient

        val = UserSecretsClient().get_secret(secret_name)
        if val and val.strip():
            return val
    except Exception:
        pass
    conf_path = Path.home() / ".config/rclone/rclone.conf"
    if conf_path.is_file():
        txt = conf_path.read_text(encoding="utf-8")
        if txt.strip():
            return txt
    return None


def _detect_remote_name(conf_text: str, preferred: str = "gdrive") -> str:
    parser = configparser.ConfigParser()
    parser.read_string(conf_text)
    sections = parser.sections()
    if preferred in sections:
        return preferred
    for sec in sections:
        if parser.get(sec, "type", fallback="").strip().lower() == "drive":
            return sec
    if sections:
        return sections[0]
    return preferred


def ensure_rclone_ready(secret_name: str = "RCLONE_CONF", preferred_remote: str = "gdrive") -> Optional[str]:
    """Configures rclone from Kaggle Secrets / env and installs rclone binary if needed. Returns remote name or None."""
    conf_text = _read_rclone_conf_text(secret_name=secret_name)
    if not conf_text:
        print(
            f"[DRIVE_SYNC] Secret '{secret_name}' non trovato: salto upload automatico su Drive "
            "(aggiungi RCLONE_CONF in Kaggle Add-ons -> Secrets per abilitare zero-click sync).",
            flush=True,
        )
        return None

    conf_path = Path.home() / ".config/rclone/rclone.conf"
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    conf_path.write_text(conf_text, encoding="utf-8")
    os.chmod(conf_path, 0o600)

    if shutil.which("rclone") is None:
        print("[DRIVE_SYNC] Installazione rclone in corso...", flush=True)
        res = subprocess.run(
            "curl -fsSL https://rclone.org/install.sh | bash",
            shell=True,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or shutil.which("rclone") is None:
            print(f"[DRIVE_SYNC][WARN] Installazione rclone fallita (Internet OFF?): {res.stderr[:300]}", flush=True)
            return None

    return _detect_remote_name(conf_text, preferred=preferred_remote)


DEFAULT_GITHUB_REPO = "AndreaGemignani/ANDRY-SkinScanner"


def _read_secret_value(secret_name: str) -> Optional[str]:
    if os.environ.get(secret_name):
        return os.environ[secret_name]
    try:
        from kaggle_secrets import UserSecretsClient

        val = UserSecretsClient().get_secret(secret_name)
        if val and val.strip():
            return val.strip()
    except Exception:
        pass
    try:
        from google.colab import userdata

        val = userdata.get(secret_name)
        if val and val.strip():
            return val.strip()
    except Exception:
        pass
    return None


def _gh_api_request(
    url: str,
    token: str,
    method: str = "GET",
    json_body: Optional[Dict[str, Any]] = None,
    raw_bytes: Optional[bytes] = None,
    content_type: str = "application/json",
    timeout: int = 180,
) -> Tuple[int, bytes]:
    import urllib.error
    import urllib.request

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ANDRY-SkinScanner-V57b-Sync",
    }
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw_bytes is not None:
        data = raw_bytes
        headers["Content-Type"] = content_type

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), e.read()


def sync_run_to_github_release(
    work_out_dir: str,
    run_name: str,
    tar_path: str,
    tar_sha: str,
    summary: Dict[str, Any],
    repo: str = DEFAULT_GITHUB_REPO,
    secret_name: str = "GH_TOKEN",
    draft: bool = True,
    quiet_if_missing: bool = False,
) -> bool:
    """
    Uploads the lightweight audit bundle + summary JSONs to a GitHub Draft Release
    (title `Audit <run_name>`, tag `audit-<run_name>`) using only Python stdlib + GH_TOKEN.
    Draft releases stay 100% hidden from public visitors even on public repositories, while
    remaining readable via authenticated `gh api` / `audit_run.py --latest`.
    Note: GitHub rewrites draft `tag_name` to `untagged-<hash>`, so existing drafts MUST be
    matched by `name == f"Audit {run_name}"` as well as `tag_name` to update in place.
    """
    import urllib.parse

    token = _read_secret_value(secret_name) or _read_secret_value("GITHUB_TOKEN")
    if not token:
        if not quiet_if_missing:
            print(
                f"[GH_SYNC] Secret '{secret_name}' non trovato: salto upload automatico su GitHub Release.",
                flush=True,
            )
        return False

    api_base = f"https://api.github.com/repos/{repo}"
    tag_name = f"audit-{run_name}"
    release_title = f"Audit {run_name}"
    verdicts = {k: v.get("verdict") for k, v in summary.get("runs", {}).items()}
    meta_block = {
        "run_name": run_name,
        "release": summary.get("release"),
        "git_commit": summary.get("git_commit"),
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_hours": summary.get("elapsed_hours"),
        "bundle_filename": os.path.basename(tar_path),
        "bundle_sha256": tar_sha,
        "verdicts": verdicts,
    }
    body = (
        "Automated research-only audit bundle (not clinically validated).\n\n"
        "```json\n" + json.dumps(meta_block, indent=2) + "\n```\n"
    )

    # 1. Look up existing draft/published release by title `Audit <run_name>` OR `tag_name`
    #    (GitHub rewrites Draft Release tag_name to `untagged-<hash>` while preserving `name`).
    st, raw = _gh_api_request(f"{api_base}/releases?per_page=30", token=token, method="GET")
    if st != 200:
        print(f"[GH_SYNC][WARN] Impossibile leggere releases di {repo} (HTTP {st}): {raw[:250]!r}", flush=True)
        return False

    releases = json.loads(raw.decode("utf-8"))
    rel = next(
        (r for r in releases if r.get("name") == release_title or r.get("tag_name") == tag_name),
        None,
    )

    if rel is None:
        payload = {
            "tag_name": tag_name,
            "target_commitish": summary.get("git_commit") or "v5-flagship",
            "name": release_title,
            "body": body,
            "draft": bool(draft),
            "prerelease": True,
        }
        st_c, raw_c = _gh_api_request(f"{api_base}/releases", token=token, method="POST", json_body=payload)
        if st_c not in (200, 201):
            print(f"[GH_SYNC][WARN] Creazione Draft Release fallita (HTTP {st_c}): {raw_c[:300]!r}", flush=True)
            return False
        rel = json.loads(raw_c.decode("utf-8"))
    else:
        rel_id = rel["id"]
        st_u, raw_u = _gh_api_request(
            f"{api_base}/releases/{rel_id}",
            token=token,
            method="PATCH",
            json_body={"name": release_title, "body": body, "draft": bool(draft)},
        )
        if st_u == 200:
            rel = json.loads(raw_u.decode("utf-8"))

    rel_id = rel["id"]
    upload_base = rel["upload_url"].split("{", 1)[0]
    existing_assets = {a["name"]: a["id"] for a in rel.get("assets", [])}

    upload_files: List[Tuple[str, str]] = [
        (tar_path, "application/gzip"),
        (os.path.join(work_out_dir, "audit_summary.json"), "application/json"),
    ]
    for opt_fn in ("last_colab_run_status.json", "last_kaggle_run_status.json", "ledger.jsonl"):
        p_opt = os.path.join(work_out_dir, opt_fn)
        if os.path.isfile(p_opt):
            upload_files.append((p_opt, "application/json"))

    all_ok = True
    for fpath, ctype in upload_files:
        fname = os.path.basename(fpath)
        if fname in existing_assets:
            _gh_api_request(
                f"{api_base}/releases/assets/{existing_assets[fname]}",
                token=token,
                method="DELETE",
            )
        with open(fpath, "rb") as f:
            payload_bytes = f.read()
        up_url = f"{upload_base}?name={urllib.parse.quote(fname)}"
        st_a, raw_a = _gh_api_request(
            up_url,
            token=token,
            method="POST",
            raw_bytes=payload_bytes,
            content_type=ctype,
            timeout=300,
        )
        if st_a not in (200, 201):
            all_ok = False
            print(f"[GH_SYNC][WARN] Upload asset '{fname}' fallito (HTTP {st_a}): {raw_a[:250]!r}", flush=True)

    if all_ok:
        kind = "Draft Release (privata)" if draft else "Release"
        print(f"[GH_SYNC] Upload completato su GitHub {kind} '{release_title}' ({repo})", flush=True)
    return all_ok


def _build_latest_run_payload(
    run_name: str,
    release: str,
    tar_path: str,
    tar_sha: str,
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": "v57_latest_run_v1",
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_name": run_name,
        "release": release,
        "git_commit": summary.get("git_commit"),
        "bundle_filename": os.path.basename(tar_path),
        "bundle_sha256": tar_sha,
        "bundle_size_bytes": int(os.path.getsize(tar_path)),
        "elapsed_hours": summary.get("elapsed_hours"),
        "stages": summary.get("stages", {}),
        "error": summary.get("error"),
        "verdicts": {k: v.get("verdict") for k, v in summary.get("runs", {}).items()},
    }


def _atomic_copy_file(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync_run_to_local_drive_dir(
    work_out_dir: str,
    run_name: str,
    tar_path: str,
    tar_sha: str,
    summary: Dict[str, Any],
    drive_local_dir: str,
    release: str = "v57b",
) -> bool:
    """
    Syncs the lightweight audit bundle, audit_summary.json, status JSON, ledger.jsonl, and
    LATEST_RUN.json directly into a natively mounted Google Drive directory (e.g. Colab Pro's
    `/content/drive/MyDrive/skinscanner/results`). Requires ZERO rclone and ZERO GH_TOKEN.
    """
    try:
        os.makedirs(drive_local_dir, exist_ok=True)
        run_dst = os.path.join(drive_local_dir, run_name)
        os.makedirs(run_dst, exist_ok=True)

        bundle_fn = os.path.basename(tar_path)
        _atomic_copy_file(tar_path, os.path.join(run_dst, bundle_fn))
        _atomic_copy_file(
            os.path.join(work_out_dir, "audit_summary.json"),
            os.path.join(run_dst, "audit_summary.json"),
        )
        for opt_fn in ("last_colab_run_status.json", "last_kaggle_run_status.json", "ledger.jsonl"):
            p_opt = os.path.join(work_out_dir, opt_fn)
            if os.path.isfile(p_opt):
                _atomic_copy_file(p_opt, os.path.join(run_dst, opt_fn))

        latest_payload = _build_latest_run_payload(
            run_name=run_name,
            release=release,
            tar_path=tar_path,
            tar_sha=tar_sha,
            summary=summary,
        )
        for lp in (
            os.path.join(work_out_dir, "LATEST_RUN.json"),
            os.path.join(drive_local_dir, "LATEST_RUN.json"),
        ):
            tmp = lp + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(latest_payload, f, indent=2)
            os.replace(tmp, lp)

        if hasattr(os, "sync"):
            os.sync()
        print(
            f"[DRIVE_LOCAL_SYNC] Sync completato in {run_dst}/ (+ LATEST_RUN.json | sha256={tar_sha[:12]}...)",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[DRIVE_LOCAL_SYNC][WARN] Errore sync diretto Drive ({drive_local_dir}): {exc}", flush=True)
        return False


def sync_run_to_drive(
    work_out_dir: str,
    run_name: str,
    out_tar_path: str,
    release: str = "v57",
    git_commit: Optional[str] = None,
    folder_id: str = DRIVE_RESULTS_FOLDER_ID,
    secret_name: str = "RCLONE_CONF",
    github_repo: Optional[str] = DEFAULT_GITHUB_REPO,
    github_secret_name: str = "GH_TOKEN",
    drive_local_dir: Optional[str] = None,
) -> bool:
    """
    Rebuilds audit_summary.json + audit bundle tar.gz and syncs them to all configured
    remote backends:
      1) Native mounted Google Drive directory (Colab Pro `--drive-local-dir`, zero tokens!)
      2) GitHub Draft Release (if `GH_TOKEN` secret/env is configured) -> private even on public repos
      3) Google Drive via `rclone` (Kaggle fallback if `RCLONE_CONF` is configured and #1 was not used)
    Never raises on network/secret failure so training runs remain fault-tolerant.
    """
    summary = build_audit_summary(
        work_out_dir=work_out_dir,
        run_name=run_name,
        release=release,
        git_commit=git_commit,
    )
    tar_path, tar_sha = build_audit_bundle(work_out_dir=work_out_dir, out_tar_path=out_tar_path)
    sz_mib = os.path.getsize(tar_path) / (1024 ** 2)
    print(f"=== PACCHETTO AUDIT AGGIORNATO: {tar_path} ({sz_mib:.2f} MiB | sha256={tar_sha[:12]}...) ===", flush=True)

    local_drive_ok = False
    if drive_local_dir:
        local_drive_ok = sync_run_to_local_drive_dir(
            work_out_dir=work_out_dir,
            run_name=run_name,
            tar_path=tar_path,
            tar_sha=tar_sha,
            summary=summary,
            drive_local_dir=drive_local_dir,
            release=release,
        )

    gh_ok = False
    if github_repo:
        try:
            gh_ok = sync_run_to_github_release(
                work_out_dir=work_out_dir,
                run_name=run_name,
                tar_path=tar_path,
                tar_sha=tar_sha,
                summary=summary,
                repo=github_repo,
                secret_name=github_secret_name,
                draft=True,
                quiet_if_missing=local_drive_ok,
            )
        except Exception as exc:
            print(f"[GH_SYNC][WARN] Errore imprevisto GitHub sync: {exc}", flush=True)

    drive_ok = local_drive_ok
    if not local_drive_ok:
        remote = ensure_rclone_ready(secret_name=secret_name)
        if remote is not None:
            bundle_fn = os.path.basename(tar_path)
            latest_payload = _build_latest_run_payload(
                run_name=run_name,
                release=release,
                tar_path=tar_path,
                tar_sha=tar_sha,
                summary=summary,
            )
            latest_local = os.path.join(work_out_dir, "LATEST_RUN.json")
            with open(latest_local, "w", encoding="utf-8") as f:
                json.dump(latest_payload, f, indent=2)

            uploads: List[Tuple[str, str]] = [
                (tar_path, f"{remote}:{run_name}/{bundle_fn}"),
                (os.path.join(work_out_dir, "audit_summary.json"), f"{remote}:{run_name}/audit_summary.json"),
                (latest_local, f"{remote}:LATEST_RUN.json"),
            ]
            for opt_fn in ("last_colab_run_status.json", "last_kaggle_run_status.json", "ledger.jsonl"):
                p_opt = os.path.join(work_out_dir, opt_fn)
                if os.path.isfile(p_opt):
                    uploads.append((p_opt, f"{remote}:{run_name}/{opt_fn}"))

            drive_ok = True
            for src, dst in uploads:
                cmd = [
                    "rclone",
                    "copyto",
                    src,
                    dst,
                    "--drive-root-folder-id",
                    folder_id,
                    "--retries",
                    "3",
                    "--low-level-retries",
                    "5",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    drive_ok = False
                    print(f"[DRIVE_SYNC][WARN] Upload fallito per {os.path.basename(src)}: {res.stderr[:300]}", flush=True)

            if drive_ok:
                print(f"[DRIVE_SYNC] Upload completato in skinscanner/results/{run_name}/ (+ LATEST_RUN.json)", flush=True)

    return bool(gh_ok or drive_ok)


def main():
    p = argparse.ArgumentParser(description="ANDRY V5.7b Colab/Kaggle -> Google Drive / GitHub Draft Release Audit Sync")
    p.add_argument("--work-out-dir", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--bundle-path", required=True)
    p.add_argument("--release", default="v57b")
    p.add_argument("--git-commit", default=None)
    p.add_argument("--drive-local-dir", default=None,
                   help="Optional locally mounted Google Drive results dir (e.g. /content/drive/MyDrive/skinscanner/results on Colab)")
    p.add_argument("--folder-id", default=DRIVE_RESULTS_FOLDER_ID)
    p.add_argument("--secret-name", default="RCLONE_CONF")
    p.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO)
    p.add_argument("--github-secret-name", default="GH_TOKEN")
    args = p.parse_args()

    sync_run_to_drive(
        work_out_dir=args.work_out_dir,
        run_name=args.run_name,
        out_tar_path=args.bundle_path,
        release=args.release,
        git_commit=args.git_commit,
        folder_id=args.folder_id,
        secret_name=args.secret_name,
        github_repo=args.github_repo,
        github_secret_name=args.github_secret_name,
        drive_local_dir=args.drive_local_dir,
    )


if __name__ == "__main__":
    main()
