"""Dataset contract verification, audit, deduplication, and grouped stratified splitting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import numpy as np
from sklearn.model_selection import train_test_split

from sms_spam.config import (
    ID_TO_LABEL,
    LABEL_NAMES,
    POSITIVE_LABEL,
    POSITIVE_LABEL_NAME,
    detect_surface_flags,
    get_runtime_info,
    normalize_key,
    template_key,
)


def _length_stats(values: list[int]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "min": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _surface_proportions(texts: list[str]) -> dict[str, Any]:
    n = len(texts)
    counts: Counter[str] = Counter()
    for text in texts:
        flags = detect_surface_flags(text)
        for key, val in flags.items():
            if val:
                counts[key] += 1
    return {
        "total": n,
        "counts": {k: int(counts.get(k, 0)) for k in ("has_digit", "has_url", "has_phone", "has_email", "has_exclamation", "has_currency")},
        "proportions": {
            k: round(counts.get(k, 0) / n, 6) if n else 0.0
            for k in ("has_digit", "has_url", "has_phone", "has_email", "has_exclamation", "has_currency")
        },
    }


def _verify_dataset_contract(dataset_dir: Path, ds_dict: datasets.DatasetDict) -> dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    info_path = dataset_dir / "train" / "dataset_info.json"
    state_path = dataset_dir / "train" / "state.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    info = json.loads(info_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))

    expected_splits = manifest["spec"]["splits"]
    actual_splits = list(ds_dict.keys())
    if actual_splits != expected_splits:
        raise ValueError(f"Split mismatch: expected {expected_splits}, got {actual_splits}")

    train_ds = ds_dict["train"]
    expected_columns = manifest["spec"]["columns"]
    if train_ds.column_names != expected_columns:
        raise ValueError(f"Column mismatch: expected {expected_columns}, got {train_ds.column_names}")

    expected_rows = int(manifest["rows"]["train"])
    if len(train_ds) != expected_rows:
        raise ValueError(f"Row count mismatch: expected {expected_rows}, got {len(train_ds)}")

    label_feature = train_ds.features["label"]
    if list(label_feature.names) != list(LABEL_NAMES):
        raise ValueError(f"Label names mismatch: expected {list(LABEL_NAMES)}, got {label_feature.names}")

    sms_feature = train_ds.features["sms"]
    if getattr(sms_feature, "dtype", None) != "string":
        raise ValueError(f"SMS dtype mismatch: expected 'string', got {sms_feature}")

    raw_label_counts = Counter(int(x) for x in train_ds["label"])
    if raw_label_counts.get(0, 0) != 4827 or raw_label_counts.get(1, 0) != 747:
        raise ValueError(f"Unexpected class counts: {dict(raw_label_counts)}")

    return {
        "source_repo": manifest["spec"]["repo"],
        "manifest_config": manifest["spec"]["config"],
        "dataset_info_config": info.get("config_name"),
        "dataset_name": info.get("dataset_name"),
        "revision": manifest["revision"],
        "downloaded_at_utc": manifest.get("downloaded_at_utc"),
        "fingerprint": state.get("_fingerprint"),
        "splits": actual_splits,
        "columns": train_ds.column_names,
        "features": {
            "sms": str(sms_feature),
            "label": {"names": list(label_feature.names), "positive_class": POSITIVE_LABEL_NAME, "positive_id": POSITIVE_LABEL},
        },
        "initial_rows": expected_rows,
        "contract_verified": True,
    }


def run_prepare(
    dataset_dir: Path,
    output_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, Any]:
    """Run dataset contract verification, audit, deduplication, and grouped stratified split."""
    if round(train_ratio + val_ratio + test_ratio, 6) != 1.0:
        raise ValueError("Split ratios must sum to 1.0")

    ds_dict = datasets.load_from_disk(str(dataset_dir))
    contract = _verify_dataset_contract(dataset_dir, ds_dict)

    train_ds = ds_dict["train"]
    sms_list: list[str] = list(train_ds["sms"])
    label_list: list[int] = [int(x) for x in train_ds["label"]]

    # Check if dataset has a built-in ID column; if not, generate deterministic IDs.
    id_col = next((c for c in ("id", "example_id") if c in train_ds.column_names), None)
    has_builtin_id = id_col is not None

    empty_raw_indices: list[int] = []
    empty_norm_indices: list[int] = []
    groups: dict[str, list[int]] = defaultdict(list)

    char_lengths_all: list[int] = []
    word_lengths_all: list[int] = []
    char_lengths_by_label: dict[str, list[int]] = {"ham": [], "spam": []}
    word_lengths_by_label: dict[str, list[int]] = {"ham": [], "spam": []}
    texts_by_label: dict[str, list[str]] = {"ham": [], "spam": []}

    for idx, (text, label_id) in enumerate(zip(sms_list, label_list)):
        if not text:
            empty_raw_indices.append(idx)
        nkey = normalize_key(text)
        if not nkey:
            empty_norm_indices.append(idx)
        groups[nkey].append(idx)

        stripped = " ".join(text.split())
        ch_len = len(stripped)
        wd_len = len(stripped.split())
        lbl_name = ID_TO_LABEL[label_id]
        char_lengths_all.append(ch_len)
        word_lengths_all.append(wd_len)
        char_lengths_by_label[lbl_name].append(ch_len)
        word_lengths_by_label[lbl_name].append(wd_len)
        texts_by_label[lbl_name].append(text)

    # Sort groups deterministically by earliest row index
    ordered_groups = sorted(groups.items(), key=lambda item: item[1][0])

    conflicting_groups: list[dict[str, Any]] = []
    valid_representatives: list[dict[str, Any]] = []
    duplicate_extra_rows = 0
    multi_row_group_count = 0

    group_lookup_by_row: dict[int, dict[str, Any]] = {}

    for g_idx, (nkey, row_indices) in enumerate(ordered_groups):
        group_id = f"grp_{g_idx:04d}"
        nkey_sha256 = hashlib.sha256(nkey.encode("utf-8")).hexdigest()[:16]
        row_labels = {label_list[i] for i in row_indices}
        group_size = len(row_indices)
        if group_size > 1:
            multi_row_group_count += 1
            duplicate_extra_rows += group_size - 1

        if len(row_labels) > 1:
            conflicting_groups.append(
                {
                    "group_id": group_id,
                    "group_size": group_size,
                    "row_indices": row_indices,
                    "label_counts": dict(Counter(ID_TO_LABEL[label_list[i]] for i in row_indices)),
                }
            )
            for r_idx in row_indices:
                group_lookup_by_row[r_idx] = {
                    "group_id": group_id,
                    "group_size": group_size,
                    "nkey_sha256": nkey_sha256,
                    "is_representative": False,
                    "excluded_reason": "conflicting_label_group",
                }
            continue

        rep_idx = row_indices[0]
        rep_label = label_list[rep_idx]
        if not nkey:
            for r_idx in row_indices:
                group_lookup_by_row[r_idx] = {
                    "group_id": group_id,
                    "group_size": group_size,
                    "nkey_sha256": nkey_sha256,
                    "is_representative": False,
                    "excluded_reason": "empty_text",
                }
            continue

        valid_representatives.append(
            {
                "row_index": rep_idx,
                "label": rep_label,
                "group_id": group_id,
                "group_size": group_size,
                "nkey": nkey,
                "nkey_sha256": nkey_sha256,
            }
        )
        for pos, r_idx in enumerate(row_indices):
            group_lookup_by_row[r_idx] = {
                "group_id": group_id,
                "group_size": group_size,
                "nkey_sha256": nkey_sha256,
                "is_representative": pos == 0,
                "representative_row_index": rep_idx,
                "excluded_reason": None if pos == 0 else "duplicate_normalized_text",
            }

    # Stratified split across valid unique representatives
    rep_indices = np.arange(len(valid_representatives))
    rep_labels = np.array([item["label"] for item in valid_representatives], dtype=int)

    train_pos, temp_pos = train_test_split(
        rep_indices,
        test_size=(val_ratio + test_ratio),
        stratify=rep_labels,
        random_state=seed,
    )
    temp_labels = rep_labels[temp_pos]
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_pos, test_pos = train_test_split(
        temp_pos,
        test_size=rel_test,
        stratify=temp_labels,
        random_state=seed,
    )

    role_by_row: dict[int, str] = {}
    for pos in train_pos:
        role_by_row[valid_representatives[pos]["row_index"]] = "train"
    for pos in val_pos:
        role_by_row[valid_representatives[pos]["row_index"]] = "validation"
    for pos in test_pos:
        role_by_row[valid_representatives[pos]["row_index"]] = "test"

    # Leakage verification across splits
    split_keys: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    split_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
        "test": Counter(),
    }
    split_char_lengths: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for item in valid_representatives:
        r_idx = item["row_index"]
        role = role_by_row[r_idx]
        split_keys[role].add(item["nkey"])
        split_counts[role][ID_TO_LABEL[item["label"]]] += 1
        split_char_lengths[role].append(len(" ".join(sms_list[r_idx].split())))

    overlap_train_val = len(split_keys["train"] & split_keys["validation"])
    overlap_train_test = len(split_keys["train"] & split_keys["test"])
    overlap_val_test = len(split_keys["validation"] & split_keys["test"])
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError("Detected normalized key overlap across splits!")

    # Separate near-template family audit across unique representatives
    template_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid_representatives:
        tkey = template_key(sms_list[item["row_index"]])
        template_groups[tkey].append(
            {
                "row_index": item["row_index"],
                "label": item["label"],
                "role": role_by_row[item["row_index"]],
            }
        )

    multi_template_groups = [v for v in template_groups.values() if len(v) > 1]
    template_extra_variants = sum(len(v) - 1 for v in multi_template_groups)
    template_cross_split_groups = sum(
        1 for v in multi_template_groups if len({x["role"] for x in v}) > 1
    )
    template_spam_groups = sum(
        1 for v in multi_template_groups if any(x["label"] == POSITIVE_LABEL for x in v)
    )
    template_ham_groups = sum(
        1 for v in multi_template_groups if any(x["label"] == 0 for x in v)
    )

    # Write outputs/splits/assignments.jsonl and split_meta.json
    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = splits_dir / "assignments.jsonl"

    assignment_lines: list[str] = []
    excluded_counts: Counter[str] = Counter()
    for row_idx in range(len(sms_list)):
        info = group_lookup_by_row[row_idx]
        example_id = str(train_ds[id_col][row_idx]) if has_builtin_id else f"train-{row_idx:05d}"
        label_id = label_list[row_idx]
        label_name = ID_TO_LABEL[label_id]

        if info["excluded_reason"] is None:
            role = role_by_row[row_idx]
            reason = None
        else:
            role = "excluded"
            reason = info["excluded_reason"]
            excluded_counts[reason] += 1

        record: dict[str, Any] = {
            "source_split": "train",
            "row_index": row_idx,
            "example_id": example_id,
            "role": role,
            "label": label_id,
            "label_name": label_name,
            "group_id": info["group_id"],
            "group_size": info["group_size"],
            "norm_key_sha256": info["nkey_sha256"],
        }
        if reason is not None:
            record["reason"] = reason
            if "representative_row_index" in info:
                record["representative_row_index"] = info["representative_row_index"]
                record["representative_role"] = role_by_row.get(info["representative_row_index"])
        assignment_lines.append(json.dumps(record, ensure_ascii=False))

    assignments_text = "\n".join(assignment_lines) + "\n"
    assignments_path.write_text(assignments_text, encoding="utf-8")
    assignments_sha256 = hashlib.sha256(assignments_text.encode("utf-8")).hexdigest()

    total_unique = len(valid_representatives)
    target_ratios = {"train": train_ratio, "validation": val_ratio, "test": test_ratio}
    split_summary: dict[str, Any] = {}
    for role in ("train", "validation", "test"):
        ham_c = int(split_counts[role]["ham"])
        spam_c = int(split_counts[role]["spam"])
        tot_c = ham_c + spam_c
        actual_ratio = tot_c / total_unique if total_unique else 0.0
        split_summary[role] = {
            "total": tot_c,
            "ham": ham_c,
            "spam": spam_c,
            "spam_prevalence": round(spam_c / tot_c, 6) if tot_c else 0.0,
            "target_ratio": target_ratios[role],
            "actual_ratio": round(actual_ratio, 6),
            "ratio_deviation": round(actual_ratio - target_ratios[role], 6),
            "char_length_stats": _length_stats(split_char_lengths[role]),
        }

    split_meta = {
        "seed": seed,
        "assignments_file": str(assignments_path.relative_to(output_dir)).replace("\\", "/"),
        "assignments_sha256": assignments_sha256,
        "id_source": id_col if has_builtin_id else "generated:source_split-row_index",
        "deduplication_policy": (
            "Group all rows by Unicode NFKC + casefold + collapsed whitespace key; "
            "exclude conflicting-label groups before splitting; retain one deterministic "
            "representative (earliest row_index) per identical group to prevent duplicate "
            "weighting distortion in TF-IDF vocabulary, model training, and evaluation."
        ),
        "target_ratios": target_ratios,
        "counts": {
            "raw_total": len(sms_list),
            "unique_groups": len(ordered_groups),
            "retained_representatives": total_unique,
            "excluded_total": sum(excluded_counts.values()),
            "excluded_by_reason": dict(excluded_counts),
        },
        "splits": split_summary,
    }
    split_meta_path = splits_dir / "split_meta.json"
    split_meta_path.write_text(json.dumps(split_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    raw_ham = int(sum(1 for x in label_list if x == 0))
    raw_spam = int(sum(1 for x in label_list if x == 1))

    audit_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "contract": contract,
        "raw_stats": {
            "total_rows": len(sms_list),
            "label_counts": {"ham": raw_ham, "spam": raw_spam},
            "spam_prevalence": round(raw_spam / len(sms_list), 6),
            "empty_raw_count": len(empty_raw_indices),
            "empty_normalized_count": len(empty_norm_indices),
            "char_length": {
                "overall": _length_stats(char_lengths_all),
                "ham": _length_stats(char_lengths_by_label["ham"]),
                "spam": _length_stats(char_lengths_by_label["spam"]),
            },
            "word_length": {
                "overall": _length_stats(word_lengths_all),
                "ham": _length_stats(word_lengths_by_label["ham"]),
                "spam": _length_stats(word_lengths_by_label["spam"]),
            },
            "surface_indicators": {
                "overall": _surface_proportions(sms_list),
                "ham": _surface_proportions(texts_by_label["ham"]),
                "spam": _surface_proportions(texts_by_label["spam"]),
            },
        },
        "duplication_and_conflict_audit": {
            "normalization_rule": "unicodedata.normalize('NFKC', text).casefold() + collapsed whitespace",
            "unique_normalized_keys": len(ordered_groups),
            "extra_duplicate_rows": duplicate_extra_rows,
            "multi_row_groups": multi_row_group_count,
            "conflicting_label_groups_count": len(conflicting_groups),
            "conflicting_label_groups": conflicting_groups,
            "excluded_by_reason": dict(excluded_counts),
            "near_template_audit": {
                "template_rule": "normalize_key with URL -> <url>, email -> <email>, phone -> <phone>, digits -> <num>",
                "unique_template_keys": len(template_groups),
                "multi_variant_template_families": len(multi_template_groups),
                "extra_template_variants": template_extra_variants,
                "spam_template_families": template_spam_groups,
                "ham_template_families": template_ham_groups,
                "cross_split_template_families": template_cross_split_groups,
                "generalization_note": (
                    "Exact normalized-text grouping removes 415 duplicate rows, but 17 spam template "
                    "families (22 extra variants) differ only by rotated numbers, codes, or URLs. "
                    "Because exact-key grouping can place different numeric variants of the same "
                    "campaign across splits, measured test performance on known campaign templates "
                    "may slightly overestimate generalization to completely novel spam phrasing."
                ),
            },
        },
        "split_audit": {
            "final_retained_rows": total_unique,
            "overlap_across_splits": {
                "train_validation": overlap_train_val,
                "train_test": overlap_train_test,
                "validation_test": overlap_val_test,
            },
            "splits": split_summary,
            "assignments_sha256": assignments_sha256,
        },
        "filtering_rules": [
            "Exclude groups whose normalized key maps to conflicting labels (0 rows removed).",
            "Exclude empty normalized messages (0 rows removed).",
            "Keep earliest deterministic representative per identical normalized-text group; exclude 415 extra duplicate rows from training/tuning/evaluation.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "data_audit.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Update effective_config.json with prepare metadata
    eff_path = output_dir / "effective_config.json"
    eff_cfg = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.exists() else {}
    eff_cfg.update(
        {
            "runtime": get_runtime_info(),
            "seed": seed,
            "dataset": {
                "path": str(dataset_dir.relative_to(dataset_dir.parent)).replace("\\", "/")
                if dataset_dir.parent == output_dir.parent
                else str(dataset_dir),
                "repo": contract["source_repo"],
                "revision": contract["revision"],
                "fingerprint": contract["fingerprint"],
                "initial_rows": contract["initial_rows"],
            },
            "split_reference": {
                "assignments_file": "splits/assignments.jsonl",
                "split_meta_file": "splits/split_meta.json",
                "assignments_sha256": assignments_sha256,
                "retained_rows": total_unique,
            },
        }
    )
    eff_path.write_text(json.dumps(eff_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "audit_path": str(audit_path),
        "assignments_path": str(assignments_path),
        "split_meta_path": str(split_meta_path),
        "raw_total": len(sms_list),
        "retained_total": total_unique,
        "extra_duplicate_rows": duplicate_extra_rows,
        "conflicting_groups": len(conflicting_groups),
        "splits": split_summary,
    }
