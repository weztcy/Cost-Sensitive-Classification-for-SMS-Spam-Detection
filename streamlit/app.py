"""Streamlit dashboard for Cost-Sensitive SMS Spam Detection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sms_spam.predict import predict_records, validate_sms_text  # noqa: E402


st.set_page_config(
    page_title="Deteksi SMS Spam (Cost-Sensitive)",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _artifact_path(*parts: str) -> Path:
    """Resolve an artifact path from project root, falling back to outputs/ if present."""
    direct = PROJECT_ROOT.joinpath(*parts)
    if direct.exists():
        return direct
    legacy = PROJECT_ROOT.joinpath("outputs", *parts)
    if legacy.exists():
        return legacy
    return direct


@st.cache_resource(show_spinner="Memuat model SMS spam...")
def load_bundle() -> tuple[dict[str, Any], dict[str, Any]]:
    model_path = _artifact_path("models", "selected_model.joblib")
    meta_path = _artifact_path("models", "selected_model_meta.json")
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model bundle not found: {model_path}")
    bundle = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return bundle, meta


@st.cache_data(show_spinner=False)
def load_json_artifact(rel_parts: tuple[str, ...]) -> Any:
    path = _artifact_path(*rel_parts)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_experiments_df() -> pd.DataFrame:
    path = _artifact_path("training", "experiments.csv")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_inference_examples() -> list[dict[str, Any]]:
    path = _artifact_path("examples", "inference.jsonl")
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def page_inference() -> None:
    bundle, meta = load_bundle()
    threshold = float(bundle["threshold"])
    model_name = bundle.get("model_name", meta.get("model_name", "logreg_word_char_balanced_c3"))
    score_scale = bundle.get("score_scale", meta.get("score_scale", "uncalibrated_predict_proba_spam"))

    st.title("Deteksi SMS Spam (Cost-Sensitive)")
    st.caption(
        f"Model aktif: `{model_name}` | Kelas positif: `spam` | "
        f"Aturan keputusan: `spam_score >= {threshold:.6f}`"
    )

    st.subheader("1. Uji Inferensi Pesan Tunggal")
    presets = [
        ("Ham: Perpustakaan", "Your library books are due tomorrow."),
        (
            "Spam: Hadiah",
            "CONGRATULATIONS! You have won a $500 gift voucher. Claim now at http://example.invalid/claim or call 0800-000-0000.",
        ),
        (
            "Spam: Huruf Kecil",
            "congratulations! you have won a $500 gift voucher. claim now at http://example.invalid/claim or call 0800-000-0000.",
        ),
        (
            "Spam: Bonus",
            "URGENT: Your mobile account bonus expires tonight! Text WIN to 80000 to unlock your free reward.",
        ),
        ("Uji Input Kosong", "   "),
    ]
    if "sms_input_text" not in st.session_state:
        st.session_state["sms_input_text"] = presets[1][1]

    with st.container(border=True):
        cols = st.columns(5)
        for col, (btn_label, preset_text) in zip(cols, presets):
            if col.button(btn_label, use_container_width=True):
                st.session_state["sms_input_text"] = preset_text

        sms_text = st.text_area(
            "Masukkan teks SMS untuk diklasifikasikan:",
            key="sms_input_text",
            height=90,
            placeholder="Ketik atau tempel pesan SMS di sini...",
        )
        clicked = st.button("Prediksi SMS", type="primary")

    if not sms_text or not sms_text.strip():
        if clicked or sms_text != "":
            st.error("Validasi gagal: field 'sms' kosong atau hanya berisi spasi.")
        else:
            st.info("Masukkan pesan SMS di atas lalu klik **Prediksi SMS**.")
    else:
        try:
            validate_sms_text(sms_text)
            pred = predict_records([{"sms": sms_text}], bundle)[0]
        except Exception as exc:
            st.error(f"Kesalahan inferensi: {exc}")
            pred = None

        if pred is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediksi Label", pred["label"].upper())
            m2.metric("Skor Spam", f"{pred['spam_score']:.6f}")
            m3.metric("Ambang Terpilih", f"{pred['threshold']:.6f}")

            if pred["label"] == "spam":
                st.error(
                    f"Pesan diklasifikasikan sebagai **SPAM** karena `spam_score` "
                    f"({pred['spam_score']:.6f}) ≥ ambang ({pred['threshold']:.6f})."
                )
            else:
                st.success(
                    f"Pesan diklasifikasikan sebagai **HAM** karena `spam_score` "
                    f"({pred['spam_score']:.6f}) < ambang ({pred['threshold']:.6f})."
                )

            st.markdown("**Keluaran Kontrak Inferensi (JSON):**")
            st.json(
                {
                    "label": pred["label"],
                    "spam_score": pred["spam_score"],
                    "threshold": pred["threshold"],
                }
            )
            st.info(
                f"Catatan skala skor: `spam_score` berada pada rentang `[0, 1]` dari "
                f"`predict_proba` regresi logistik dengan `class_weight='balanced'` "
                f"(`{score_scale}`); probabilitas belum dikalibrasi secara terpisah."
            )

    st.subheader("2. Batch Inferensi (File JSONL)")
    uploaded = st.file_uploader(
        'Unggah file `.jsonl` berisi objek `{"sms": "..."}` per baris',
        type=["jsonl", "txt"],
    )
    if uploaded is not None:
        raw_text = uploaded.read().decode("utf-8", errors="replace")
        records = []
        parse_errors = []
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            if not line.strip():
                parse_errors.append(f"Baris {idx}: baris kosong; diharapkan objek JSON dengan field 'sms'.")
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict) or "sms" not in obj:
                    parse_errors.append(f"Baris {idx}: field wajib 'sms' tidak ditemukan.")
                    continue
                validate_sms_text(obj["sms"], line_num=idx)
                records.append(obj)
            except Exception as exc:
                parse_errors.append(f"Baris {idx}: {exc}")
        for err in parse_errors:
            st.error(err)
        if records:
            batch_preds = predict_records(records, bundle)
            st.dataframe(pd.DataFrame(batch_preds), hide_index=True, use_container_width=True)

    st.subheader("3. Contoh Prediksi Buatan (`examples/inference.jsonl`)")
    examples = load_inference_examples()
    if examples:
        ex_preds = predict_records(examples, bundle)
        ex_df = pd.DataFrame(
            [
                {
                    "sms": p["sms"],
                    "label": p["label"],
                    "spam_score": f"{p['spam_score']:.6f}",
                    "threshold": f"{p['threshold']:.6f}",
                }
                for p in ex_preds
            ]
        )
        st.table(ex_df, hide_index=True)


def page_evaluation() -> None:
    st.title("Evaluasi Model & Penyetelan Ambang")

    final_metrics = load_json_artifact(("metrics", "final.json")) or {}
    experiments_df = load_experiments_df()
    selection = load_json_artifact(("training", "selection.json")) or {}

    test_split = final_metrics.get("test_split", {})
    models_block = final_metrics.get("models", {})
    base_m = models_block.get("baseline", {})
    sel_m = models_block.get("selected_model", {})
    sel_tuned = sel_m.get("at_selected_threshold", {})
    sel_def = sel_m.get("at_default_threshold", {})
    comp = final_metrics.get("comparison_summary", {})

    st.caption(
        f"Model terpilih: `{sel_m.get('model_name', 'logreg_word_char_balanced_c3')}` | "
        f"Evaluasi akhir pada split `test` terkunci (n={test_split.get('total_examples', 774)}, "
        f"prevalensi spam={test_split.get('spam_prevalence', 0.1240):.4f})."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Arsitektur Terpilih", "LogReg W+C")
    c2.metric(
        "Test Average Precision",
        f"{sel_m.get('average_precision', 0.0):.4f}",
        f"{comp.get('selected_vs_baseline_ap_diff', 0.0):+.4f} vs baseline",
    )
    c3.metric(
        "Test F2 (Ambang Terpilih)",
        f"{sel_tuned.get('f2', 0.0):.4f}",
        f"{comp.get('selected_tuned_vs_selected_default_f2_diff', 0.0):+.4f} vs ambang 0.50",
    )
    fn_diff = int(sel_tuned.get("fn", 0)) - int(sel_def.get("fn", 0))
    fp_diff = int(sel_tuned.get("fp", 0)) - int(sel_def.get("fp", 0))
    c4.metric(
        "FN / FP pada Test",
        f"FN={sel_tuned.get('fn', 2)} | FP={sel_tuned.get('fp', 1)}",
        f"FN {fn_diff:+d}, FP {fp_diff:+d}",
    )

    st.subheader("Perbandingan Eksperimen Validasi (`experiments.csv`)")
    if not experiments_df.empty:
        exp_rows = []
        for _, r in experiments_df.iterrows():
            exp_rows.append(
                {
                    "Model": r.get("model_name", ""),
                    "Fitur": r.get("feature_mode", ""),
                    "Teks": r.get("preprocess_mode", ""),
                    "Val AP": f"{float(r.get('val_ap', 0.0)):.4f}",
                    "F2 (0.50)": f"{float(r.get('val_default_f2', 0.0)):.4f}",
                    "Ambang": f"{float(r.get('val_best_threshold', 0.0)):.4f}",
                    "F2 (Tuned)": f"{float(r.get('val_best_f2', 0.0)):.4f}",
                    "FP": int(r.get("val_best_fp", 0)),
                    "FN": int(r.get("val_best_fn", 0)),
                    "Status": r.get("status", "ok"),
                }
            )
        st.dataframe(pd.DataFrame(exp_rows), hide_index=True, use_container_width=True)

    sel_val = selection.get("selected_model", {})
    val_def = sel_val.get("val_default_metrics", {})
    val_sel = sel_val.get("val_selected_metrics", {})
    base_val = selection.get("baseline", {})
    st.info(
        f"Selected '{sel_val.get('model_name', 'logreg_word_char_balanced_c3')}' with highest "
        f"validation AP ({sel_val.get('val_ap', 0.990654):.6f} vs baseline {base_val.get('val_ap', 0.938399):.6f}). "
        f"Threshold tuned on validation from 0.5000 (F2={val_def.get('f2', 0.9504):.4f}, "
        f"FP={val_def.get('fp', 4)}, FN={val_def.get('fn', 5)}) to "
        f"{sel_val.get('selected_threshold', 0.3613):.4f} (F2={val_sel.get('f2', 0.9592):.4f}, "
        f"FP={val_sel.get('fp', 8)}, FN={val_sel.get('fn', 3)})."
    )

    st.subheader(f"Perbandingan Performa pada Test Split (n={test_split.get('total_examples', 774)})")
    test_rows = []
    for m_block in (base_m, sel_m):
        mname = m_block.get("model_name", "")
        ap = float(m_block.get("average_precision", 0.0))
        for tag, key in (("Bawaan", "at_default_threshold"), ("Validasi", "at_selected_threshold")):
            sub = m_block.get(key, {})
            if not sub:
                continue
            thr = float(sub.get("threshold", 0.5))
            thr_str = f"{thr:.2f}" if tag == "Bawaan" else f"{thr:.4f}"
            test_rows.append(
                {
                    "Model": mname,
                    "Ambang": f"{tag} ({thr_str})",
                    "AP": f"{ap:.4f}",
                    "Precision": f"{float(sub.get('precision', 0.0)):.4f}",
                    "Recall": f"{float(sub.get('recall', 0.0)):.4f}",
                    "F1": f"{float(sub.get('f1', 0.0)):.4f}",
                    "F2": f"{float(sub.get('f2', 0.0)):.4f}",
                    "FPR": f"{float(sub.get('fpr', 0.0)):.4f}",
                    "FP": int(sub.get("fp", 0)),
                    "FN": int(sub.get("fn", 0)),
                }
            )
    if test_rows:
        st.dataframe(pd.DataFrame(test_rows), hide_index=True, use_container_width=True)

    st.subheader("Grafik Validasi & Evaluasi Test")
    g1, g2 = st.columns(2)
    with g1:
        p2 = _artifact_path("figures", "02_validation_thresholds.png")
        if p2.exists():
            st.image(str(p2), use_container_width=True)
    with g2:
        p3 = _artifact_path("figures", "03_test_precision_recall.png")
        if p3.exists():
            st.image(str(p3), use_container_width=True)

    p4 = _artifact_path("figures", "04_test_confusion_matrices.png")
    if p4.exists():
        st.image(str(p4), use_container_width=True)


def page_audit() -> None:
    st.title("Audit Data, Kebocoran & Analisis Kesalahan")

    audit = load_json_artifact(("data_audit.json",)) or {}
    final_metrics = load_json_artifact(("metrics", "final.json")) or {}

    contract = audit.get("contract", {})
    raw_stats = audit.get("raw_stats", {})
    dup_audit = audit.get("duplication_and_conflict_audit", {})
    split_audit = audit.get("split_audit", {})
    near_tpl = dup_audit.get("near_template_audit", {})
    overlap = split_audit.get("overlap_across_splits", {})
    overlap_sum = sum(int(v) for v in overlap.values()) if overlap else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baris Awal", f"{contract.get('initial_rows', 5574):,}")
    m2.metric("Baris Unik Tersisa", f"{split_audit.get('final_retained_rows', 5159):,}")
    m3.metric("Duplikat Dihapus", f"{dup_audit.get('extra_duplicate_rows', 415):,}")
    m4.metric(
        "Konflik Label / Overlap",
        f"{dup_audit.get('conflicting_label_groups_count', 0)} / {overlap_sum}",
    )

    st.markdown(
        f"Sumber: `{contract.get('source_repo', 'ucirvine/sms_spam')}` | "
        f"Revisi: `{contract.get('revision', '')}` | "
        f"Teks Kosong: `{raw_stats.get('empty_raw_count', 0)}` | "
        f"Keluarga Template Mirip: {near_tpl.get('spam_template_families', 17)} keluarga spam "
        f"({near_tpl.get('extra_template_variants', 22)} varian angka/URL tambahan)"
    )

    c_left, c_right = st.columns([1.0, 1.0])
    with c_left:
        st.subheader("Distribusi Kelas Setelah Deduplikasi")
        p1 = _artifact_path("figures", "01_sms_class_balance.png")
        if p1.exists():
            st.image(str(p1), use_container_width=True)

    with c_right:
        st.subheader("Indikator Permukaan (Data Awal, n=5.574)")
        surf = raw_stats.get("surface_indicators", {})
        ham_p = surf.get("ham", {}).get("proportions", {})
        spam_p = surf.get("spam", {}).get("proportions", {})
        tot_p = surf.get("overall", {}).get("proportions", {})
        indicators = [
            "has_digit",
            "has_phone",
            "has_url",
            "has_currency",
            "has_exclamation",
            "has_email",
        ]
        surf_rows = [
            {
                "Indikator": ind,
                "Ham (%)": f"{round(100.0 * float(ham_p.get(ind, 0.0)), 2):.4f}",
                "Spam (%)": f"{round(100.0 * float(spam_p.get(ind, 0.0)), 2):.4f}",
                "Total (%)": f"{round(100.0 * float(tot_p.get(ind, 0.0)), 2):.4f}",
            }
            for ind in indicators
        ]
        st.dataframe(pd.DataFrame(surf_rows), hide_index=True, use_container_width=True)
        st.info(near_tpl.get("generalization_note", ""))

    st.subheader("Contoh Kesalahan pada Test Split (Detail Kontak Disamarkan)")
    sel_m = final_metrics.get("models", {}).get("selected_model", {})
    err_block = sel_m.get("error_analysis_at_selected", {})
    err_counts = err_block.get("counts", {})
    sel_thr = sel_m.get("at_selected_threshold", {}).get("threshold", 0.3613)
    def_fn = sel_m.get("at_default_threshold", {}).get("fn", 4)
    sel_fn = err_counts.get("fn", 2)

    st.markdown(
        f"**Pada Ambang Terpilih ({sel_thr:.4f}):** FP = {err_counts.get('fp', 1)} "
        f"(Ham Terblokir), FN = {sel_fn} (Spam Lolos), TP = {err_counts.get('tp', 94)}, "
        f"TN = {err_counts.get('tn', 677)}."
    )

    def _fmt_err_table(items: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "example_id": it.get("example_id", ""),
                    "spam_score": f"{float(it.get('spam_score', 0.0)):.4f}",
                    "char_length": int(it.get("char_length", 0)),
                    "pattern_tags": ", ".join(it.get("pattern_tags", [])),
                    "masked_sms": it.get("masked_sms", ""),
                }
                for it in items
            ]
        )

    fps = err_block.get("false_positives", [])
    fns = err_block.get("false_negatives", [])
    st.markdown("**False Positives (Pesan Ham yang Salah Ditandai Spam):**")
    if fps:
        st.table(_fmt_err_table(fps), hide_index=True)
    st.markdown("**False Negatives (Pesan Spam yang Lolos sebagai Ham):**")
    if fns:
        st.table(_fmt_err_table(fns), hide_index=True)

    caught = int(def_fn) - int(sel_fn)
    st.markdown(
        f"**Bandingkan dengan Ambang Bawaan (0.5000):** FN berjumlah {def_fn} dan "
        f"{caught} pesan spam tambahan tertangkap setelah ambang diturunkan ke {sel_thr:.4f}."
    )


def main() -> None:
    pages = [
        st.Page(page_inference, title="Inferensi SMS", icon="📩"),
        st.Page(page_evaluation, title="Evaluasi & Ambang", icon="📊"),
        st.Page(page_audit, title="Audit Data & Kesalahan", icon="🔍"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
