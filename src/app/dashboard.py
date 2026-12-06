"""Streamlit UI for VisionInspect AI industrial CAD-to-real inspection dashboard."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app.components import (
    InspectionBundle,
    extract_component_roi_crops,
    list_available_samples,
    run_inspection_bundle,
    validate_custom_upload,
)
from src.app.report_generator import (
    KNOWN_LIMITATIONS,
    encode_bgr_to_png_bytes,
    report_to_csv_bytes,
    report_to_json_bytes,
)

STATUS_HEX: dict[str, str] = {
    "PRESENT": "#22C55E",
    "ABSENT": "#EF4444",
    "UNCERTAIN": "#FACC15",
    "LOW_VISIBILITY": "#9CA3AF",
    "OCCLUDED_IN_CAD_VIEW": "#475569",
}

ALL_STATUSES = [
    "PRESENT",
    "ABSENT",
    "UNCERTAIN",
    "LOW_VISIBILITY",
    "OCCLUDED_IN_CAD_VIEW",
]


def _inject_industrial_css() -> None:
    """Apply clean dark industrial styling with subtle borders and status badges."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #111317;
            color: #E5E7EB;
        }
        .vi-header {
            border-bottom: 1px solid #2A2F3A;
            padding-bottom: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .vi-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #F9FAFB;
            margin: 0;
        }
        .vi-subtitle {
            font-size: 0.95rem;
            color: #9CA3AF;
            margin: 0.2rem 0 0 0;
        }
        .vi-card {
            background-color: #1A1D24;
            border: 1px solid #2A2F3A;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .vi-badge {
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _status_badge_html(status: str) -> str:
    """Render an inline HTML badge with consistent status color."""
    color = STATUS_HEX.get(status, "#9CA3AF")
    if status == "OCCLUDED_IN_CAD_VIEW":
        return (
            f'<span class="vi-badge" style="background:#1E293B;color:#CBD5E1;'
            f'border:1px dashed #64748B;">{status}</span>'
        )
    text_col = "#0B0F14" if status in ("PRESENT", "UNCERTAIN", "LOW_VISIBILITY") else "#FFFFFF"
    return f'<span class="vi-badge" style="background:{color};color:{text_col};">{status}</span>'


@st.cache_data(show_spinner=False)
def _cached_run_inspection(
    case_name: str,
    cad_path_str: str,
    mask_path_str: str,
    json_path_str: str,
    real_path_str: str,
    output_root_str: str,
    min_visible_area_px: int,
    present_threshold: float,
    absent_threshold: float,
    washer_present_threshold: float,
    washer_absent_threshold: float,
) -> InspectionBundle:
    """Cache inspection results by sample and configuration to prevent recomputation."""
    return run_inspection_bundle(
        case_name=case_name,
        cad_path=Path(cad_path_str),
        mask_path=Path(mask_path_str),
        json_path=Path(json_path_str),
        real_path=Path(real_path_str),
        output_root=Path(output_root_str),
        min_visible_area_px=min_visible_area_px,
        present_threshold=present_threshold,
        absent_threshold=absent_threshold,
        washer_present_threshold=washer_present_threshold,
        washer_absent_threshold=washer_absent_threshold,
    )


def _build_components_dataframe(bundle: InspectionBundle) -> pd.DataFrame:
    """Convert component verification results into a structured DataFrame."""
    rows: list[dict[str, Any]] = []
    for r in bundle.results:
        vis_status = (
            "OCCLUDED_IN_CAD_VIEW"
            if r.pixel_area == 0
            else ("LOW_VISIBILITY" if r.status == "LOW_VISIBILITY" else "INSPECTABLE")
        )
        rows.append(
            {
                "Stencil": r.stencil_value,
                "Component Name": r.name,
                "Category": r.category,
                "Pixel Area": r.pixel_area,
                "Visibility Status": vis_status,
                "Detection Result": r.status,
                "Heuristic Score (Not Prob.)": r.heuristic_score,
                "Evidence Quality": r.evidence_quality,
            }
        )
    return pd.DataFrame(rows)


def _render_overview_page(bundle: InspectionBundle) -> None:
    """Render dynamic overview KPIs, category breakdown, and inspection summary."""
    payload = bundle.report_payload
    counts = payload["status_counts"]
    total = payload["total_mapped_components"]
    n_present = counts.get("PRESENT", 0)
    n_absent = counts.get("ABSENT", 0)
    n_uncertain = counts.get("UNCERTAIN", 0)
    n_low_vis = counts.get("LOW_VISIBILITY", 0)
    n_occluded = counts.get("OCCLUDED_IN_CAD_VIEW", 0)

    inspectable_total = max(1, total - n_occluded - n_low_vis)
    inspectable_decided = n_present + n_absent
    coverage_pct = (inspectable_decided / inspectable_total) * 100.0

    st.subheader(f"Overview — {bundle.case_name} / {bundle.sample_name}")

    cols = st.columns(7)
    cols[0].metric("Total Mapped", total)
    cols[1].metric("PRESENT", n_present)
    cols[2].metric("ABSENT", n_absent)
    cols[3].metric("UNCERTAIN", n_uncertain)
    cols[4].metric("LOW_VISIBILITY", n_low_vis)
    cols[5].metric("OCCLUDED (CAD)", n_occluded)
    cols[6].metric("Inspectable Coverage", f"{coverage_pct:.1f}%")

    reg = payload["registration_metrics"]
    if not reg["success"]:
        st.error(
            f"Registration failed ({reg.get('failure_reason', 'unknown')}). "
            "Inspectable components were conservatively marked UNCERTAIN."
        )
    else:
        st.info(
            f"Registration: **{reg['method_used']}** | Gradient NCC: **{reg['gradient_ncc']:.3f}** | "
            f"Edge Overlap: **{reg['edge_overlap_score']:.3f}** | "
            f"Decided {inspectable_decided}/{inspectable_total} inspectable components."
        )

    st.markdown("#### Category-Wise Breakdown")
    df = _build_components_dataframe(bundle)
    categories = ["BOLT", "NUT", "WASHER", "PLATE", "OTHER"]
    cat_rows = []
    for cat in categories:
        sub = df[df["Category"] == cat]
        cat_rows.append(
            {
                "Category": cat,
                "Total": len(sub),
                "PRESENT": int((sub["Detection Result"] == "PRESENT").sum()),
                "ABSENT": int((sub["Detection Result"] == "ABSENT").sum()),
                "UNCERTAIN": int((sub["Detection Result"] == "UNCERTAIN").sum()),
                "LOW_VISIBILITY": int((sub["Detection Result"] == "LOW_VISIBILITY").sum()),
                "OCCLUDED_IN_CAD_VIEW": int((sub["Detection Result"] == "OCCLUDED_IN_CAD_VIEW").sum()),
            }
        )
    cat_df = pd.DataFrame(cat_rows)

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.dataframe(cat_df, use_container_width=True, hide_index=True)
    with c_right:
        fig, ax = plt.subplots(figsize=(6.0, 3.2), facecolor="#1A1D24")
        ax.set_facecolor("#1A1D24")
        y_pos = range(len(categories))
        left_acc = [0] * len(categories)
        for status in ALL_STATUSES:
            vals = cat_df[status].tolist()
            ax.barh(
                y_pos,
                vals,
                left=left_acc,
                color=STATUS_HEX[status],
                label=status,
                edgecolor="#111317",
            )
            left_acc = [a + b for a, b in zip(left_acc, vals)]
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(categories, color="#E5E7EB", fontsize=9)
        ax.tick_params(axis="x", colors="#9CA3AF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#2A2F3A")
        ax.spines["bottom"].set_color("#2A2F3A")
        ax.legend(
            loc="lower right",
            fontsize=7,
            facecolor="#111317",
            edgecolor="#2A2F3A",
            labelcolor="#E5E7EB",
        )
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def _render_visual_inspection_page(bundle: InspectionBundle) -> None:
    """Render CAD, real, segmentation overlay, annotated real, and registration overlay."""
    st.subheader(f"Visual Inspection — {bundle.case_name} / {bundle.sample_name}")
    reg = bundle.report_payload["registration_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reg Success", "YES" if reg["success"] else "NO")
    m2.metric("Method", reg["method_used"])
    m3.metric("Gradient NCC", f"{reg['gradient_ncc']:.4f}")
    m4.metric("Edge Overlap", f"{reg['edge_overlap_score']:.4f}")

    view_mode = st.radio(
        "Inspection Layout",
        ["Side-by-Side Comparison", "Full-Width Single View"],
        horizontal=True,
    )

    if view_mode == "Side-by-Side Comparison":
        r1c1, r1c2 = st.columns(2)
        r1c1.image(bundle.cad_display_rgb, caption="CAD Reference (FG_00)", use_container_width=True)
        r1c2.image(bundle.real_display_rgb, caption=f"Real Assembly ({bundle.sample_name})", use_container_width=True)

        r2c1, r2c2 = st.columns(2)
        r2c1.image(bundle.cad_seg_overlay_display_rgb, caption="CAD Segmentation Overlay", use_container_width=True)
        r2c2.image(bundle.annotated_real_display_rgb, caption="Annotated Real Detection Result", use_container_width=True)

        st.image(bundle.reg_overlay_display_rgb, caption="CAD-to-Real Registration Overlay (Cyan = CAD Edges)", use_container_width=True)
    else:
        choice = st.selectbox(
            "Select Full-Width Image",
            [
                "Annotated Real Detection Result",
                "CAD-to-Real Registration Overlay",
                "CAD Segmentation Overlay",
                "CAD Reference",
                "Real Assembly",
            ],
        )
        img_map = {
            "Annotated Real Detection Result": bundle.annotated_real_display_rgb,
            "CAD-to-Real Registration Overlay": bundle.reg_overlay_display_rgb,
            "CAD Segmentation Overlay": bundle.cad_seg_overlay_display_rgb,
            "CAD Reference": bundle.cad_display_rgb,
            "Real Assembly": bundle.real_display_rgb,
        }
        st.image(img_map[choice], caption=choice, use_container_width=True)


def _render_component_explorer_page(bundle: InspectionBundle) -> None:
    """Render searchable/filterable component table and detailed ROI/cue inspector."""
    st.subheader("Component Explorer & Detail")
    df = _build_components_dataframe(bundle)

    f1, f2, f3 = st.columns([1.4, 1.4, 1.0])
    search_text = f1.text_input("Search component name or stencil ID", "")
    status_filter = f2.multiselect(
        "Filter by Detection Result",
        ALL_STATUSES,
        default=ALL_STATUSES,
    )
    cat_filter = f3.multiselect(
        "Filter by Category",
        ["BOLT", "NUT", "WASHER", "PLATE", "OTHER"],
        default=["BOLT", "NUT", "WASHER", "PLATE", "OTHER"],
    )

    filtered = df[
        df["Detection Result"].isin(status_filter) & df["Category"].isin(cat_filter)
    ]
    if search_text.strip():
        q = search_text.strip().lower()
        filtered = filtered[
            filtered["Component Name"].str.lower().str.contains(q)
            | filtered["Stencil"].astype(str).str.contains(q)
        ]

    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Component Detail")
    if filtered.empty:
        st.warning("No components match the current filter criteria.")
        return

    options = [
        f"[{int(row['Stencil']):02d}] {row['Component Name']} ({row['Detection Result']})"
        for _, row in filtered.iterrows()
    ]
    selected_label = st.selectbox("Select Component to Inspect", options)
    selected_stencil = int(selected_label.split("]")[0].lstrip("["))
    res_map = {r.stencil_value: r for r in bundle.results}
    res = res_map[selected_stencil]

    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(f"**Component:** `{res.name}` (Stencil `{res.stencil_value}`)")
    d2.markdown(f"**Status:** {_status_badge_html(res.status)}", unsafe_allow_html=True)
    d3.metric("Heuristic Score (Not Prob.)", f"{res.heuristic_score:.3f}" if res.heuristic_score is not None else "N/A")
    d4.metric("Evidence Quality", f"{res.evidence_quality:.3f}" if res.evidence_quality is not None else "N/A")

    st.markdown(f"**Engine Explanation:** {res.reason}")

    cad_crop, real_crop, mask_crop = extract_component_roi_crops(bundle, selected_stencil)
    c1, c2, c3 = st.columns(3)
    with c1:
        if cad_crop is not None:
            st.image(cad_crop, caption="CAD ROI", use_container_width=True)
        else:
            st.info("No CAD ROI (0 px in CAD mask).")
    with c2:
        if real_crop is not None:
            st.image(real_crop, caption="Projected Real-Image ROI", use_container_width=True)
        else:
            st.info("No projected Real ROI available.")
    with c3:
        if mask_crop is not None:
            st.image(mask_crop, caption="Component Binary Mask", use_container_width=True)
        else:
            st.info("Empty binary mask.")

    if res.evidence is not None:
        st.markdown("#### Visual Cues & Measurements")
        st.json(res.evidence.__dict__ if hasattr(res.evidence, "__dict__") else res.evidence)


def _render_registration_diagnostics_page(bundle: InspectionBundle) -> None:
    """Render registration metrics, transform matrix, feature matches, and diff image."""
    st.subheader("Registration Diagnostics")
    reg = bundle.report_payload["registration_metrics"]

    if not reg["success"]:
        st.error(
            "REGISTRATION FAILED — Component detection may be unreliable. "
            "All inspectable components have been marked UNCERTAIN rather than ABSENT."
        )
    else:
        st.success(f"Registration succeeded via `{reg['method_used']}`.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transform Type", reg["transform_type"])
    c2.metric("Gradient NCC", f"{reg['gradient_ncc']:.4f}")
    c3.metric("Edge Overlap", f"{reg['edge_overlap_score']:.4f}")
    c4.metric("ECC Correlation", f"{reg['ecc_correlation']:.4f}")
    c5.metric("ORB Inliers / Matches", f"{reg['orb_inliers']} / {reg['orb_good_matches']}")

    st.markdown("#### 3×3 Transformation Matrix (Full-Resolution CAD → Real)")
    st.dataframe(pd.DataFrame(bundle.transform_matrix), use_container_width=True, hide_index=True)

    v1, v2 = st.columns(2)
    v1.image(bundle.feature_match_display_rgb, caption="ORB Gradient Feature Matches", use_container_width=True)
    v2.image(bundle.reg_diff_display_rgb, caption="Edge Difference Visualization (Green=Real, Red=CAD, Yellow=Aligned)", use_container_width=True)


def _render_reports_page(bundle: InspectionBundle) -> None:
    """Render downloadable JSON, CSV, and PNG artifacts."""
    st.subheader("Report Generation & Downloads")
    payload = bundle.report_payload
    stem = f"{bundle.case_name}_{Path(bundle.sample_name).stem}"

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.download_button(
        "Download JSON Report",
        data=report_to_json_bytes(payload),
        file_name=f"{stem}_inspection_report.json",
        mime="application/json",
        use_container_width=True,
    )
    d2.download_button(
        "Download CSV Report",
        data=report_to_csv_bytes(payload),
        file_name=f"{stem}_inspection_report.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d3.download_button(
        "Annotated CAD (PNG)",
        data=encode_bgr_to_png_bytes(bundle.annotated_cad_full_bgr),
        file_name=f"{stem}_annotated_cad.png",
        mime="image/png",
        use_container_width=True,
    )
    d4.download_button(
        "Annotated Real (PNG)",
        data=encode_bgr_to_png_bytes(bundle.annotated_real_full_bgr),
        file_name=f"{stem}_annotated_real.png",
        mime="image/png",
        use_container_width=True,
    )
    d5.download_button(
        "Registration Overlay (PNG)",
        data=encode_bgr_to_png_bytes(bundle.reg_overlay_full_bgr),
        file_name=f"{stem}_registration_overlay.png",
        mime="image/png",
        use_container_width=True,
    )

    st.markdown("#### Report Metadata & Documented Limitations")
    st.json(
        {
            "sample_name": payload["sample_name"],
            "case_name": payload["case_name"],
            "timestamp_utc": payload["timestamp_utc"],
            "total_mapped_components": payload["total_mapped_components"],
            "status_counts": payload["status_counts"],
            "limitations": KNOWN_LIMITATIONS,
        }
    )


def _render_custom_upload_page(
    min_vis_px: int,
    present_th: float,
    absent_th: float,
    washer_present_th: float,
    washer_absent_th: float,
) -> None:
    """Render validated custom CAD/Real/Mask/JSON upload section."""
    st.subheader("Custom Dataset Upload")
    st.caption(
        "Upload a custom Real Image, CAD Reference Image, Segmentation Mask, and Component Mapping JSON. "
        "Files are validated before running the inspection engine."
    )

    u1, u2 = st.columns(2)
    real_file = u1.file_uploader("Real Assembly Image (.png, .jpg, .bmp)", type=["png", "jpg", "jpeg", "bmp"])
    cad_file = u2.file_uploader("CAD Reference Image (.png, .jpg, .bmp)", type=["png", "jpg", "jpeg", "bmp"])
    u3, u4 = st.columns(2)
    mask_file = u3.file_uploader("CAD Segmentation Mask (.bmp, .png)", type=["bmp", "png"])
    json_file = u4.file_uploader("Component Mapping JSON (.json)", type=["json"])

    if st.button("Validate & Run Custom Inspection", type="primary"):
        real_bytes = real_file.getvalue() if real_file else None
        cad_bytes = cad_file.getvalue() if cad_file else None
        mask_bytes = mask_file.getvalue() if mask_file else None
        json_bytes = json_file.getvalue() if json_file else None

        ok, errors, warnings = validate_custom_upload(real_bytes, cad_bytes, mask_bytes, json_bytes)
        for w in warnings:
            st.info(w)
        if not ok:
            for err in errors:
                st.error(err)
            return

        with st.spinner("Running VisionInspect AI engine on custom upload..."):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                cad_p = tmp / (cad_file.name if cad_file else "FG_00.png")
                real_p = tmp / (real_file.name if real_file else "BG_00.png")
                mask_p = tmp / (mask_file.name if mask_file else "Mask_00_00.bmp")
                json_p = tmp / "0000.json"

                cad_p.write_bytes(cad_bytes or b"")
                real_p.write_bytes(real_bytes or b"")
                mask_p.write_bytes(mask_bytes or b"")
                json_p.write_bytes(json_bytes or b"")

                bundle = run_inspection_bundle(
                    case_name="CustomUpload",
                    cad_path=cad_p,
                    mask_path=mask_p,
                    json_path=json_p,
                    real_path=real_p,
                    output_root=Path("outputs/app"),
                    min_visible_area_px=min_vis_px,
                    present_threshold=present_th,
                    absent_threshold=absent_th,
                    washer_present_threshold=washer_present_th,
                    washer_absent_threshold=washer_absent_th,
                )
                st.session_state["active_bundle"] = bundle
                st.success(f"Custom inspection complete for {real_p.name}. Switch to Overview or Visual Inspection to explore.")


def render_dashboard() -> None:
    """Main Streamlit entry function for the VisionInspect AI dashboard."""
    st.set_page_config(
        page_title="VISIONINSPECT AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_industrial_css()

    st.markdown(
        '<div class="vi-header">'
        '<h1 class="vi-title">VISIONINSPECT AI</h1>'
        '<p class="vi-subtitle">CAD-to-Real Component Inspection System</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select View",
            [
                "Overview",
                "Visual Inspection",
                "Component Explorer & Detail",
                "Registration Diagnostics",
                "Reports & Exports",
                "Custom Dataset Upload",
            ],
        )

        st.markdown("---")
        st.header("Dataset & Sample")
        dataset_root_str = st.text_input("Dataset Root", value="data/raw/AI_sample_CAD")
        dataset_root = Path(dataset_root_str)

        samples_by_case: dict[str, list[Any]] = {}
        try:
            samples_by_case = list_available_samples(dataset_root)
        except Exception as exc:
            st.error(f"Dataset error: {exc}")

        selected_case = None
        selected_sample_tuple = None
        if samples_by_case:
            selected_case = st.selectbox("Test Case", list(samples_by_case.keys()))
            sample_entries = samples_by_case[selected_case]
            sample_names = [entry[0] for entry in sample_entries]
            selected_sample_name = st.selectbox("Real-Image Sample", sample_names)
            selected_sample_tuple = next(
                entry for entry in sample_entries if entry[0] == selected_sample_name
            )

        st.markdown("---")
        st.header("Inspection Configuration")
        min_vis_px = st.number_input("Low-Visibility Threshold (px)", min_value=10, max_value=5000, value=150, step=10)
        present_th = st.slider("Fastener Present Threshold", 0.30, 0.85, 0.52, 0.02)
        absent_th = st.slider("Fastener Absent Threshold", 0.10, 0.50, 0.34, 0.02)
        washer_present_th = st.slider("Washer Present Threshold", 0.30, 0.85, 0.50, 0.02)
        washer_absent_th = st.slider("Washer Absent Threshold", 0.10, 0.50, 0.32, 0.02)

        run_clicked = st.button("Run Inspection", type="primary", use_container_width=True)

    if selected_sample_tuple is not None:
        sample_name, case_paths, real_path = selected_sample_tuple
        if run_clicked or "active_bundle" not in st.session_state:
            with st.spinner(f"Inspecting {selected_case} / {sample_name}..."):
                st.session_state["active_bundle"] = _cached_run_inspection(
                    case_name=selected_case or "TestCase",
                    cad_path_str=str(case_paths.cad_path),
                    mask_path_str=str(case_paths.mask_path),
                    json_path_str=str(case_paths.json_path),
                    real_path_str=str(real_path),
                    output_root_str="outputs/app",
                    min_visible_area_px=int(min_vis_px),
                    present_threshold=float(present_th),
                    absent_threshold=float(absent_th),
                    washer_present_threshold=float(washer_present_th),
                    washer_absent_threshold=float(washer_absent_th),
                )

    bundle: InspectionBundle | None = st.session_state.get("active_bundle")

    if page == "Custom Dataset Upload":
        _render_custom_upload_page(
            int(min_vis_px),
            float(present_th),
            float(absent_th),
            float(washer_present_th),
            float(washer_absent_th),
        )
        return

    if bundle is None:
        st.warning("No valid dataset loaded. Check Dataset Root or use Custom Dataset Upload.")
        return

    if page == "Overview":
        _render_overview_page(bundle)
    elif page == "Visual Inspection":
        _render_visual_inspection_page(bundle)
    elif page == "Component Explorer & Detail":
        _render_component_explorer_page(bundle)
    elif page == "Registration Diagnostics":
        _render_registration_diagnostics_page(bundle)
    elif page == "Reports & Exports":
        _render_reports_page(bundle)
