"""Shared UI styling, KPI cards, formatting, and export helpers for Streamlit."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import streamlit as st

import config

CUSTOM_CSS = """
<style>
    /* Global layout polish */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .ddsei-hero {
        background: linear-gradient(135deg, #1E1B4B 0%, #312E81 48%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.75rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -10px rgba(30, 27, 75, 0.35);
    }
    .ddsei-hero h1 {
        color: #FFFFFF;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .ddsei-hero p {
        color: #E0E7FF;
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
    }
    .ddsei-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .badge-synthetic {
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #F59E0B;
    }
    .badge-real {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #22C55E;
    }
    .badge-mixed {
        background-color: #E0E7FF;
        color: #3730A3;
        border: 1px solid #6366F1;
    }
    .badge-forecast {
        background-color: #CFFAFE;
        color: #155E75;
        border: 1px solid #06B6D4;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.0rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
        height: 100%;
    }
    .kpi-label {
        color: #64748B;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        color: #0F172A;
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        color: #475569;
        font-size: 0.78rem;
        margin-top: 0.3rem;
    }
    .module-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .module-num {
        color: #4F46E5;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
    }
    .module-title {
        color: #0F172A;
        font-size: 1.0rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .module-desc {
        color: #475569;
        font-size: 0.86rem;
        line-height: 1.45;
    }
    .section-title {
        color: #0F172A;
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0.8rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .callout-note {
        background-color: #EEF2FF;
        border-left: 4px solid #4F46E5;
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        color: #1E1B4B;
        font-size: 0.88rem;
        margin: 0.6rem 0;
    }
    .callout-warn {
        background-color: #FFFBEB;
        border-left: 4px solid #D97706;
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        color: #78350F;
        font-size: 0.88rem;
        margin: 0.6rem 0;
    }
</style>
"""


def inject_custom_css() -> None:
    """Apply consistent SaaS dashboard styling across all pages."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    data_source_mode: str = "synthetic",
) -> None:
    """Render a branded top banner with clear data provenance pill."""
    badge_map = {
        "synthetic": ("SYNTHETIC DEMO DATA", "badge-synthetic"),
        "real": ("UPLOADED USER DATA", "badge-real"),
        "mixed": ("MIXED: REAL + SYNTHETIC DEMO", "badge-mixed"),
        "forecast": ("SIMULATED / FORECASTED TREND DATA", "badge-forecast"),
    }
    badge_label, badge_cls = badge_map.get(data_source_mode, badge_map["synthetic"])
    st.markdown(
        f"""
        <div class="ddsei-hero">
            <span class="ddsei-badge {badge_cls}">{badge_label}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent_color: str = "#4F46E5",
) -> None:
    """Render a clean KPI card with a subtle top color accent."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def infer_data_source_mode(df: pd.DataFrame | None) -> str:
    """Classify active dataset provenance for clear UI labeling."""
    if df is None or df.empty or "data_source" not in df.columns:
        return "synthetic"
    sources = set(df["data_source"].dropna().astype(str).unique())
    has_synth = any("synthetic" in s.lower() or "demo" in s.lower() for s in sources)
    has_real = any("upload" in s.lower() or "api" in s.lower() or "real" in s.lower() for s in sources)
    if has_synth and has_real:
        return "mixed"
    if has_real:
        return "real"
    return "synthetic"


def format_compact_number(num: float | int | None) -> str:
    """Format large numbers concisely (e.g., 1.2M, 45.3K)."""
    if num is None or pd.isna(num):
        return "0"
    n = float(num)
    abs_n = abs(n)
    if abs_n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if abs_n >= 1_000:
        return f"{n / 1_000:.1f}K"
    if abs_n == int(abs_n):
        return f"{int(n):,}"
    return f"{n:,.2f}"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe_name = str(name)[:31]
            frame.to_excel(writer, sheet_name=safe_name, index=False)
    buf.seek(0)
    return buf.read()


def _peek_xlsx_headers_fast(buf: io.BytesIO) -> list[str] | None:
    """Stream-read only row 1 from an .xlsx zip archive in milliseconds (avoids loading huge sharedStrings)."""
    import xml.etree.ElementTree as ET
    import zipfile

    try:
        buf.seek(0)
        with zipfile.ZipFile(buf, "r") as zf:
            names = set(zf.namelist())
            sheet_name = "xl/worksheets/sheet1.xml"
            if sheet_name not in names:
                candidates = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
                if not candidates:
                    return None
                sheet_name = candidates[0]

            # Parse only the first <row> element and stop immediately
            raw_cells: list[tuple[str, str]] = []
            with zf.open(sheet_name) as sf:
                for event, elem in ET.iterparse(sf, events=("end",)):
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "c":
                        ctype = elem.attrib.get("t", "")
                        val = ""
                        for child in elem:
                            ctag = child.tag.rsplit("}", 1)[-1]
                            if ctag == "v" and child.text is not None:
                                val = child.text
                                break
                            if ctag == "is":
                                val = "".join(child.itertext())
                                break
                        raw_cells.append((ctype, val))
                    elif tag == "row":
                        break

            if not raw_cells:
                return []

            needed_sst: set[int] = set()
            for ctype, val in raw_cells:
                if ctype == "s" and val.isdigit():
                    needed_sst.add(int(val))

            sst_map: dict[int, str] = {}
            if needed_sst and "xl/sharedStrings.xml" in names:
                max_idx = max(needed_sst)
                idx = 0
                with zf.open("xl/sharedStrings.xml") as stf:
                    for _, elem in ET.iterparse(stf, events=("end",)):
                        if elem.tag.rsplit("}", 1)[-1] == "si":
                            if idx in needed_sst:
                                sst_map[idx] = "".join(elem.itertext())
                            elem.clear()
                            if idx >= max_idx or len(sst_map) == len(needed_sst):
                                break
                            idx += 1

            headers: list[str] = []
            for ctype, val in raw_cells:
                if ctype == "s" and val.isdigit():
                    text_val = sst_map.get(int(val), "")
                else:
                    text_val = val
                text_val = str(text_val).strip()
                if text_val:
                    headers.append(text_val)
            return headers
    except Exception:
        return None


def peek_uploaded_columns(uploaded_file: Any) -> list[str]:
    """Read only header names from CSV or Excel quickly (avoids hanging on huge workbooks)."""
    name = str(getattr(uploaded_file, "name", "")).lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else None
    if raw_bytes is not None:
        buf = io.BytesIO(raw_bytes)
    else:
        buf = uploaded_file
        if hasattr(buf, "seek"):
            buf.seek(0)

    if name.endswith(".csv"):
        try:
            df_head = pd.read_csv(buf, nrows=0)
        except UnicodeDecodeError:
            buf.seek(0)
            df_head = pd.read_csv(buf, nrows=0, encoding="latin-1")
        return [str(c) for c in df_head.columns]
    if name.endswith(".xlsx"):
        if isinstance(buf, io.BytesIO):
            fast_cols = _peek_xlsx_headers_fast(buf)
            if fast_cols is not None:
                return fast_cols
            buf.seek(0)
        import openpyxl

        wb = openpyxl.load_workbook(buf, read_only=True, data_only=True)
        try:
            ws = wb.active
            first_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ())
            return [str(c).strip() for c in first_row if c is not None and str(c).strip() != ""]
        finally:
            wb.close()
    if name.endswith(".xls"):
        df_head = pd.read_excel(buf, nrows=0)
        return [str(c) for c in df_head.columns]
    raise ValueError(f"Unsupported file format for '{name}'. Upload a .csv or .xlsx file.")


def safe_read_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """Read CSV or Excel file objects safely with clear error messaging."""
    name = str(getattr(uploaded_file, "name", "")).lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else None
    buf = io.BytesIO(raw_bytes) if raw_bytes is not None else uploaded_file
    if raw_bytes is None and hasattr(buf, "seek"):
        buf.seek(0)

    if name.endswith(".csv"):
        try:
            return pd.read_csv(buf)
        except UnicodeDecodeError:
            buf.seek(0)
            return pd.read_csv(buf, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(buf)
    raise ValueError(f"Unsupported file format for '{name}'. Upload a .csv or .xlsx file.")
