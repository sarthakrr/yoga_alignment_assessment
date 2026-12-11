"""Assessment history persistence, CSV export, and ReportLab PDF report generation."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.helpers import ASSESSMENT_HISTORY_CSV, DATA_DIR, load_alignment_rules, utc_iso_now

HISTORY_COLUMNS = [
    "session_id",
    "date_utc",
    "asana_id",
    "asana_name",
    "source_type",
    "duration_seconds",
    "overall_score",
    "classification",
    "measurement_coverage",
    "mean_confidence",
    "validation_status",
    "identified_corrections",
]


class AssessmentHistoryManager:
    """Reads, appends, and exports assessment session history."""

    def __init__(self, csv_path: Path = ASSESSMENT_HISTORY_CSV) -> None:
        self.csv_path = csv_path
        self.sessions_dir = self.csv_path.parent / "sessions"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def load_history(self) -> pd.DataFrame:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return pd.DataFrame(columns=HISTORY_COLUMNS)
        try:
            df = pd.read_csv(self.csv_path)
            for col in HISTORY_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            return df[HISTORY_COLUMNS]
        except Exception:
            return pd.DataFrame(columns=HISTORY_COLUMNS)

    def append_record(self, record: Dict[str, Any]) -> pd.DataFrame:
        df = self.load_history()
        row = {col: record.get(col) for col in HISTORY_COLUMNS}
        if not row.get("date_utc"):
            row["date_utc"] = utc_iso_now()
        if not row.get("session_id"):
            row["session_id"] = f"ya-{len(df) + 1:04d}"
        new_df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        new_df.to_csv(self.csv_path, index=False)
        return new_df

    def save_session_detail(
        self,
        record: Dict[str, Any],
        joints: List[Dict[str, Any]],
        key_frames_rgb: Optional[Dict[str, np.ndarray]] = None,
        angle_timeline: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Persist CSV summary row plus rich per-session JSON and real captured frame JPEGs."""
        df = self.load_history()
        sid = record.get("session_id") or f"ya-{len(df) + 1:04d}"
        record["session_id"] = sid
        if not record.get("date_utc"):
            record["date_utc"] = utc_iso_now()

        self.append_record(record)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        saved_frames: Dict[str, str] = {}
        if key_frames_rgb:
            for tag, rgb_arr in key_frames_rgb.items():
                if rgb_arr is not None and rgb_arr.size > 0:
                    img_path = self.sessions_dir / f"{sid}_{tag}.jpg"
                    cv2.imwrite(str(img_path), cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))
                    saved_frames[tag] = str(img_path)

        payload = {
            **{col: record.get(col) for col in HISTORY_COLUMNS},
            "joints": joints,
            "angle_timeline": angle_timeline or [],
            "frames": saved_frames,
        }
        json_path = self.sessions_dir / f"{sid}.json"
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        return sid

    def load_session_detail(self, session_id: str) -> Optional[Dict[str, Any]]:
        json_path = self.sessions_dir / f"{session_id}.json"
        if not json_path.exists():
            return None
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    def list_detailed_sessions(self, asana_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load saved sessions (merging JSON detail if present, else CSV summary)."""
        df = self.load_history()
        if df.empty:
            return []
        if asana_id:
            df = df[df["asana_id"] == asana_id]
        sessions: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            sid = str(row["session_id"])
            detail = self.load_session_detail(sid)
            if detail is not None:
                sessions.append(detail)
            else:
                sessions.append(
                    {
                        **row.to_dict(),
                        "joints": [],
                        "angle_timeline": [],
                        "frames": {},
                    }
                )
        return sessions

    def export_csv_bytes(self) -> bytes:
        df = self.load_history()
        return df.to_csv(index=False).encode("utf-8")


class PDFReportGenerator:
    """Generates clean, research-grade PDF assessment reports using ReportLab."""

    def build_report_bytes(
        self,
        asana_config: Dict[str, Any],
        session_record: Dict[str, Any],
        joint_rows: List[Dict[str, Any]],
    ) -> bytes:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.65 * inch,
            leftMargin=0.65 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "YATitle",
            parent=styles["Heading1"],
            fontSize=20,
            textColor=colors.HexColor("#263D35"),
            spaceAfter=4,
        )
        subtitle_style = ParagraphStyle(
            "YASubtitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#55715E"),
            spaceAfter=12,
        )
        section_style = ParagraphStyle(
            "YASection",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#263D35"),
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "YABody",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#26332C"),
        )

        story: List[Any] = [
            Paragraph("YOGAALIGN — Posture Alignment Assessment Report", title_style),
            Paragraph("Find your balance. Perfect your alignment.", subtitle_style),
        ]

        score_val = session_record.get("overall_score")
        has_score = score_val is not None and pd.notna(score_val) and np.isfinite(float(score_val))
        score_str = f"{float(score_val):.1f} / 100" if has_score else "Unable to Assess"
        cov_val = session_record.get("measurement_coverage")
        has_cov = cov_val is not None and pd.notna(cov_val) and np.isfinite(float(cov_val))
        cov_str = f"{float(cov_val) * 100:.0f}%" if has_cov else "N/A"
        conf_val = session_record.get("mean_confidence")
        has_conf = conf_val is not None and pd.notna(conf_val) and np.isfinite(float(conf_val))
        conf_str = f"{float(conf_val) * 100:.0f}%" if has_conf else "N/A"

        summary_data = [
            ["Asana", f"{asana_config.get('sanskrit_name')} ({asana_config.get('english_name')})"],
            ["Assessment Date (UTC)", str(session_record.get("date_utc", utc_iso_now()))],
            ["Duration", f"{float(session_record.get('duration_seconds', 0.0)):.1f} s"],
            ["Overall Alignment Score", score_str],
            ["Classification", str(session_record.get("classification", "N/A"))],
            ["Measurement Coverage", cov_str],
            ["Mean Landmark Confidence", conf_str],
            ["Reference Status", str(asana_config.get("validation_status", "provisional")).upper()],
        ]
        summary_table = Table(summary_data, colWidths=[2.2 * inch, 4.6 * inch])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5EFE5")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#26332C")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8D0C2")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(summary_table)

        story.append(Paragraph("Joint-Wise Angle Analysis", section_style))
        if joint_rows:
            table_rows = [["Joint / Segment", "Detected", "Target", "Acceptable Range", "Deviation", "Status"]]
            for jr in joint_rows:
                cur = jr.get("current_angle", jr.get("mean_detected_angle"))
                cur_s = f"{float(cur):.1f}°" if cur is not None else "N/A"
                tgt = jr.get("target_angle")
                tgt_s = f"{float(tgt):.1f}°" if tgt is not None else "N/A"
                rng_s = str(jr.get("acceptable_range", ""))
                if not rng_s and jr.get("min_acceptable") is not None:
                    rng_s = f"{float(jr['min_acceptable']):.0f}°–{float(jr['max_acceptable']):.0f}°"
                dev = jr.get("deviation_deg", jr.get("mean_deviation_deg"))
                dev_s = f"{float(dev):.1f}°" if dev is not None else "N/A"
                st_s = str(jr.get("status", "assessed")).title()
                table_rows.append([str(jr.get("label", jr.get("joint_key", ""))), cur_s, tgt_s, rng_s, dev_s, st_s])

            j_table = Table(table_rows, colWidths=[1.9 * inch, 0.85 * inch, 0.8 * inch, 1.25 * inch, 0.85 * inch, 1.15 * inch])
            j_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263D35")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#F5EFE5")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D8D0C2")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAF7F1")]),
                        ("PADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(j_table)
        else:
            story.append(Paragraph("No joint-level measurements recorded in this session.", body_style))

        story.append(Paragraph("Key Corrective Guidance", section_style))
        corr_text = str(session_record.get("identified_corrections") or "No major deviations recorded.")
        story.append(Paragraph(corr_text, body_style))

        story.append(Spacer(1, 14))
        disclaimer = load_alignment_rules().get("safety_and_limitations", {}).get("therapeutic_disclaimer", "")
        story.append(Paragraph(f"<b>Therapeutic & Research Notice:</b> {disclaimer}", body_style))

        doc.build(story)
        return buffer.getvalue()
