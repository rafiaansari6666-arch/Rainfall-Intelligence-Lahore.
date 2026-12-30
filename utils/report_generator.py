"""Automated PDF Research Report Generator using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config
from utils.interpolation_methods import (
    build_utm_grid,
    grid_to_png_bytes,
    idw_predict,
    leave_one_out_cv,
    ordinary_kriging_predict,
    prepare_interpolation_points,
    spline_predict,
)
from utils.mapping import prepare_station_map_data
from utils.prediction_models import prepare_monthly_series, train_and_evaluate_models
from utils.rainfall_statistics import (
    analyze_series_trend,
    compute_annual_summary,
    compute_dashboard_summary,
    compute_monthly_distribution,
    explain_trend_plain_english,
)

NAVY = colors.HexColor("#1E3A8A")
BLUE = colors.HexColor("#2563EB")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _bar_chart_drawing(
    labels: list[str], values: list[float], title: str, width: float = 460, height: float = 175
) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(String(10, height - 14, title, fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 28
    chart.width = width - 60
    chart.height = height - 55
    chart.data = [values]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 30
    chart.categoryAxis.labels.dy = -6
    chart.valueAxis.valueMin = 0
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = BLUE
    chart.bars[0].strokeColor = NAVY
    drawing.add(chart)
    return drawing


def generate_pdf_report(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    quality_report: dict[str, Any],
) -> bytes:
    """Generate a comprehensive PDF research report from actual Lahore rainfall datasets."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.6 * inch,
        title=config.APP_TITLE,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], textColor=NAVY, fontSize=20, spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=6)

    story: list[Any] = []

    # 1. Title & Metadata
    story.append(Paragraph(config.APP_TITLE, title_style))
    story.append(Paragraph(config.APP_SUBTITLE, body_style))
    story.append(
        Paragraph(
            f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
            f"<b>Study Area:</b> Lahore, Pakistan (Station Network) | "
            f"<b>Data Source:</b> {config.DATA_FOLDER}",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    if wide_df.empty or long_df.empty:
        story.append(Paragraph("No valid rainfall datasets were available when generating this report.", body_style))
        doc.build(story)
        return buf.getvalue()

    summary = compute_dashboard_summary(wide_df, long_df)
    annual_df = compute_annual_summary(wide_df)
    monthly_df = compute_monthly_distribution(long_df)

    # 2. Study Overview & Data Quality
    story.append(Paragraph("1. Study Period, Station Coverage & Data-Quality Summary", h2_style))
    mapped_count = int(stations_df["latitude"].notna().sum())
    unmapped_count = int(stations_df["latitude"].isna().sum())
    overview_rows = [
        ["Metric", "Value"],
        ["Study Period", f"{summary['study_start']} – {summary['study_end']} ({wide_df['year'].nunique()} years)"],
        ["Monitoring Stations", f"{summary['num_stations']} total ({mapped_count} mapped, {unmapped_count} unmapped)"],
        ["Files Loaded", f"{quality_report['files_loaded']} / {quality_report['files_total']} (Failed: {quality_report['files_failed']})"],
        ["Total Monthly Observations", f"{summary['total_monthly_observations']:,} ({summary['total_station_year_records']} station-year records)"],
        ["Missing Monthly Cells", f"{quality_report['missing_monthly_cells']}"],
        ["Duplicate Station-Year Records", f"{quality_report['duplicate_station_years']}"],
        ["Negative Rainfall Values", f"{quality_report['negative_rainfall_values']}"],
    ]
    story.append(_styled_table(overview_rows, col_widths=[2.6 * inch, 4.3 * inch]))
    story.append(Spacer(1, 8))

    # 3. Historical Rainfall Analysis
    story.append(Paragraph("2. Historical Rainfall Analysis", h2_style))
    story.append(
        Paragraph(
            f"Across {summary['study_start']}–{summary['study_end']}, the average annual station rainfall was "
            f"<b>{summary['avg_annual_rainfall_mm']:.1f} mm</b>. The highest annual station total was "
            f"<b>{summary['max_annual_rainfall_mm']:.1f} mm</b> ({summary['max_annual_context']}), while the "
            f"lowest was <b>{summary['min_annual_rainfall_mm']:.1f} mm</b> ({summary['min_annual_context']}). "
            f"Peak single-month rainfall reached <b>{summary['max_monthly_rainfall_mm']:.1f} mm</b> "
            f"({summary['max_monthly_context']}).",
            body_style,
        )
    )
    story.append(
        _bar_chart_drawing(
            [str(int(y)) for y in annual_df["year"]],
            [round(float(v), 1) for v in annual_df["mean_station_rainfall_mm"]],
            "Annual Mean Station Rainfall (mm)",
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        _bar_chart_drawing(
            [m[:3] for m in monthly_df["month"]],
            [round(float(v), 1) for v in monthly_df["mean_rainfall_mm"]],
            "Mean Monthly Rainfall Distribution (mm)",
        )
    )
    story.append(Spacer(1, 8))

    # 4. Rainfall Trend Analysis
    story.append(Paragraph("3. Rainfall Trend Analysis", h2_style))
    trend_res = analyze_series_trend(annual_df["year"].values, annual_df["mean_station_rainfall_mm"].values)
    trend_text = explain_trend_plain_english(trend_res, "Lahore Network Mean Annual Rainfall").replace("**", "")
    story.append(Paragraph(trend_text, body_style))

    trend_rows = [
        ["Statistical Test", "Estimate", "p-value", "Interpretation (alpha = 0.05)"],
        [
            "Sen's Slope Estimator",
            f"{trend_res['sen_slope']:+.2f} mm/yr",
            "—",
            "Non-parametric median annual change",
        ],
        [
            "Mann-Kendall Test",
            f"Z = {trend_res['mk_z']:+.3f}",
            f"{trend_res['mk_p_value']:.4f}",
            trend_res["mk_trend"],
        ],
        [
            "Linear Regression (OLS)",
            f"{trend_res['lr_slope']:+.2f} mm/yr (R²={trend_res['lr_r2']:.3f})",
            f"{trend_res['lr_p_value']:.4f}",
            "Significant" if trend_res["lr_significant"] else "Not Significant",
        ],
    ]
    story.append(_styled_table(trend_rows, col_widths=[1.8 * inch, 1.8 * inch, 0.9 * inch, 2.4 * inch]))
    story.append(Spacer(1, 8))

    # 5. Spatial Interpolation Maps & Evaluation
    story.append(Paragraph("4. Spatial Interpolation & Cross-Validation (EPSG:32643)", h2_style))
    mapped_df, _, metric_lbl = prepare_station_map_data(wide_df, long_df, stations_df)
    x_obs, y_obs, z_obs, _ = prepare_interpolation_points(mapped_df)
    if len(z_obs) >= 4:
        gx, gy, grid_x, grid_y = build_utm_grid(x_obs, y_obs, grid_size=60)
        idw_g = idw_predict(x_obs, y_obs, z_obs, grid_x, grid_y)
        spl_g = spline_predict(x_obs, y_obs, z_obs, grid_x, grid_y, smoothing=0.2)
        krg_g, _, _ = ordinary_kriging_predict(x_obs, y_obs, z_obs, grid_x, grid_y, "spherical")

        cv_idw = leave_one_out_cv(x_obs, y_obs, z_obs, "IDW")
        cv_spl = leave_one_out_cv(x_obs, y_obs, z_obs, "Spline", smoothing=0.2)
        cv_krg = leave_one_out_cv(x_obs, y_obs, z_obs, "Ordinary Kriging", variogram_model="spherical")

        cv_rows = [
            ["Method", "RMSE (mm)", "MAE (mm)", "Mean Error (mm)"],
            ["IDW (p=2)", f"{cv_idw['rmse']:.2f}", f"{cv_idw['mae']:.2f}", f"{cv_idw['me']:+.2f}"],
            ["Spline (RBF)", f"{cv_spl['rmse']:.2f}", f"{cv_spl['mae']:.2f}", f"{cv_spl['me']:+.2f}"],
            ["Ordinary Kriging (Spherical)", f"{cv_krg['rmse']:.2f}", f"{cv_krg['mae']:.2f}", f"{cv_krg['me']:+.2f}"],
        ]
        story.append(_styled_table(cv_rows, col_widths=[2.3 * inch, 1.5 * inch, 1.5 * inch, 1.6 * inch]))
        story.append(Spacer(1, 6))

        idw_png = io.BytesIO(grid_to_png_bytes(idw_g, f"IDW - {metric_lbl}"))
        krg_png = io.BytesIO(grid_to_png_bytes(krg_g, f"Kriging (Spherical) - {metric_lbl}"))
        img_row = [[RLImage(idw_png, width=3.2 * inch, height=2.6 * inch), RLImage(krg_png, width=3.2 * inch, height=2.6 * inch)]]
        story.append(Table(img_row, colWidths=[3.45 * inch, 3.45 * inch]))
        story.append(Spacer(1, 8))
    else:
        story.append(Paragraph("Insufficient mapped stations (<4) for spatial interpolation.", body_style))

    # 6. AI Rainfall Prediction & Model Evaluation
    story.append(Paragraph("5. AI Rainfall Prediction & Model Evaluation", h2_style))
    monthly_series, diag = prepare_monthly_series(long_df, "All Stations (Lahore Network Mean)")
    pred_res = train_and_evaluate_models(monthly_series, train_ratio=0.8, forecast_horizon_months=12)
    if pred_res["ok"]:
        story.append(
            Paragraph(
                f"Chronological 80/20 evaluation on {diag['valid_months']} monthly network observations "
                "(no future leakage). Note: future estimates are statistical model outputs, not guaranteed weather forecasts.",
                body_style,
            )
        )
        m_rows = [["Model", "Test RMSE (mm)", "Test MAE (mm)", "Test R²"]]
        for _, r in pred_res["metrics_df"].iterrows():
            m_rows.append([r["Model"], f"{r['RMSE']:.2f}", f"{r['MAE']:.2f}", f"{r['R2']:.3f}"])
        story.append(_styled_table(m_rows, col_widths=[2.3 * inch, 1.5 * inch, 1.5 * inch, 1.6 * inch]))
        story.append(Spacer(1, 8))

    # 7. Key Research Findings
    story.append(Paragraph("6. Key Research Findings (Data-Derived)", h2_style))
    wettest_yr = annual_df.loc[annual_df["mean_station_rainfall_mm"].idxmax()]
    driest_yr = annual_df.loc[annual_df["mean_station_rainfall_mm"].idxmin()]
    wettest_mo = monthly_df.loc[monthly_df["mean_rainfall_mm"].idxmax()]
    findings = [
        f"• Wettest year in network mean: {int(wettest_yr['year'])} ({wettest_yr['mean_station_rainfall_mm']:.1f} mm); "
        f"driest year: {int(driest_yr['year'])} ({driest_yr['mean_station_rainfall_mm']:.1f} mm).",
        f"• Peak monsoon month on average: {wettest_mo['month']} ({wettest_mo['mean_rainfall_mm']:.1f} mm).",
        f"• Annual network trend: {trend_res['mk_trend']} (Sen's slope {trend_res['sen_slope']:+.2f} mm/yr, Mann-Kendall p = {trend_res['mk_p_value']:.4f}).",
    ]
    for f_txt in findings:
        story.append(Paragraph(f_txt, body_style))

    doc.build(story)
    return buf.getvalue()
