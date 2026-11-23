"""Patch existing reports with responsive, decluttered modern CSS."""

import re
from pathlib import Path

new_style = """
        * { box-sizing: border-box; }
        body {
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #0b0f19;
            color: #f1f5f9;
            margin: 0;
            padding: 24px;
            line-height: 1.5;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        .header {
            background: linear-gradient(135deg, #111827 0%, #1a2234 100%);
            padding: 24px 28px;
            border-radius: 12px;
            margin-bottom: 24px;
            border: 1px solid #1f2937;
            border-left: 6px solid #06b6d4;
            box-shadow: 0 4px 16px rgba(0,0,0,0.3);
        }
        .header h1 { margin: 0 0 12px 0; font-size: 22px; font-weight: 700; color: #f9fafb; letter-spacing: -0.01em; }
        .header-meta { display: flex; gap: 12px 20px; font-size: 13px; color: #9ca3af; flex-wrap: wrap; align-items: center; }
        .meta-item { display: inline-flex; gap: 6px; align-items: center; background: rgba(255,255,255,0.03); padding: 5px 12px; border-radius: 6px; border: 1px solid #1f2937; }
        .meta-item strong { color: #cbd5e1; }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
            gap: 24px;
            margin-bottom: 28px;
        }
        @media (max-width: 1100px) {
            .grid {
                grid-template-columns: 1fr;
            }
        }
        .card {
            background: #111827;
            border: 1px solid #1f2937;
            padding: 20px 22px;
            border-radius: 12px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.3);
            min-height: 520px;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            transition: border-color 0.2s;
        }
        .card:hover {
            border-color: #374151;
        }
        .card h2 {
            margin: 0 0 16px 0;
            font-size: 15px;
            font-weight: 600;
            border-bottom: 1px solid #1f2937;
            padding-bottom: 10px;
            color: #38bdf8;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .chart-wrapper,
        .card > div:not(h2) {
            flex: 1;
            min-height: 440px !important;
            height: 440px !important;
            width: 100% !important;
            position: relative;
        }
        .plotly-graph-div,
        .js-plotly-plot {
            min-height: 440px !important;
            height: 440px !important;
            width: 100% !important;
        }
        .badge {
            display: inline-flex;
            align-items: center;
            padding: 3px 10px;
            border-radius: 9999px;
            font-weight: 600;
            font-size: 11px;
            letter-spacing: 0.02em;
        }
        .badge.success { background-color: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }
        .badge.warning { background-color: rgba(244, 63, 94, 0.15); color: #f43f5e; border: 1px solid rgba(244, 63, 94, 0.3); }
        .success-badge { color: #10b981; font-weight: 500; font-size: 13px; margin: 8px 0; }
        .report-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            margin-top: 8px;
        }
        .report-table th, .report-table td {
            padding: 10px 14px;
            border-bottom: 1px solid #1f2937;
            text-align: left;
        }
        .report-table th { background: #0b0f19; color: #38bdf8; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.05em; }
        .report-table tr:hover td { background: rgba(255,255,255,0.02); }
"""

for p in Path("runs").rglob("report.html"):
    text = p.read_text(encoding="utf-8")
    if "<style>" in text and "</style>" in text:
        text = re.sub(r"<style>.*?</style>", f"<style>{new_style}</style>", text, flags=re.DOTALL)
        p.write_text(text, encoding="utf-8")
        print(f"Patched {p}")
print("All reports patched successfully.")
