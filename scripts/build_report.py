"""生成最终 PDF 报告：读取真实实验产物 -> HTML -> Edge 无头打印为 PDF。

用法：python scripts/build_report.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
DATA = REPORT / "data"
FIG = REPORT / "figures"
sys.path.insert(0, str(ROOT))


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(name):
    path = ROOT / "var" / name / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def git_commit():
    pinned = DATA / "code_commit.txt"
    if pinned.exists():
        return pinned.read_text(encoding="utf-8").strip()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "(未提交)"


def fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(headers, rows, cls="", widths=None):
    cols = ""
    if widths:
        cols = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}">{cols}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def figure(name, caption, width="88%"):
    path = FIG / name
    if not path.exists():
        return ""
    return (
        f'<figure><img src="figures/{name}" style="width:{width}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def code(text):
    return f"<pre>{text}</pre>"


def box(title, html):
    return f'<div class="box"><div class="box-title">{title}</div>{html}</div>'


CSS = """
@page { size: A4; margin: 17mm 16mm 16mm 16mm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 10.2pt; line-height: 1.62;
       color: #1b2430; margin: 0; }
h1 { font-size: 24pt; line-height: 1.25; margin: 0 0 6pt 0; color: #0f2a55; }
h2 { font-size: 15.5pt; color: #0f2a55; border-bottom: 2px solid #2563eb; padding-bottom: 4pt;
     margin: 0 0 10pt 0; page-break-before: always; }
h2.nobreak { page-break-before: auto; }
h3 { font-size: 11.8pt; color: #1e3a8a; margin: 14pt 0 5pt 0; page-break-after: avoid; }
h4 { font-size: 10.6pt; color: #334155; margin: 10pt 0 3pt 0; }
p { margin: 5pt 0; text-align: justify; }
ul, ol { margin: 4pt 0 6pt 0; padding-left: 18pt; }
li { margin: 2pt 0; }
code { font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.6pt;
       background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }
pre { font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.0pt; line-height: 1.45;
      background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3px solid #2563eb;
      padding: 7pt 9pt; border-radius: 4px; white-space: pre-wrap; word-break: break-word; margin: 6pt 0;
      page-break-inside: avoid; }
table { width: 100%; border-collapse: collapse; margin: 7pt 0 10pt 0; font-size: 8.9pt;
        page-break-inside: auto; }
tr { page-break-inside: avoid; }
th { background: #e8eefb; color: #0f2a55; text-align: left; padding: 4pt 5pt; border: 1px solid #c7d4ee;
     font-weight: 600; }
td { padding: 3.5pt 5pt; border: 1px solid #dbe4f3; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f7f9fd; }
figure { margin: 9pt 0 12pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; border: 1px solid #e2e8f0; border-radius: 4px; }
figcaption { font-size: 8.6pt; color: #475569; margin-top: 4pt; }
.box { background: #f0f6ff; border: 1px solid #bfd3f5; border-radius: 5px; padding: 7pt 10pt; margin: 8pt 0; }
.box-title { font-weight: 700; color: #1d4ed8; margin-bottom: 3pt; font-size: 9.6pt; }
.warn { background: #fff7ed; border-color: #fed7aa; }
.warn .box-title { color: #c2410c; }
.cover { height: 252mm; display: flex; flex-direction: column; justify-content: center; }
.cover .kicker { color: #2563eb; font-weight: 700; letter-spacing: 2px; font-size: 11pt; }
.cover .sub { font-size: 12.5pt; color: #334155; margin-top: 8pt; }
.cover .meta { margin-top: 34pt; font-size: 10pt; color: #334155; }
.cover .meta table { width: 82%; font-size: 9.6pt; }
.toc { font-size: 10pt; }
.toc div { margin: 4pt 0; }
.toc .l2 { padding-left: 16pt; color: #334155; font-size: 9.3pt; }
.small { font-size: 8.8pt; color: #475569; }
.tag { display: inline-block; background: #dbeafe; color: #1d4ed8; border-radius: 3px;
       padding: 0 5px; font-size: 8.4pt; margin-right: 4px; }
"""


def load_context():
    ctx = {}
    ctx["report_dir"] = REPORT
    ctx["commit"] = git_commit()
    ctx["m1"] = read_json(DATA / "m1_stats.json", {})
    ctx["m3"] = read_json(ROOT / "var/m3/toy_results.json", {})
    ctx["verification"] = read_json(ROOT / "var/m4_checks/verification.json", {})
    ctx["m4_summary"] = read_json(ROOT / "var/m4_pilot/summary.json", {})
    ctx["m4_config"] = read_json(ROOT / "var/m4_pilot/config.json", {})
    ctx["m4_prov"] = read_json(ROOT / "var/m4_pilot/provenance.json", {})
    ctx["m4_metrics"] = metrics("m4_pilot")
    ctx["m4_sample"] = read_json(ROOT / "var/m4_sample.json", {})
    ctx["m4_debug_sample"] = read_json(ROOT / "var/m4_debug_sample.json", {})
    for name in ("baseline", "candidate"):
        ctx[f"m5_{name}_summary"] = read_json(ROOT / f"var/m5_{name}/summary.json", {})
        ctx[f"m5_{name}_config"] = read_json(ROOT / f"var/m5_{name}/config.json", {})
        ctx[f"m5_{name}_prov"] = read_json(ROOT / f"var/m5_{name}/provenance.json", {})
        ctx[f"m5_{name}_metrics"] = metrics(f"m5_{name}")
        ctx[f"m5_{name}_sample"] = read_json(ROOT / f"var/m5_{name}_sample.json", {})
    ctx["m5_trials"] = read_json(DATA / "m5_trials.json", {})
    ctx["m4_checks"] = read_json(ROOT / "var/m4_checks/verification.json", {})
    return ctx


EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def build():
    from report_front import cover, section_delivery, toc
    from report_m1 import section as m1
    from report_m2 import section as m2
    from report_m3 import section as m3
    from report_m4 import section as m4
    from report_m5 import section as m5
    from report_pdf import section as pdf
    from report_repro import section as repro

    ctx = load_context()
    parts = [
        cover(ctx),
        toc(),
        section_delivery(ctx),
        m1(ctx),
        m2(ctx),
        m3(ctx),
        m4(ctx),
        m5(ctx),
        pdf(ctx),
        repro(ctx),
    ]
    html = (
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<title>CS336 Assignment 1 报告</title><style>"
        + CSS
        + "</style></head><body>"
        + "".join(parts)
        + "</body></html>"
    )
    target = REPORT / "report.html"
    target.write_text(html, encoding="utf-8")
    pdf_path = REPORT / "CS336_Assignment1_Report.pdf"
    url = "file:///" + str(target).replace("\\", "/")
    result = subprocess.run(
        [EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf_path}", url],
        capture_output=True, text=True,
    )
    if not pdf_path.exists():
        print("Edge stderr:", result.stderr[-2000:])
        raise SystemExit("PDF 生成失败")
    print(f"HTML: {target}\nPDF : {pdf_path} ({pdf_path.stat().st_size/1024:.0f} KB)")
    return pdf_path


if __name__ == "__main__":
    build()
