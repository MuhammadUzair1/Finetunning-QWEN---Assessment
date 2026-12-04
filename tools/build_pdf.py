"""Render scale_up_plan.md to scale_up_plan.pdf (A4) with headless Chrome/Edge.
Run: python tools/build_pdf.py   (needs the `markdown` package and Chrome or Edge)"""
import subprocess, sys
from pathlib import Path
import markdown

ROOT = Path(__file__).resolve().parents[1]
CSS = """
@page { size: A4; margin: 12mm 13mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; line-height: 1.33; color: #1a1a1a; }
h1 { font-size: 13.5pt; margin: 0 0 4pt; color: #12355b; }
h2 { font-size: 10.2pt; margin: 8pt 0 3pt; color: #12355b; border-bottom: 1px solid #c9d3df; padding-bottom: 1pt; }
p { margin: 3pt 0; }
ul, ol { margin: 2pt 0 3pt; padding-left: 15pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 4pt; font-size: 8pt; }
th, td { border: 1px solid #c9d3df; padding: 2pt 4pt; vertical-align: top; text-align: left; }
th { background: #e8eef5; }
code { font-family: Consolas, monospace; font-size: 7.8pt; background: #f2f4f7; padding: 0 2px; }
"""
md = (ROOT / "scale_up_plan.md").read_text(encoding="utf-8")
html = markdown.markdown(md, extensions=["tables"])
src = ROOT / "tools" / "_scale_up_plan.html"
src.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>",
               encoding="utf-8")
browsers = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium"]
out = ROOT / "scale_up_plan.pdf"
for b in browsers:
    try:
        subprocess.run([b, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", src.as_uri()], check=True, capture_output=True, timeout=120)
        break
    except (FileNotFoundError, subprocess.CalledProcessError):
        continue
else:
    sys.exit("no headless browser found")
src.unlink()
pages = out.read_bytes().count(b"/Type /Page") - out.read_bytes().count(b"/Type /Pages")
print(f"wrote {out.name}: {pages} page(s)")
