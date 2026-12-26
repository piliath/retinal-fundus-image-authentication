from pathlib import Path
from io import BytesIO
import base64
import html
import re
import subprocess
import tempfile
from PIL import Image

ROOT = Path(__file__).resolve().parent
MD = ROOT / "module2_report.md"
HTML_OUT = ROOT / "module2_report.html"
PDF_OUT = ROOT / "module2_report.pdf"


def inline(text):
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def image_tag(alt, rel_path):
    p = (ROOT / rel_path).resolve()
    im = Image.open(p)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, "white")
        if im.mode in ("RGBA", "LA"):
            bg.paste(im, mask=im.getchannel("A"))
        else:
            bg.paste(im)
        im = bg
    # Keep the standalone report light enough to send by mail/IM.
    im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=88, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg"
    return (
        f'<figure><img src="data:{mime};base64,{b64}" alt="{html.escape(alt)}">'
        f'<figcaption>{html.escape(alt)}</figcaption></figure>'
    )


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(md_text):
    lines = md_text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # image line
        m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if m:
            out.append(image_tag(m.group(1), m.group(2)))
            i += 1
            continue

        # heading
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue

        # table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = split_row(lines[i])
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
            for row in rows:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>")
            out.append("</tbody></table>")
            continue

        # bullet list
        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue

        # paragraph
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            ns = nxt.strip()
            if not ns or ns.startswith("|") or re.match(r"^#{1,6}\s+", nxt) or re.match(r"^\s*[-*]\s+", nxt) or re.fullmatch(r"!\[(.*?)\]\((.*?)\)", ns):
                break
            para.append(ns)
            i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")
    return "\n".join(out)


def main():
    body = convert(MD.read_text(encoding="utf-8"))
    css = """
    :root { color-scheme: light; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #f3f5f8; color: #1f2933; font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; line-height: 1.7; }
    main { max-width: 1080px; margin: 0 auto; padding: 36px 44px 60px; background: #fff; }
    h1 { font-size: 28px; line-height: 1.35; margin: 0 0 10px; color: #102a43; }
    h2 { font-size: 22px; margin-top: 34px; padding-bottom: 6px; border-bottom: 2px solid #d9e2ec; color: #102a43; }
    h3 { font-size: 18px; margin-top: 28px; color: #243b53; }
    p { margin: 10px 0; }
    ul { margin: 8px 0 14px; padding-left: 24px; }
    li { margin: 4px 0; }
    code { background: #eef2f6; padding: 1px 5px; border-radius: 4px; font-family: Consolas, "Courier New", monospace; font-size: 0.92em; color: #b42318; }
    table { width: 100%; border-collapse: collapse; margin: 12px 0 18px; font-size: 14px; }
    th, td { border: 1px solid #cbd5e1; padding: 7px 9px; text-align: left; vertical-align: top; }
    th { background: #eef4fb; font-weight: 600; }
    tr:nth-child(even) td { background: #fbfdff; }
    figure { margin: 16px 0 24px; padding: 10px; border: 1px solid #e2e8f0; border-radius: 8px; background: #fff; }
    figure img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
    figcaption { text-align: center; color: #627d98; font-size: 13px; margin-top: 8px; }
    a { color: #2563eb; }
    @media print {
      @page { size: A4; margin: 16mm 15mm; }
      body { background: #fff; }
      main { max-width: none; padding: 0; }
      h1 { font-size: 22px; }
      h2 { font-size: 18px; page-break-after: avoid; }
      h3 { font-size: 15px; page-break-after: avoid; }
      table { font-size: 11px; }
      figure { page-break-inside: avoid; border: none; padding: 0; }
      figure img { max-height: 210mm; width: auto; max-width: 100%; }
      a { color: inherit; text-decoration: none; }
    }
    """
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>模块二：Mask、冻结特征、预处理与叠加路径实验</title>
<style>{css}</style>
</head>
<body><main>
{body}
</main></body></html>"""
    HTML_OUT.write_text(page, encoding="utf-8")
    print("HTML:", HTML_OUT)

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    browser = next((p for p in edge_candidates if p.exists()), None)
    if browser is None:
        print("PDF: skipped (Edge/Chrome not found; open HTML and print to PDF)")
        return
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={td}",
            f"--print-to-pdf={PDF_OUT}",
            HTML_OUT.resolve().as_uri(),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        if r.returncode == 0 and PDF_OUT.exists():
            print("PDF:", PDF_OUT)
        else:
            print("PDF: failed")
            print(r.stdout[-1000:])
            print(r.stderr[-1000:])


if __name__ == "__main__":
    main()
