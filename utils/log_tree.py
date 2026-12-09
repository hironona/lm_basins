"""Render research_log.md as an exploration tree -> research_tree.md + research_tree.html"""
import re, sys
from pathlib import Path

STATUS = {  # status: (fill, stroke, meaning)  muted, colorblind-safe
    "open": ("#FFFFFF", "#888888", "open: not tested yet"),
    "supported": ("#DCEBF7", "#0072B2", "supported by the result"),
    "refuted": ("#FBE3D6", "#D55E00", "refuted by the result"),
    "inconclusive": ("#EEEEEE", "#B0B0B0", "inconclusive"),
}
RESULT = ("#FFFFFF", "#555555")
log = Path(sys.argv[1] if len(sys.argv) > 1 else "research_log.md")
entry = re.compile(r"^### \[(\w+)\]\s*(.+?)\s*\nparent:\s*(\w+)\s*\|\s*status:\s*(\w+)[^\n]*(?:\nfinding:\s*(.+))?", re.M)

def lab(s):  # $x$ -> $$x$$ (Mermaid KaTeX syntax); escape quotes
    s = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", r"$$\1$$", s.strip())
    s = re.sub(r" (?=\$\$)|(?<=\$\$) ", "#nbsp;", s)  # keep spaces next to math (Mermaid drops them)
    return s.replace('"', "#quot;")

lines = ["flowchart TD"]
lines += [f"  classDef {s} fill:{f},stroke:{c},color:#333" for s, (f, c, _) in STATUS.items()]
lines += [f"  classDef result fill:{RESULT[0]},stroke:{RESULT[1]},stroke-dasharray:4 3,color:#333"]
nodes, has_result = entry.findall(log.read_text()), set()
for nid, title, parent, status, finding in nodes:
    lines.append(f'  {nid}["<b>{nid}</b>#nbsp;{lab(title)}"]:::{status.lower()}')
    if finding and not finding.startswith("<"):
        has_result.add(nid)
        lines.append(f'  {nid}_r(["{lab(finding)}"]):::result')
        lines.append(f"  {nid} --- {nid}_r")
for nid, _, parent, _, _ in nodes:
    if parent.lower() != "none":
        src = f"{parent}_r" if parent in has_result else parent
        lines.append(f"  {src} --> {nid}")
mmd = "\n".join(lines)

def swatch(fill, stroke, dash=False, radius=2):
    style = "dashed" if dash else "solid"
    return (f'<span style="display:inline-block;width:22px;height:14px;background:{fill};'
            f'border:1.5px {style} {stroke};border-radius:{radius}px;vertical-align:middle;margin-right:6px"></span>')
legend = "".join(f"<div>{swatch(f, c)}{m}</div>" for f, c, m in STATUS.values())
legend += (f"<div>{swatch(*RESULT, dash=True, radius=8)}result: one-line finding of the experiment</div>"
           "<div style='margin-top:6px;color:#555'><b>Nxx</b> = entry ID in research_log.md &nbsp;·&nbsp; "
           "rectangle = hypothesis / question &nbsp;·&nbsp; arrow = led to the next hypothesis</div>")
out = log.with_name("research_tree")
out.with_suffix(".md").write_text(f"```mermaid\n{mmd}\n```\n")
out.with_suffix(".html").write_text(
    '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Research tree</title></head>'
    '<body style="font-family:Inter,Helvetica,Arial,sans-serif;color:#333;margin:24px">'
    f'<div style="font-size:13px;line-height:1.7;margin-bottom:16px">{legend}</div>'
    f'<pre class="mermaid">\n{mmd}\n</pre><script type="module">'
    'import m from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";'
    'm.initialize({theme:"base",flowchart:{curve:"basis"}});</script></body></html>')
print(f"wrote {out}.md and {out}.html")
