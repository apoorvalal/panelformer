#!/usr/bin/env bash
# Standalone local rendering with Quarto 2, Python/Jupyter, Node and KaTeX.
set -euo pipefail
cd "$(dirname "$0")"
paper=warm-start
export QUARTO_PYTHON="${QUARTO_PYTHON:-$(command -v python3)}"
stage=$(mktemp -d "$PWD/.render.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp "$paper.qmd" "$stage/"
(cd "$stage" && quarto render "$paper.qmd" --to html --quiet)
# Quarto 2 currently leaves local assets next to the document and uses
# KaTeX's default dual output in its deferred auto-render call.
"$QUARTO_PYTHON" - "$stage/$paper.html" <<'PY'
from pathlib import Path
import sys, re, base64, html, subprocess, json
file = Path(sys.argv[1])
def asset(m):
    return (file.parent/m[1]).read_bytes()
s = file.read_text()
# Carry the versioned source download with the standalone paper.
def package_link(m):
    archive = Path('../dist') / m[1]
    if not archive.is_file():
        return 'href="https://github.com/apoorvalal/panelformer/archive/refs/tags/v0.1.0.tar.gz"'
    import hashlib
    if hashlib.sha256(archive.read_bytes()).hexdigest() != 'fbd6723e1ad1af810fcb424c2aed93446e6dbb9cd10e5b40c52d93dee31fd598':
        raise ValueError("Unexpected v0.1.0 package. Point the link at the tagged source instead.")
    encoded = base64.b64encode(archive.read_bytes()).decode('ascii')
    return 'href="data:application/gzip;base64,' + encoded + '"'
s = re.sub(r'href="(panelformer-[0-9.]+\.tar\.gz)"', package_link, s)
s = re.sub(r'<link rel="stylesheet" href="([\w-]+_files/styles\.css)">',lambda m:'<style>'+asset(m).decode()+'</style>',s)
s = re.sub(r'<script src="([\w-]+_files/[\w./-]+\.js)"></script>',lambda m:'<script>'+asset(m).decode()+'</script>',s)
s = re.sub(r'<img src="([\w-]+_files/figure-html/[\w.-]+\.png)"',lambda m:'<img src="data:image/png;base64,'+base64.b64encode(asset(m)).decode()+'"',s)
# Typeset the Quarto math spans once. The delivered file needs no CDN or
# JavaScript to display equations, even when opened from a file manager.
katex = Path('/usr/share/javascript/katex')
expr = re.compile(r'<span class="math (inline|display)">(.*?)</span>', re.S)
items = [[mode,html.unescape(tex[2:-2])] for mode,tex in expr.findall(s)]
render = """
const k = require(process.argv[1])
const rows = JSON.parse(require('fs').readFileSync(0,'utf8'))
process.stdout.write(JSON.stringify(rows.map(([mode,tex]) =>
    k.renderToString(tex,{displayMode: mode === 'display', output: 'html',throwOnError:true}))))
"""
nodes = iter(json.loads(subprocess.run(['node','-e',render,str(katex/'katex.min.js')],
    input=json.dumps(items),text=True,stdout=subprocess.PIPE,check=True).stdout))
def math_span(m):
    tex=html.escape(html.unescape(m[2][2:-2].strip()),quote=True)
    return f'<span class="math {m[1]}" role="math" aria-label="{tex}">{next(nodes)}</span>'
s = expr.sub(math_span,s)
css = (katex/'katex.min.css').read_text()
css = re.sub(r'\.katex \.katex-mathml\{[^}]*\}','',css)
def embed(m):
    data = base64.b64encode((katex/m[1]).read_bytes()).decode()
    return "src:url(data:font/woff2;base64,"+data+") format('woff2')"
css = re.sub(r'src:url\((fonts/[^)]+\.woff2)\)[^;]+',embed,css)
license_text=Path('/usr/share/doc/fonts-katex/copyright').read_text().replace('*/','* /')
s = re.sub(r'<link rel="stylesheet" href="https://cdn[^"]+katex\.min\.css">',lambda m:
    '<style>/* '+license_text+' */\n'+css+'</style>',s)
s = re.sub(r'<script defer src="https://cdn[^"]+katex@[^>]*></script>','',s)
s = re.sub(r'<script>\s*document.addEventListener\("DOMContentLoaded", function \(\) \{\s*const draw = window.katex.render;.*?</script>','',s,flags=re.S)
assert items and s.count('class="katex-html"') == len(items)
assert not re.search(r'<math\b|class="katex-mathml"|(?:src|href)="https://cdn\.',s)
assert s.count('src="data:image/png;base64,') == 12
file.write_text(s)
PY
cmp "$paper.qmd" "$stage/$paper.qmd"
mv "$stage/$paper.html" .
