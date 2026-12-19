import pathlib, re

engine = pathlib.Path("sketch_engine.js").read_text(encoding="utf-8")
for rel in ["templates/index.html", "static/index.html", "index.html"]:
    p = pathlib.Path(rel)
    if not p.exists():
        continue
    text = p.read_text(encoding="utf-8")
    if "ayunshiRealisticSketch" in text:
        print("Already patched:", rel)
        continue
    m = re.search(r"</script>\s*</body>", text, flags=re.I)
    if m:
        text = text[:m.start()] + "\n" + engine + "\n" + text[m.start():]
    else:
        text = text + "\n<script>\n" + engine + "\n</script>\n"
    p.write_text(text, encoding="utf-8")
    print("Updated:", rel)
