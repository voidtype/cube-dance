"""Each shared link needs a real page and working assets on GitHub Pages."""
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urljoin, urlsplit


def test_direct_links(tmp_path):
    root = Path(__file__).resolve().parents[1]
    site = tmp_path / "cube-dance"
    subprocess.run([sys.executable, str(root / "web/build_pages.py"), "--out", str(site)], check=True)
    routes = json.loads((site / "play/routes.json").read_text(encoding="utf-8"))
    assert {"settimes", "workshop", "studio", "decks", "raffle", "links"} <= routes.keys()
    for slug in routes:
        page = (site / slug / "index.html").read_text(encoding="utf-8")
        base = re.search(r'<base href="([^"]+)"', page)
        address = urljoin(f"/cube-dance/{slug}/", base[1] if base else "")
        assert address == "/cube-dance/play/"
        refs = re.findall(r'(?:src|href)="(\./[^"]+)"', page)
        assert any(ref.startswith("./main.js") for ref in refs)
        for ref in refs + ["bridge.py", "cube_dance.zip", "routes.js", "canvas.js"]:
            path = urlsplit(urljoin(address, ref)).path
            assert (tmp_path / path.lstrip("/")).is_file(), path
