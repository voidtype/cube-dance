"""Write docs/shows.csv, the list of every song that has its own show. Run it after adding shows:

    python tools/index_shows.py
"""
import ast
import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def show(path):
    """What a show says about itself, without running it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    song = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SONG":
            song = ast.literal_eval(node.value)
    idea = re.split(r"(?<=[.!?])\s", " ".join((ast.get_docstring(tree) or "").split()))[0]
    if len(idea) > 80:
        idea = idea[:80].rsplit(" ", 1)[0] + "..."
    length = int(song.get("seconds") or 0)
    return [song.get("title", ""), song.get("artist", ""), round(float(song.get("bpm") or 0)) or "",
            f"{length // 60}:{length % 60:02d}" if length else "", idea, path.name]


def main():
    text = (REPO / "docs" / "favourite-shows.md").read_text(encoding="utf-8")
    best, _, liked = text.partition("## Also liked")
    rows = []
    for path in (REPO / "songs").glob("*.py"):
        row = show(path)
        row.insert(4, "A+" if path.name in best else "liked" if path.name in liked else "")
        rows.append(row)
    rows.sort(key=lambda r: (r[1].lower() or "~", r[0].lower(), r[-1]))
    with open(REPO / "docs" / "shows.csv", "w", newline="", encoding="utf-8") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(["song", "artist", "bpm", "length", "rating", "idea", "file in songs/"])
        table.writerows(rows)
    print(f"{len(rows)} shows listed in docs/shows.csv")


if __name__ == "__main__":
    main()
