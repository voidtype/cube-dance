#!/bin/zsh
# Opens Cube Dance and Simple CDJ: two decks that play from your rekordbox library, with the cube following.
cd "${0:A:h}" || exit 1
uv sync --inexact --extra rekordbox || exit 1  # once, before both start
uv run --no-sync cube-dance --cdj &
uv run --no-sync simple-cdj "$@"
