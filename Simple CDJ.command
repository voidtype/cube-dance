#!/bin/zsh
# Two simple CDJs that play from your rekordbox library, with the cube following along.
cd "${0:A:h}" || exit 1
exec uv run --extra rekordbox cube-dance --cdj "$@"
