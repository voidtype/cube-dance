#!/bin/zsh
set -eu
exec "${0:A:h}/Start Cube Link.command" --rekordbox "$@"
