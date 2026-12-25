#!/bin/zsh
# Starts the show, keeps the display awake, and starts it again if it stops by itself.
# Fill these in, then double-click this file in Finder.
CONTROLLER=""      # the LED controller's address, e.g. 169.254.10.2
INPUT=""           # the sound input's name, from: uv run --no-sync cube-dance --list-audio-inputs
LAPTOP=""          # this laptop's address on the deck network, e.g. 169.254.10.1 (empty: work it out)
MAX_AMPS=0         # the most the LED supplies can give together (0: no limit)

cd "${0:A:h}" || exit 1
if [[ -z $CONTROLLER || -z $INPUT ]]; then
  echo "Open $0 in a text editor and fill in CONTROLLER and INPUT first."
  exit 1
fi
while true; do
  caffeinate -di uv run --no-sync cube-dance --live --input-device "$INPUT" --dj-link-udp --dj-link-announce \
    ${LAPTOP:+--dj-link-bind} $LAPTOP --song-programs songs --genre-looks --sacn "$CONTROLLER" --led-max-amps $MAX_AMPS "$@"
  code=$?
  case $code in 0|2|130) break;; esac  # quit, a wrong option, or Ctrl-C
  echo "$(date +%T) Cube Dance stopped ($code): starting it again"
  sleep 1
done
