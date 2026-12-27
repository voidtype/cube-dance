#!/bin/zsh
# Starts the show, keeps the display awake, and starts it again if it stops by itself.
# Fill these in, then double-click this file in Finder.
CONTROLLER=""      # empty: find it. With several, its name or address, from: uv run --no-sync cube-dance --list-leds
INPUT=""           # the sound input's name, from: uv run --no-sync cube-dance --list-audio-inputs
CHANNELS=""        # which inputs the mixer is plugged into, e.g. 7-8 (empty: the first two). --input-test shows them all
LAPTOP=""          # this laptop's address on the deck network, e.g. 169.254.10.1 (empty: work it out)

cd "${0:A:h}" || exit 1
if [[ -z $INPUT ]]; then
  echo "Open $0 in a text editor and fill in INPUT first."
  exit 1
fi
export CUBE_DANCE_RESTARTS=1  # tells it to stop if it ever hangs, as this starts it again
while true; do
  caffeinate -di uv run --no-sync cube-dance --live --input-device "$INPUT" ${CHANNELS:+--input-channels} $CHANNELS --dj-link-udp --dj-link-announce \
    ${LAPTOP:+--dj-link-bind} $LAPTOP --song-programs songs --genre-looks --sacn "$CONTROLLER" "$@"
  code=$?
  case $code in 0|2|130) break;; esac  # quit, a wrong option, or Ctrl-C
  echo "$(date +%T) Cube Dance stopped ($code): starting it again"
  sleep 1
done
