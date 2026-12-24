"""Stream the audible Lumi mix into Cube Dance's live input and track display."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from cube_dance.audio.live import LiveAudioInput
from cube_dance.dj_link import DEFAULT_PORT
from tools.prolink_lab.playback import output


class DeckMonitor(LiveAudioInput):
    def __init__(self):
        self.output = sd.query_devices(kind="output")
        super().__init__(sr=int(self.output["default_samplerate"]))
        self.stats = (0, 0, 0)
        self._worker = None

    def start(self):
        context = mp.get_context("spawn")
        self._stop = context.Event()
        self._blocks = context.Queue(maxsize=16)
        self._worker = context.Process(target=output, args=(self.sr, self._blocks, self._stop),
                                       daemon=True, name="Cube audio output")
        self._worker.start()
        self._reader = threading.Thread(target=self._receive, name="Cube audio input", daemon=True)
        self._reader.start()
        print(f"Monitoring on {self.output['name']} at {self.sr} Hz", flush=True)

    def _receive(self):
        while not self._stop.is_set():
            try:
                block = self._blocks.get(timeout=.2)
            except queue.Empty:
                if self._worker.is_alive():
                    continue
                block = "Audio worker stopped"
            if isinstance(block, str):
                self.error = block
                self.active = False
                print(f"Audio error: {block}", file=sys.stderr, flush=True)
                return
            when, pcm, self.stats = block
            # Analyze at the first sample's DAC time. The trailing FFT already
            # weights older audio, so waiting for the block to finish adds lag.
            delay = when - time.monotonic()
            if delay > 0 and self._stop.wait(min(delay, .1)):
                return
            self._write(np.frombuffer(pcm, dtype=np.float32).reshape(-1, 2))
            self.active = True

    def close(self):
        if self._worker is None:
            return
        self._stop.set()
        self._reader.join(timeout=1)
        self._worker.join(timeout=2)
        if self._worker.is_alive():
            self._worker.terminate()
            self._worker.join(timeout=1)
        self._worker = None
        self._blocks.close()
        self.active = False
        print("Audio underflows, missed analysis blocks, confirmed seeks:", self.stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--zoom-first", action="store_true")
    parser.add_argument("--input-device")
    args = parser.parse_args()
    audio = DeckMonitor()
    try:
        if args.viewer:
            from cube_dance.app import CubeWindow, run
            if args.zoom_first:
                CubeWindow.initial_zoom = frozenset({1})
            if args.input_device:
                device = args.input_device
                feed = LiveAudioInput(device=int(device) if device.isdigit() else device, request_channels=1)
                print(f"Cube input: {feed.device}, mono, {feed.sr} Hz", flush=True)
                audio.start()
                run(audio_file=feed, dj_link_port=DEFAULT_PORT)
            else:
                run(audio_file=audio, dj_link_port=DEFAULT_PORT)
        else:
            audio.start()
            while not audio.error:
                time.sleep(2)
                print(audio.stats, flush=True)
    finally:
        audio.close()


if __name__ == "__main__":
    main()
