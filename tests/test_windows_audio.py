"""Windows lists one microphone under several audio systems, and some of them fail."""
import io
from pathlib import Path
import sys

import numpy as np
import pytest
import sounddevice as sd

from cube_dance import cli
from cube_dance.audio import LiveAudioInput, live as live_module
from cube_dance.audio.live import _Resampler, list_input_devices
from tests.test_audio_recovery import Handle, opened, until  # noqa: F401 - fixture

APIS = [{"name": n} for n in ("MME", "Windows DirectSound", "Windows WASAPI")]


def device_list(*rows):
    return [dict(name=n, hostapi=api, max_input_channels=ch, max_output_channels=0,
                 default_samplerate=float(rate)) for n, api, ch, rate in rows]


@pytest.fixture
def windows(monkeypatch):
    devices = device_list(("Microphone (Yeti Stereo Microph", 0, 2, 44100),
                          ("Microphone (Yeti Stereo Microphone)", 1, 2, 44100),
                          ("Microphone (Yeti Stereo Microphone)", 2, 2, 48000))
    real = sd._get_device_id

    def query(index=None, kind=None):
        if index is None and kind is None:
            return devices
        return devices[real(index, kind, raise_on_error=True)]

    monkeypatch.setattr(sd, "query_devices", query)
    monkeypatch.setattr(sd, "query_hostapis", lambda i=None: APIS if i is None else APIS[i])
    monkeypatch.setattr(live_module, "FIRST_BLOCK", .05)
    return devices


def test_shared_name_moves_past_refused_and_silent_audio_systems(windows, opened, monkeypatch):  # noqa: F811
    refused = []

    def start(self):
        if self.options["device"] == 1:
            refused.append(1)
            raise sd.PortAudioError("Unanticipated host error", -9999)
        self.active = True

    monkeypatch.setattr(Handle, "start", start)
    windows.append(dict(windows[2], hostapi=0))  # a third system that works
    windows[2]["default_samplerate"] = 48000.
    live = LiveAudioInput(device="Yeti Stereo Microphone", request_channels=1)
    assert live.sr == 44100
    live.start()
    try:
        until(lambda: opened and opened[-1].options["device"] == 2)
        assert refused
        assert not live.active  # open, but silent so far
        until(lambda: opened[-1].options["device"] == 3)
        assert next(h for h in opened if h.options["device"] == 2).closed
        opened[-1].block(480, .5)
        until(lambda: live.active)
        assert opened[-1].options["samplerate"] == 48000
        assert live._captured in (440, 441)  # converted to the analysis rate
        assert np.allclose(live.window_at(0, 400), .5)
    finally:
        live.close()


def test_different_devices_are_never_guessed_between(windows):
    windows[:] = device_list(("Volt 1", 1, 2, 48000), ("Volt 2", 1, 2, 48000))
    with pytest.raises(ValueError, match="Multiple input devices"):
        live_module.matching_inputs(sd, "Volt")
    assert live_module.matching_inputs(sd, "Volt 2") == []


def test_input_list_names_the_audio_system(windows):
    assert "Windows WASAPI" in list_input_devices()[2]


@pytest.mark.parametrize("source,target", [(48000, 44100), (44100, 48000), (16000, 44100)])
def test_resampler_is_continuous_across_blocks(source, target):
    tone = np.sin(2 * np.pi * 200 * np.arange(source) / source)[:, None].astype("f4")
    convert = _Resampler(source, target)
    out = np.concatenate([convert(b) for b in np.array_split(tone, 97)])[:, 0]
    assert abs(len(out) - target) <= 2
    np.testing.assert_allclose(out, np.sin(2 * np.pi * 200 * np.arange(len(out)) / target), atol=.002)


def test_symbols_do_not_crash_a_cp1252_console(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    monkeypatch.setattr("cube_dance.audio.list_input_devices", lambda: ["\u25cf \u2192"])
    assert cli.main(["--list-audio-inputs"]) == 0
    sys.stdout.flush()
    assert b"? ?" in raw.getvalue()


def test_programs_load_as_utf8_whatever_the_system_encoding():
    root = Path(cli.__file__).parent
    bare = [str(p) for p in root.rglob("*.py") if ".read_text()" in p.read_text(encoding="utf-8")]
    assert not bare
