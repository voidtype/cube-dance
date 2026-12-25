"""Tolerant track-attached lighting controls (presets, faders, knobs, F1 flags).

Lets an operator attach Cube Dance's live F1/mixer controls to a particular song and have
them automatically recalled whenever that track plays — even across different file versions,
remasters, radio/extended edits, filenames, bitrates, pitch shifts, or master volumes.

Matching combines:
1. **Normalised text similarity:** strips file extensions, track numbers, diacritics, and
   common edition/mastering noise (``Extended Mix``, ``Original Mix``, ``Radio Edit``,
   ``Remaster``, ``Master v3``, ``320kbps``, ``-3dB``, ``feat.``) plus splits combined
   ``"Artist - Title"`` strings when artist tags are missing.
2. **Volume-invariant waveform shape fingerprint (optional):** a 32-bin mean-subtracted,
   L2-normalised energy contour (100% invariant to gain/volume changes), compared with
   shift-tolerant cosine similarity so trimmed intros/outros still match.
3. **Soft tempo/duration signals:** tolerates DJ pitch adjustments (±8% BPM) and edit
   length differences without rejecting clear title/artist matches.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from .lookahead import WaveformEnvelope

_EXT_RE = re.compile(r"\.(?:flac|wav|mp3|aif|aiff|m4a|aac|ogg|opus|alac)$", re.IGNORECASE)
_LEADING_NUM_RE = re.compile(r"^\s*\d{1,3}\s*[-._)]\s+")
_FEAT_RE = re.compile(r"\b(?:feat\.?|ft\.?|featuring)\b.*$", re.IGNORECASE)
_NOISE_TAG_RE = re.compile(
    r"[\(\[\{][^)\]\}]*\b(?:"
    r"original|extended|radio|club|dub|vocal|instrumental|acapella|clean|dirty|explicit|"
    r"remaster(?:ed)?|master(?:ed)?|mix|edit|version|ver|vip|demo|final|wip|rough|"
    r"320\s*kbps|256\s*kbps|192\s*kbps|flac|wav|mp3|16\s*bit|24\s*bit|44\.?1\s*k?hz|48\s*k?hz|"
    r"v\d+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?\s*db|\d{4}"
    r")\b[^)\]\}]*[\)\]\}]",
    re.IGNORECASE,
)
_TRAILING_NOISE_RE = re.compile(
    r"\s*[-_]\s*(?:original\s+mix|extended\s+mix|radio\s+edit|club\s+mix|club\s+edit|"
    r"remaster(?:ed)?|master\s*v?\d*|v\d+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?\s*db|\d{3}\s*kbps)\s*$",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

DEFAULT_SHAPE_BINS = 32
SAME_SHAPE = 0.93  # waveforms this alike can vouch for a track whose text doesn't match
_COMMON_ARTIST_WORDS = {"the", "dj", "mc", "and"}

_GENRE_ALIASES = {
    "dnb": "drum and bass",
    "d b": "drum and bass",
    "d and b": "drum and bass",
    "drum n bass": "drum and bass",
    "drumnbass": "drum and bass",
    "drum bass": "drum and bass",
    "ukg": "uk garage",
    "psy": "psy trance",
    "psytrance": "psy trance",
    "hiphop": "hip hop",
    "r b": "r and b",
    "rnb": "r and b",
}


def normalize_genre(genre: str) -> str:
    """Canonicalise a genre tag (case/punctuation/common DJ shorthand tolerant)."""
    s = normalize_field(genre, strip_version_tags=False)
    if not s:
        return ""
    if s in _GENRE_ALIASES:
        return _GENRE_ALIASES[s]
    # Expand shorthand aliases inside multi-word subgenres (e.g. "liquid dnb" -> "liquid drum and bass")
    for alias, full in _GENRE_ALIASES.items():
        if full in s:
            continue
        s = re.sub(rf"\b{re.escape(alias)}\b", full, s)
    return " ".join(s.split())


def score_genre_match(query_genre: str, candidate_genre: str) -> float:
    """Compute tolerant match score in ``[0, 1]`` between two genre tags.

    Handles exact matches (``1.0``), shorthand aliases (``DnB`` <-> ``Drum & Bass``),
    and subgenre -> parent genre fallback (``Liquid Drum & Bass`` -> ``Drum & Bass``).
    """
    qg = normalize_genre(query_genre)
    cg = normalize_genre(candidate_genre)
    if not qg or not cg:
        return 0.0
    if qg == cg:
        return 1.0
    # A subgenre falls back to its parent, by whole words so "trap" isn't "rap". Never the
    # other way: a "bass" track isn't drum and bass. The closest parent wins.
    if set(cg.split()) <= set(qg.split()):
        return 0.8 + 0.1 * len(cg) / len(qg)
    close = SequenceMatcher(None, qg, cg).ratio()
    return close if close >= 0.9 else 0.0  # typos only: "deep house" isn't "tech house"


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_field(text: str, *, strip_version_tags: bool = True) -> str:
    """Canonicalise a track title or artist string, stripping format/edition noise."""
    if not text:
        return ""
    s = _strip_accents(str(text)).strip()
    s = _EXT_RE.sub("", s)
    s = _LEADING_NUM_RE.sub("", s)
    if strip_version_tags:
        # Iteratively remove nested/multiple noise tags like "(Extended Mix) [Master v3] (-3dB)"
        for _ in range(4):
            nxt = _NOISE_TAG_RE.sub(" ", s)
            nxt = _TRAILING_NOISE_RE.sub("", nxt)
            if nxt == s:
                break
            s = nxt
    s = _FEAT_RE.sub("", s)
    s = s.lower().replace("&", " and ")
    s = _NON_ALNUM_RE.sub(" ", s).strip()
    return s


def split_artist_title(title: str, artist: str = "") -> tuple[str, str]:
    """Return ``(norm_title, norm_artist)``, handling ``'Artist - Title'`` when artist is blank."""
    raw_title = (title or "").strip()
    raw_artist = (artist or "").strip()
    if not raw_artist and " - " in raw_title:
        left, right = raw_title.split(" - ", 1)
        if left.strip() and right.strip():
            raw_artist, raw_title = left.strip(), right.strip()
    return normalize_field(raw_title), normalize_field(raw_artist, strip_version_tags=False)


def _text_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    seq = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    jacc = len(ta & tb) / max(1, len(ta | tb))
    # Contained substring boost (e.g. "night swim" vs "night swim live")
    sub = 0.0
    if a in b or b in a:
        short, long_ = (a, b) if len(a) <= len(b) else (b, a)
        sub = 0.85 * (len(short) / max(1, len(long_))) + 0.15
    return max(seq, 0.55 * seq + 0.45 * jacc, sub)


def waveform_shape_signature(
    wf_or_env,
    *,
    duration_s: float | None = None,
    bins: int = DEFAULT_SHAPE_BINS,
) -> tuple[float, ...]:
    """Compute a volume-invariant 32-bin unit-L2 waveform energy contour."""
    if wf_or_env is None or bins <= 0:
        return ()
    if isinstance(wf_or_env, WaveformEnvelope):
        env = wf_or_env
    else:
        env = WaveformEnvelope.from_waveform(wf_or_env, duration_s=duration_s)
    if env is None or env.energy.size < 4:
        return ()

    n = env.energy.size
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    vec = np.array(
        [float(env.energy[edges[i] : max(edges[i] + 1, edges[i + 1])].mean()) for i in range(bins)],
        dtype=np.float64,
    )
    vec -= vec.mean()
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return ()
    vec /= norm
    return tuple(round(float(x), 4) for x in vec)


def shape_similarity(a: tuple[float, ...], b: tuple[float, ...], max_shift: int = 2) -> float:
    """Shift-tolerant cosine similarity in ``[0, 1]`` between two waveform shape vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    best = 0.0
    for shift in range(-max_shift, max_shift + 1):
        if shift == 0:
            sa, sb = va, vb
        elif shift > 0:
            sa, sb = va[shift:], vb[:-shift]
        else:
            sa, sb = va[:shift], vb[-shift:]
        na = float(np.linalg.norm(sa))
        nb = float(np.linalg.norm(sb))
        if na > 1e-8 and nb > 1e-8:
            cos = float(np.dot(sa, sb) / (na * nb))
            if cos > best:
                best = cos
    return max(0.0, min(1.0, best))


@dataclass(frozen=True)
class TrackSignature:
    title: str = ""
    artist: str = ""
    bpm: float | None = None
    duration_s: float | None = None
    shape: tuple[float, ...] = ()

    def canonical(self) -> tuple[str, str]:
        return split_artist_title(self.title, self.artist)


@dataclass(frozen=True)
class TrackControls:
    """Lighting control snapshot attached to a track."""

    presets: tuple[str, ...] = ()
    faders: tuple[float, ...] = ()
    deck_knobs: dict[str, tuple[float, ...]] = field(default_factory=dict)  # str(deck_idx) -> 4 knob values
    buttons: dict[str, bool] = field(default_factory=dict)
    focus_deck: int = 0
    program: str | None = None
    notes: str = ""

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "presets": list(self.presets),
            "faders": [round(float(v), 4) for v in self.faders],
            "deck_knobs": {str(k): [round(float(v), 4) for v in vals] for k, vals in self.deck_knobs.items()},
            "buttons": {str(k): bool(v) for k, v in self.buttons.items()},
            "focus_deck": int(self.focus_deck),
            "program": self.program,
            "notes": self.notes,
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> TrackControls:
        return cls(
            presets=tuple(str(p) for p in data.get("presets", ())),
            faders=tuple(float(v) for v in data.get("faders", ())),
            deck_knobs={
                str(k): tuple(float(v) for v in vals)
                for k, vals in (data.get("deck_knobs") or {}).items()
            },
            buttons={str(k): bool(v) for k, v in (data.get("buttons") or {}).items()},
            focus_deck=int(data.get("focus_deck", 0)),
            program=str(data["program"]) if data.get("program") else None,
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class TrackBinding:
    key: str
    signature: TrackSignature
    controls: TrackControls
    kind: str = "track"  # "track" (specific song) or "genre"
    genre: str = ""


def score_track_match(query: TrackSignature, candidate: TrackSignature) -> float:
    """Compute a tolerant match score in ``[0, 1]`` between two track signatures."""
    qt, qa = query.canonical()
    ct, ca = candidate.canonical()

    title_sim = _text_similarity(qt, ct) if (qt and ct) else 0.0
    artist_sim = _text_similarity(qa, ca) if (qa and ca) else 0.0
    shape_sim = shape_similarity(query.shape, candidate.shape) if (query.shape and candidate.shape) else 0.0

    # Text-driven score
    text_score = 0.0
    if qt and ct:
        if qa and ca:
            text_score = 0.72 * title_sim + 0.28 * artist_sim
            # Penalise clearly unrelated artists even if a short title collides (e.g. "Intro")
            if artist_sim < 0.30 and title_sim < 0.99:
                text_score *= 0.65
            elif artist_sim < 0.25 and len(qt) <= 8:
                text_score *= 0.70
        else:
            # One side lacks an artist tag (common with WAVs / unlabelled USB tracks)
            text_score = 0.92 * title_sim

    # Showing another song's look is worse than showing none. "Part 1" and "Part 2" read
    # alike, so different titles or artists need the waveform to agree.
    lengths_agree = not (query.duration_s and candidate.duration_s) or (
        abs(query.duration_s / candidate.duration_s - 1.0) <= 0.05)
    same_shape = shape_sim >= SAME_SHAPE and lengths_agree
    same_artist = not (qa and ca) or artist_sim >= 0.8 or bool(
        (set(qa.split()) & set(ca.split())) - _COMMON_ARTIST_WORDS)
    if qt and ct and not same_shape and (qt != ct or not same_artist):
        return min(text_score, 0.6)

    # Soft BPM compatibility (DJ pitch fader ±8%, plus half/double-time tolerance)
    bpm_factor = 1.0
    if query.bpm and candidate.bpm and query.bpm > 20 and candidate.bpm > 20:
        ratio = query.bpm / candidate.bpm
        rel_err = min(abs(ratio - 1.0), abs(ratio - 2.0), abs(ratio - 0.5))
        if rel_err <= 0.08:
            bpm_factor = 1.03
        elif rel_err > 0.22:
            bpm_factor = 0.85

    # Combine text and waveform shape: either strong text OR strong waveform shape can match!
    if shape_sim > 0.0 and text_score > 0.0:
        combined = max(text_score, 0.55 * text_score + 0.45 * shape_sim)
    elif shape_sim > 0.0:
        # Pure waveform-shape match (e.g. completely untagged file or renamed copy)
        combined = shape_sim * 0.90 if same_shape else 0.0
    else:
        combined = text_score

    return max(0.0, min(1.0, combined * bpm_factor))


def built_in_look(title: str = "", artist: str = "", genre: str = "", **_) -> str | None:
    """The preset made for this song, or else for its genre, or ``None``."""
    from .presets import GENRE_LOOKS, SONG_LOOKS

    song = TrackSignature(title=title, artist=artist)
    for (its_title, its_artist), preset in SONG_LOOKS.items():
        if artist and score_track_match(song, TrackSignature(title=its_title, artist=its_artist)) >= 0.72:
            return preset
    best = max(GENRE_LOOKS, key=lambda g: score_genre_match(genre, g))
    return GENRE_LOOKS[best] if score_genre_match(genre, best) >= 0.78 else None


class TrackControlStore:
    """Persistent JSON store of track-attached lighting controls with tolerant lookup."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._bindings: dict[str, TrackBinding] = {}
        self._genres: dict[str, TrackBinding] = {}
        if self.path is not None and self.path.is_file():
            self.load()

    @property
    def bindings(self) -> tuple[TrackBinding, ...]:
        return tuple(self._bindings.values())

    @property
    def genre_bindings(self) -> tuple[TrackBinding, ...]:
        return tuple(self._genres.values())

    def has_any(self) -> bool:
        return bool(self._bindings or self._genres)

    def load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        entries = raw.get("tracks", raw) if isinstance(raw, dict) else {}
        loaded: dict[str, TrackBinding] = {}
        if isinstance(entries, dict):
            for key, item in entries.items():
                if not isinstance(item, dict) or key in ("version", "genres"):
                    continue
                sig_d = item.get("signature", {})
                sig = TrackSignature(
                    title=str(sig_d.get("title", "")),
                    artist=str(sig_d.get("artist", "")),
                    bpm=float(sig_d["bpm"]) if sig_d.get("bpm") is not None else None,
                    duration_s=float(sig_d["duration_s"]) if sig_d.get("duration_s") is not None else None,
                    shape=tuple(float(x) for x in sig_d.get("shape", ())),
                )
                ctrls = TrackControls.from_json_dict(item.get("controls", {}))
                loaded[str(key)] = TrackBinding(key=str(key), signature=sig, controls=ctrls, kind="track")
        self._bindings = loaded
        genre_entries = raw.get("genres", {}) if isinstance(raw, dict) else {}
        loaded_genres: dict[str, TrackBinding] = {}
        if isinstance(genre_entries, dict):
            for key, item in genre_entries.items():
                if not isinstance(item, dict):
                    continue
                g_name = str(item.get("genre", key))
                ctrls = TrackControls.from_json_dict(item.get("controls", {}))
                loaded_genres[str(key)] = TrackBinding(
                    key=str(key),
                    signature=TrackSignature(title=g_name),
                    controls=ctrls,
                    kind="genre",
                    genre=g_name,
                )
        self._genres = loaded_genres

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "tracks": {
                key: {
                    "signature": {
                        "title": b.signature.title,
                        "artist": b.signature.artist,
                        "bpm": b.signature.bpm,
                        "duration_s": b.signature.duration_s,
                        "shape": list(b.signature.shape),
                    },
                    "controls": b.controls.to_json_dict(),
                }
                for key, b in sorted(self._bindings.items())
            },
            "genres": {
                key: {
                    "genre": b.genre,
                    "controls": b.controls.to_json_dict(),
                }
                for key, b in sorted(self._genres.items())
            },
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def bind(self, signature: TrackSignature, controls: TrackControls, *, key: str | None = None) -> TrackBinding:
        """Attach ``controls`` to ``signature`` and persist if a backing file is configured."""
        nt, na = signature.canonical()
        binding_key = key or (f"{na}::{nt}" if na else nt) or f"track-{len(self._bindings) + 1}"
        binding = TrackBinding(key=binding_key, signature=signature, controls=controls, kind="track")
        self._bindings[binding_key] = binding
        self.save()
        return binding

    def bind_genre(self, genre: str, controls: TrackControls, *, key: str | None = None) -> TrackBinding:
        """Attach ``controls`` to a genre (e.g. ``'Drum & Bass'``) as a fallback when no song matches."""
        norm = normalize_genre(genre)
        if not norm:
            raise ValueError("Genre name must be non-empty")
        binding_key = key or f"genre::{norm}"
        binding = TrackBinding(
            key=binding_key,
            signature=TrackSignature(title=genre.strip()),
            controls=controls,
            kind="genre",
            genre=genre.strip(),
        )
        self._genres[binding_key] = binding
        self.save()
        return binding

    def remove(self, key: str) -> bool:
        if key in self._bindings:
            del self._bindings[key]
            self.save()
            return True
        if key in self._genres:
            del self._genres[key]
            self.save()
            return True
        return False

    def match(
        self,
        title: str = "",
        artist: str = "",
        *,
        genre: str = "",
        bpm: float | None = None,
        duration_s: float | None = None,
        waveform=None,
        threshold: float = 0.72,
        genre_threshold: float = 0.78,
    ) -> tuple[TrackBinding, float] | None:
        """Find the best matching song binding, falling back to genre bindings if no song matches."""
        if not self._bindings and not self._genres:
            return None
        if self._bindings:
            shape = waveform_shape_signature(waveform, duration_s=duration_s) if waveform is not None else ()
            query = TrackSignature(title=title, artist=artist, bpm=bpm, duration_s=duration_s, shape=shape)
            best: TrackBinding | None = None
            best_score = 0.0
            for binding in self._bindings.values():
                s = score_track_match(query, binding.signature)
                if s > best_score:
                    best_score = s
                    best = binding
            if best is not None and best_score >= threshold:
                return best, best_score

        if genre and self._genres:
            best_g: TrackBinding | None = None
            best_g_score = 0.0
            for binding in self._genres.values():
                s = score_genre_match(genre, binding.genre)
                if s > best_g_score:
                    best_g_score = s
                    best_g = binding
            if best_g is not None and best_g_score >= genre_threshold:
                return best_g, best_g_score
        return None

    def capture_live_genre(self, genre: str, mixer, control_state, *, notes: str = "") -> TrackBinding:
        """Snapshot the active ``DeckMixer`` and ``ControlState`` and bind them to a genre."""
        n_decks = getattr(mixer, "n_decks", 4)
        presets = tuple(str(mixer.preset_name[i]) for i in range(n_decks))
        faders = tuple(float(control_state.faders[i]) for i in range(min(len(control_state.faders), n_decks)))
        deck_knobs = {str(i): tuple(float(v) for v in mixer.knob_vals(i)) for i in range(n_decks)}
        buttons = {k: bool(v) for k, v in control_state.buttons.items() if k != "BROWSE"}
        ctrls = TrackControls(
            presets=presets,
            faders=faders,
            deck_knobs=deck_knobs,
            buttons=buttons,
            focus_deck=int(control_state.focus_deck) % max(1, n_decks),
            notes=notes,
        )
        return self.bind_genre(genre, ctrls)

    # --- Live mixer / F1 capture & recall helpers ----------------------------

    def capture_live(
        self,
        title: str,
        artist: str,
        mixer,
        control_state,
        *,
        bpm: float | None = None,
        duration_s: float | None = None,
        waveform=None,
        notes: str = "",
    ) -> TrackBinding:
        """Snapshot the active ``DeckMixer`` and ``ControlState`` and bind them to a track."""
        n_decks = getattr(mixer, "n_decks", 4)
        presets = tuple(str(mixer.preset_name[i]) for i in range(n_decks))
        faders = tuple(float(control_state.faders[i]) for i in range(min(len(control_state.faders), n_decks)))
        deck_knobs = {
            str(i): tuple(float(v) for v in mixer.knob_vals(i))
            for i in range(n_decks)
        }
        buttons = {k: bool(v) for k, v in control_state.buttons.items() if k != "BROWSE"}
        shape = waveform_shape_signature(waveform, duration_s=duration_s) if waveform is not None else ()
        sig = TrackSignature(title=title, artist=artist, bpm=bpm, duration_s=duration_s, shape=shape)
        ctrls = TrackControls(
            presets=presets,
            faders=faders,
            deck_knobs=deck_knobs,
            buttons=buttons,
            focus_deck=int(control_state.focus_deck) % max(1, n_decks),
            notes=notes,
        )
        return self.bind(sig, ctrls)

    @staticmethod
    def apply_to_live(binding: TrackBinding, mixer, control_state) -> None:
        """Apply a matched ``TrackBinding`` onto a live ``DeckMixer`` and ``ControlState``."""
        ctrls = binding.controls
        n_decks = getattr(mixer, "n_decks", 4)
        for i, preset in enumerate(ctrls.presets[:n_decks]):
            if preset and preset != mixer.preset_name[i]:  # don't restart a look already showing
                try:
                    mixer.set_deck_preset(i, preset)
                except Exception:
                    pass
        if ctrls.faders:
            for i, vol in enumerate(ctrls.faders[: len(control_state.faders)]):
                control_state.faders[i] = max(0.0, min(1.0, float(vol)))
            mixer.volumes = list(control_state.faders)
        for k_str, vals in ctrls.deck_knobs.items():
            try:
                deck_i = int(k_str)
            except ValueError:
                continue
            if 0 <= deck_i < n_decks:
                for knob_i, v in enumerate(vals):
                    mixer.set_knob(deck_i, knob_i, max(0.0, min(1.0, float(v))))
        for btn, val in ctrls.buttons.items():
            if btn in control_state.buttons and btn != "BROWSE":
                control_state.buttons[btn] = bool(val)
        focus = int(ctrls.focus_deck) % max(1, n_decks)
        control_state.focus_deck = focus
        if hasattr(mixer, "preset_index") and focus < len(mixer.preset_index):
            control_state.p = mixer.preset_index[focus]
