"""Load + validate the real-hardware fixture mapping (Phase 1).

Two inputs combine into one validated, in-memory :class:`Mapping`:

* **The MadMapper inventory** -- ``reference/led_cube_mapping.json``, extracted
  from Luke's ``.mad`` file. Each fixture carries its ArtNet address (universe +
  DMX channel span), per-pixel channel offsets, an LED count, and a
  ``cubeSection`` tag. Some fixtures carry no addressable LEDs (they're structural
  placeholders), and some almost certainly don't exist on the physical cube --
  Luke left spares in the file.

* **An editable association config** -- ``fixture_map.toml`` (this package, or a
  path you pass). It says, per ``cubeSection`` (with per-fixture overrides), which
  cube-model element a fixture belongs to (``edge`` 0-11 / ``corner`` 0-7) and
  whether it's ``enabled``. This is the remappable layer: swap out mistakes, flip
  unused fixtures off, or wire in new components by editing data -- never code.

Phase 1 deliberately stops at *intent + validation*: it records each fixture's
geometry association and surfaces inconsistencies (channel overlaps, count
mismatches, unmapped fixtures). Binding a fixture to concrete cube-model pixel
indices, and emitting ArtNet, are later phases that consume this structure.

Run it standalone for a report::

    python -m cube_dance.hardware.mapping            # validate the defaults
    python -m cube_dance.hardware.mapping --init     # regenerate a starter config
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path

# --- Paths -------------------------------------------------------------------
_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
DEFAULT_JSON = _REPO_ROOT / "reference" / "led_cube_mapping.json"
DEFAULT_CONFIG = _PKG_DIR / "fixture_map.toml"

# Cube model geometry (see cube_dance/geometry.py): 12 edges, 8 corners.
N_EDGES = 12
N_CORNERS = 8
DMX_MAX = 512  # channels per universe
VALID_KINDS = ("edge", "corner", "none")

_VERTEX_RE = re.compile(r"-(\d+)$")


# --- Parsed MadMapper inventory ---------------------------------------------
@dataclass(frozen=True)
class ArtnetAddress:
    """A fixture's ArtNet/DMX address. Channels are 1-based, inclusive."""

    universe: int
    start_channel: int
    end_channel: int
    channel_count: int


@dataclass(frozen=True)
class RawFixture:
    """One fixture exactly as the MadMapper file describes it (no opinions)."""

    name: str
    led_count: int
    section: str  # the ``cubeSection`` tag
    artnet: ArtnetAddress | None
    channel_offsets: tuple[int, ...]  # 1-based R offset of each pixel within the strip
    structural: bool  # came from ``structuralFixtures`` (expected to carry no LEDs)
    vertex: int | None  # the trailing ``-N`` index, if any (which cube vertex)
    # The universe/start the MadMapper file records even when it reserves zero
    # channels (structural fixtures) -- a base for synthesising best-guess addressing.
    raw_universe: int | None = None
    raw_start: int | None = None

    @property
    def has_leds(self) -> bool:
        return self.led_count > 0 and self.artnet is not None


# --- The editable association layer ------------------------------------------
@dataclass(frozen=True)
class RuleSpec:
    """Default association for every fixture in a ``cubeSection``."""

    section: str
    kind: str = "none"
    panel: str | None = None
    enabled: bool = False
    note: str = ""
    # Best-guess addressing for fixtures the .mad reserves with zero LED data
    # (the structural beams/columns). When >0 and the fixture has no real
    # channel_offsets, the loader synthesises ``led_count`` pixels at the start
    # address the file records. Speculative until verified on the rig.
    led_count: int = 0
    color_order: str | None = None  # None -> [output] color_order


@dataclass(frozen=True)
class OverrideSpec:
    """Per-fixture override. Any field left ``None`` falls back to the section rule."""

    name: str
    enabled: bool | None = None
    kind: str | None = None
    element_id: int | None = None
    panel: str | None = None
    reverse: bool | None = None
    universe: int | None = None       # start address, wins over the file and any chain
    start_channel: int | None = None
    led_count: int | None = None
    color_order: str | None = None
    note: str = ""


@dataclass(frozen=True)
class ChainSpec:
    """One controller output: a start address + the fixtures daisy-chained on it."""

    name: str
    universe: int
    channel: int = 1
    fixtures: tuple[str, ...] = ("*",)  # globs; each expands in the .mad's own order


@dataclass(frozen=True)
class OutputSpec:
    """How pixels become DMX channels. Everything wiring-specific lives here."""

    color_order: str = "RGB"    # any order of R,G,B plus optional W, e.g. "GRB", "GRBW"
    white: str = "off"          # W channel: "off" = always 0, "min" = min(r,g,b)
    addressing: str = "file"    # "file" = start addresses from the .mad; "chain" = [[output.chain]]
    split_pixels: bool = False  # may one pixel's channels span two universes?
    chains: tuple[ChainSpec, ...] = ()


@dataclass(frozen=True)
class LongStripSpec:
    """Which face of a beam/column a long strip is on, and which of its two lines."""

    face: str
    line: str
    reverse: bool = False


def _check_order(order: str) -> str:
    order = str(order).upper()
    if sorted(order) not in (sorted("RGB"), sorted("RGBW")):
        raise ValueError(f"color_order must use R, G, B (and optionally W) once each, got {order!r}")
    return order


def _parse_output(d: dict) -> OutputSpec:
    out = OutputSpec(
        color_order=_check_order(d.get("color_order", "RGB")),
        white=d.get("white", "off"),
        addressing=d.get("addressing", "file"),
        split_pixels=bool(d.get("split_pixels", False)),
        chains=tuple(
            ChainSpec(name=str(c.get("name", i)), universe=int(c["universe"]),
                      channel=int(c.get("channel", 1)), fixtures=tuple(c.get("fixtures", ["*"])))
            for i, c in enumerate(d.get("chain", []))
        ),
    )
    if out.white not in ("off", "min"):
        raise ValueError(f"output.white must be 'off' or 'min', got {out.white!r}")
    if out.addressing not in ("file", "chain"):
        raise ValueError(f"output.addressing must be 'file' or 'chain', got {out.addressing!r}")
    return out


# Physical-layout tables; a custom config that omits one inherits the shipped one.
_GEOMETRY_TABLES = ("panels", "corner_layout", "cladding", "beams", "long_strip")


@dataclass(frozen=True)
class FixtureMapConfig:
    """The parsed ``fixture_map.toml``: vertex table + section rules + overrides."""

    output: OutputSpec = field(default_factory=OutputSpec)
    clad: dict[int, tuple[str, ...]] = field(default_factory=dict)  # vertex -> clad corner faces
    panels: dict = field(default_factory=dict)
    corner_layout: dict[str, str] = field(default_factory=dict)
    cladding: dict[str, tuple[str, ...]] = field(default_factory=dict)
    beams: dict[int, int] = field(default_factory=dict)  # vertex -> vertex its beam runs to
    long_strips: dict[str, LongStripSpec] = field(default_factory=dict)
    vertices: dict[int, int] = field(default_factory=dict)
    rules: dict[str, RuleSpec] = field(default_factory=dict)
    overrides: dict[str, OverrideSpec] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "FixtureMapConfig":
        p = Path(path) if path else DEFAULT_CONFIG
        with open(p, "rb") as fh:
            data = tomllib.load(fh)
        if any(t not in data for t in _GEOMETRY_TABLES):
            with open(DEFAULT_CONFIG, "rb") as fh:
                shipped = tomllib.load(fh)
            data = {**{t: shipped[t] for t in _GEOMETRY_TABLES}, **data}
        # A vertex is either a bare corner id, or {corner = id, clad = [faces]}.
        vertices, clad = {}, {}
        for k, v in data.get("vertices", {}).items():
            if isinstance(v, dict):
                vertices[int(k)] = int(v["corner"])
                if "clad" in v:
                    clad[int(k)] = tuple(v["clad"])
            else:
                vertices[int(k)] = int(v)
        rules = {}
        for r in data.get("rule", []):
            spec = RuleSpec(
                section=r["section"],
                kind=r.get("kind", "none"),
                panel=r.get("panel"),
                enabled=bool(r.get("enabled", False)),
                note=r.get("note", ""),
                led_count=int(r.get("led_count", 0)),
                color_order=_check_order(r["color_order"]) if "color_order" in r else None,
            )
            rules[spec.section] = spec
        overrides = {}
        for o in data.get("fixture", []):
            spec = OverrideSpec(
                name=o["name"],
                enabled=o.get("enabled"),
                kind=o.get("kind"),
                element_id=o.get("element_id"),
                panel=o.get("panel"),
                reverse=o.get("reverse"),
                universe=o.get("universe"),
                start_channel=o.get("start_channel"),
                led_count=o.get("led_count"),
                color_order=_check_order(o["color_order"]) if "color_order" in o else None,
                note=o.get("note", ""),
            )
            overrides[spec.name] = spec
        return cls(
            vertices=vertices, rules=rules, overrides=overrides,
            meta=data.get("meta", {}), path=p,
            output=_parse_output(data.get("output", {})),
            clad=clad,
            panels=data["panels"],
            corner_layout=dict(data["corner_layout"]),
            cladding={k: tuple(v) for k, v in data["cladding"].items()},
            beams={int(k): int(v) for k, v in data["beams"].items()},
            long_strips={
                r["name"]: LongStripSpec(r["face"], r["line"], bool(r.get("reverse", False)))
                for r in data["long_strip"]
            },
        )

    def long_strip(self, raw: "RawFixture") -> LongStripSpec | None:
        """Face + line of a beam/column fixture (its name minus the ``-N`` vertex)."""
        return self.long_strips.get(_VERTEX_RE.sub("", raw.name)) if raw.structural else None

    def is_clad(self, raw: "RawFixture") -> bool:
        """Is this fixture on a face that physically has a panel on it?"""
        face = corner_face(raw.section)
        if face is not None:
            faces = self.clad.get(raw.vertex)
            return faces is None or face in faces
        strip = self.long_strip(raw)
        if strip is not None:
            return strip.face in self.cladding.get(beam_kind(raw.section), ())
        return True


def corner_face(section: str) -> str | None:
    """Corner face ("left" | "right" | "top") a section is on, else None.

    ``vertical_*`` strips are the fourth side of each face, not beam accents.
    """
    parts = section.split("_")
    return parts[1] if len(parts) > 1 and parts[0] in ("corner", "vertical") \
        and parts[1] in ("left", "right", "top") else None


def beam_kind(section: str) -> str | None:
    if section in ("column", "corner_inside", "corner_outside"):
        return "column"
    if section.startswith("horizontal"):
        return "top" if section.endswith("top") else "bottom"
    return None


# --- The resolved association + the fixture carrying it ----------------------
@dataclass(frozen=True)
class Association:
    """A fixture's place in the cube model, resolved from config.

    ``element_id`` is concrete for corners (looked up from the vertex table) and
    left ``None`` for edges in Phase 1 -- the edge<->fixture index binding is a
    later phase; ``kind``/``panel``/``vertex`` capture the intent until then.
    """

    kind: str  # "edge" | "corner" | "none"
    element_id: int | None
    panel: str | None
    reverse: bool
    source: str  # where the decision came from: rule:<section> / override:<name> / unmatched
    synthetic: bool = False  # addressing was best-guessed (no real LED data in the .mad)


@dataclass(frozen=True)
class MappedFixture:
    raw: RawFixture
    enabled: bool
    assoc: Association
    color_order: str = "RGB"

    @property
    def addressable(self) -> bool:
        """Enabled *and* actually carrying drivable LEDs."""
        return self.enabled and self.raw.has_leds


@dataclass(frozen=True)
class Mapping:
    """The whole resolved mapping plus where it came from."""

    fixtures: tuple[MappedFixture, ...]
    config: FixtureMapConfig
    json_path: Path
    source_summary: dict = field(default_factory=dict)

    @property
    def addressable(self) -> tuple[MappedFixture, ...]:
        return tuple(f for f in self.fixtures if f.addressable)

    def total_leds(self) -> int:
        return sum(f.raw.led_count for f in self.addressable)

    def output_order(self) -> tuple[MappedFixture, ...]:
        """Addressable fixtures in the canonical output order.

        The single source of truth for pixel ordering: both the ArtNet layout and
        the HardwareCubeModel iterate this so colour-buffer row ``i`` always maps
        to the same physical LED. Sorted by (universe, start channel); pixels
        within a fixture follow its ``channel_offsets`` order.
        """
        return tuple(sorted(
            self.addressable,
            key=lambda f: (f.raw.artnet.universe, f.raw.artnet.start_channel),
        ))


# --- Loading -----------------------------------------------------------------
def _parse_vertex(name: str) -> int | None:
    m = _VERTEX_RE.search(name)
    return int(m.group(1)) if m else None


def _parse_artnet(block: dict | None) -> ArtnetAddress | None:
    if not block:
        return None
    cc = int(block.get("channelCount", 0))
    if cc <= 0:
        return None
    return ArtnetAddress(
        universe=int(block["universe"]),
        start_channel=int(block["startChannel"]),
        end_channel=int(block["endChannel"]),
        channel_count=cc,
    )


def _raw_from_entry(entry: dict, *, structural: bool) -> RawFixture:
    offsets = tuple(int(o) for o in entry.get("pixelMapping", {}).get("channelOffsets", []))
    block = entry.get("artnet") or {}
    return RawFixture(
        name=entry["name"],
        led_count=int(entry.get("ledCount", 0)),
        section=entry.get("cubeSection", ""),
        artnet=_parse_artnet(entry.get("artnet")),
        channel_offsets=offsets,
        structural=structural,
        vertex=_parse_vertex(entry["name"]),
        raw_universe=int(block["universe"]) if "universe" in block else None,
        raw_start=int(block["startChannel"]) if "startChannel" in block else None,
    )


def load_madmapper(json_path: str | Path | None = None) -> list[RawFixture]:
    """Parse every fixture (light-bearing + structural) from the MadMapper JSON."""
    p = Path(json_path) if json_path else DEFAULT_JSON
    data = json.loads(Path(p).read_text(encoding="utf-8"))
    raws = [_raw_from_entry(e, structural=False) for e in data.get("fixtures", [])]
    raws += [_raw_from_entry(e, structural=True) for e in data.get("structuralFixtures", [])]
    return raws


def resolve(raw: RawFixture, config: FixtureMapConfig) -> MappedFixture:
    """Apply the section rule then any per-fixture override to one fixture."""
    rule = config.rules.get(raw.section)
    if rule is not None:
        enabled, kind, panel = rule.enabled, rule.kind, rule.panel
        source = f"rule:{raw.section}"
    else:
        enabled, kind, panel = False, "none", None
        source = "unmatched"
    reverse = False
    element_id: int | None = None

    ov = config.overrides.get(raw.name)
    if ov is not None:
        if ov.enabled is not None:
            enabled = ov.enabled
        if ov.kind is not None:
            kind = ov.kind
        if ov.panel is not None:
            panel = ov.panel
        if ov.reverse is not None:
            reverse = ov.reverse
        source = f"override:{raw.name}"

    # Corners get a concrete id from the (editable) vertex table; edges wait for
    # the Phase-3 binder. An explicit override id always wins.
    if kind == "corner" and raw.vertex is not None:
        element_id = config.vertices.get(raw.vertex)
    if ov is not None and ov.element_id is not None:
        element_id = ov.element_id

    if enabled and not config.is_clad(raw):
        enabled, source = False, "unclad"

    order = (ov and ov.color_order) or (rule and rule.color_order) or config.output.color_order
    step = len(order)

    # The .mad gives long strips a start address but no pixels, so the count comes
    # from config. Speculative -- confirmed at integration.
    count = raw.led_count
    synthetic = False
    if not raw.channel_offsets and rule is not None and rule.led_count > 0 and enabled and kind != "none":
        count, synthetic = rule.led_count, True
    if ov is not None and ov.led_count is not None:
        count = ov.led_count
    moved = ov is not None and (ov.universe is not None or ov.start_channel is not None)
    if count and (count != raw.led_count or step != 3 or moved):
        a = raw.artnet
        uni = a.universe if a else (raw.raw_universe or 0)
        start = a.start_channel if a else (raw.raw_start or 1)
        if ov is not None:
            uni = uni if ov.universe is None else ov.universe
            start = start if ov.start_channel is None else ov.start_channel
        raw = _readdress(raw, uni, start, count, step)

    return MappedFixture(raw, enabled, Association(kind, element_id, panel, reverse, source, synthetic), order)


def _readdress(raw: RawFixture, universe: int, channel: int, count: int, step: int) -> RawFixture:
    return replace(
        raw, led_count=count,
        channel_offsets=tuple(1 + step * i for i in range(count)),
        artnet=ArtnetAddress(universe, channel, channel + step * count - 1, step * count),
    )


def pixel_addresses(f: MappedFixture, split_pixels: bool) -> list[int]:
    """Flat 0-based address (universe * 512 + channel) of each pixel's first channel.

    Unless ``split_pixels``, a pixel that would straddle two universes moves whole
    to the next one. That is what Luke's .mad does: 170 RGB pixels per universe,
    last 2 channels unused (visible as 2-channel gaps between its fixtures).
    """
    a, step = f.raw.artnet, len(f.color_order)
    base, skip, out = a.universe * DMX_MAX + a.start_channel - 1, 0, []
    for off in f.raw.channel_offsets:
        flat = base + off - 1 + skip
        room = DMX_MAX - flat % DMX_MAX
        if not split_pixels and room < step:
            flat, skip = flat + room, skip + room
        out.append(flat)
    return out


def _file_order(f: MappedFixture) -> tuple[int, int]:
    return (f.raw.raw_universe or 0, f.raw.raw_start or 0)


def _apply_chains(fixtures: tuple[MappedFixture, ...], config: FixtureMapConfig) -> tuple[MappedFixture, ...]:
    """Readdress enabled fixtures back-to-back along the configured outputs."""
    out = {f.raw.name: f for f in fixtures}
    todo = sorted((f for f in fixtures if f.addressable), key=_file_order)
    for chain in config.output.chains:
        cursor = chain.universe * DMX_MAX + chain.channel - 1
        for pattern in chain.fixtures:
            for f in [f for f in todo if fnmatchcase(f.raw.name, pattern)]:
                todo.remove(f)
                ov = config.overrides.get(f.raw.name)
                if ov is not None and (ov.universe is not None or ov.start_channel is not None):
                    continue  # explicitly addressed: not part of the run
                step = len(f.color_order)
                room = DMX_MAX - cursor % DMX_MAX
                if not config.output.split_pixels and room < step:
                    cursor += room
                uni, ch = divmod(cursor, DMX_MAX)
                f = replace(f, raw=_readdress(f.raw, uni, ch + 1, f.raw.led_count, step))
                out[f.raw.name] = f
                cursor = pixel_addresses(f, config.output.split_pixels)[-1] + step
    # Fixtures on no chain have no address: leave them dark; validate() reports them.
    for f in todo:
        ov = config.overrides.get(f.raw.name)
        if ov is not None and (ov.universe is not None or ov.start_channel is not None):
            continue
        out[f.raw.name] = replace(f, enabled=False, assoc=replace(f.assoc, source="unchained"))
    return tuple(out[f.raw.name] for f in fixtures)


def build_mapping(
    json_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> Mapping:
    """Load both inputs and resolve the association for every fixture."""
    p = Path(json_path) if json_path else DEFAULT_JSON
    raws = load_madmapper(p)
    config = FixtureMapConfig.load(config_path)
    fixtures = tuple(resolve(r, config) for r in raws)
    if config.output.addressing == "chain":
        fixtures = _apply_chains(fixtures, config)
    summary = json.loads(Path(p).read_text(encoding="utf-8")).get("summary", {})
    return Mapping(fixtures=fixtures, config=config, json_path=Path(p), source_summary=summary)


# --- Validation --------------------------------------------------------------
@dataclass(frozen=True)
class Issue:
    severity: str  # "error" | "warn" | "info"
    code: str
    message: str


def validate(mapping: Mapping) -> list[Issue]:
    """Surface every inconsistency between intent, config, and the hardware data."""
    issues: list[Issue] = []
    add = issues.append

    for f in mapping.fixtures:
        r, a = f.raw, f.assoc

        if a.kind not in VALID_KINDS:
            add(Issue("error", "bad-kind", f"{r.name}: unknown kind {a.kind!r}"))
        if a.source == "unmatched":
            add(Issue("warn", "unmatched",
                      f"{r.name}: section {r.section!r} has no rule -> disabled by default"))

        # Per-pixel offsets must describe exactly the declared LEDs.
        if r.has_leds and len(r.channel_offsets) != r.led_count:
            add(Issue("error", "offset-count",
                      f"{r.name}: {len(r.channel_offsets)} channel offsets != {r.led_count} LEDs"))

        if f.enabled and a.kind == "none":
            add(Issue("warn", "enabled-no-target",
                      f"{r.name}: enabled but has no geometry target (kind=none)"))
        if f.enabled and not r.has_leds:
            add(Issue("info", "enabled-no-leds",
                      f"{r.name}: enabled but carries no addressable LEDs "
                      f"(structural/placeholder) -- supply ArtNet data to drive it"))
        if a.kind == "corner" and r.vertex is not None and a.element_id is None:
            add(Issue("warn", "vertex-unmapped",
                      f"{r.name}: vertex {r.vertex} missing from [vertices] table"))
        if a.element_id is not None:
            limit = N_EDGES if a.kind == "edge" else N_CORNERS
            if not (0 <= a.element_id < limit):
                add(Issue("error", "id-range",
                          f"{r.name}: {a.kind} id {a.element_id} out of range 0..{limit - 1}"))

        if a.source == "unchained":
            add(Issue("error", "unchained",
                      f"{r.name}: addressing = \"chain\" but no [[output.chain]] includes it"))
        if f.enabled and r.structural and mapping.config.long_strip(r) is None:
            add(Issue("error", "no-long-strip",
                      f"{r.name}: no [[long_strip]] entry says which face it is on"))

    # DMX channel collisions, on the flat address space (fixtures cross universes).
    split = mapping.config.output.split_pixels
    spans = []
    for f in mapping.addressable:
        px = pixel_addresses(f, split)
        spans.append((px[0], px[-1] + len(f.color_order) - 1, f))
    spans.sort(key=lambda t: t[:2])
    for (_, end, prev), (start, _, cur) in zip(spans, spans[1:]):
        if start <= end:
            uni, ch = divmod(start, DMX_MAX)
            add(Issue("error", "channel-overlap",
                      f"universe {uni} ch {ch + 1}: {cur.raw.name} overlaps the end of {prev.raw.name}"))

    # Reconcile the REAL addressable total against the file's own summary
    # (synthesised structural pixels don't count -- they aren't in the file).
    declared = mapping.source_summary.get("totalAddressableLEDs")
    if declared is not None:
        got = sum(f.raw.led_count for f in mapping.fixtures
                  if f.raw.has_leds and not f.raw.structural)
        if got != declared:
            add(Issue("info", "led-total",
                      f"file declares {declared} addressable LEDs; parsed {got} "
                      f"(differs only if fixtures changed)"))
    n_synth = sum(1 for f in mapping.addressable if f.assoc.synthetic)
    if n_synth:
        add(Issue("info", "synthetic-addressing",
                  f"{n_synth} structural fixtures use a configured LED count "
                  f"(the .mad records only their start address) -- confirm at the "
                  f"integration test"))
    return issues


# --- Reporting + CLI ---------------------------------------------------------
def format_report(mapping: Mapping, issues: list[Issue]) -> str:
    fixtures = mapping.fixtures
    n_light = sum(1 for f in fixtures if not f.raw.structural)
    n_struct = sum(1 for f in fixtures if f.raw.structural)
    n_enabled = sum(1 for f in fixtures if f.enabled)
    n_addr = len(mapping.addressable)

    lines = []
    lines.append(f"MadMapper inventory : {mapping.json_path}")
    lines.append(f"Association config  : {mapping.config.path}")
    lines.append("")
    lines.append(f"fixtures            : {len(fixtures)}  ({n_light} light, {n_struct} structural)")
    lines.append(f"enabled             : {n_enabled}")
    lines.append(f"addressable (driven): {n_addr} fixtures, {mapping.total_leds()} LEDs")
    lines.append("")

    # Per-section breakdown.
    sections: dict[str, list[MappedFixture]] = {}
    for f in fixtures:
        sections.setdefault(f.raw.section, []).append(f)
    lines.append("by cubeSection:")
    for sec in sorted(sections):
        fs = sections[sec]
        en = sum(1 for f in fs if f.enabled)
        leds = sum(f.raw.led_count for f in fs if f.addressable)
        kind = fs[0].assoc.kind
        flag = "on " if en else "off"
        lines.append(f"  [{flag}] {sec:<22} kind={kind:<6} {len(fs):>2} fixtures, "
                     f"{en} enabled, {leds} LEDs")
    lines.append("")

    order = {"error": 0, "warn": 1, "info": 2}
    counts = {s: sum(1 for i in issues if i.severity == s) for s in order}
    lines.append(f"issues: {counts['error']} errors, {counts['warn']} warnings, "
                 f"{counts['info']} info")
    for i in sorted(issues, key=lambda i: order[i.severity]):
        lines.append(f"  [{i.severity:<5}] {i.code}: {i.message}")
    return "\n".join(lines)


def generate_default_config_toml(raws: list[RawFixture]) -> str:
    """Emit a starter ``fixture_map.toml`` from an inventory.

    Best-effort heuristics: corner sections -> ``corner``, vertical/horizontal/
    column sections -> ``edge``; sections that carry real LEDs are enabled, the
    rest start disabled. Hand-edit afterwards -- this is a scaffold, not truth.
    """
    sections: dict[str, list[RawFixture]] = {}
    for r in raws:
        sections.setdefault(r.section, []).append(r)

    def guess_kind(sec: str) -> str:
        if sec.startswith("corner"):
            return "corner"
        if sec.startswith(("vertical", "horizontal", "column")):
            return "edge"
        return "none"

    out = ["[meta]", 'source = "reference/led_cube_mapping.json"', ""]
    out.append("[vertices]")
    for v in range(1, 9):
        out.append(f'"{v}" = {v - 1}')
    out.append("")
    for sec in sorted(sections):
        fs = sections[sec]
        has_leds = any(f.has_leds for f in fs)
        kind = guess_kind(sec)
        out.append("[[rule]]")
        out.append(f'section = "{sec}"')
        out.append(f'kind = "{kind if has_leds else kind}"')
        out.append(f"enabled = {'true' if has_leds and kind != 'none' else 'false'}")
        if not has_leds:
            out.append('note = "no addressable LEDs in this extraction"')
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="cube-dance-map", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None, help="MadMapper inventory JSON (default: reference/).")
    ap.add_argument("--config", default=None, help="fixture_map.toml (default: packaged).")
    ap.add_argument("--init", action="store_true",
                    help="Print a starter config generated from the inventory and exit.")
    args = ap.parse_args(argv)

    if args.init:
        print(generate_default_config_toml(load_madmapper(args.json)))
        return 0

    mapping = build_mapping(args.json, args.config)
    issues = validate(mapping)
    print(format_report(mapping, issues))
    return 1 if any(i.severity == "error" for i in issues) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
