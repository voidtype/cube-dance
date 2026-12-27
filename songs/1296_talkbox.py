"""A talkbox fed by a transparent hose. Each kick forces a tangerine lump round the
floor bends. The two halves of the mouth squeeze syllables out over the crowd,
pursing on high tones and dragging the lower lip down on the lows. Snares spit
violet out of the hinges. At the drop the blockage blows all four corners open,
then on the reprise even the far end of the tube starts talking back."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Talkbox (Camo & Krooked Remix)", "artist": "DJ Fresh", "bpm": 175.0, "seconds": 311}
SWATCHES = {"juice": "#ff5404", "shell": "#6920ff", "lip": "#ff2263",
            "tongue": "#ff9631", "glint": "#fff2c4", "gas": "#bf70ff"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    axis = np.abs(cube.xyz).argmin(1)
    mouth = (axis != 2) & (z > 0)
    # Distance from the nose to the chin, following either cheek.
    arch = np.where(axis == 1, 2-y, np.where(y > 0, abs(x), 4-abs(x)))
    tube = ((axis == 2) & (y < 0)) | ((axis == 0) & (y < 0) & (z < 0))
    # From the pump in the middle of the rear rail to each front elbow.
    run = np.where(axis == 2, 2+z, abs(x))
    crown = ((axis == 2) & (y > 0)) | ((axis == 0) & (y > 0) & (z < 0))
    vent = np.where(axis == 2, 1-z, 3-abs(x))
    back = (axis == 1) & (z < 0)
    def group(mask, d):
        return np.flatnonzero(mask), d[mask].astype(np.float32), np.sign(x[mask])
    return dict(h=Hero("voice", 370, 1030), score=Score(), lips=group(mouth, arch),
                hose=group(tube, run), spray=group(crown, vent), reed=group(back, y),
                age=9., snare=9., tick=0., count=0, shots=[], pitch=.5,
                jaw=.25, bass=0., lean=1, first=0)


def paint(rgb, ids, ink, w):
    m = np.flatnonzero(w > .006)
    if m.size:
        active, a = ids[m], w[m].astype(np.float32)
        for j in range(3):
            rgb[active, j] += a * ink[j]


def band(d, r):
    return np.clip((r - abs(d))*32 + .5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["h"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(shots=[], snare=9., age=9., tick=0., jaw=.25, count=0, bass=0., first=0)
    if s.drop:
        st["first"] = e.beats
    block = (e.beats-st["first"])//8
    flip = 1 if block % 2 else -1
    act = (block//4 + s.drops) % 4
    repeat = s.drops >= 2
    bang = min(1., max(0., (10-s.since)/2))
    drive = max(s.drive, bang, .72*e.drive)
    st["tick"] += dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.27))
    bass = st["bass"]
    st["snare"] = 0. if e.snap else st["snare"]+dt
    st["age"] += dt
    if h.note:
        st["age"] = 0.
        st["count"] += 1
        st["pitch"] = float(h.pitch)
        st["lean"] = flip * (1 if st["count"]%2 else -1)
    if e.kick or s.drop:
        st["shots"].append([0., flip if e.beats%2 else -flip])
    st["shots"] = [v for v in st["shots"][-3:] if v[0] < 1.65]
    if s.opened < 12 and not s.drops:
        drive *= .55 + .45*s.opened/12
    # The mouth draws all the pressure out of the pipe just before it blows.
    alive = min(1., 3.5*f.energy)
    valve = min(1., .23+.095*max(0., s.togo)) if not bang else 1.
    amp = alive * valve * (1+.29*bang)
    strike = np.exp(-st["age"]/.38)
    sing = max(h.level, strike)
    p = .6*st["pitch"] + .4*h.pitch
    st["jaw"] += ((.12 + sing*(1-.60*p))-st["jaw"])*(1-np.exp(-dt/.12))
    jaw = st["jaw"]
    sn = st["snare"]

    # Each lump has a dark neck, an orange body and a catchlight at the leading edge.
    i, u, side = st["hose"]
    d = u - (1.42 + .68*bass + .24*side*flip)
    if act in (1, 3):
        d = abs(d) - .52
    body = band(d, (.08+.19*bass+.09*bang)*(1 if act%2 == 0 else .6))
    paint(rgb, i, c["juice"], body*(.18+.54*drive))
    for shot in st["shots"]:
        a, lead = shot
        d = u - (a*2.78-.16*(side != lead))
        paint(rgb, i, c["tongue"], band(d, .36+.10*bang)*((side == lead) | (bang > .5))*(.42+.45*drive))
        paint(rgb, i, c["glint"], band(d-.29, .055)*((side == lead) | (bang > .5))*(.43+.21*drive))
        shot[0] += dt

    # Bass squeezes the two bellows in opposition. In the reprise they mime the jaws.
    i, y, side = st["reed"]
    dist = abs(y - side*flip*(.58-.96*bass)) if not repeat else abs(abs(y)-(.22+.55*jaw))
    width = (.09+.15*bass+.10*bang) * (.68 if repeat else 1.)
    paint(rgb, i, c["shell"], band(dist, width)*(.14+.60*drive))
    paint(rgb, i, c["juice"], band(dist-width, .035)*(.3+.4*bass)*drive)

    # The hinges blow out backwards, a snare cracking the vapour into two jets.
    i, u, side = st["spray"]
    if sn < 1.7:
        d = u - 2.6*sn + .23*(side == flip)
        if block//2%2:
            d = abs(d)-.38
        paint(rgb, i, c["gas"], band(d, .21 if block//2%2 else .35)*(.46+.44*drive))
    if bang or drive > .3:
        d = u - (1.5 + .96*np.sin(st["tick"]*1.57 + side*flip))
        paint(rgb, i, c["shell"], band(d, .14+.21*bang)*(.38*e.air+.47*bang))
    rgb *= s.light * amp * (1-.24*sing)

    # Fold a pair of lips over the four front bends. The black between them is
    # the vowel. Strike both inner edges, then leave a narrow hot rim as it holds.
    i, u, side = st["lips"]
    arch = np.minimum(u, 4-u)
    top = u < 2
    tilt = .15*side*st["lean"]*(.28+sing) if act != 2 else .23*side*flip
    gap = .17 + 1.28*jaw + .16*e.crack
    centre = 2-gap + tilt + np.where(top, .16*jaw, -.29*jaw)
    if s.calm > 4 and drive < .45:
        centre += .31*np.sin(st["tick"]*.63+side*.9)
    # One-beat compression followed by the first long open vowel.
    if bang:
        centre = centre*(1-bang)+bang*(1.02+.69*np.exp(-s.since*4)+.38*np.sin(2*s.since)*(side if repeat else 1))
    breadth = .115+.095*drive+.105*sing+.09*bang
    off = arch-centre
    rim = band(off, breadth)
    colour = c["lip"]*(1-bang)+c["shell"]*bang
    shine = alive*s.hero_light*(.36+.64*valve)
    paint(rgb, i, colour, rim*(.62+.33*drive+.32*bang)*shine)
    paint(rgb, i, c["glint"], band(off-breadth+.055, .044+.036*strike)*(.38+.86*sing)*shine)
    paint(rgb, i, c["tongue"], band(off+.09, .05+.06*jaw)*sing*(u > 2)*shine)
    # An intake in the bottom lip, then two streams part under the upper lip.
    flipjaw = repeat and block%4 in (1, 2)
    hinge = (u if flipjaw else 4-u)
    paint(rgb, i, c["juice"], band(hinge-.26-.58*bass, .075+.14*bass)*(.37+.53*drive)*shine)
    if sn < 1.0:
        paint(rgb, i, c["gas"], band(arch-(1.08+sn*1.5), .21)*(side == flip)*(1-sn)*shine)
    if bang or block%4 == 3:
        teeth = band(abs(arch-.36)-.17, .065)
        paint(rgb, i, c["gas"], teeth*(.38*drive+.28*bang+.22*sing)*shine)
