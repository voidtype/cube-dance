"""The floor is a shallow beach folded up the walls. Each kick runs further over the sand,
then leaves a fading scallop below the last one. The voice draws an ivory thread through the
marks and the snare tears it into spray. At the drop a green breaker erases them up to the roof.
The next breaks in two directions and the last folds back over itself."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fade Out Lines - The Avener Rework", "artist": "The Avener, Phoebe Killdeer",
        "bpm": 119.0, "seconds": 276}
SWATCHES = {"glass": "#00985a", "lip": "#5df3ae", "cream": "#fff1ca",
            "sand": "#a35731", "deep": "#005842"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    idx = np.flatnonzero((~cube.corners & ((z>-.59) | ((abs(x)>.74)&(abs(y)<.74)))) |
                         (cube.diagonals & (z>.7)))
    x, y, z = x[idx], y[idx], z[idx]
    # Parallel contours wrap from the waterline at the front sill up to the crown.
    beach = np.arctan2(abs(x), -y) * (4/np.pi)
    back = np.maximum(0., .8-z)
    beach += .32*back + .071*np.sin(12*x+4*z) + .038*np.cos(19*y-7*z)
    grain = cube.rng.random(len(idx)).astype(np.float32)
    shore = (z>.69) | ((y<-.7) & (z>-.4))
    bars = ~cube.corners[idx]
    gain = np.where(shore, 1., np.where(z>0,.55,.32)).astype(np.float32)
    return dict(score=Score(), singer=Hero("voice", 300, 1140), beach=beach, x=x, y=y,
                idx=idx, work=np.zeros((len(idx),3),np.float32), grain=grain, shore=shore, gain=gain,
                bars=bars, top=(y>.74)&(z>.68),
                wave=8., foam=[], depth=.4, water=0., clock=0., strike=9.,
                angle=1, first=0, height=2.6, line=1.5, target=1.5, chapter=0)


def wash(rgb, col, strength):
    v = np.asarray(strength, np.float32)
    for k in range(3):
        rgb[:, k] += v*col[k]


def band(d, r):
    return np.clip((r-abs(d))*24+.45, 0, 1)


def render(f, output):
    st, c = f.state, f.colour
    rgb = st["work"]
    rgb.fill(0)
    h = st["singer"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(wave=8., foam=[], water=0., clock=0., strike=9., first=0, chapter=0)
    if s.drop:
        st.update(foam=[], first=e.beats, wave=8., chapter=s.drops)
        if f.track and f.track.elapsed is not None:
            st["chapter"] = 1+sum(a.kind=="chorus" and b.kind!="chorus" and b.time<f.track.elapsed
                                  for a,b in zip(f.track.phrases, f.track.phrases[1:]))
    n = e.beats - st["first"]
    slope = -1 if n//8%2 else 1
    double = (n//16)%2
    scene = (n//32 + st["chapter"]) % 4
    st["clock"] += dt
    t = st["clock"]
    st["water"] += (e.rumble-st["water"])*(1-np.exp(-dt*9))
    bass = st["water"]
    go = max(s.drive, np.clip((12-s.since)/4, 0, 1))
    crest = np.clip((12-s.since)/4, 0, 1)
    if e.snap:
        st["strike"], st["angle"] = 0., -st["angle"]
    else:
        st["strike"] += dt
    # Each successive uprush stops lower down the beach. Preserve its high water mark.
    st["wave"] += dt
    if e.kick and s.since > 2.6:
        st["wave"] = 0.
        st["height"] = 2.85 - .28*(n%4) + .23*bass - .32*(scene==2)
        st["depth"] = .24*slope if double else -.13*slope
    if st["wave"] >= .44 and st["wave"]-dt < .44:
        st["foam"] = [(st["height"], st["depth"], t)] + st["foam"][:3]
    if h.note:
        st["target"] = .7 + 2.43*h.pitch
    st["line"] += (st["target"]-st["line"])*(1-np.exp(-dt*8))
    x, y = st["x"], st["y"]
    b, shore, gain = st["beach"], st["shore"], st["gain"]
    grain = st["grain"]
    # Wet sand and the trailing edge of the water move out of phase.
    bend = .12*np.sin(4*x + 2.7*y + t*.8) + .24*slope*x
    rim = 1.06 + .39*np.sin(t*.81) + .82*bass + bend
    sand = band(b-rim+.45, .32) * (grain>.33) * shore
    wash(rgb, c["sand"], sand*(.46+.3*bass))
    hollow = band(b-rim, .18+.22*bass)*(.34+.74*go)
    wash(rgb, c["deep"], hollow*gain*st["bars"])
    lines = np.zeros_like(b)
    for height, tilt, born in st["foam"]:
        age = t-born
        if age < 5:
            d = b-height-tilt*x+.075*age+.047*np.sin(6*y+born)
            lines = np.maximum(lines, band(d,.063)*np.exp(-age*.43))
    wash(rgb, c["cream"], lines*gain*(.31+.35*go))
    u = st["wave"]
    if u < 1.18:
        front = .13+(st["height"]-.13)*(1-(1-u/.44)**2 if u<.44 else 1-(u-.44)**1.4)
        d = b-front-st["depth"]*x
        slosh = min(1.,(1.18-u)*2.5)*(.25+.78*go)
        wash(rgb, c["glass"], band(d+.29,.31+.12*bass)*gain*slosh)
        wash(rgb, c["lip"], band(d,.101)*st["bars"]*gain*slosh)
    # Snare breaks across the upper rail, fanning down one side. Hats scatter above it.
    a = st["strike"]
    if a < 1.1:
        breaker = b - 3.95 + 2.75*a + st["angle"]*x*.54
        wash(rgb, c["lip"], band(breaker, .32)*(grain>.33)*gain*go*(.94-a*.57))
    wash(rgb, c["cream"], (grain>.79)*st["top"]*st["bars"]*e.air*(.49+.49*np.sin(10*x+3*t)))
    # Let the tall wave take the whole width of the beach. It leaves the top thread behind.
    if s.since < 12:
        u = s.since
        rising = 1.11 + 3.14*min(1.,u/2.65)**.74
        if st["chapter"] == 2:
            d = 2.05+abs(b-2.05)-rising*.68-1.4
        elif st["chapter"] >= 3:
            d = b + x*.59 - rising + max(0.,u-2.7)*1.38
        else:
            d = b-rising
        if u < 5.6:
            wash(rgb, c["glass"], band(d+.52,.68)*(.34+.66*gain))
            wash(rgb, c["cream"], band(d,.135)*gain*1.12)
        wash(rgb, c["lip"], st["top"]*(grain>.28)*(abs(x) < min(1.3, max(0.,u-1.4)))*crest*(.48+.23*e.air))
    if st["chapter"] >= 3 and s.since < 8:
        # A curl of spindrift follows the returning wave across the crown.
        wash(rgb, c["cream"], band(x-.82*np.cos(s.since*1.6),.29)*st["top"]*.82)
    live = min(1.,3.5*f.energy)
    withdraw = .28+.72*np.clip((s.togo-1)/7,0,1)
    rgb *= live*s.light*withdraw*(1-.22*h.shine)*(1+.15*crest)
    # The vocal is a single continuous contour, with a broken reflection below.
    drift = .21*np.sin(t*1.12+3*x) + .27*np.sin(.42*t)
    thread = b-st["line"]-drift-(.41 if scene in (0,3) else -.22)*x
    hot = band(thread,.10+.118*h.level) + .41*band(thread+.42,.063)*(grain>.28)
    wash(rgb, c["cream"], hot*shore*(.42+.72*h.level)*s.hero_light*live)
    output[st["idx"]] += rgb
