"""These Shoulders as a mountain relay. Two runners climb the front uprights,
exchange a knotted cord on the ridge and race back down. Each sung syllable
pulls a new ivory knot tight, its height set by the voice. In the quiet the
load hangs between them. The drop unfurls it over four shoulders, reading the
knots across the roof and shaking them down the posts. On the return the
cords double back, reading in pairs from opposite ends."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Original Mix", "artist": "Signalrunners/Julie Thompson", "bpm": 128.0, "seconds": 596}
SWATCHES = {"ochre": "#ffa016", "crimson": "#f50635", "wool": "#ffe7ae", "clay": "#c02c08"}
KNOBS = {"stride": Knob(1., .45, 1.8), "tassels": Knob(1., .45, 1.5)}
PADS = {"tie": Pad("fire", "wool"), "unfurl": Pad("hold", "ochre")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Distance from the middle of the ridge, measured over the two shoulders.
    across = abs(x) < abs(z)
    ridge = across & (y > 0) & cube.rails
    path = np.flatnonzero((z > 0) & (ridge | cube.posts | cube.corners))
    rope = np.flatnonzero(cube.posts)
    roof = np.flatnonzero((y > 0) & cube.rails)
    base = np.flatnonzero((y < 0) & cube.rails)
    trim = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice", 360, 1130), score=Score(), x=x, y=y, z=z,
                path=path, dist=np.where(ridge, abs(x), 1 + np.maximum(0, .96-y))[path],
                rope=rope, strand=(abs(x[rope]) > .93), roof=roof, base=base, trim=trim,
                flat=np.where(across, x, z), side=~across, cross=cube.diagonals,
                leg=0., clock=0., kick=9., snap=9., note=9., turn=0, start=0,
                knots=np.zeros((2, 5), np.float32), active=0, row=2, bass=0.)


def paint(rgb, i, colour, power):
    j = np.flatnonzero(power > .01)
    k, a = i[j], power[j].astype(np.float32)
    for channel in range(3):
        rgb[k, channel] += a*colour[channel]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 360, 1130), leg=0., kick=9., snap=9., note=9.,
                 turn=0, clock=0., start=0, bass=0.)
        v["knots"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, leg=0., turn=0)
    n = e.beats-v["start"]
    act = (s.scene + max(0, s.drops-1)) % 4
    pair = bool(s.drops and s.drops % 2 == 0) ^ bool(n//16 % 2)
    flood = max(0., min(1., (10-s.since)/2))
    go = max(s.drive, flood)
    read = max(flood, float(f.pad["unfurl"].held), np.clip((s.storm-.56)*2.3, 0., 1.)*go if s.drops else 0.)
    v["clock"] += b
    t = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low = v["bass"]
    v["leg"] += b*(.16+.34*go+.17*e.thump)*f.knob["stride"]
    # At the crest they pass the load without breaking stride.
    leg = int((v["leg"]+1)/2)
    handover = leg != v["turn"]
    v["turn"] = leg
    p = v["leg"]%2-1
    centre = .08+2.52*abs(p)
    v["note"] += b
    v["knots"] *= np.exp(-b/17)
    if h.note or handover or f.pad["tie"].pressed or s.drop:
        v["active"] = leg%2 if handover else 1-v["active"]
        row = min(4, int(5*h.pitch))
        if row == v["row"] and not h.on:
            row = (row+2)%5
        v.update(note=0., row=row)
        v["knots"][v["active"], row] = 1.
    hit = max(np.exp(-v["note"]/.48), .72*h.level)
    x, y, z = v["x"], v["y"], v["z"]
    ochre, red, wool = c["ochre"], c["crimson"], c["wool"]
    # Bass lifts the foothills. Each footfall forks into two long steps.
    i = v["base"]
    u = abs(v["flat"][i])
    approach = .24+.49*low
    if act in (1, 3):
        approach = 1-approach
    heel = np.abs(u - approach)
    depth = np.where(z[i] > .72, 1., 0.)
    paint(rgb, i, red, (heel < .105+.08*low)*(.28+.61*low)*depth*(.55+.45*go))
    step = v["kick"]*1.32
    toe = abs(u-(1-step if n//8%2 else step))
    paint(rgb, i, ochre, (toe < .15)*max(0., 1-.52*step)*go*(depth+.65*(v["side"][i] & ((x[i]>0)==bool(n//8%2)))))

    # The roof becomes a knotted header. A clap snaps the slack out from the centre.
    i = v["roof"]
    u = v["flat"][i]
    phase = (s.since if s.drops else t) * (.5 if act < 2 else 1.)
    scan = 1-abs(phase%4-2)
    if n//8%2:
        scan *= -1
    d = abs((2*abs(u)-1 if pair else u)-scan)
    tooth = abs(4*u-np.rint(4*u))
    depth = np.where(z[i] > .7, 1., .57)
    paint(rgb, i, ochre, (tooth < .15)*read*depth*(.58+.32*low))
    paint(rgb, i, red, (d < .30)*read*depth)
    paint(rgb, i, wool, (d < .13)*read*depth)
    snap = abs(abs(u)-v["snap"]*1.65)
    paint(rgb, i, ochre, (snap < .18)*max(0., 1-v["snap"])*go*(z[i]>0))
    paint(rgb, i, wool, (tooth < .08)*e.air*go*.65*v["side"][i])

    # Fringe. A tug travels down each cord after the reader passes its fastening.
    i = v["rope"]
    right = (x[i] > 0).astype(int)
    front = z[i] > 0
    delay = (.5*right if not pair else 0.)+.34*(~front)
    shake = np.sin(2*np.pi*(phase-delay)-3*y[i])
    twist = np.where(v["strand"], 1., -1.)
    pos = (1-y[i])*2.5 + shake*(.07+.31*read+.17*e.crack)*twist
    if act == 3 and read > .5:
        pos = 5-pos
    row = np.clip(pos.astype(int), 0, 4)
    gap = abs(pos-row-.5)
    stored = v["knots"][right, row]
    light = np.where(front, 1., .55*read)
    cord = (v["strand"] & front & (pos < 1.3+2.4*read))
    paint(rgb, i, c["clay"], cord*light*(.31+.36*read))
    knot = gap < (.12+.045*read+.055*low)*f.knob["tassels"]
    paint(rgb, i, red, knot*light*(.32+.55*stored+.48*read))
    wave = abs(pos-((phase-delay)%2)*2.65)
    paint(rgb, i, ochre, (wave < .51)*read*light)
    paint(rgb, i, wool, (wave < .29)*knot*read*light)
    i = v["trim"]
    badge = (y[i] > 0) ^ (n//8%2 == 1)
    paint(rgb, i, red, v["cross"][i]*badge*(.26+.65*go)*(z[i]>0))
    paint(rgb, i, ochre, (~v["cross"][i])*(y[i]>0)*(z[i]>0)*read*(.36+.56*e.thump))

    # Runners trail two separate ends of wool. A sung knot punches through their path.
    i = v["path"]
    lag = (centre-v["dist"])*(1 if p>=0 else -1)
    load = (x[i]>0) == bool(leg%2)
    fringe = (lag>.12) & (lag<1.04*f.knob["tassels"]) & (np.cos(lag*22)>-.28)
    body = (abs(lag)<.22+.09*go) | fringe
    power = body*np.where(load, 1., .62)*(.83+.17*go)*(1-.89*read)
    paint(rgb, i, ochre, (x[i]<0)*power)
    paint(rgb, i, red, (x[i]>=0)*power)
    rgb *= s.light*(.21+.79*np.clip(s.togo/8, 0, 1))*(1-.19*hit)
    paint(rgb, i, wool, (abs(lag)<.135)*load*(.66+.53*hit)*s.hero_light)
    i = v["rope"]
    marked = front & (right==v["active"]) & (row==v["row"])
    paint(rgb, i, wool, marked*(gap < .24+.22*hit)*hit*1.32*s.hero_light)
    rgb *= min(1., 4*f.energy)
