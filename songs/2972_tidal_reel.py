"""Calibre's satellite swings on a copper wire. Syllables tug the ball away
from its mooring, leaving broad standing waves in the sub. The first cut
sends a turquoise curl racing back along the slack wire. The second releases
a counterweight that swings through the first. The last reels them home."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strung Out (Calibre Remix)", "artist": "Calyx & Teebee", "bpm": 174.0, "seconds": 399}
SWATCHES = {"ore": "#c63b14", "copper": "#ff8737", "core": "#fff2be",
            "wake": "#007389", "arc": "#00e7c7", "spark": "#adfff5"}
KNOBS = {"swing": Knob(1., .4, 1.5), "tension": Knob(1., .45, 1.55)}
PADS = {"cut": Pad("fire", "arc"), "twin": Pad("toggle", "copper")}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # Perimeter distance starting at the bottom left. A unit is one side.
    m = np.maximum(abs(x), abs(y)) + 1e-6
    a, b = x/m, y/m
    u = np.where(-b >= abs(a), .5+.5*a, np.where(a >= abs(b), 1.5+.5*b,
                 np.where(b >= abs(a), 2.5-.5*a, 3.5-.5*b))).astype(np.float32)
    long = cube.rails & (abs(z) < abs(x))
    i, j, k = [np.flatnonzero(q) for q in (~long & (z > 0), ~long & (z < 0), long)]
    thin = (z[i] > .94) & ~cube.diagonals[i]
    return dict(hero=Hero("voice", 320, 790), score=Score(), face=(i, u[i], thin),
                echo=(j, u[j]), stays=(k, .5-.5*z[k], x[k]*y[k] > 0),
                t=0., swing=0., head=.18, pull=0., tilt=1, crack=9., kick=9.,
                burst=99., end=0., note=9., twin=0., bass=0., pass_no=0, direction=1)


def light(rgb, i, col, level):
    j = np.flatnonzero(level > .008)
    p, w = i[j], level[j]
    for k in range(3):
        rgb[p, k] += col[k]*w


def gap(d):
    return abs(d - 4*np.rint(d*.25))


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 320, 790), t=0., swing=0., head=.18, pull=0.,
                 crack=9., kick=9., burst=99., end=0., note=9., twin=0., bass=0., pass_no=0, direction=1)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["pass_no"] = s.drops
        if f.track and f.track.phrase and f.track.phrases:
            phrases = f.track.phrases
            v["pass_no"] = max(s.drops, sum(p.kind == "chorus" and
                (not j or phrases[j-1].kind != "chorus") for j, p in enumerate(phrases)
                if p.time <= (f.track.elapsed or 0)+.15*s.span))
    turn = v["pass_no"]
    if s.drop or f.pad["cut"].pressed:
        v.update(burst=0., end=v["head"], direction=(-1 if turn == 2 else 1))
        if s.drop:
            v["t"] = 0.
    v["t"] += b
    t = v["t"]
    block = int(t//8)
    act = (block//4 + turn) % 4
    cut = v["burst"]
    v["burst"] += b
    release = min(1., max(0., (10-cut)/2))
    intro = not turn and f.track and f.track.phrase and f.track.phrase in f.track.phrases[:2]
    bare = .52 if intro else 1.
    go = max(s.drive, release)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["tilt"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v.get("pitch", .5)) > .19 and v["note"] > .38):
        v.update(note=0., pitch=h.pitch, pull=.23+.52*h.pitch)
    v["pull"] *= np.exp(-b/(1.6 if h.on else .74))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.22))
    low = v["bass"]
    kick, snap = v["kick"], v["crack"]
    # A long pendulum in the air, a short skipping orbit when the break rolls.
    speed = (.12+.20*go+.13*low*go)*(.75, 1., 1.35, .88)[act]
    v["swing"] += b*speed*f.knob["swing"]
    a = v["swing"]
    arc = np.sin(a+.46*np.sin(.5*a)) if act != 2 else 2*abs(np.sin(a*.7))-1
    wind = min(1., .18+t/90) if not s.drops else 1.
    home = (1.58 + 1.12*arc)*wind + v["pull"]
    if turn >= 3:
        home *= .42 + .58*np.exp(-t/46)
    if s.togo < 8:
        home = .18+(home-.18)*s.togo/8
    v["head"] += (home-v["head"])*(1-np.exp(-b/.21))
    head = v["head"]
    if cut < 8:
        # Keep the old end fixed at first, then let go with an overshoot.
        spring = (1-np.exp(-cut*1.1)*np.cos(2.9*cut))
        head = v["end"]+(1.98+.65*np.sin(1.52*cut)-v["end"])*spring
        head += min(1., max(0., (cut-6)/2))*(v["head"]-head)
    direction = v["direction"]
    head *= direction
    paired = (turn == 2 and (act != 1 or release)) or f.pad["twin"].active
    v["twin"] += (float(bool(paired))-v["twin"])*(1-np.exp(-b/.48))
    twin = v["twin"]
    i, u, thin = v["face"]
    along = u if direction > 0 else 4-u
    length = max(.14, abs(head))
    wired = along < length
    harmonic = (2, 3, 5, 4)[act]+block//2%2
    nodes = np.sin(along*(harmonic*np.pi/max(.82, length))*f.knob["tension"])**2
    hum = (nodes > .89-.37*low)
    light(rgb, i, c["ore"], (wired & thin)*(.60+.21*low))
    light(rgb, i, c["copper"], (wired & hum)*(.31+.48*low))
    loose = np.sin(3.14*(along+length)*(.9+harmonic*.22)+a)**2
    light(rgb, i, c["wake"], (~wired & (loose > .92-.29*low))*go*.82*bare)
    # Kicks stretch a loop out of the mooring, snares split the wave
    # at the weight and send the ends through opposite stays.
    wave = gap(u-(2 if block%2 else 0))
    pulse = abs(wave-2.35*kick)
    light(rgb, i, c["copper"], (pulse < .17)*max(0., 1-kick/1.35)*go)
    discharge = abs(gap(u-head)-2.68*snap)
    light(rgb, i, c["spark"], (discharge < .12)*max(0., 1-snap)*go*.86)
    j, d, pair = v["stays"]
    hit = abs(d-1.36*snap) < .23
    light(rgb, j, c["arc"], (hit & (pair == (v["tilt"] > 0)))*max(0., 1-snap)*go)
    curl = np.cos((2+block%2)*np.pi*d-a*2+pair*np.pi)
    light(rgb, j, c["wake"], (curl > .89-.25*low)*go*bare*(.49+.47*low))
    j, r = v["echo"]
    light(rgb, j, c["wake"], (gap(r+head) < .18+.12*low)*go*.73*bare)
    light(rgb, j, c["arc"], (abs(gap(r-2)-2.15*kick)<.14)*max(0., 1-kick)*go*.56*bare)
    if release:
        tip = direction*(1.18+.95*np.sin(2.2*cut))*(1-np.exp(-2*cut))
        if turn >= 3:
            tip = (2.-cut*.25)*np.cos(cut*1.6)
        fire = gap(u-tip)
        light(rgb, i, c["arc"], (fire < .51)*release)
        light(rgb, i, c["spark"], (fire < .145)*release)
        light(rgb, j, c["arc"], (gap(r+tip-2)<.52)*release*.75)
        if turn >= 3:
            # Wind the extinguished end back through a second arc.
            light(rgb, i, c["arc"], (gap(u+tip) < .36)*release*.89)
    build = .21+.79*min(1., max(0., s.togo/8))
    rgb *= s.light*build*(1-.23*h.level)*(.62 if intro else 1.)
    # Dark space between the incandescent ball and the fine copper ring.
    for centre, power, metal, core in ((2-head, twin, "arc", "spark"), (head, 1., "copper", "core")):
        if power < .02:
            continue
        radius = .154+.056*h.level+.097*max(0., 1-v["note"]/.6)
        d = gap(u-centre)
        rgb[i[d < radius+.13]] *= 1-.96*power
        shine = power*s.hero_light*(.65+.35*build)
        light(rgb, i, c[metal], ((d < radius) | (abs(d-radius-.085)<.027))*shine)
        light(rgb, i, c[core], (d < .60*radius)*shine*(.76+.45*h.level))
    rgb *= min(1., .18+3.3*f.energy)
