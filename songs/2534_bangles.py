"""The two grandmothers dress a wrist for Namaste Senorita. Each sung note slips on
another bangle, three Jaipur golds and a Seville red. Bass gathers the loose strings
on the floor, kicks knock them apart and a clap shakes the jewellery on the arm.
The wrist flicks at the drop. The rings fly up as one, hang, then fall two a beat.
The second time the other wrist catches them upside down and the two exchange places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Namaste Senorita", "artist": "UN*DEUX", "bpm": 125.0, "seconds": 145}
SWATCHES = {"gold": "#ffb20a", "marigold": "#ff6600", "lacquer": "#fc0220", "glint": "#fff3ad"}
KNOBS = {"clatter": Knob(1., .5, 1.7), "bangle width": Knob(1., .65, 1.35)}
PADS = {"flick": Pad("fire", "gold"), "invert wrist": Pad("toggle", "lacquer")}
RING = np.arange(8, dtype=np.float32)


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    arms = []
    for right, rear in ((False, False), (True, False), (True, True), (False, True)):
        i = np.flatnonzero(cube.posts & ((x > 0) == right) & ((z < 0) == rear))
        u = y[i] / max(abs(y[i]))
        # Parallel strips share heights. Compute the stack only once at each height.
        heights, index = np.unique(np.round(.5+.5*u, 3), return_inverse=True)
        arms.append((i, heights, index, np.sign(x[i] - x[i].mean())))
    along = np.where(abs(x) < abs(z), x, z)
    rails = []
    for top in (False, True):
        i = np.flatnonzero(cube.rails & ((y > 0) == top))
        u = along[i] / max(abs(along[i]))
        keep = z[i] >= -.7
        u, index = np.unique(np.round(u[keep], 3), return_inverse=True)
        i = i[keep]
        rails.append((i, u, index, np.where(z[i] > .7, 1., .52).astype(np.float32)[:,None]))
    j = np.flatnonzero(cube.corners)
    return dict(arms=arms, rails=rails, trim=(j, x[j], y[j], z[j], cube.diagonals[j]),
                score=Score(), hero=Hero("voice", 360, 920), age=np.full(8, 20.), count=2,
                flick=99., kick=9., snap=9., note=9., pitch=.5, hand=0, time=0., base=0,
                pair=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 360, 920), count=2, flick=99., kick=9., snap=9.,
                 note=9., hand=0, time=0., base=0, pair=False)
        v["age"][:] = 20.
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    v["flick"] += b * f.knob["clatter"]
    if s.drop:
        v["base"] = e.beats
        # A cue may have skipped the first chorus.
        v["pair"] = s.drops % 2 == 0
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["pair"] = sum(p.kind == "chorus" and (not k or parts[k-1].kind != "chorus")
                            for k,p in enumerate(parts) if p.time <= (f.track.elapsed or 0)) % 2 == 0
    n = e.beats-v["base"]
    burst = min(1., max(0., (10-s.since)/2))
    drive = max(s.drive, burst)
    fold = (s.scene + int(v["pair"])) % 3
    hit = h.note or (h.on and abs(h.pitch-v["pitch"]) > .18 and v["note"] > .35)
    if hit:
        v.update(note=0., pitch=h.pitch, hand=1-v["hand"])
    # On a full wrist the next phrase gives the rings a shorter toss.
    auto = e.beat and n % 16 == 0 and v["count"] == 8 and drive > .48 and s.togo > 12
    if s.drop or f.pad["flick"].pressed or (auto and v["flick"] > 9):
        v.update(flick=0., count=8)
        v["age"][:] = 20.
    elif v["flick"] > 6 and (hit or (e.beat and n % 2 == 0 and v["note"] > 1)):
        if v["count"] == 8:
            v["count"] = 4 if drive > .4 else 1
        v["age"][v["count"]] = 0.
        v["count"] += 1

    # Up together, a suspended fan, then a separate fall and rebound for every ring.
    t, a = v["flick"], v["age"]
    paired = v["pair"] ^ f.pad["invert wrist"].active
    kick, snap = v["kick"], v["snap"]
    shake = .073*np.sin(14*snap)*np.exp(-snap*2.6)
    ring_colours = np.array([c["gold"], c["marigold"], c["gold"], c["lacquer"]]*2)
    flash = np.exp(-v["note"]/.37)
    for m, (i, u, index, lane) in enumerate(v["arms"]):
        if m == 1 and n < 8 and not s.drops and t > 8:
            continue
        if m >= 2 and not (burst or (drive > .48 and m == 2+n//8%2)):
            continue
        opposite = m % 2
        lag = (.0, .28, .52, .78)[m] * (t >= 1.4)
        local = max(0., t-lag)
        home = .049+.079*RING
        if t < 7:
            rise = 1-(1-min(1., local/.86))**3
            fall = local-1.55-.5*RING
            pos = home + .35*rise*(1-np.clip(fall/.76, 0, 1)**2)
            rebound = np.maximum(0, fall-.76)
            pos += .075*np.maximum(0, np.sin(11*rebound))*np.exp(-3*rebound)
            shine = np.exp(-abs(fall-.76)*6)
        else:
            wait = a-.76
            pos = home+(1-home)*(1-np.minimum(1., a/.76)**2)
            pos += .07*np.maximum(0, np.sin(10*wait))*np.exp(-3*np.maximum(0, wait))
            shine = np.exp(-abs(wait)*6) + .5*(wait<0)
        pos += (.03+.065*drive)*np.exp(-kick*3)*np.sin(kick*7+RING*.34)
        if opposite and (paired or (fold == 2 and n//8 % 2)):
            u = 1-u
        if m >= 2 and fold == 1:
            u = 1-u
        gap = abs(u[:, None] + shake*f.knob["clatter"]*(1-2*opposite) - pos)
        gap[:,v["count"]:] = 3
        idx = gap.argmin(1)
        d = abs(gap[np.arange(len(u)), idx][index] + .19*lane*shake)
        idx = idx[index]
        width = (.017+.006*e.rumble+.002*burst)*f.knob["bangle width"]
        stripe = np.clip((width-d)*220+.5, 0, 1)
        power = (1., .83, .36, .32)[m] * (.56+.21*drive+.26*burst)
        if m >= 2:
            power *= drive
        rim = (d > .66*width) * (.22+.42*e.air)
        ping = shine[idx] + flash*(idx == int(7*v["pitch"]))*(1 if m == v["hand"] else .4)
        rgb[i] = stripe[:,None]*power*(ring_colours[idx]+(rim+ping)[:,None]*c["glint"])

    # The clasp on a corner turns, briefly revealing its crossed gold wire.
    i, x, y, z, wire = v["trim"]
    high = (y>0) ^ ((x>0) & paired)
    clasp = high == ((t < 1.8) or (snap < .38))
    light = np.where(z>0, 1., .22*burst) * (.44+.42*drive+.25*burst)
    rgb[i] = c["lacquer"]*(clasp*wire*light)[:,None] + c["gold"]*((~wire)*light*(burst+.82*e.crack)*(~clasp))[:,None]

    # Two strings of loose beads. The lower one parts under a kick, the upper
    # runs to the hand that caught the last note. The hats catch the facets.
    for top, (i, u, index, depth) in enumerate(v["rails"]):
        if top:
            centre = (1 if v["hand"] else -1)*min(.94, 1.32*v["note"])
            spread = .31+.17*h.level+.18*burst
            dist = abs(u-centre)
            if (n//8 % 2 and drive > .55) or burst:
                dist = np.minimum(dist, abs(u+centre))
            chain = (dist < spread) & (np.cos(28*(u-centre)) > -.38)
            strand = (chain*(.42+.4*drive+.18*burst))[:,None]*c["marigold"]
            strand += ((dist < .15)*(.27+flash+.52*h.level))[:,None]*c["glint"]
            facets = (np.cos(44*u) > .55)*min(1., 3*e.air)*max(0., 1-5*abs(f.audio.beat-.5))
            strand += (facets*drive)[:,None]*c["gold"]
        else:
            offset = .48*e.rumble + .13*np.sin(.8*v["time"])
            d = abs(abs(u)-offset)
            petals = (d < .24+.16*e.rumble) & (np.cos(22*d) > -.42)
            floor = (.42+.48*drive+.2*burst)
            strand = (petals*floor)[:,None]*c["lacquer"]
            gap = abs(abs(u)-min(1.1, 1.7*kick))
            strand += ((gap<.18)*floor*max(0., 1.3-1.4*kick))[:,None]*c["gold"]
        rgb[i] = strand[index]*depth
    rgb *= s.light * (.26+.74*min(1., s.togo/8)) * min(1., .22+3*f.energy)
