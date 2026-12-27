"""Strings of Life in string art. Each chord pins the two ends of a new ivory
string to the front frame, one climbing while the other comes towards its foot.
In the long break the strings are plucked loose and re-tied at the next corner.
On the drop the two fans hinge open like wings, plum on the return stroke.
The next pair opens across the other diagonal and folds against the first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strings Of Life - Original Mix", "artist": "Carl Hanaghan", "bpm": 122.0, "seconds": 420}
SWATCHES = {"ivory": "#fff1bd", "plum": "#970965", "silk": "#f55292", "brass": "#ff9224"}
KNOBS = {"tension": Knob(1., .4, 1.6), "swing": Knob(1., .3, 1.4)}
PADS = {"pluck": Pad("fire", "ivory"), "cross": Pad("toggle", "silk")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    axis = np.abs(cube.xyz).argmin(axis=1)
    depth = np.flatnonzero((axis == 2) & ~cube.corners)
    frames = []
    for side in (1, -1):
        i = np.flatnonzero((z*side > 0) & ((axis != 2) | cube.corners))
        post = np.abs(x[i]) > np.abs(y[i])
        # The two arms of a right angle share a pin number, counted
        # in reverse order on the horizontal. The opposite angle answers.
        u = np.where(post, y[i]*np.sign(x[i]), -x[i]*np.sign(y[i]))
        frames.append((i, u, post, np.where(post, x[i]>0, y[i]>0)))
    return dict(score=Score(), hero=Hero("stab", 288, 1450), tone=Hero("lead", 302, 610),
                frames=frames, depth=depth, z=z[depth], high=y[depth]>0, right=x[depth]>0,
                pins=np.zeros(12, np.float32), key=0, age=9., pitch=.5,
                kick=9., snap=9., bass=0., start=0, bow=0., hand=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",288,1450), tone=Hero("lead",302,610), key=0, age=9.,
                 kick=9., snap=9., bass=0., start=0, bow=0., hand=0)
        v["pins"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    tone = v["tone"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, key=0)
    n = e.beats-v["start"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    v["age"] += b
    go = max(s.drive, min(1., max(0., (12-s.since)/3)))
    opening = min(1., max(0., (10-s.since)/2))
    act = (s.scene+s.drops)%4
    paired = (s.drops%2 == 0 and s.drops>0) ^ f.pad["cross"].active
    flip = (n//16 + s.drops + f.pad["cross"].active)%2
    # The short attacks and the pitched line sometimes arrive together.
    change = tone.on and abs(tone.pitch-v["pitch"])>.20 and v["age"]>.3
    if ((h.note or tone.note or change) and v["age"]>.14) or f.pad["pluck"].pressed or s.drop:
        v["age"], v["pitch"] = 0., tone.pitch
        v["hand"] ^= 1
        v["key"] = (v["key"] + (-1 if n//8%2 else 1))%6
        v["pins"][v["key"]+6*v["hand"]] = 1.
        if paired or opening:
            v["pins"][v["key"]+6*(1-v["hand"])] = 1.
    v["pins"] *= np.exp(-b/(3.2+4*go))
    v["bow"] += b*(.12+.35*go+.30*s.storm)*f.knob["swing"]
    tuck = min(1.,max(0.,s.togo/8))
    bass, k, snap = v["bass"], v["kick"], v["snap"]
    strike = np.exp(-v["age"]/.40)
    # Soundboard. The kick travels down both low bridges. A crack
    # strikes the top bridges from behind, out to the audience.
    i, z, high = v["depth"], v["z"], v["high"]
    if go>.03:
        pulse = np.clip((.33-np.abs(z-1+2.7*k))*12,0,1)*(~high)
        bow = np.clip((.38-np.abs(z+.94-3.2*snap))*14,0,1)*high
        d = z*np.where(v["right"],1.,-1.) if n//8%2 else z
        resonant = np.abs(d-.52*np.sin(v["bow"]*2))<.075+.17*bass
        rgb[i] = go*((pulse[:,None]*c["brass"] + bow[:,None]*c["silk"]) +
                      resonant[:,None]*c["plum"]*(.5+.52*bass))
    rgb *= s.light*tuck
    for back,(i,u,post,right) in enumerate(v["frames"]):
        t = -u if flip else u
        wing = right ^ ((~post) & bool(flip))
        # Fold the scale about the hinge. Six endpoints crowd one end of
        # the post while their partners stretch out across the floor.
        phase = v["bow"] + (np.pi*.5 if back else 0.)
        if paired or act == 3:
            phase = phase + wing*np.pi
        if opening:
            phase = np.pi*s.since/(2 if paired else 4) + (wing*np.pi if paired else 0.)
        bend = np.sin(phase)*(.14+.24*s.storm+.08*go)*f.knob["tension"]
        if act == 2:
            bend = np.where(post,bend,-bend)
        pos = 3*(1+t + bend*(1-t*t))
        pin = np.clip(pos.astype(int),0,5)
        edge = np.abs(pos-pin-.5)
        held = v["pins"][pin+wing*6]
        live = (pin==v["key"]) & ((wing==v["hand"]) | paired | (opening>.1))
        # Bass pulls the lower strings taut, the snare sweeps a plectrum
        # across the upper fan. In the break one hand lets the other ring.
        bass_side = (~wing if not flip else wing) ^ bool(n//8%2)
        if back:
            # Only the bass bridges have a reflection, on alternate strings.
            echo = (pin%2==n//2%2) & ((edge < .11+.05*opening) & (go>.36))
            echo &= bass_side | (opening>.1)
            rgb[i] = (echo*(.28+.39*bass+.22*opening)*s.light*tuck)[:,None]*c["silk"]
            continue
        pick = np.clip(1.5-np.abs(pos-snap*9)*1.25,0,1)*go
        lift = np.clip(1.4-np.abs((t)+.86-2.5*k)*3,0,1)*go
        width = .097+.035*go+.03*bass*bass_side+.078*opening+.048*held
        teeth = np.clip((width-edge)*25+.5,0,1)
        strung = (held>.17) | ((pin%2==n//8%2) & (go>.28)) | (opening>.1)
        teeth *= strung
        power = (.21+.37*go+.32*held+.23*opening+.26*bass*bass_side)
        power *= (.45+.55*((wing==v["hand"]) | (go>.35) | (held>.15)))
        bright = np.clip(.45+.55*np.cos(phase)+.32*held,0,1)
        base = c["ivory"] if opening else c["silk"]
        colour = c["plum"] + np.asarray(bright)[...,None]*(base-c["plum"])
        body = colour*(power*teeth)[:,None]
        body += (lift*(edge<.27))[:,None]*c["brass"]*.86
        body += (pick*(edge<.27))[:,None]*c["silk"]*.85
        body *= s.light*tuck*(1-.32*strike)
        pluck = live*np.clip((.25+.18*strike-edge)*24,0,1)
        body += c["ivory"]*(pluck*(1.4*strike+.58*tone.level+.18)*s.hero_light)[:,None]
        rgb[i] = body
    rgb *= min(1.,.16+f.energy*3)
