"""An apricot head nods under twelve copper wires. Each vocal catch pulls
the handle down and fans out pearl tips, leaving little lilac shivers behind.
The first release sends them all the way to the floor. Then they rock ear to
ear, and on the last pass the two hands work in opposite directions."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "So Good to Me", "artist": "Chris Malinchak", "bpm": 121.0, "seconds": 306}
SWATCHES = {"apricot": "#ff9257", "wire": "#d04b1f", "pearl": "#fff7db",
            "tingle": "#b080ff", "cool": "#6421c4"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    # Two fans, each starting at the centre of a top rail. Three lengths
    # on each of the four posts, shortest on the inside of the bend.
    fan = np.flatnonzero((np.abs(z) > .78) & ((y > .78) | (abs(x) > .78)))
    u, v, side = np.abs(x[fan]), y[fan], x[fan] > 0
    front = z[fan] > 0
    reach = np.where(v>.79, u, 2-v).astype(np.float32)
    chord = (np.where(v>.79, v, u)>1.).astype(int) + (abs(z[fan])>1.)
    group = 6*(~front).astype(int)+3*side.astype(int)+chord
    floor = np.flatnonzero((y < -.48) & (z > -.62))
    wings = np.flatnonzero((y > .78) & (abs(z) <= .78))
    return dict(h=Hero("voice", 290, 640), score=Score(), group=group, fan=fan,
                reach=reach, front=front, chord=chord, fleck=g.grain[fan],
                floor=floor, x=x[floor], y=y[floor]+1., z=z[floor]-1.,
                wings=wings, along=z[wings], right=x[wings]>0,
                touch=0., pressure=0., pull=0., phase=0., pitch=.4,
                age=9., snap=9., note=9., lean=1., bass=0., origin=0, pass_no=0)


def put(rgb, idx, colour, a):
    for k in range(3):
        rgb[idx, k] += colour[k]*a


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["h"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(touch=0., pressure=0., pull=0., phase=0., pitch=.4,
                 age=9., snap=9., note=9., lean=1., bass=0., origin=0, pass_no=0)
    if s.drop:
        w.update(origin=e.beats, phase=0., pass_no=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            w["pass_no"] = max(s.drops, sum(p.kind == "chorus" and p.time <= f.track.phrase.time and
                                          (not i or phrases[i-1].kind != "chorus")
                                          for i, p in enumerate(phrases)))
    n = e.beats-w["origin"]
    alternate, echo, scene = n//8 % 2, n//16 % 2, s.scene % 4
    release = min(1., max(0., (12-s.since)/4))
    go = max(s.drive, release)
    act = w["pass_no"]
    w["age"] = 0. if e.kick or s.drop else w["age"]+dt
    w["snap"] = 0. if e.snap else w["snap"]+dt
    w["note"] += dt
    if h.note:
        w.update(lean=-w["lean"], note=0., pitch=h.pitch, touch=1.)
    w["touch"] *= np.exp(-dt/(.52+.11*min(3, act)))
    w["bass"] += (min(1., e.rumble)-w["bass"])*(1.-np.exp(-dt*7))
    b, voice = w["bass"], max(w["touch"], h.level)
    # A damped handle stores the motion of a whole sung phrase.
    target = .14+.52*voice+.26*b+.17*h.held
    for _ in range(3):
        step = min(.08, dt/3)
        w["pull"] += (40*(target-w["pressure"])-9*w["pull"])*step
        w["pressure"] += w["pull"]*step
    press = min(1., max(0., w["pressure"]))
    t = w["phase"] = w["phase"]+dt
    kick = np.exp(-w["age"]*3.1)
    # The bass rolls the head. It flattens and spreads on contact with the kick.
    swing = .26*np.sin(t*np.pi/(4 if go>.55 else 8))*(.35+b)
    x = w["x"]-swing
    dome = np.sqrt(x*x+(w["y"]*(1.1+.65*kick))**2+w["z"]**2)
    radius = .38+.34*b+.09*go+.30*kick
    cheek = np.clip((radius-dome)*10, 0, 1)
    put(rgb, w["floor"], c["apricot"], cheek*(.4+.29*b+.22*kick))
    pulse = abs(dome-.2-1.45*w["age"])
    put(rgb, w["floor"], c["tingle"], np.clip((.21-pulse)*8, 0, 1)*go*max(0., 1.2-w["age"]))
    # A dozen independently sprung tines. Their tips level out together
    # on the release and then bounce back to different resting lengths.
    j = np.arange(12)
    hand = (j//3 % 2)*2-1
    length = j % 3-1
    tilt = .39*w["lean"]*voice+.16*np.sin(t*1.57)
    if act == 2 or scene == 2:
        tilt += .53*np.sin(t*np.pi/2)
    wave = np.sin(t*np.pi/(4 if echo else 8) + .45*length + (j//6)*1.9)
    depth = .31+1.65*press+.35*wave+tilt*hand
    if act >= 3 or scene == 3:
        depth = np.where(hand > 0, depth, 2.99-depth)
    spread = .22+.27*press+.13*go
    tips = depth + spread*length + .24*kick
    if release:
        fall = min(1., s.since/1.7)
        flick = .3*np.cos(8*s.since+length)*np.exp(-s.since*.4)
        plunge = .98+1.77*fall+flick+.16*length
        if act >= 2:
            plunge -= .74*(1+np.sin(2.3*t+hand*(1.6 if act>=3 else .65)))
        tips += (plunge-tips)*release*(.72+.28*np.exp(-s.since*.35))
    tips = np.clip(tips, .23, 3.)
    r, idx, near = w["reach"], w["fan"], w["front"]
    gap = tips[w["group"]]-r
    lead = np.where(near, 1., .17*go+.38*release)
    # Gaps between wires open wider as the handle comes down.
    open_wire = (w["chord"]==1) & ((r > .65) | (r < .26) | (release > .3))
    wire = (gap>.13) & (open_wire | (gap<.37) | (r < .21))
    put(rgb, idx, c["wire"], wire*lead*(.56+.3*b+.14*release))
    # A snare sends a ripple down from the handle. Syllables leave a
    # smaller set of goosebumps, travelling on after the wire has lifted.
    jolt = abs(r-(.29+3.36*w["snap"]))
    beads = np.clip((.29-jolt)*9, 0, 1)*go*lead
    put(rgb, idx, c["tingle"], beads*(.77+.16*release))
    wake = abs(gap+.25+1.45*w["note"])
    stipple = np.clip((.48-wake)*6, 0, 1)*(w["fleck"]>.65)
    put(rgb, idx, c["tingle"], stipple*lead*(.37+.43*voice))
    # The side wires bow out to the offbeat then pluck back to the hub.
    bow = np.where(w["right"]==bool(alternate), 1., -1.)*(.14+.57*b-.47*e.air)
    arch = np.clip((.13+.09*go-abs(w["along"]-bow))*9, 0, 1)
    put(rgb, w["wings"], c["cool"], arch*(.25+.56*go))
    alive = min(1., f.energy*3)
    dim = .3+.7*min(1., max(0., s.togo/8))
    rgb *= alive*dim*s.light
    pearl = np.clip((.146+.064*w["pitch"]+.04*release-abs(gap))*16, 0, 1)
    shine = (.49+.37*voice+.11*release)*lead
    put(rgb, idx, c["pearl"], pearl*shine*alive*dim**.5*s.hero_light)
    put(rgb, idx, c["apricot"], (r<.13+.13*voice)*lead*alive*s.hero_light*dim)
