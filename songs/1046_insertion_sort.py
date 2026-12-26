"""Six uneven organ pipes in chalk lilac. Each syllable compares neighbours,
trading a tall pipe for a short one. The sour lemon pipe refuses to fit.
The kick lifts their feet and a clap stamps the comparison crosses. At the
drop the missing length shoots across the lintel and locks the stairs level
by level. On the return the stairs hang from the ceiling like piano keys.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Everything In Its Right Place (Gigamesh Remix)", "artist": "Radiohead", "bpm": 126.0, "seconds": 272}
SWATCHES = {"chalk": "#bbafda", "lemon": "#dcff00", "ink": "#0b525c",
            "glass": "#14bea9", "paper": "#f7ffda"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Three distinct chords per post. Count from the leftmost outer strip
    # through the two inner ones to the outer strip at the far right.
    p = g.post
    column = np.where(abs(x[p]) < .88, 2, (abs(z[p]) > .88).astype(int))
    column = np.where(x[p] < 0, column, 5-column)
    rail = cube.rails & (abs(x) < .7693)
    side = cube.rails & ~rail
    face = g.corner & (z > 0)
    u = np.clip((x[rail]+.77)/1.54,0,.9999)
    return dict(score=Score(), voice=Hero("voice", 312, 675), posts=np.flatnonzero(p),
                column=column, high=(y[p]+.77)/1.54, near=z[p] > 0,
                bar=np.flatnonzero(rail), u=u, slot=(u*6).astype(int), front=z[rail] > 0,
                top=y[rail] > 0, side=np.flatnonzero(side), deep=(.77-z[side])/1.54,
                left=x[side] < 0, upper=y[side] > 0, joints=np.flatnonzero(face),
                diag=cube.diagonals[face], above=y[face] > 0, right=x[face] > 0,
                order=np.array([5,1,4,0,3,2]), length=np.array([5.,1.,4.,0.,3.,2.]),
                accent=np.zeros(6), barline=-1, pos=0, hand=0, origin=0,
                kick=8., clap=8., voice_age=8., low=0., prior=0)


def paint(rgb, ix, col, value):
    chosen = np.flatnonzero(value > .005)
    leds, gain = ix[chosen], value[chosen].astype(np.float32)
    for k in range(3):
        rgb[leds,k] += col[k]*gain


def compare(a, reverse):
    line = a["order"]
    # Find the next inversion, resuming one slot beyond the last swap.
    for _ in range(5):
        k = a["pos"] % 5
        a["pos"] += 1
        if (line[k] < line[k+1]) == reverse:
            line[k], line[k+1] = line[k+1], line[k]
            a["accent"][k:k+2] = (1.,.65) if reverse else (.65,1.)
            return
    a["accent"][a["hand"]] = 1.


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["voice"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(kick=8., clap=8., voice_age=8., origin=0, barline=-1, prior=0, low=0.)
        a["accent"].fill(0)
        if f.track and f.track.elapsed is not None:
            a["prior"] = sum(l.kind == "chorus" and r.kind != "chorus" and r.time <= f.track.elapsed
                             for l,r in zip(f.track.phrases, f.track.phrases[1:]))
    if s.drop:
        a.update(origin=e.beats, barline=-1, kick=0., clap=0.)
    n = max(0,e.beats-a["origin"])
    passage = n//32
    bar = n//8 % 4
    drop = a["prior"]+s.drops
    reverse = bool((passage + drop//2)%2)
    hang = bool((int(drop > 0 and drop%2 == 0) + n//16) % 2)
    hit = max(0.,min(1.,(12-s.since)/4))
    go = max(hit,s.drive)
    alive = min(1.,f.energy*3.1)
    if n//8 != a["barline"]:
        a["barline"] = n//8
        a["pos"] = 0
        if s.since < 7:
            a["order"][:] = np.arange(6)[::-1] if reverse else np.arange(6)
            a["length"][:] = a["order"]
        elif bar%2 == 0 or s.since < 16:
            patterns = ((5,1,4,0,3,2),(2,4,5,1,3,0),(3,0,5,2,4,1),(4,2,0,5,1,3))
            a["order"][:] = patterns[(passage+bar+drop)%4]
            if reverse:
                a["order"][:] = 5-a["order"]
    a["kick"] = 0. if e.kick else a["kick"] + dt
    a["clap"] = 0. if e.snap else a["clap"] + dt
    a["voice_age"] += dt
    a["accent"] *= np.exp(-dt/.48)
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-dt/.15))
    if h.note:
        a["voice_age"] = 0.
        a["hand"] = min(5,max(0,int(h.pitch*6)))
        if s.since >= 8:
            compare(a,reverse)
        a["accent"][a["hand"]] = 1.
    elif e.beat and go > .5 and a["voice_age"] > 1.3 and s.since >= 8:
        compare(a,reverse)
    a["length"] += (a["order"]-a["length"])*(1-np.exp(-dt/.15))
    melody = np.exp(-a["voice_age"]/.36)
    k, j, low = a["kick"], a["clap"], a["low"]
    spring = np.sin(min(1.,k*1.8)*np.pi)
    weight = .45+.42*go+.13*hit
    # Hinged steps. The reverse face is a shorter, bass-controlled reflection.
    idx, near = a["column"], a["near"]
    pos = 1-a["high"] if hang else a["high"]
    pos = np.where(near,pos,1-pos)
    start = .035 + .19*spring*go
    length = .18+.145*a["length"][idx]
    length *= np.where(near,1.,(.15+.47*low)*go)
    end = start+(1.-start)*length
    edge = end-pos
    full = (edge > 0) & (pos >= start)
    accents = a["accent"][idx]
    key = a["order"][idx] == 5
    travelling = s.since < 1.42
    # Seen head-on, the outside chord hides its partner. Carry the
    # lemon tip on the visible chord when that happens.
    key |= ((idx == 1) & (a["order"][0] == 5)) | ((idx == 4) & (a["order"][5] == 5))
    body = full & near & (~key | travelling)
    paint(rgb,a["posts"],c["chalk"],body*weight*(.48+.25*accents+.24*hit))
    paint(rgb,a["posts"],c["glass"],full*~near*(.31+.49*low)*go)
    paint(rgb,a["posts"],c["paper"],near*(np.abs(edge)<.045+.035*accents)*(.45+.55*accents))
    paint(rgb,a["posts"],c["lemon"],near*key*(pos>=start)*(pos<.93)*(0. if travelling else .84+.28*h.level))
    # A kick leaves a thick floating plinth, separated from the pipes by a gap.
    paint(rgb,a["posts"],c["glass"],(pos < start-.035)*go*near)
    checker = (a["right"] != a["above"]) == bool((n//2)%2)
    feet = a["above"] == hang
    paint(rgb,a["joints"],c["glass"],feet*~a["diag"]*go*(.31+.59*np.exp(-k/.48)+.20*hit))
    paint(rgb,a["joints"],c["paper"],a["diag"]*go*np.exp(-j/.36)*(.46+.52*checker))
    # The side comparison rails clap shut like two bookends. Bass opens
    # matching dark green drawers directly behind the bases.
    back = a["deep"]
    slide = np.abs(back-.5)
    closing = np.abs(slide - max(0.,.5-.95*j)) < .148
    paint(rgb,a["side"],c["chalk"],closing*go*max(0.,1.-j)*(.6+.4*(a["left"]==bool(bar%2))))
    drawer = (a["upper"]==hang) & (back < .065+.34*low+.24*hit)
    paint(rgb,a["side"],c["ink"],drawer*go*(.77+.38*hit))
    # Six numbered slots in the two rails. Hats tap the dividers. The
    # singer picks out one key, with the next two letters held in memory.
    u, slot, face = a["u"], a["slot"], a["front"]
    fraction = u*6-slot
    shelf = a["top"] != hang
    dots = (fraction < .16+.115*a["length"][slot]) & (fraction > .045)
    paint(rgb,a["bar"],c["chalk"],dots*face*shelf*(.31+.28*go+.25*hit))
    offbeat = max(0.,1-abs(f.audio.beat-.55)*5)
    paint(rgb,a["bar"],c["paper"],(fraction>.79)*shelf*offbeat*e.air*go)
    paint(rgb,a["bar"],c["glass"],(~shelf)*(abs(u-.5)<.07+.30*low)*go*face*.85)
    if hit:
        paint(rgb,a["side"],c["lemon"],(a["upper"]!=hang)*(back<.36+.27*spring)*hit*.76)
    hold = min(1.,s.togo/8) if s.since>12 else 1.
    rgb *= s.light*(.24+.76*hold)*(.98-.23*melody)*(1+.26*hit)
    if travelling:
        lane = 1-u if reverse else u
        distance = s.since/1.42 - lane
        sweep = np.clip((distance+.08)*16,0,1)*np.clip(1.3-distance*3.1,0,1)
        rgb[a["bar"][face & shelf & (sweep>.05)]] *= .08
        paint(rgb,a["bar"],c["lemon"],sweep*face*shelf*1.35)
    else:
        call = (slot==a["hand"])*max(h.level,melody)
        paint(rgb,a["bar"],c["lemon"],face*(fraction<.89)*np.maximum(call,a["accent"][slot]*.71)*(.48+.7*shelf))
    rgb *= s.hero_light*alive
