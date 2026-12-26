"""Eden, seen through an arch of leaves. A gold-scaled emerald snake rears
from a post and lunges along the arch with each note. Claps knock fruit loose
and the kick makes the roots buck. All the apples ripen together at the drop.
On the return there's another jaw in the roots, biting the other way."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Paradise", "artist": "HI-LO, DANNY AVILA", "bpm": 133.0, "seconds": 163}
SWATCHES = {"scale": "#00b354", "leaf": "#94ef09", "fruit": "#ff0024",
            "gold": "#ffb429", "fang": "#fff5cf", "root": "#006b40"}


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz/1.30).T
    # Three edges form an arch. Its reflection in the floor is a second
    # hunting ground. Continue through the corner lacing without doubling it.
    arches = []
    for h in (y,-y):
        i = np.flatnonzero((z>.77) & (cube.posts | (h>.76)))
        u = np.where(np.abs(x[i]) < h[i], 1.5+.5*x[i],
                     np.where(x[i]<0, .5+.5*h[i], 2.5-.5*h[i]))
        arches.append((i, u, (x[i]+h[i]+z[i])*7))
    floor = np.flatnonzero(cube.rails & (y<0))
    return dict(hero=Hero("lead",404,1008), score=Score(), x=x, y=y, z=z,
                arches=arches, arm=p.arm.astype(np.float32), floor=floor,
                canopy=np.flatnonzero(cube.rails & (y>0)), posts=np.flatnonzero(cube.posts),
                fruit=np.flatnonzero(p.arm<.63), diagonal=cube.diagonals, grain=p.grain,
                depth=np.where(z>.58,1.,.25).astype(np.float32),
                along=np.where(np.abs(x)<np.abs(z), x, z).astype(np.float32),
                rustle=p.lane.astype(np.float32), clock=0., kick=9., age=9., pitch=.5,
                jaw=.48, target=.48, direction=1, start=0, two=False, count=0,
                falling=[], last=1, swell=0.)


def paint(rgb,i,c,v):
    j = np.flatnonzero(v>.012)
    if j.size:
        rgb[i[j]] += c*v[j,None]


def render(f,rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(clock=0., kick=9., age=9., jaw=.48, target=.48, direction=1, start=0,
                  two=False, count=0, falling=[], swell=0., hero=Hero("lead",404,1008))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st["start"] = e.beats
        st["two"] = s.drops > 1 or bool(f.track and (f.track.progress or 0)>.5)
        st["direction"] = -1 if st["two"] else 1
        st["jaw"] = 1.98 if st["two"] else 1.02
    b = e.beats-st["start"]
    turn, twin = b//8%2, b//16%2
    scene = s.scene%3
    ripe = min(1.,max(0.,(10-s.since)/2))
    go = max(ripe,s.drive)
    st["clock"] += dt
    t = st["clock"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    k = st["kick"]
    st["swell"] += (e.rumble-st["swell"])*(1-np.exp(-dt/.17))
    bass = st["swell"]
    st["age"] += dt
    # Bite farther for a higher note. Each eight switches which branch
    # the serpent favours. It recoils between attacks.
    if h.note or s.drop or (h.on and abs(h.pitch-st["pitch"])>.16 and st["age"]>.32):
        st["count"] += 1
        st["age"], st["pitch"] = 0., h.pitch
        if st["count"]%4 == 0 and turn:
            st["direction"] *= -1
        reach = .34+.72*h.pitch
        pos = st["jaw"]+reach*st["direction"]
        if pos > 2.84 or pos < .16:
            st["direction"] *= -1
            pos = st["jaw"]+reach*st["direction"]
        st["target"] = pos
    age = st["age"]
    recoil = min(.18,max(0.,age-.14)*.33)
    st["jaw"] += (st["target"]-st["direction"]*recoil-st["jaw"])*(1-np.exp(-dt/.066))
    # A kick ripples through the roots. Bass makes the two forks grow
    # in from opposite sides, with a black cleft between their tips.
    i = st["floor"]
    a = st["along"][i]
    side = -1 if (b+turn)%2 else 1
    fork = np.abs(a+.16*np.sin(2.2*t))- .47
    veins = np.clip((.043+.168*bass-np.abs(fork))*35,0,1)
    paint(rgb,i,c["scale"],veins*(.18+.72*go)*(.36+.64*bass)*np.where((st['z'][i]>0)|twin,1.,.10))
    if k < .98:
        d = (np.abs(a) if twin else .5+.5*side*a)-1.26*k
        shoot = np.clip((.15-np.abs(d))*19,0,1)*(.30+.53*go)
        paint(rgb,i,c["leaf"],shoot)
        paint(rgb,i,c["gold"],shoot*(np.abs(d)<.047)*.61)
    # Serrated canopy. An offbeat opens the leaves all the way to their tips.
    i = st["canopy"]
    a = st["along"][i]
    wind = np.sin(t*np.pi*.50)
    leaf = np.sin((9+scene*2)*a+wind+st["rustle"][i]*1.25)
    hat = max(0.,1-abs(f.audio.beat-.51)*5)*min(1.,3.4*e.air)
    paint(rgb,i,c["root"],(leaf>.52)*(.25+.75*go)*(.56+.44*bass)*np.where(st['z'][i]>0,1.,.23))
    paint(rgb,i,c["leaf"],(leaf>.62)*hat*(.28+.38*go))

    # Red fruit hang from the stronger branch and fall on the clap.
    i = st["fruit"]
    upper = st["y"][i]>0
    chosen = (st["x"][i]>0) == bool(turn)
    size = .15+.075*bass+.21*ripe
    flesh = np.clip((size-st["arm"][i])*23,0,1)
    tree = upper if not st["two"] else (upper ^ chosen)
    bearing = tree & (chosen | (ripe>0) | (twin & (go>.6)))
    if s.drop or e.snap:
        st["last"] *= -1
        st["falling"] = st["falling"][-2:]+[[0.,st["last"]]]
    paint(rgb,i,c["fruit"],flesh*bearing*(.57+.43*go)*st["depth"][i])
    paint(rgb,i,c["gold"],st["diagonal"][i]*bearing*ripe*.44)
    i = st["posts"]
    for item in st["falling"]:
        v, hand = item
        item[0] += dt
        y = st["y"][i]
        if st["two"] and hand>0:
            y = -y
        gap = y-(.88-2.16*v*v)
        active = (st["x"][i]*hand>0) | (ripe>.5) | (scene==2 and go>.62)
        scale = (.42+.58*go)*active*st["depth"][i]
        paint(rgb,i,c["fruit"],(np.abs(gap)<.168)*scale)
        paint(rgb,i,c["gold"],(np.abs(gap-.13)<.048)*scale)
        paint(rgb,i,c["leaf"],((gap>.25)&(gap<.52))*(st["grain"][i]>.62)*scale*.58)
    st["falling"] = [v for v in st["falling"] if v[0]<1.04]
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))

    # Scales compress behind the head, then spread into large diamonds.
    # Breaks keep a single jaw tasting the air over the front of the stage.
    power = max(h.level, np.exp(-age/.43))
    for n,(i,u,twist) in enumerate(st["arches"]):
        if n and not (st["two"] and go>.45):
            continue
        loc = st["jaw"]+.085*np.sin(t*2.12)
        if n:
            loc = 3-loc
        way = st["direction"]*(1-2*n)
        d = (loc-u)*way
        length = .40+.53*go+.36*ripe
        if n:
            length *= .72
        slit = np.cos((15+scene*4)*d+1.65*np.sin(twist+2*t))
        body = (d>.082)*np.clip((length-d)*11,0,1)
        lit = s.hero_light*(1-.23*n)*(.42+.58*min(1.,max(0.,s.togo/5)))
        paint(rgb,i,c["scale"],body*(slit>-.56)*lit)
        paint(rgb,i,c["gold"],body*(slit>.78)*lit*.69)
        paint(rgb,i,c["fang"],(np.abs(d)<.115)*lit*(.47+.46*power))
        paint(rgb,i,c["fruit"],(np.abs(d+.22)<.047)*power*lit)
    # The bends pass through several times as many LEDs as a straight.
    # Keep the white jaw distinct where a fruit and a fang meet.
    i = st["fruit"]
    limit = np.where(st["arm"][i]<.29, .64, .94)
    rgb[i] *= np.minimum(1., limit/(np.max(rgb[i],axis=1)+.001))[:,None]
    rgb *= min(1., .15+3*f.energy)
