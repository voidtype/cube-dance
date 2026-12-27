"""Overdose on a frosted rowan. The line passes a berry from bird to bird.
Each gulp shows red through a fawn breast, then the branch lurches. The
break kicks the tails up and claps the wings. At the drop the birds tip
backwards one by one, swinging down the posts. The berries go double.
The next flock falls from the outside in and hangs on by its lemon toes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Overdose", "artist": "Wilkinson", "bpm": 174.0, "seconds": 276}
SWATCHES = {"fawn": "#df8551", "lemon": "#eaff13", "rowan": "#ff0019",
            "ice": "#9bb9ef", "snow": "#fffae9", "wine": "#940023"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Perch bends over both shoulders. Use the outer strands for birds
    # and the two underneath them for the narrow branch.
    face = np.flatnonzero(z > .755)
    rear = np.flatnonzero(z < -.755)
    arc = (4/np.pi*np.arctan2(x,y)).astype(np.float32)
    perch = np.flatnonzero((z>.75) & (y>.76) & (y<.82))
    foot = np.flatnonzero((y<-.75) & (z>-.7))
    wings = np.flatnonzero((np.abs(z)<.755) & (y>0))
    buds = np.flatnonzero((y<0) & g.post)
    birds = []
    for sign in (-1,1):
        for order in range(2):
            take = face[(sign*arc[face]>(.25 if order else -.31)) & (sign*arc[face]<(3.1 if order else 2.24))]
            birds.append((take,sign*arc[take],sign,order,z[take]))
    return dict(hero=Hero("voice",320,850), score=Score(), g=g, perch=perch, foot=foot,
                posts=np.flatnonzero(g.post), wings=wings, buds=buds, x=x, y=y, z=z, birds=birds, face=face, rear=rear,
                arc=arc, clock=0., base=0, fed=0, hunger=np.zeros(4,np.float32),
                kick=8., snare=8., sub=0., wobble=0., drift=0., side=1)


def cut(x):
    return np.clip(x,0,1)


def light(rgb, i, strength, colour):
    active = np.flatnonzero(strength > .002)
    if active.size:
        pixels, value = i[active], strength[active]
        for k in range(3):
            rgb[pixels,k] += value*colour[k]


def render(f,rgb):
    t, c = f.state, f.colour
    h, g = t["hero"], t["g"]
    s = t["score"].follow(f,h)
    db, e = f.dt/s.span, s.ear
    if f.discontinuity:
        t.update(clock=0., base=0, fed=0, kick=8., snare=8., sub=0., wobble=0., drift=0., side=1)
        t["hunger"].fill(0)
    if s.drop:
        t["base"] = e.beats
    if e.snap:
        t["side"] *= -1
    t["snare"] = 0. if e.snap else t["snare"]+db
    t["kick"] = 0. if e.kick else t["kick"]+db
    t["hunger"] *= np.exp(-db*2.5)
    n = e.beats-t["base"]
    mirror = n//8%2
    reverse = n//16%2
    if h.note:
        t["fed"] = (t["fed"]+(-1 if reverse else 1))%4
        t["hunger"][(1,0,2,3)[t["fed"]]] = 1.
        t["wobble"] += .24+.42*float(h.pitch)
    t["wobble"] *= float(np.exp(-db*.53))
    t["sub"] += float((e.rumble-t["sub"])*(1-np.exp(-db*5)))
    bass = t["sub"]
    impact = float(cut((12-s.since)/4))
    drive = max(impact,float(s.drive))
    live = min(1., f.energy*3.5)
    t["clock"] += db
    t["drift"] += db*(.073+.13*drive+.12*bass)
    now = t["clock"]
    x, y, z = t["x"], t["y"], t["z"]
    fallen = s.drops > 0 and (s.storm>.44 or drive>.55)
    second = s.drops >= 2
    # One branch. The ice cracks open from the centre, leaving little
    # icicles on the inside edges. The berries push the limbs down.
    i = t["perch"]
    bend = .15*float(np.sin(now*.51)) + .12*min(1.,t["wobble"])
    frost = cut((.78-np.abs(x[i]-bend))*12)*(.42+.58*(g.grain[i]>.5))
    light(rgb,i,frost*(.36+.24*drive+.34*impact),c["ice"])
    i = t["buds"]
    gap = np.abs(y[i]+.78-.53*bass-.16*x[i]*(-1 if mirror else 1))
    bunch = cut((.10+.14*bass-gap)*14)
    light(rgb,i,bunch*(.42+.68*bass)*(.42+.58*drive),c["wine"])
    light(rgb,i,bunch*(gap<.078)*(.37+.63*bass),c["rowan"])

    # A kick flicks the two tails away from each other below the DJ.
    i = t["foot"]
    k = t["kick"]
    if k < 1.52:
        track = np.abs(x[i]+.57*z[i]) if not reverse else np.abs(x[i]-.57*z[i])
        fork = track-1.45*k+.19
        light(rgb,i,cut((.28-np.abs(fork))*13)*(.14+.83*drive),c["fawn"])
        light(rgb,i,cut((.105-np.abs(fork-.25))*18)*drive,c["lemon"])
    # Alternating wingbeats on the snare, with black bars in the primaries.
    i = t["wings"]
    a = t["snare"]
    if a < 1.48:
        reach = z[i]-.69+1.82*a-.56*a*a
        feathers = cut((.42-np.abs(reach))*10)*(.18+.82*(np.cos(21*reach)>.01))
        near = .39+.61*(x[i]*t["side"]>0)
        light(rgb,i,feathers*near*(.22+.98*drive),c["snow"])
    # Double vision. Each fruit has a smaller twin trailing it by an
    # increasing distance. At the second fall they roll against each other.
    for i in (t["face"], t["rear"]):
        back = i is t["rear"]
        if back and not fallen:
            continue
        u = t["arc"][i]
        pairs = 3 if fallen else 2
        phase = t["drift"]*(-1 if back else 1)
        if second and not back:
            phase = -phase
        step = 8/pairs
        d = (u-phase+step*.5)%step-step*.5
        radius = .092+.060*bass+.046*impact
        fruit = cut((radius-np.abs(d))*29)
        if fallen and (not back or mirror):
            double = .43+.17*float(np.sin(.73*now))
            fruit += .72*cut((radius*.76-np.abs(d-double))*28)
        light(rgb,i,fruit*(.55 if back else .93),c["rowan"])
        light(rgb,i,fruit*(d<-.055)*.37,c["snow"])
    if impact:
        # Frost shaken off the perch rushes along the four uprights.
        i = t["posts"]
        streak = (y[i]+.74*s.since+x[i]*.27)%1.48
        light(rgb,i,cut((.42-streak)*5)*impact*(.5+.5*g.grain[i]),c["ice"])
    dim = min(1.,.22+.09*max(0.,s.togo))
    rgb *= live*s.light*dim*(.89+.15*impact-.17*float(h.level))

    # The birds are hinged at the feet. As each falls, compress it to
    # an edge-on sliver and exchange the tail and the black eye stripe.
    for j,(i,u,sign,order,depth) in enumerate(t["birds"]):
        rank = (1,0,2,3)[j] if not second else (2,0,3,1)[j]
        age = s.since-rank*.54
        fall = float(cut(age/1.08)) if fallen else 0.
        hinge = 1-2*fall
        gulp = float(t["hunger"][j])
        wave = float(np.sin(now*(.67+.13*drive)+order*1.9+sign))
        loc = .36+.77*order + bend*sign + .13*wave*min(1.,t["wobble"])
        if not fallen:
            # A different neighbour teeters out of line each two bars.
            loc += .18*wave*(rank == n//8%4) + .24*gulp
            loc += .19*(1.-drive)*order*wave
        if fall:
            swing = .24*wave+.22*float(np.sin(2.7*age)*np.exp(-max(0.,age-1)*.65))
            loc += fall*(.72+.42*order+swing+.16*drive*mirror)
        size = (.265+.133*gulp+.045*impact)*(.37+.63*abs(hinge))
        close = np.flatnonzero(np.abs(u-loc) < 1.23*size+.023)
        i = i[close]
        q = (u[close]-loc-.13*(depth[close]-.87)*sign)/size
        if hinge < 0:
            q = -q
        if s.scene%2 and reverse:
            q = -q
        body = cut((.84-np.abs(q))*8)*(np.abs(q-.43)>.12)
        tip = cut((.21-np.abs(q+.98))*10)
        breast = cut((.36-np.abs(q+.09))*8)
        power = (.63+.29*drive+.26*impact)*live*s.hero_light*(.51+.49*dim)
        if order and not fallen:
            power *= min(1.,.1+now/19)*(.62+.38*drive)
        shadow = 1-.79*body*live
        for channel in range(3):
            rgb[i,channel] *= shadow
        light(rgb,i,body*power*(1-.88*gulp),c["fawn"])
        light(rgb,i,tip*power,c["lemon"])
        light(rgb,i,breast*power*(.1+1.6*gulp),c["rowan"])
        light(rgb,i,body*(q>.56)*power*(.42+gulp),c["snow"])
