"""Recurring Dream. A screensaver seen by its projections on the four edges
of a black screen. A singing note leaves a phosphor copy at the previous
position. Each rebound changes the ink but always misses the corner.
At the drop it sticks there and rings in three colours. The second time
the reflected copy hits the opposite corner with it and breaks loose."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Recurring Dream", "artist": "Technimatic", "bpm": 170.0, "seconds": 259}
SWATCHES = {"aqua": "#00f6d0", "ochre": "#ffc129", "violet": "#9235ff", "glass": "#cbfff7"}
INK = ("aqua","ochre","violet")
KNOBS = {"glide": Knob(1.,.25,2.), "memory": Knob(1.,.25,1.8)}
PADS = {"bullseye": Pad("fire","ochre"), "double": Pad("toggle","violet")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    screen = np.flatnonzero((cube.posts | (cube.rails & (abs(x)<.765))) & (z>0))
    links = np.flatnonzero(cube.rails & (abs(z)<.765))
    corner = np.flatnonzero(cube.corners & (z>0))
    vert = cube.posts[screen]
    u = np.where(vert,y[screen],x[screen])
    wall = np.where(vert,x[screen],y[screen])
    # Manhattan distance from each possible corner along the trusses.
    distances = {}
    for a,b in ((1,1),(-1,1),(1,-1),(-1,-1)):
        distances[a,b] = (abs(x-a)+abs(y-b)+abs(z-1)).astype(np.float32)
    return dict(score=Score(),hero=Hero("lead",324,990),screen=screen,links=links,
                corner=corner,vert=vert,u=u,wall=wall,x=x,y=y,z=z,dist=distances,
                cross=cube.diagonals,ink=0,px=-.31,py=.32,dx=1,dy=1,
                copies=[],kick=8.,slap=8.,note=9.,hit=99.,start=0,round=0,
                clock=0.,low=0.,goal=(1,1),bounce=9.,high=.5)


def paint(rgb,i,colour,amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += colour*amount[j,None]


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",324,990),copies=[],kick=8.,slap=8.,note=9.,
                 hit=99.,start=0,round=0,bounce=9.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["bullseye"].pressed:
        if s.drop:
            v.update(start=e.beats,round=s.drops)
            if f.track and f.track.phrase:
                v["round"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span)
        a,d = (-1,1) if v["round"]>=2 else (1,1)
        v.update(hit=0.,goal=(a,d),px=.68*a,py=.68*d,dx=-a,dy=-d,copies=[],ink=0)
    else:
        v["hit"] += b
    age = v["hit"]
    full = min(1.,max(0.,(10-age)*.5))
    opening = not v["round"] and s.opened < 32 and age>10
    go = max(s.drive*(.34 if opening else 1.),full)
    n = e.beats-v["start"]
    swap, twist = n//8%2, n//16%2
    act = (s.scene+v["round"])%3
    second = v["round"]>=2
    double = f.pad["double"].active or (second and full) or (v["round"] and go>.6 and (act==2 or twist))
    v["clock"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["bounce"] += b
    v["note"] += b
    if h.note or (h.on and abs(v["high"]-h.pitch)>.23 and v["note"]>.36):
        v["copies"] = v["copies"][-3:]+[[v["px"],v["py"],v["ink"],0.]]
        v.update(note=0.,high=h.pitch)
    pulse = max(h.level,np.exp(-v["note"]/.44))
    # Unequal periods, specular reflections. The last two beats pull
    # the light into the top corner. Until then leave a narrow black gap.
    stride = (.117+.216*go+.11*pulse)*b*f.knob["glide"]
    if age>.65:
        for j,(pos,vel) in enumerate((("px","dx"),("py","dy"))):
            v[pos] += stride*v[vel]*(1 if j==swap else .713)
            if abs(v[pos])>.65:
                v[pos] = np.sign(v[pos])*(1.30-abs(v[pos]))
                v[vel] *= -1
                v.update(ink=(v["ink"]+1)%3,bounce=0.)
    x,y = v["px"], v["py"]
    if 0<s.togo<2 and age>10:
        p = (1-s.togo/2)**2
        x,y = (1-p)*x+p*(.68 if not v["round"] else -.68), (1-p)*y+p*.68
    ink = c[INK[v["ink"]]]
    kick,slap = v["kick"],v["slap"]
    i = v["links"]
    z = v["z"][i]
    # Bass writes a trail into the depth of the glass. The knock of
    # the kick sends a solid copy forwards along the two bottom edges.
    bow = np.abs(z+.63-1.14*low)
    upper = v["y"][i]>0
    paint(rgb,i,c["violet"],(bow<.17+.17*low)*(.23+.69*go))
    paint(rgb,i,c["aqua"],(~upper)*(np.abs(z+.78-1.97*kick)<.29)*go)
    paint(rgb,i,c["ochre"],upper*(np.abs(z-.77+1.94*slap)<.24)*go)
    # A rebound leaves one short-lived afterimage on the two nearest
    # corners. Only their outward rails light until the perfect hit.
    i = v["corner"]
    cx,cy = v["x"][i],v["y"][i]
    nearest = (cx*x>0) & (cy*y>0)
    rim = (~v["cross"][i]) & (v["z"][i]>.95)
    approach = max(0.,min(1.,(abs(x)+abs(y)-.68)*2.6))
    paint(rgb,i,ink,rim*nearest*(.55*approach+.44*np.exp(-v["bounce"]/.39)))
    paint(rgb,i,c["violet"], rim*(cy<0)*(cx*x<0)*go*e.thump)
    paint(rgb,i,c["ochre"], rim*(cy>0)*(cx*x<0)*go*e.crack*.86)
    i,u,vertical = v["screen"],v["u"],v["vert"]
    # Snare splits the top shadow. The kick flattens the lower one.
    bar = np.abs(np.abs(u-x*.48)-min(1.,slap*1.31))
    paint(rgb,i,c["ochre"],(~vertical)*(v["wall"]>0)*(bar<.16)*go*max(0.,1-slap))
    paint(rgb,i,c["violet"],(~vertical)*(v["wall"]<0)*(np.abs(u-x)<.19+.52*e.thump)*go)
    # Where the melody was. The old rectangles contract to hard pixels.
    for mark in v["copies"]:
        px,py,k,life = mark
        mark[3] += b/f.knob["memory"]
        d = np.abs(u-np.where(vertical,py,px))
        paint(rgb,i,c[INK[k]],(d<.17/(1+life))*((.28 if opening else .41)*np.exp(-life/1.06)))
    v["copies"] = [m for m in v["copies"] if m[3]<3.3]
    rgb *= s.light*min(1.,.15+.11*max(0.,s.togo))
    # The perfect hit stays printed while successive squares of colour
    # radiate out of its three arms. On the reprise an inverted print replies.
    if full:
        a,d = v["goal"]
        for j in range(2 if second else 1):
            r = v["dist"][(-a,-d) if j else (a,d)]
            limit = 2.76 if not j else 1.81
            ring = (r-.91*age+.40*j)%1.78
            k = np.flatnonzero((r<limit)&(ring<.77)&(r<.8+age*1.95))
            layer = np.minimum(2,(ring[k]*3.90).astype(int))
            colours = np.stack([c[INK[(j+m)%3]] for m in range(3)])
            rgb[k] = colours[layer]*(full*(1.12-.17*r[k,None]))
            k = np.flatnonzero(r<.53)
            rgb[k] = (c["glass"] if age<.40 else colours[int(age)%3])*full*.91
    # Project the same moving slab on all four sides. White glass on the
    # leading edge marks each new note, even during the quiet opening.
    for j in range(2 if double else 1):
        # One axis of the copy can unlock on the backbeat.
        ghost = -y if j and act==2 and swap else y
        center = np.where(vertical,ghost,x)*(1-2*j)
        d = np.abs(u-center)
        half = np.where(vertical,.126+.092*v["high"],.18+.085*low)
        size = half+.067*pulse+.12*full
        colour = c[INK[(v["ink"]+2)%3]] if j else ink
        near = v["wall"]*np.where(vertical,x,y)*(1-2*j)>0
        amount = (.43+.42*near+.14*go)*(.57 if j else 1.)*s.hero_light*min(1.,.3+.16*max(0.,s.togo))
        mask = d<size
        rgb[i[mask]] = colour*amount[mask,None]
        if not j:
            paint(rgb,i,c["glass"],(abs(d-size+.056)<.049)*pulse*s.hero_light*min(1.,.3+.16*max(0.,s.togo)))
    rgb *= min(1.,.16+f.energy*4)
