"""When the second toothbrush arrives. One blue toothbrush taps against the glass.
A coral brush leans in from the other side. Each sung note lifts one striped head,
the brushes touch and the cold bathroom mirror turns apricot. The tap opens at
the drop and the brushes tumble over one another in a whirlpool. On later drops
foam spills over both lips of the glass and the two brushes trade places."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "When U Came Into My Life", "artist": "Folamour", "bpm": 124.0, "seconds": 487}
SWATCHES = {"blue": "#226bff", "coral": "#ff3527", "glass": "#93aacb", "apricot": "#ff8433",
            "water": "#00ccac", "mint": "#adffe0", "cream": "#ffe9bf"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.30).T
    # Unwrap both rims. Position zero is the centre of the top rail.
    upright = cube.posts | cube.corners
    side = cube.rails & (abs(x)>abs(z))
    arch = np.flatnonzero(upright | (~side & (y>0)))
    u = np.where(upright, np.sign(x)*(1-y*.5), x*.5)[arch]
    floor = np.flatnonzero(cube.rails & (y<0))
    lip = np.flatnonzero(side & (y>0))
    return dict(score=Score(), hero=Hero("voice",295,700), g=g, x=x,y=y,z=z,
                arch=arch, u=u, front=z[arch]>0, floor=floor, lip=lip,
                foot=np.where(side,1-z*.5,abs(x)*.5)[floor], post=np.flatnonzero(upright),
                time=0., turn=0., lift=np.zeros(2), singer=0, kick=9., clap=9.,
                warmth=0., start=0, verse=0, pitch=.4, bounce=0.)


def add(rgb, i, ink, a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += ink*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,700), time=0., turn=0., kick=9., clap=9.,
                 warmth=0., start=0, verse=0, bounce=0.)
        v["lift"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    v["time"] += db
    if s.drop:
        v.update(start=e.beats, turn=0., verse=s.drops)
        if f.track and f.track.phrase:
            v["verse"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-v["start"]
    act = (s.scene+v["verse"])%4
    rush = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,rush)
    t = v["time"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["clap"] = 0. if e.snap else v["clap"]+db
    k,cl = v["kick"],v["clap"]
    v["bounce"] += (e.rumble-v["bounce"])*(1-np.exp(-db/.19))
    low = v["bounce"]
    pair = min(1.,max(0.,(t-16)/4)) if not s.drops else 1.
    v["warmth"] += (pair-v["warmth"])*(1-np.exp(-db/24))
    mirror = c["glass"]+(c["apricot"]-c["glass"])*v["warmth"]
    v["lift"] *= np.exp(-db/.58)
    if h.note:
        v["singer"] = 1-v["singer"] if pair>.5 else 0
        v["lift"][v["singer"]] = 1.
        v["pitch"] = h.pitch
    if h.on:
        j = v["singer"]
        v["lift"][j] = max(v["lift"][j],.68*h.level)
    wet = max(rush,s.storm*go if s.drops else 0.)
    v["turn"] += db*(.46+.33*low+.42*rush)*wet
    turn = v["turn"]
    # The heavy foot of the glass. Each impact sends two rings out from
    # the middle. The line of water between them rocks to the bass.
    i,d = v["floor"],v["foot"]
    x,z = v["x"][i],v["z"][i]
    slope = .13*np.sin(t*1.57)*np.sign(x)
    pool = .13+.27*low+slope+.12*wet
    ring = np.abs(d-1.93*k)
    rear = np.where(z>-.72,1.,0.)
    add(rgb,i,mirror, (d<pool)*(.28+.28*low)*(.54+.46*go)*rear)
    add(rgb,i,c["water"],(abs(d-pool)<.058)*(.35+.55*wet)*rear)
    add(rgb,i,c["mint"] if wet>.5 else c["glass"],(ring<.22)*max(0.,1-k)*(.36+.64*go)*rear)
    # The snap rings along the two sides of the lip. Small glints in the mirror.
    i = v["lip"]
    d = .5-.5*v["z"][i]
    swipe = np.abs(d-1.6*cl)
    add(rgb,i,mirror, (swipe<.255)*max(0.,1-cl)*(.36+.64*go))
    glint = np.cos(26*d+turn*3+v["x"][i]*2)>.84
    add(rgb,i,c["mint"],glint*(.09+e.air*.52+wet*.40))
    # Helical current, with a foamy white crest on each turn. On alternate
    # drops the first surge runs over the rim and pours back down.
    i = v["post"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    back = np.where(z>0,1.,.53)
    down = v["verse"]%2==0
    spiral = y*(1.2 if act<2 else 1.76)+np.sign(x)*.19+.24*np.sign(z)
    spiral += (.43 if down else -.43)*turn+.22*v["g"].lane[i]
    curl = spiral-np.floor(spiral)
    head = min(1.,.31+s.since*.36)
    water = (y*(-1 if down else 1)<2*head-1)*back*wet
    add(rgb,i,c["water"],(curl<.24+.08*low)*water*.91)
    add(rgb,i,c["mint"],(curl<.095)*water*(.55+.42*e.air))
    rim = np.abs(y+.42-.34*low-.13*x*np.sin(t*1.57))
    add(rgb,i,mirror,(rim<.05+.055*go)*(z>0)*(.4+.28*e.thump))
    i,u,front = v["arch"],v["u"],v["front"]
    # Broken reflection of the glass. Only the moving highlights show.
    gleam = np.abs(np.sin(4.6*u+.46*t+low))
    add(rgb,i,mirror,(~front)*(gleam<.16)*(.17+.17*go))
    rgb *= s.light*(.18+.82*min(1.,s.togo/8))*(1-.18*h.shine)
    # A long enamel handle, narrow neck and four tufts. The two handles
    # pivot from opposite sides. At contact the overlying brush swaps.
    rock = np.cos(t*np.pi/2)
    reach = .64 + .14*rock + .12*np.sin(t*.4)
    if n//8%2:
        reach -= .37*(.5+.5*np.sin(t*1.57))*pair
    whirl = np.cos(turn*(1.38 if n//16%2 else 1.))
    for j in ((1,0) if v["singer"]==0 else (0,1)):
        sign = 1-2*j
        lift = v["lift"][j]
        tip = (reach-.27*lift*(.65+v["pitch"])+.12*e.crack*sign)*(1-wet)
        tip += wet*(.85*whirl+.10*lift*sign)
        gap = u*sign-tip
        far = .40+.10*go+.08*low
        body = (gap>.065)&(gap<far)
        neck = (gap>-.015)&(gap<=.065)
        tuft = (gap>-.31)&(gap<=-.015)
        stripes = np.cos(85*gap)>-.05
        strength = (pair if j else 1.)*s.hero_light*(.41+.59*min(1.,s.togo/7))
        ink = c["coral" if j else "blue"]
        show = front*strength
        handle = body*(.70+.21*go+.18*e.thump)+.28*neck
        add(rgb,i,ink,handle*show)
        add(rgb,i,c["cream"] if j else c["mint"],tuft*stripes*(.67+.65*lift)*show)
    rgb *= min(1.,.17+f.energy*3.5)
