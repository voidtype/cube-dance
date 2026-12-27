"""Netsky's Memory Lane as a strip of wallpaper. The lead tugs a loose end
around the hall and leaves pencil marks on the door jamb. Each skin hides
an older print, from orange lozenges to blue rosettes and little yellow ducks.
Kicks buckle the skirting, the bass lifts the seams and snares fling scraps
back into the hall. At the drop five curls tear free, exposing warm plaster.
The later drops unwind from the other end, then from both ends together."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Memory Lane", "artist": "Netsky", "bpm": 175, "seconds": 335}
SWATCHES = {"paper": "#ffbe78", "diamond": "#ff3705", "rose": "#152bff",
            "duck": "#ffe315", "plaster": "#ff6851", "curl": "#fff2cf"}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz01.T
    # Lay the front wall out flat. Keep the crossed corner laces separate
    # from the print so a torn edge can reveal them.
    wall = cube.posts | (cube.rails & (abs(g.z)>abs(g.x)))
    u = np.where(cube.posts, np.where(x>.5,2.-y,3.+y),np.where(y>.5,x,3.-x))
    face = wall & (z>.5)
    back = wall & (z<.5) & (g.lane>.72)
    scraps = cube.rails & ~wall
    trim = cube.diagonals & (z>.5)
    def section(mask,*fields):
        return (np.flatnonzero(mask),) + tuple(v[mask] for v in fields)
    return dict(score=Score(), tune=Hero("lead",310,890),
                print=section(face|back,u,g.lane.astype(np.float32),z>.5),
                scraps=section(scraps,z,x>.5,y>.5,g.lane.astype(np.float32)),
                skirt=section(face & (y<.5),u-2.5),
                jamb=section(cube.posts & (z>.5) & (x<.5),y),
                trim=section(trim,g.near), seam=section(cube.corners & ~cube.diagonals & (z>.5),g.near,g.lane),
                time=0., rag=9., kick=9., notes=0, pulled=0., tip=0., grain=0.,
                pitch=.5, tug=9., marks=[], bass=0., left=True)


def ink(rgb, j, colour, v):
    lit = np.flatnonzero(v>.004)
    if lit.size:
        rgb[j[lit]] += v[lit,None].astype(np.float32)*colour


def render(f,rgb):
    a, c = f.state, f.colour
    h = a["tune"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(time=0.,rag=9.,kick=9.,notes=0,pulled=0.,tip=0.,grain=0.,tug=9.,marks=[],bass=0.)
    a["time"] += dt
    a["tug"] += dt
    a["kick"] = 0. if e.kick else a["kick"]+dt
    a["rag"] = 0. if e.snap else a["rag"]+dt
    if e.snap:
        a["left"] = not a["left"]
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.16))
    t,k,r,b = a["time"],a["kick"],a["rag"],a["bass"]
    release = min(1.,max(0.,(12.-s.since)/3))
    drive = max(s.drive,release)
    alive = min(1.,f.energy*3.4)
    act = (s.scene+s.drops)%4
    half = e.beats//16%2
    swap = e.beats//8%2
    if h.note:
        a["pitch"] = h.pitch
        a["notes"] += 1
        a["pulled"] += .17+.42*h.pitch
        a["tug"] = 0.
        a["marks"] = a["marks"][-4:]+[[.16+.68*h.pitch,0.]]
    a["tip"] += (a["pulled"]-a["tip"])*(1-np.exp(-dt/.16))
    a["grain"] += dt*(.036+.062*drive+.045*b)
    tip = a["tip"]+a["grain"]
    tug = max(0.,1.-a["tug"]/.67)

    # The loose edge divides two different repeat patterns. Unprinted space
    # is left black. Offset the printed runs to fold the diamonds into pleats.
    j,u,lane,front = a["print"]
    direction = -1. if (s.drops%2==0 and s.drops) else 1.
    q = np.where(front,u,4.-u)
    if s.drops>=3 and not half:
        q = abs(q-2.)*2.
    length = tip-q*direction+.055*lane
    curl = length%4.
    layer = (np.floor(length/4.).astype(np.int32)+act)%4
    repeat = (q*(2. if half else 3.)+.08*np.sin(t*.5)+lane*.16*(1.-b))%1.
    width = .092+.064*drive+.06*b
    blot = abs(repeat-.50)
    lozenge = abs(repeat-.5) + .18*abs(lane-.5)
    petals = abs(blot-.16)
    paper = (blot<width)*.69
    orange = (lozenge<width+.045)
    roses = (petals<width*.55)
    ducks = (abs(repeat-.32)<width*.69) | (abs(repeat-.64)<width*.33)
    reveal = np.clip((t*.094+.9+drive-curl)*3,0,1) if not s.drops else 1.
    power = np.where(front,1.,.46)*(.58+.28*drive-.60*release)*reveal
    for n,(colour,stamp) in enumerate((("paper",paper),("diamond",orange),("rose",roses),("duck",ducks))):
        ink(rgb,j,c[colour],stamp*(layer==n)*power)
    ink(rgb,j,c["paper"],(blot<.049)*(layer==2)*power)

    # Bass opens one corner at a time, pulling a wide tongue of plaster
    # down the adjoining rails. A kick makes the baseboard buckle sideways.
    hinge = (0.,2.,1.,3.)[(e.beats//2+swap)%4]
    gap = abs((u-hinge+2.)%4.-2.)
    ink(rgb,j,c["plaster"],(gap<.12+.48*b)*front*(.32+.64*b)*drive*(1.-.72*release))
    j,near = a["trim"]
    corner = (3,7,5,1)[int(hinge)]
    ink(rgb,j,c["diamond"],(near==corner)*(.32+.75*b))
    if k < 1.2:
        j,x = a["skirt"]
        ridge = abs(abs(x+.11*(1 if swap else -1))-(.84*k if not half else .88-.84*k))
        ink(rgb,j,c["diamond"],np.clip(1.35-4.8*ridge,0,1)*(.53+.7*drive)*(1-k/1.4))
    # Scraps whip down the depth rails and split into strips.
    if r < 1.6:
        j,z,right,top,lane = a["scraps"]
        paper = abs(1.-z-r*(.75+.38*lane)+.15*(top!=swap))
        fleck = np.clip((.22-paper)*12,0,1)*(1.-r/1.6)*(.4+.6*drive)
        ink(rgb,j,c["duck" if half else "rose"],fleck*(right==a["left"]))
        ink(rgb,j,c["paper"],fleck*(right!=a["left"])*.82)
        j,u,lane,front = a["print"]
        torn = abs((u-(1. if a["left"] else 3.)+2.)%4-2.)
        ink(rgb,j,c["curl"],(abs(torn-r)<.16)*front*(1-r/1.6)*(.37+.39*drive)*(1-.7*release))

    # All five layers split on the first downbeat. Slower curls follow the
    # first one, separated by a dark slit where the backing has come away.
    j,u,lane,front = a["print"]
    if release:
        ix = j[front]
        strip = (q[front]*direction-.64*s.since+.18*lane[front])%4.
        patch = abs(strip%.8-.4)
        palette = np.stack([c[k] for k in ("paper","diamond","rose","duck","plaster")])
        lit = patch < .237
        rgb[ix[lit]] += palette[np.minimum((strip[lit]*1.25).astype(int),4)]*release
        ink(rgb,ix,c["curl"],(patch<.032)*release*.45)
        j2,near,runs = a["seam"]
        ink(rgb,j2,c["plaster"],(runs<.49)*release*.83)
    rgb *= alive*s.light*(.17+.83*min(1.,max(0.,s.togo/10)))*(1.-.21*tug)

    # The leading roll and its shadow. Pencil ticks keep the last five
    # pitches on the jamb, then fade in the order they were drawn.
    edge = abs((curl+2.)%4.-2.)
    rgb[j[(edge<.37)&front]] *= .12
    strength = s.hero_light*alive
    ink(rgb,j,c["curl"],(edge<.139+.125*h.level)*front*strength*(.68+.5*tug))
    ink(rgb,j,c["rose"],(abs(curl-.316)<.044)*front*strength)
    j2,near = a["trim"]
    at = (3,7,5,1)[int(round(tip*direction))%4]
    if abs(tip-round(tip))<.17 and (s.drops<3 or half):
        ink(rgb,j2,c["curl"],(near==at)*strength)
    j,y = a["jamb"]
    if a["marks"]:
        rgb[j[abs(y-a["marks"][-1][0])<.088]] *= .08
    for mark in a["marks"]:
        mark[1] += dt
        v = mark[1]
        if v<9:
            ink(rgb,j,c["duck"],(abs(y-mark[0])<.018+.035*max(0.,1.-v))*strength*(1.-v/9))
