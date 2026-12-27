"""A class of little oak desks with inky legs, a clock and a duck-egg window.
One desk daydreams its way up the window frame, shedding a paper plane with
each high note. The bell drops it back onto the floor and sends all the others
floating up in rows. The breakbeat bounces their lids and blows the windows
open. At the second bell the ceiling becomes another classroom, upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Daydreamer", "artist":"Technicolour/Komatic", "bpm":175.0, "seconds":406}
SWATCHES = {"oak":"#d97632", "ink":"#8040dc", "sky":"#72e5df", "page":"#fff9bb", "air":"#9795fe"}
KNOBS = {"float":Knob(1.,.45,1.5), "wings":Knob(1.,.5,1.65)}
PADS = {"plane":Pad("fire","page"), "ceiling":Pad("toggle","ink")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Unfold each half window from the centre of the floor up to the lintel.
    front = ((abs(z)>.96)&(cube.posts | cube.corners | (abs(x)<.999)))
    i = np.flatnonzero(front)
    u = abs(x[i])
    r = y[i]
    along = np.where(r < -u,u,np.where(r>u,5.2-u,2.6+r))
    lip = np.where(abs(r)>u,abs(r)>1.15, u>1.15)
    j = np.flatnonzero(front & (z>0))
    k = np.flatnonzero(~front)
    return dict(hero=Hero("lead",405,965),score=Score(), i=i, u=along, lip=lip,
                sign=np.sign(x[i]), far=z[i]<0, joint=cube.corners[i], cross=cube.diagonals[i],
                j=j, arc=np.where(x[j]<0,-1.,1.).astype(np.float32)*along[z[i]>0],
                outside=z[j]>1.15, k=k, depth=z[k], high=y[k]>0, side=np.sign(x[k]),
                t=0., lift=0., drift=0., start=0, second=False, bell=99., note=9., tap=8.,
                clap=9., hands=1, low=0., planes=[], turn=1, step=0, pitch=.5)


def paint(rgb,i,tone,power):
    a = np.flatnonzero(power>.01)
    rgb[i[a]] += tone*power[a,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",405,965), lift=0., t=0., start=0, second=False, bell=99.,
                 note=9., tap=8., clap=9., low=0., planes=[], step=0, drift=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["bell"] += b
    if s.drop:
        v.update(start=e.beats,bell=0.,second=s.drops%2==0,drift=0.,lift=1.)
        if f.track and f.track.phrase:
            v["second"] = any(p.kind=="chorus" and p.time<f.track.phrase.time-8*s.span
                              for p in f.track.phrases)
    n = e.beats-v["start"]
    v["tap"] = 0. if e.kick or s.drop else v["tap"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    if e.snap:
        v["hands"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    t, bell, low = v["t"],v["bell"],v["low"]
    first = np.clip((11-bell)/3,0.,1.)
    go = max(first,s.drive)
    up = bool(s.drops and (s.storm>.52 or s.drive>.62)) or f.pad["ceiling"].active
    inverted = v["second"] ^ f.pad["ceiling"].active
    tilt = 1 if n//8%2 else -1
    scene = s.scene%4
    # The last desk rises almost imperceptibly at first, then escapes.
    if bell<1.15:
        v["lift"] = max(0.,1-(bell/1.12)**2)
    elif up:
        v["lift"] = 0.
    else:
        v["lift"] = min(1.,max(v["lift"]+b*(.003+.007*h.shine),1-s.togo/21))
    v["note"] += b
    if h.note or f.pad["plane"].pressed or (h.on and abs(v["pitch"]-h.pitch)>.2 and v["note"]>.35):
        v.update(note=0.,pitch=h.pitch,step=v["step"]+1)
        if not up:
            v["lift"] = min(1.,v["lift"]+.014)
        v["turn"] = -v["turn"] if up else tilt
        v["planes"] = v["planes"][-3:]+[[0.,v["turn"],h.pitch]]
    jump = 1-min(1.,v["tap"]/.88)
    hop = 4*jump*(1-jump)
    slam = max(0.,1-v["clap"]/.82)
    v["drift"] += b*(.12+.26*low)*f.knob["float"] if up else 0.
    i,u,side,back = v["i"],v["u"],v["sign"],v["far"]
    trim, outside = v["joint"],v["lip"]
    # The sky lives on the outer window sill. In a break the opening grows
    # towards the desk. A snare throws one sash open right down to the floor.
    reach = 4.56-.91*v["lift"]-.24*go+.16*np.sin(t*.21)
    sash = (side==v["hands"])*slam*go
    window = (u>reach-2.02*sash)&(outside | v["cross"])
    light = np.where(back,.10,.94).astype(np.float32)
    paint(rgb,i,c["sky"],window*(.27+.23*sash+.10*h.shine)*light)
    # Seconds tick across the top of the window, then double back.
    dial = abs((5.2-u)*side-1.95+.25*(e.beats%16))<.10
    paint(rgb,i,c["page"],dial*~back*(.66+.23*e.air))
    # A classroom in profile. Tops sit on the outer rail, twin legs inside.
    # Bass flexes the gap between rows. The breakbeat jumps the entire row.
    shift = .17*hop*go+.08*low
    if up:
        move = v["drift"]
        q = u if not inverted else (5.2-u if n<16 else np.where(side==tilt,5.2-u,u))
        if scene==1:
            q = abs(q-2.6)
        if scene==2:
            q = np.where(back,5.2-q,q)
        if scene==3:
            q = np.where(side==tilt,q,5.2-q)
        stagger = (.16+.16*low)*side*(n//16%2)+.24*back
        height = move+shift+stagger+.13*np.sin(t*1.45+u*1.8)*low
        spacing = 1.29+.15*(n//8%2)
        d = (q-height+spacing*.5)%spacing-spacing*.5
        row = (q<min(5.2,1.4+bell*1.72))
    else:
        d = (u-shift+.02)%.64-.32
        row = (u<1.43+shift)&~((side==tilt)&(u>.68)&~back)
    wood = row & (abs(d)<(.225 if up else .20)) & (outside | (d<-.08)) & ~v["cross"]
    feet = row & (abs(abs(d)-.15)<.053) & ~outside
    power = np.where(back,.18 if up else .42,.96)*(.67+.22*low+.16*jump)
    paint(rgb,i,c["ink"] if up and inverted else c["oak"],wood*power)
    paint(rgb,i,c["ink"],feet*power)
    if up:
        # The bell leaves the room turned inside out, blue ink on the lids.
        trimline = row & (abs(d-.17)<.06) & outside
        paint(rgb,i,c["air"] if inverted else c["page"],trimline*power*.63)
        paint(rgb,i,c["ink"],trim*v["cross"]*(side==tilt)*~back*(.36+.33*e.thump))
    # A gust from the window ripples through the desks in the depth rails.
    k,z = v["k"],v["depth"]
    top = v["high"]
    wind = z-tilt*.38*hop-.16*np.sin(t*.51)*v["side"]
    mark = abs(wind*1.56-np.rint(wind*1.56))
    paint(rgb,k,c["oak"],(~top)*(mark<(.125 if up else .24))*(.45+.42*jump))
    paint(rgb,k,c["ink"],(~top)*(mark<.093)*(.44+.40*low))
    gust = abs(z-1.16+v["clap"]*2.66)<.36
    paint(rgb,k,c["sky"],gust*top*go*.64)
    paint(rgb,k,c["air"],top*(mark<.086)*go*.48)
    if bell<3:
        paint(rgb,i,c["sky"],(abs((5.2-u if inverted else u)-1.36*bell)<.42)*(~back)*.57)
    pre = max(0.,1-s.togo/9)
    rgb *= s.light*(1-.77*pre)*(1+.15*first)

    # The dreamer, its lid pitched up on a note. The next note releases
    # a folded sheet which banks round the top bar and down the far post.
    j,a = v["j"],v["arc"]
    ink = max(h.level,np.exp(-v["note"]/.45))
    desk = .95+v["lift"]*(2.82+.36*np.sin(t*.38)*f.knob["float"]+.28*ink)
    if up and inverted:
        desk = 5.2-desk
    gap = a*tilt-desk
    lid = abs(gap-.075*v["outside"]*ink)<.245
    paint(rgb,j,c["page"],lid*(.56+.33*ink)*s.hero_light)
    paint(rgb,j,c["ink"],(abs(abs(gap)-.26)<.052)*s.hero_light)
    for plane in v["planes"]:
        age,way,pitch = plane[:3]
        plane[0] += b
        if len(plane)==3:
            plane.append(desk)
        pos = plane[3]+age*(1.12+pitch)*(.64+.52*go)
        lag = (pos-a*way+5.2)%10.4-5.2
        fold = lag-.16*v["outside"]
        wing = np.clip((.375*f.knob["wings"]-abs(fold))*10,0,1)
        shade = max(0.,1-age/3.1)**1.6
        paint(rgb,j,c["page"] if age<.86 else c["air"],wing*shade*s.hero_light)
    v["planes"] = [p for p in v["planes"] if p[0]<3.1]
    rgb *= min(1.,.23+3.5*f.energy)
