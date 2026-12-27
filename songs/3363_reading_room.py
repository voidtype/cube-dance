"""Let's Get Loud in the silent reading room. Brass stabs raise a shushing
finger over a banker's lamp. A heel taps under the desk and the green books
start slipping off the shelves. On the chorus their covers fly apart in a
fan of mango and pink. Four beats later the finger conducts the horns.
The return flips whole stacks against one another, from the middle out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Let's Get Loud", "artist": "Jennifer Lopez", "bpm": 130.99, "seconds": 239}
SWATCHES = {"cloth": "#009956", "brass": "#ffad21", "mango": "#ff6403",
            "page": "#ff0068", "ivory": "#fff8c1"}
KNOBS = {"fan": Knob(1, .55, 1.38), "swing": Knob(1, .3, 1.65)}
PADS = {"shush": Pad("hold", "ivory"), "spill": Pad("fire", "page")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    # Each book has an outside cover and four leaves, one per strip of truss.
    u = 3*(y[post]+1)
    leaf = ((abs(x[post])> .92)*2 + (abs(z[post])>.92)).astype(np.float32)
    side = np.abs(x) > np.abs(z)
    rail = np.where(side, z, x)
    front = np.flatnonzero((cube.posts | (cube.rails & (y>0))) & (z>.81))
    arc = np.where(cube.posts, np.sign(x)*(2-y), x)
    return dict(h=Hero("stab",340,1150), score=Score(), posts=post, row=np.floor(u),
                spine=u%1, leaf=leaf, x=x,y=y,z=z, rail=rail, side=side,
                front=front, arc=arc[front], corners=np.flatnonzero(cube.corners),
                desk=np.flatnonzero(cube.rails & (y<0)), shelf=np.flatnonzero(cube.rails & (y>0)),
                time=0., tap=8., clap=8., spill=99., note=9., call=0, low=0., aim=1.8,
                start=0, edition=0, foot=1, flip=1, turn=0.)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("stab",340,1150), tap=8., clap=8., spill=99., note=9.,
                 edition=0, start=0, low=0., turn=0., time=0.)
    h=v["h"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, edition=s.drops, turn=0.)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["edition"]=sum(p.kind=="chorus" and (not i or ph[i-1].kind!="chorus")
                             for i,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.15)
    v["spill"]=0. if s.drop or f.pad["spill"].pressed else v["spill"]+b
    v["tap"]=0. if e.kick or s.drop else v["tap"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.kick:
        v["foot"]*=-1
    if e.snap:
        v["flip"]*=-1
    v["note"]+=b
    if h.note:
        v.update(note=0.,call=v["call"]+1)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.15))
    v["time"]+=b
    t,low,age=v["time"],v["low"],v["spill"]
    n=e.beats-v["start"]
    returning=v["edition"]>=2
    rush=min(1.,max(0.,(11-age)/3))
    open_book=rush>0 or (s.storm>.63 and s.drops>0)
    drive=max(rush,s.drive)
    force=max(h.level,np.exp(-v["note"]/.38))
    act=(s.scene+2*returning)%4
    v["turn"]+=b*(.13+.36*drive+.31*low)*f.knob["fan"]
    x,y,z=v["x"],v["y"],v["z"]
    # Covers slide forward with the bass. The front edges of the leaves
    # separate as they turn, with the gold lettering still on the spine.
    i=v["posts"]
    left=x[i]<0
    row,u,leaf=v["row"],v["spine"],v["leaf"]
    rank=(row if act<2 else abs(row-2.5)*1.7)
    if n//8%2:
        rank=5-rank
    order=np.where(left & (act%2==1),5-rank,rank)
    delay=order*.155+leaf*.068+(z[i]<0)*.38
    phase=v["turn"]-delay+left*(.5 if n//16%2 else 0)
    if age<2:
        phase=age*.62-delay*.53
    flap=.5+.5*np.sin(6.283*phase)
    pull=(np.abs(row-(v["call"]+left*2)%6)<.1)*force
    # Five accents across two bars let a whole shelf jump in answer.
    slot=int(2*((n%8)+f.audio.beat))
    clave=(slot in (0,3,6,10,12)) * min(1.,2.5*e.air)
    pull=np.maximum(pull,clave*(row==(n//2+2)%6)*drive)
    width=np.clip((.22+.18*drive+.13*low+.21*pull)*f.knob["fan"],.22,.88)
    edge=u-.5-(flap-.5)*(.29 if open_book else .13)
    book=np.abs(edge)<width/2
    strength=np.where(z[i]>0,1.,(.31+.22*rush)*((row%2)==(n//2%2))*drive)
    if open_book:
        pink=edge<width*(flap-.5)
        if returning:
            pink ^= left
        body=(.48+.45*flap+.26*rush+.22*e.thump)*strength
        paint(rgb,i,c["page"],book*pink*body)
        paint(rgb,i,c["mango"],book*(~pink)*body)
        paint(rgb,i,c["ivory"],book*(abs(edge-width*(flap-.5))<.038)*strength*.67)
    else:
        paint(rgb,i,c["cloth"],book*strength*(.45+.29*drive+.24*flap))
        paint(rgb,i,c["brass"],book*(abs(edge+.11)<.041)*strength*.82)
        paint(rgb,i,c["page"],book*pull*strength)
    # The lamp stays put while the heel hammers, then skids across the desk.
    i=v["desk"]
    d=v["rail"][i]
    k=v["tap"]
    foot=v["foot"]*(.64-.86*min(1.,k*1.55))
    close=np.where(z[i]>.75,1.,.52*drive*(x[i]*v["foot"]>0)*(v["side"][i]))
    toe=abs(d-foot)<.22+.12*low
    paint(rgb,i,c["mango"],toe*close*max(0.,1-k)*1.32)
    lamp=.48*np.sin(t*.49) if open_book else -.35
    shade=abs(d-lamp)
    paint(rgb,i,c["brass"],(shade<.23)*(z[i]>.8)*(.63+.35*force))
    paint(rgb,i,c["cloth"],(shade<.36)*(shade>.24)*(z[i]>.8)*.8)
    paint(rgb,i,c["page" if open_book else "cloth"],
          (np.abs(abs(d)-.52)<.045+.24*low)*(.46+.52*low)*close*drive)
    # A hard slap sends a single loose book sliding along the top shelf.
    i=v["shelf"]
    a=v["clap"]
    d=v["rail"][i]*v["flip"]
    if n//16%2:
        d=abs(d)*2-1
    slip=d+.76-1.56*min(1.,a*1.32)
    paint(rgb,i,c["page" if open_book else "mango"],(abs(slip)<.37)*max(0.,1-a)*1.2*
          np.where(z[i]>.7,1.,drive*.63*(x[i]*v["flip"]<0)*v["side"][i]))
    paint(rgb,i,c["brass"],(abs(slip-.23)<.075)*max(0.,1-a)*drive*(z[i]>.45))
    # Corner lacing is the gilt endpaper. The spine and the diagonal
    # cross each other in opposite directions on the second chorus.
    i=v["corners"]
    diag=f.cube.diagonals[i]
    select=(x[i]*y[i]>0) ^ bool(n//2%2)
    if returning:
        select ^= (z[i]<0)
    side=(z[i]>0)*np.where(select,1.,.16+.64*rush)
    paint(rgb,i,c["page" if open_book else "cloth"],(diag==select)*side*
          (.18+.48*low+.3*e.thump+.34*rush)*drive)
    paint(rgb,i,c["mango"],(diag!=select)*side*(rush*.81+.55*e.crack*drive*select)*(z[i]>.6))
    rgb*=s.light*(.22+.78*min(1.,s.togo/8))*(1-.18*force)
    # One upright finger. After a bar of stunned silence it sweeps an
    # entire downstroke on the horns, with a shorter upbeat on the answer.
    i=v["front"]
    shush=f.pad["shush"].held
    if open_book and age>=4 and not shush:
        target=(-1 if v["call"]%2 else 1)*(.48+1.57*h.pitch+.41*force)
        target+=.45*np.sin(t*np.pi)*f.knob["swing"]
    elif open_book and not shush:
        target=-1.62
    else:
        target=(1 if n//8%2 else -1)*(2.24-.92*force)
    v["aim"]+=(target-v["aim"])*(1-np.exp(-b/.14))
    gap=abs(v["arc"]-v["aim"])
    paint(rgb,i,c["ivory"],(gap<.13+.23*force+.16*shush)*(.48+.77*max(force,shush))*s.hero_light)
    rgb*=min(1.,f.energy*3.6)
