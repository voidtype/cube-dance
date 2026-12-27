"""Twelve mint tablets punched through a silver blister pack by the growl.
A dent, a torn black socket, then a tablet shooting away from the crowd.
The empty sheet buckles from both ends on the first drop. On the return it
twists diagonally and the torn sockets snap back in a different order."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"No More Vaccine - Mefjus Remix", "artist":"Rawtekk", "bpm":172.0, "seconds":319}
SWATCHES = {"chalk":"#abffe6", "mint":"#00ff99", "nickel":"#657b99",
            "foil":"#dceaff", "tear":"#008663"}
KNOBS = {"dent":Knob(1,.25,1.55), "crumple":Knob(1,.2,1.5)}
PADS = {"pop":Pad("fire","mint"), "crush":Pad("fire","foil")}
ORDER = ((0,1,2,11,10,9,3,4,5,8,7,6),(1,7,4,10,0,6,2,8,5,11,3,9),
         (0,11,1,10,2,9,3,8,4,7,5,6),(3,10,5,0,7,2,9,4,11,6,1,8))


def setup(cube):
    at=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    rail=cube.rails & (abs(x)<.8)
    sheet=np.flatnonzero((rail | cube.posts) & (z>0))
    # Three dies per edge. Keep the black gutter between adjacent dies.
    side=np.where(rail,np.where(y>0,0,2),np.where(x>0,1,3))[sheet]
    u=np.choose(side,[x[sheet],-y[sheet],-x[sheet],y[sheet]])
    reg=(u-u.min())/(u.max()-u.min())*2.999
    cell=side*3+reg.astype(int)
    deep=np.flatnonzero(cube.rails & ~rail)
    corner=np.flatnonzero(cube.corners)
    return dict(score=Score(),hero=Hero("bass",48,255), sheet=sheet, cell=cell, side=side,
                d=reg%1-.5, u=u, deep=deep, corner=corner, diag=cube.diagonals[corner],
                lane=(at.lane.astype(np.float32)-.5),grain=at.grain,posts=np.flatnonzero(cube.posts),
                x=x,y=y,z=z, punched=np.zeros(12),age=np.full(12,10.),count=0,
                thumb=0, fold=99., bang=9., snap=9., time=0., start=0, reverse=False,
                shots=[], pressure=0., notch=0, reload=0.)


def lay(rgb,i,colour,power):
    j=np.flatnonzero(power>.005)
    if j.size:
        level=power[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[i[j],k]+=level*colour[k]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,255),count=0,fold=99.,bang=9.,snap=9.,shots=[],
                 start=0,reverse=False,pressure=0.,notch=0,time=0.,reload=0.)
        v["age"][:]=10
        v["punched"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["age"]+=b
    v["fold"]+=b
    v["reload"]+=b
    v["bang"]=0 if e.kick or s.drop else v["bang"]+b
    v["snap"]=0 if e.snap or s.drop else v["snap"]+b
    landed=s.drop and (not f.track or not f.track.phrase or f.track.phrase.kind=="chorus" or s.togo<1)
    if landed:
        v.update(start=e.beats,reverse=s.drops%2==0,count=0)
        if f.track and f.track.phrase:
            v["reverse"]=any(p.kind=="chorus" and p.end<f.track.phrase.time for p in f.track.phrases)
    if landed or f.pad["crush"].pressed:
        v.update(fold=0.,count=12,reload=0.,shots=[])
        v["punched"][:]=1
        v["age"][:]=4
    fold=v["fold"]
    boost=np.clip((10-fold)/2,0,1)
    drive=max(s.drive,boost)
    run=e.beats-v["start"]
    mode=(run//32+2*v["reverse"])%4
    flip=(-1)**(run//8%2)
    plan=ORDER[mode]
    if v["count"]>=12 and v["reload"]>(2.4 if fold<3 else .95):
        v["count"]=0
        v["punched"][:]=0
        v["age"][:]=9
    if v["count"]<12:
        left=[j for j in plan if not v["punched"][j]]
        v["thumb"]=left[0] if flip==1 else left[-1]
        if h.note or f.pad["pop"].pressed or (e.kick and h.since>s.span and drive>.55):
            j=v["thumb"]
            v["age"][j]=0
            v["punched"][j]=1
            v["count"]+=1
            v["reload"]=0.
            v["shots"]=v["shots"][-2:]+[[0.,(j//3+int(j%3==2))%4]]
    v["pressure"]+=(h.level-v["pressure"])*(1-np.exp(-b/.13))
    if e.snap:
        v["notch"]+=1
    x,y,z=v["x"],v["y"],v["z"]
    low=min(1.,.62*v["pressure"]+.48*e.rumble)
    k,a=v["bang"],v["snap"]
    # Fist. Bend each strip to a different depth. The accordion opens one fold at a time.
    crush=max(0.,1-fold/4)**.75
    pulse=max(crush, max(0.,1-k/.85)*drive*.66)
    i=v["posts"]
    skew=np.sign(x[i])*flip if v["reverse"] or mode==3 else 1
    ridge=abs(y[i]-.26*skew*pulse-.22*v["lane"][i])
    centre=.68-.56*pulse
    if mode==1:
        centre=.17+.45*pulse
    if v["reverse"] and boost:
        # Twist into two opposing wedges with a mint bevel at the fold.
        ridge=abs(y[i]-.46*np.sign(x[i])*np.cos(fold*1.5)-.48*v["lane"][i])
        centre=.12+.24*min(1.,fold/6)
    seam=abs(ridge-centre)
    crease=np.clip((.075+.14*boost+.12*low-seam)*18,0,1)
    lit=(.19+.56*drive+.25*boost)*np.where(z[i]>0,1.,.52)
    if not boost:
        lit*=((z[i]>0) | (x[i]*flip>0))
    lay(rgb,i,c["mint" if v["reverse"] else "tear"],crease*lit)
    lay(rgb,i,c["foil"],(seam<.063+.09*crush)*lit*(.29+.78*pulse))
    # A snare tears the foil across two opposite edges, leaving jagged borders.
    i=v["sheet"]
    cell,side=v["cell"],v["side"]
    cross=(side+v["notch"]//2)%2==0
    gap=abs(v["u"]*flip+.76-1.65*a+.15*v["lane"][i])
    rip=(gap<.30)*cross*max(0.,1-a/1.3)
    lay(rgb,i,c["foil"],rip*(.28+.72*drive))
    # The last sockets empty in order on the way into the drop.
    occupied=1-v["punched"][cell]
    if s.togo<12:
        occupied*=cell<s.togo
    pinch=f.knob["crumple"]*pulse
    d=abs(v["d"]+.18*pinch*v["lane"][i]*np.sign(v["u"])+.05*crush*np.sin(18*v["u"]))
    dent=(cell==v["thumb"])*low*f.knob["dent"]
    hole=v["age"][cell]
    size=.22+.055*low-.12*dent
    cap=np.clip((size-d)*33,0,1)*occupied
    rim=(abs(d-.37+.06*dent)<.034+.024*boost)
    torn=rim*(.86*occupied+.58*(v["grain"][i]>.68))
    lay(rgb,i,c["nickel"],torn*(.54+.4*drive))
    lay(rgb,i,c["mint"],cap*(.53+.24*drive+.26*boost))
    lay(rgb,i,c["chalk"],(d<.084)*cap*(.4+.51*dent))
    # Kick stamps two corners across the packet. The other pair catch the hats.
    i=v["corner"]
    pair=((x[i]*y[i]>0)==bool((run//2)%2))
    stars=(pair & (z[i]>0))*(.27+.71*drive*max(0.,1-k/.86))
    lay(rgb,i,c["mint"],stars)
    lay(rgb,i,c["foil"],v["diag"]*(~pair)*min(1.,2*e.air)*drive)
    i=v["deep"]
    for shot in v["shots"]:
        age,j=shot
        shot[0]+=b
        track=((x[i]>0)==(j in (1,2))) & ((y[i]>0)==(j<2))
        trail=z[i]-.84+1.5*age
        lay(rgb,i,c["mint"],track*np.clip(1.4-abs(trail)/.34,0,1)*(.6+.4*drive))
    v["shots"]=[p for p in v["shots"] if p[0]<1.45]
    if boost:
        pleat=abs(np.sin((4+2*v["reverse"])*z[i]+1.7*fold+.25*x[i]))
        lay(rgb,i,c["mint"],(pleat<.48)*boost*.78)
    rgb*=s.light*(.2+.8*min(1.,max(0.,s.togo/8)))
    i=v["sheet"]
    # The silver pocket turns inside out. Black centre survives the strike.
    edge=abs(d-.09-.5*hole)
    pop=(edge<.135)*(hole<.95)
    lay(rgb,i,c["chalk"],pop*(1-.58*hole)*s.hero_light)
    if crush:
        if v["reverse"]:
            hinge=abs(v["u"]-.43*np.where(side<2,1,-1)*np.cos(1.5*fold))
            lay(rgb,i,c["mint"],(hinge<.42)*crush*s.hero_light)
            lay(rgb,i,c["foil"],(hinge<.13)*crush*s.hero_light)
        else:
            lay(rgb,i,c["foil"],(d<.12+.10*crush)*crush*s.hero_light)
    rgb*=min(1.,3.2*f.energy+.14)
