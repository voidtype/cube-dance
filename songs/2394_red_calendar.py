"""Twenty-four little fir card doors surround the red face. One turns back each bar
and a sax note puts a gold tongue in a red window at the height of the note.
The big doors fly apart on the drop. Candlelight escapes up both jambs, then
through the side walls, then from four corners towards the centre. The kick
works the foot bolts, claps fold the lintel and bass swings the loose flaps."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Man With The Red Face - JFK Club Mix", "artist": "Mark Knight/Funkagenda", "bpm": 127.0, "seconds": 431}
SWATCHES = {"card": "#00ac61", "velvet": "#b40011", "face": "#ff1305", "wax": "#ffac16", "wick": "#fff1a2"}
KNOBS = {"hinge": Knob(1,.45,1.4), "breath": Knob(1,.5,1.65)}
PADS = {"unwrap": Pad("fire","wax"), "duet": Pad("toggle","face")}


def setup(cube):
    a = Place(cube)
    # Unfold the frame into three sets of four strips, matched door for door.
    edge = np.concatenate(cube.paths)
    pos = np.concatenate([np.linspace(0,.99999,len(i),dtype=np.float32) for i in cube.paths])
    x,y,z = a.x[edge],a.y[edge],a.z[edge]
    along = np.abs(z)<np.minimum(abs(x),abs(y))
    wall = np.where(along,1,np.where(z>0,0,2))
    row = np.where(cube.posts[edge], (x>0).astype(int), 2+(y>0).astype(int))
    # Omit rear strips, which the folded card conceals throughout.
    edge,pos,wall,row = (q[wall<2] for q in (edge,pos,wall,row))
    leaf = (pos*6).astype(int)
    local = pos*6-leaf
    day = (row*6+leaf)
    return dict(hero=Hero("lead",280,880),score=Score(),i=edge,u=pos,wall=wall,row=row,
                day=day,leaf=leaf,fold=np.where(day%2,local,1-local).astype(np.float32),
                right=a.x[a.corner]>0, order=cube.rng.permutation(24), corner=np.flatnonzero(a.corner),
                front=a.z[a.corner]>0,upper=a.y[a.corner]>0,lace=cube.diagonals[a.corner],
                t=0.,beat=0,kick=9.,snap=9.,note=9.,pitch=.4,side=0,throw=99.,bass=0.,tongues=np.zeros(12))


def ink(rgb,i,c,m):
    j=np.flatnonzero(m>.009)
    light=m[j].astype(np.float32)
    idx=i[j]
    for chan in range(3):
        rgb[idx,chan]+=c[chan]*light


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",280,880),kick=9.,snap=9.,note=9.,throw=99.,beat=0,bass=0.)
        v["tongues"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    if s.drop:
        v["beat"]=e.beats
    n=e.beats-v["beat"]
    v["throw"]=0. if s.drop or f.pad["unwrap"].pressed else v["throw"]+b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.15))
    v["note"]+=b
    v["tongues"]*=np.exp(-b/.70)
    act=(s.scene+s.drops)%4
    flare=max(0.,min(1.,(10-v["throw"])/2))
    go=max(s.drive,flare)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["note"]>.24):
        v.update(note=0.,pitch=h.pitch,side=1-v["side"])
    key=int(np.clip(v["pitch"]*6,0,5))
    if v["note"]<.16 or h.on:
        v["tongues"][key+6*v["side"]]=max(.7*h.level,1-v["note"]*.55)
        if f.pad["duet"].active or flare or act==3:
            v["tongues"][5-key+6*(1-v["side"])]=max(.6*h.level,.94-v["note"]*.55)

    i,u,d,w,r,j,g=(v[k] for k in ("i","u","day","wall","row","leaf","fold"))
    front=w==0
    # The old windows keep their candle, but the last few are slowly folded shut.
    age=((n//4-v["order"])%24)[d]
    number=2+int(4*go)+2*(n//16%2)
    kept=(age<number)&front
    # A brass crease down the paper, then the moving cut edge, then the dark cutout.
    strike=np.minimum(1.,v["kick"]*1.45)
    clap=np.minimum(1.,v["snap"]*1.7)
    swing=(.15+.43*v["bass"]+.13*np.cos(v["t"]*1.57+np.arange(6,dtype=np.float32))[j]) * go
    bolt=(r==2)&((w==0)|(u>.48))&(abs(abs(u-.5)-.45*strike)<.145)
    slit=(r==3)&((w==0)|(u>.48))&(abs(np.where(n//8%2,u,1-u)-clap)<.21)
    # Stripes of green card alternate with red lining. Each act changes the folds.
    choice=((j+(r if act%2 else 0)+n//(1 if act==2 else 2))%2)==0
    if act==1:
        choice=abs(j-2.5)<(1+n%4)
    elif act==3:
        choice=(j+r+n//2)%3!=0
    panel=front | ((w==1)&(u>.44))
    warmth=.62+.19*np.sin(v["t"]*1.4+np.arange(24,dtype=np.float32))
    aperture=np.where(kept,warmth[age],swing*choice*panel)
    aperture=np.maximum(aperture,go*np.maximum(bolt*(1-strike*.46),slit*(1-clap*.55)))
    # A double door parts from the centre, a second pair from the hinges,
    # then the two fronts meet. Each leaves independent little windows alight.
    run=v["throw"]
    dist=abs(u-.5)*2
    if s.drops%3==2:
        dist=np.where(w==1,1-u,1-dist)
    elif s.drops%3==0:
        dist=abs(dist-.5)*2
    release=(dist+.40*w)<(.2+run*1.3)
    wide=flare*release
    aperture=np.maximum(aperture,wide*(.64+.09*e.thump))
    aperture=np.minimum(.94,aperture*f.knob["hinge"])
    window=(g<aperture)&(g>.07)
    crease=(g>.82)&(g<.95)&panel&((r<2)|choice)
    hole=(abs(g-.36)<.085)&((d+n//8)%3==0)
    ink(rgb,i,c["card"],crease*(.48+.42*go)*(1-.82*flare))
    ink(rgb,i,c["velvet"],window*(~hole)*(.42+.48*go))
    ink(rgb,i,c["wax"],window*(~hole)*np.maximum(kept*(.82-.055*age),wide*.88))
    ink(rgb,i,c["face"],window*(r<2)*(.3+.7*v["bass"])*go)
    ink(rgb,i,c["wax"],bolt*go*(.42+.58*e.thump))
    ink(rgb,i,c["wick"],slit*go*(1-clap)**.7)
    # The folded stars in the corner lacing tilt up on the clap.
    lid=np.where(v["upper"],e.crack,e.thump)**.65
    star=v["front"] & (v["lace"]==(n//8%2==0)) & ((v["right"]^v["upper"])==(n//2%2==0))
    ink(rgb,v["corner"],c["card"],star*(.24+.6*go)*(1-flare))
    ink(rgb,v["corner"],c["wax"],v["front"]*np.maximum(lid*go*.60*star,flare*.82))
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.26*h.shine)
    # A red mask with one pale slit, held until the sax lets go.
    horn=v["tongues"][d%12]*front*(r<2)*f.knob["breath"]*s.hero_light
    # In the second unveiling the red lining peels off in two solid pieces.
    if flare:
        peel=abs(abs(u-.5)-.46*abs(np.sin(run*(.78 if s.drops%2 else 1.57))))
        band=front*(r<2 if s.drops%2 else r>=2)*(peel<.16)
        rgb[i[band]]=c["face"]*flare*s.hero_light
    mask=i[horn>.35]
    rgb[mask]*=.12
    ink(rgb,i,c["face"],horn*1.45)
    ink(rgb,i,c["wick"],horn*(abs(g-.51)<.21)*1.25)
    rgb*=min(1.,.12+3*f.energy)
