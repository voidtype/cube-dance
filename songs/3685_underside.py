"""A mushroom seen from underneath. Lime gills bunch and spread above you.
The voice pulls sticky beads down from them and the bass makes the stalks
corrugate. In the hush the beads hang still. At the drop the gills cascade
down both stalks, flinging the beads back up. The second cap grows upside down."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Mushrooms (Justin Martin Remix)", "artist": "Marshall Jefferson, Noosa Heads, Justin Martin", "bpm": 125.0, "seconds": 501}
SWATCHES = {"gill": "#aeff16", "sap": "#8222ff", "milk": "#d2ffcd", "bruise": "#4023ce"}
KNOBS = {"pleats": Knob(1.,.6,1.65), "stretch": Knob(1.,.55,1.55)}
PADS = {"bead": Pad("fire","milk"), "invert": Pad("toggle","gill")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    rings=[]
    for sign in (1,-1):
        i=np.flatnonzero(cube.rails & (sign*y>0))
        angle=np.arctan2(x[i],z[i])
        rings.append((i, angle, np.cos(angle), np.sin(3*angle), z[i]>.74, abs(y[i])>.88))
    p=np.flatnonzero(cube.posts)
    j=np.flatnonzero(cube.corners)
    return dict(score=Score(),hero=Hero("voice",290,920),rings=rings,p=p,y=y[p]*1.3,
                side=np.sign(x[p]),near=z[p]>0,inner=abs(x[p])<.88,
                joint=j,high=y[j]>0,right=x[j]>0,front=z[j]>0,cross=cube.diagonals[j],
                t=0.,twist=0.,kick=9.,snap=9.,sap=[],bass=0.,call=0,flip=1,turn=0,start=0)


def paint(rgb,i,col,w):
    j=np.flatnonzero(w>.008)
    rgb[i[j]]+=col*w[j,None]


def ribs(w,width):
    return np.clip(.5+24*(width-abs(w-np.rint(w))),0,1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,920),t=0.,twist=0.,kick=9.,snap=9.,sap=[],
                 bass=0.,call=0,flip=1,turn=0,start=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        v.update(t=0.,turn=s.drops,start=e.beats,sap=[])
        if f.track and f.track.phrase:
            v["turn"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span)
    v["t"]+=dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    if e.snap:
        v["flip"]*=-1
    age=s.since
    bloom=max(0.,min(1.,(10-age)*.5))
    go=max(s.drive,bloom)
    n=e.beats-v["start"]
    swap=n//8%2
    fork=n//16%2
    act=(s.scene+v["turn"])%4
    under=(v["turn"]==2 and s.storm>.5) ^ f.pad["invert"].active
    sign=-1 if under else 1
    t,k,q=v["t"],v["kick"],v["snap"]
    v["bass"]+=(min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.115))
    bass=v["bass"]
    v["twist"]+=dt*(.035+.18*go+.27*bass)*(-1 if swap else 1)
    twist=v["twist"]
    lift=min(1.,max(0.,s.togo/8))
    # Gills are radial slices. The clap squeezes them together on one
    # side and the spaces widen across the opposite half of the cap.
    for m,(i,a,ca,flute,near,outside) in enumerate(v["rings"]):
        cap=m==int(under)
        freq=(4.1,5.4,3.3,4.65)[act]*f.knob["pleats"]
        if cap:
            warp=.62*np.sin(a+.68*t)+.29*flute*np.sin(.85*t)
            fold=abs(a) if fork else a
            u=freq*fold+twist+warp+v["flip"]*e.crack*ca*.72
            width=.122+.045*bass+.043*bloom
            lines=ribs(u,width)
            shade=ribs(u+.39,.103)*~outside
            light=(.48+.27*go+.16*bloom)*np.where(near,1.,.08+.26*go*(ca>0)*outside)
            paint(rgb,i,c["gill"],lines*light)
            paint(rgb,i,c["sap"],shade*(.4+.26*go)*near)
            # A rip in the canopy opens outwards on the snare.
            gap=abs(abs(a)-2.8*q)
            paint(rgb,i,c["milk"],(gap<.29)*near*max(0.,.68-q)*go)
        else:
            # Root pads kicked away from one another, then drawn together.
            reach=min(1.,k*1.75)
            d=abs(a)-(.68*(1-reach) if fork else .68*reach)
            foot=np.clip((.21+.06*bass-abs(d))*20,0,1)*near
            paint(rgb,i,c["gill"],foot*max(0.,1.05-k)*go)
            u=2.4*a-.42*twist+.5*e.thump
            rows=ribs(u,.11+.10*bass)
            paint(rgb,i,c["bruise"],rows*(ca>.33)*(.25+.53*bass+.18*bloom)*(.21+.79*go))
            if bloom:
                paint(rgb,i,c["gill"],ribs(freq*a-twist,.14)*(ca>0)*bloom*.64)

    # The cap's folds run down the stalks, going from one long curl
    # to a pair spiralling against each other. Kick sends a bulge back up.
    i=v["p"]
    y=v["y"]*sign
    front=v["near"]
    side=v["side"]
    high=.5-.5*y
    bend=side*(.24*np.sin(t*.74)+.14*v["inner"])
    flow=high if act!=3 else abs(high-.5)
    w=flow*(2.35+.85*fork)+bend-twist*(side if swap else 1.)
    corr=ribs(w,.118+.060*bass)
    skin=(.26+.63*go)*np.where(front,1.,.09*go+.29*bloom*v["inner"])
    paint(rgb,i,c["sap"],corr*skin)
    bump=abs(high-(1.-1.35*k))
    paint(rgb,i,c["gill"],np.clip((.116-bump)*29,0,1)*skin*max(0.,1.-k*.86))
    if bloom or (s.storm>.6 and swap):
        dist=high if not fork else 2*abs(high-.5)
        ripple=ribs(dist*2.-t*.70+.11*v["inner"],.15+.07*bloom)
        paint(rgb,i,c["gill"],ripple*skin*max(.53*s.storm,bloom))
    # Clusters under the rim pop in pairs. Offbeat hats pick out the
    # crossed lace under each opening, alternating with the opposite root.
    j=v["joint"]
    up=v["high"]^under
    active=v["right"]==bool((n//2+swap)%2)
    sprout=v["front"] & (up | (active & (bloom>.1)))
    ink=np.where(v["front"],1.,.08)
    paint(rgb,j,c["sap"],sprout*(~v["cross"])*(active|fork|bool(bloom))*ink*(.39+.4*bass))
    hat=min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*4)
    paint(rgb,j,c["gill"],v["cross"]*(active^up)*ink*(.23+.54*hat+.19*bloom)*go)
    if bloom:
        paint(rgb,j,c["gill"],(up^active)*v["front"]*bloom*.58)
    rgb*=s.light*(.24+.76*lift)*(1-.17*h.shine)

    # A new syllable stretches a thin filament. It snaps free with a
    # little accelerating pearl. The first eight beats reverse gravity.
    if h.note or f.pad["bead"].pressed or s.drop:
        v["call"]+=1
        hand=(-1 if v["call"]%2 else 1)
        for direction in ((hand,-hand) if s.drop or f.pad["bead"].pressed else (hand,)):
            v["sap"].append([direction,0.,.29+.43*h.pitch, bool(bloom)])
        v["sap"]=v["sap"][-5:]
    bead=np.zeros_like(y)
    thread=np.zeros_like(y)
    for drop in v["sap"]:
        hand,a,length,back=drop
        drop[1]+=dt*(.49+.51*go)
        pos=min(.78,length*f.knob["stretch"])*(1-np.exp(-a*2.7))+max(0.,a-.88)**2
        u=1-high if back else high
        branch=front&(side==hand)
        tip=abs(u-pos)
        bead=np.maximum(bead,np.clip((.103+.029*h.level-tip)*26,0,1)*branch)
        thread=np.maximum(thread,branch*v["inner"]*(u<pos)*(u>max(0.,a-.83)*1.8))
    v["sap"]=[d for d in v["sap"] if d[1]<1.85]
    paint(rgb,i,c["sap"],thread*.64*s.hero_light)
    paint(rgb,i,c["milk"],bead*.82*s.hero_light)
    rgb*=min(.86,.16+3*f.energy)
    np.minimum(rgb,1.,out=rgb)
