"""A small house spirit does the washing up while everyone sleeps. Below a china
shelf a blue pilot burns. Piano attacks send a tawny hand to the next cup,
straightening it with a wipe. The voice catches in the glaze. In the choruses
the cupboard opens on a second service. A saucer of cream is waiting at the
foot of the last post. The little washer leaves a copper coin and slips away."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"How I Made My Millions - Remastered", "artist":"Radiohead", "bpm":176.84, "seconds":187}
SWATCHES = {"pilot":"#2752fa", "china":"#5fc7ef", "tawny":"#ff920f",
            "cream":"#ffebbe", "coin":"#ff520a"}
KNOBS = {"tilt":Knob(1.,0.,1.9), "cloth":Knob(1.,.45,1.8)}
PADS = {"polish":Pad("fire","tawny"), "cream":Pad("hold","cream")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    i=np.flatnonzero(z>.78)
    a,b=x[i],y[i]
    # Shelf coordinates, starting at the bottom left and going up. Four
    # cup positions on each side, with handles on the outside rail.
    u=np.where(abs(b)>abs(a),np.where(b>0,3+a,7-a),np.where(a<0,1+b,5-b))*2
    cell=np.floor(u).astype(int)%16
    outside=np.maximum(abs(a),abs(b))>.916
    skew=(g.lane[i].astype(np.float32)-.5)*np.where(cell%2,.54,-.54)
    sides=np.flatnonzero(cube.rails & (abs(x)>.79) & (abs(z)<.78))
    floor=np.flatnonzero((y<-.78)&(z>.74))
    return dict(hero=Hero("stab",175,840), song=Hero("voice",410,920), score=Score(fade=False),
                face=i,u=u,cell=cell,skew=skew,outside=outside,
                floor=floor,base=x[floor],sides=sides,z=z[sides],left=x[sides]<0,high=y[sides]>0,
                saucer=g.gaps[i,5].astype(np.float32)*2, lace=cube.diagonals[i],
                clean=np.zeros(16,np.float32), clock=0.,hand=.5,goal=.5,wait=2.,spot=0,
                lid=0.,chord=0.,sigh=0.,fall=0.,polish=0.,end=0.,outro=None,start=0,hum=.5)


def dab(rgb,i,c,a):
    j=np.flatnonzero(a>.004)
    rgb[i[j]]+=a[j,None]*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",175,840),song=Hero("voice",410,920),hand=.5,goal=.5,
                 wait=2.,spot=0,lid=0.,chord=0.,sigh=0.,end=0.,outro=None,start=0,polish=0.)
        v["clean"].fill(0)
    h,voice=v["hero"],v["song"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    voice.hear(f.audio,e,f.dt,s.span)
    v["clock"]+=b
    t=v["clock"]
    if s.drop:
        v["start"]=e.beats
    scene=(e.beats-v["start"])//16
    v["wait"]+=b
    v["polish"]=1. if f.pad["polish"].pressed else v["polish"]*np.exp(-b/3)
    v["chord"]*=np.exp(-b/1.6)
    v["sigh"]*=np.exp(-b/2.1)
    if voice.note:
        v["sigh"]=1.
    v["hum"]+=(voice.pitch-v["hum"])*(1-np.exp(-b/.65))
    # The piano has a long decay. The hand moves once per chord, while
    # little notes within a chord only glint off the rim.
    if h.note or e.snap or e.kick or f.pad["polish"].pressed:
        v["chord"]=1.
        if v["wait"]>1.48 or f.pad["polish"].pressed:
            v["spot"]=(v["spot"]+1)%16
            v["goal"]+=1.
            v["wait"]=0.
    v["hand"]+=(v["goal"]-v["hand"])*(1-np.exp(-b/.44))
    v["clean"]*=np.exp(-b/21)
    v["clean"][v["spot"]]=min(1.,.15+v["wait"])
    v["fall"]+=b*(.054+.096*e.rumble+.042*e.thump)
    chorus=bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    wide=max(float(chorus), min(1.,max(0.,(12-s.since)/3.)))
    v["lid"]+=(wide-v["lid"])*(1-np.exp(-b/(.76 if wide else 3.)))
    lid=v["lid"]
    if f.track and f.track.phrase and f.track.phrase.kind=="outro":
        v["outro"]=f.track.phrase.time
    if v["outro"] is not None and f.track and f.track.duration:
        v["end"]=np.clip(((f.track.elapsed or 0)-v["outro"])/max(.01,f.track.duration-v["outro"]),0.,1.)
    end=v["end"]
    # Walk to the saucer by the shorter route.
    home=min(1.,end*2.3)
    hand=v["hand"]+.095*np.sin(t*1.5)+.13*e.crack
    hand+=((12-hand+8)%16-8)*home
    i,u,cell=v["face"],v["u"],v["cell"]
    clean=v["clean"][cell]
    order=(15-cell if s.drops%2==0 else cell)
    reveal=np.clip((s.since-.39*order)*1.9,0,1)*lid
    upright=np.maximum(clean,reveal)
    angle=v["skew"]*(1-upright)*f.knob["tilt"]
    pos=u-cell-.5+angle
    # Glazed bowls with a dark cut between body and handle.
    distance=abs(pos)
    bowl=np.clip((.248+.045*upright-distance)*24,0,1)
    handle=(pos>.30)&(pos<.429)&v["outside"]
    shelf=(cell//4==1)|(cell//4==3)
    rim=(distance<.22)&(distance>.135)&(~v["outside"])
    wash=.15+.17*clean+.14*lid+.11*s.drive
    dab(rgb,i,c["china"],(bowl+.75*handle)*shelf*wash)
    dab(rgb,i,c["cream"],rim*shelf*(.14+.4*clean+.21*lid))
    # A second row of copper rims rolls out across the front with the
    # opening door. When the piano returns high, unfold the other way.
    gilt=(distance<.31)&(distance>.18)&v["outside"]&shelf
    dab(rgb,i,c["tawny"],gilt*reveal*.78)
    hinge=v["lace"]&((cell<8)==bool((s.drops+scene)%2))
    dab(rgb,i,c["tawny"],hinge*lid*(.59+.17*h.level))
    # A singing note lights the glaze on one pair, chosen by pitch.
    pick=min(3,int(v["hum"]*4))
    pair=np.where(cell<8,cell%4,3-cell%4)==pick
    glint=max(.75*voice.level,v["sigh"])
    dab(rgb,i,c["cream"],pair*shelf*bowl*glint*.55)
    # Soapy water snakes down the two posts at different rates, lifting
    # a little on low notes. One side catches the other's last droplet.
    climb=np.where(cell<4,u,12-u)
    wave=(climb+v["fall"]+np.where(cell<4,.0,.55+.25*np.sin(.28*t))+angle)%1.46
    dab(rgb,i,c["tawny"],(wave>1.13)*(~shelf)*reveal*(.36+.2*voice.level))
    suds=np.clip((.72-wave)*3.4,0,1)*(~shelf)
    dab(rgb,i,c["pilot"],suds*(.38+.22*e.rumble+.18*lid))
    dab(rgb,i,c["china"],(wave<.18)*(~shelf)*(.32+.26*v["chord"]+.14*lid))
    # The doors swing apart, exposing the service running into the depth.
    j,z=v["sides"],v["z"]
    depth=.79-z
    open_side=v["left"]==bool(scene%2)
    row=abs((depth*2.45+.12*np.sin(t*.39))%1-.5)
    show=(depth<.33+.37*open_side+.83*lid+.14*e.thump)
    dab(rgb,j,c["pilot"],(row<.32)*show*(.32+.17*lid+.14*e.rumble))
    dab(rgb,j,c["tawny"],(row<.195)*show*(v["high"]==open_side)*(.13+.31*lid+.17*e.crack))
    # The pilot burns low and blue, reflected in the sink.
    j,x=v["floor"],v["base"]
    flame=abs(x+.58+.036*np.sin(1.3*t))
    dab(rgb,j,c["pilot"],np.clip((.24+.08*e.rumble-flame)*8,0,1)*.79)
    rgb*=(1-.77*end)*(.68+.32*min(1.,s.togo/7))*(.82+.26*lid)
    # The cloth warms everything behind it, a little pale thumb leads.
    behind=(hand-u+8)%16-8
    width=f.knob["cloth"]*(1+.7*v["polish"])
    wipe=np.clip(1.-abs(behind-.37*width)/(1.17*width),0,1)
    thumb=np.clip((.27+.085*h.level-abs(behind))*7,0,1)
    gone=min(1.,max(0.,(end-.47)*3.5))
    dab(rgb,i,c["tawny"],wipe*(.8+.18*v["chord"])*(1-gone))
    dab(rgb,i,c["cream"],thumb*(.37+.27*v["chord"])*(1-gone))
    cream=max(min(1.,end*4),float(f.pad["cream"].held))
    if cream:
        r=v["saucer"]
        dab(rgb,i,c["cream"],((r>.18)&(r<.49))*cream*(.91-.83*gone))
        dab(rgb,i,c["coin"],(r<.23)*(~v["lace"])*gone)
    rgb*=min(1.,.19+f.energy*3.4)*max(0.,min(1.,(1-end)*10))
