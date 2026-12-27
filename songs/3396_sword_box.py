"""Claptone's sword box. Silver blades slide through an oxblood cabinet,
one on each vocal attack. The gold catches close in pairs on the kick.
At the drop every sword is pulled free together. The doors fold back,
leaving a gold mask with two black eye slits. It winks on the voice.
Next time the blades come out crossed and the mask bows to the crowd."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Kill Me (Claptone Remix)", "artist": "Riva Starr, Rssll", "bpm": 120., "seconds": 370}
SWATCHES = {"gold": "#ffbb12", "leaf": "#fff28a", "wine": "#aa001f",
            "steel": "#3badd2", "edge": "#c5f7ff"}
KNOBS = {"blade": Knob(1,.52,1.28), "brow": Knob(1,.55,1.38)}
PADS = {"withdraw": Pad("fire","steel"), "wink": Pad("hold","gold")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T.astype(np.float32)
    p=np.sort(abs(cube.xyz),axis=1)
    side=cube.rails & (abs(x)>.8)
    front=(z>.8) & ~side
    # Four front scabbards and four side slots, grouped by the direction
    # the blade enters. Consecutive stabs always change axis.
    bank=np.where(side,4+2*(x>0)+(y>0),np.where(cube.posts,(x>0)*2,1+2*(y>0)))
    along=np.where(side,z,np.where(cube.posts,y,x))
    sign=np.array([1,1,-1,-1,-1,1,1,-1],np.float32)
    i=np.flatnonzero(cube.edges & (side | front))
    return dict(score=Score(),voice=Hero("voice",275,730),x=x,y=y,z=z,
                slot=i,bank=bank[i],u=.5+.61*along[i]*sign[bank[i]],
                bevel=p[i,1]>1.26, trim=(p[:,1]>1.26) | cube.diagonals,
                post=np.flatnonzero(cube.posts & (z>0)), lintel=np.flatnonzero(front & cube.rails & (y>0)),
                foot=np.flatnonzero(front & cube.rails & (y<0)), side=np.flatnonzero(side),
                corner=np.flatnonzero(cube.corners & (z>0)),diag=cube.diagonals,
                target=np.zeros(8,np.float32),depth=np.zeros(8,np.float32),
                start=0,stage=0,t=0.,eye=1,note=9.,pitch=.4,stab=0,curtain=99.,
                mask=0.,kick=9.,clap=9.,bass=0.,next=0)


def add(rgb,i,c,a):
    j=np.flatnonzero(a>.012)
    rgb[i[j]]+=a[j,None].astype(np.float32)*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",275,730),start=0,stage=0,note=9.,stab=0,curtain=99.,
                 mask=0.,kick=9.,clap=9.,bass=0.,next=0)
        v["target"].fill(0)
        v["depth"].fill(0)
    h=v["voice"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    if s.drop or f.pad["withdraw"].pressed:
        v.update(start=e.beats,curtain=0.,mask=1.,stage=v["stage"]+1)
        v["target"].fill(0)
        v["depth"].fill(1.)
    else:
        v["curtain"]+=b
    age=v["curtain"]
    n=e.beats-v["start"]
    act=(s.scene+max(0,v["stage"]-1))%4
    flip=n//8%2
    reveal=np.clip((12-age)/4,0,1)
    go=max(s.drive,reveal)
    target=max(reveal,s.storm if s.drops and s.calm<4 else 0.)
    v["mask"]+=(target-v["mask"])*(1-np.exp(-b/1.42))
    mask=v["mask"]*min(1.,max(0.,s.togo/16))
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.19))
    bass=v["bass"]
    v["note"]+=b
    attack=h.note or (h.on and v["note"]>.34 and abs(v["pitch"]-h.pitch)>.21)
    if attack:
        v.update(note=0.,pitch=h.pitch,eye=-v["eye"])
    call=max(np.exp(-v["note"]/.43),.65*h.level)
    # The blade through the top leaves through the bottom. As the final
    # bar approaches, every slot is occupied and no sword can turn.
    blades=v["target"]
    if age>3:
        if attack or (e.beat and n%4==0 and go>.35):
            order=(0,3,6,2,1,5,0,7,2,4) if not flip else (3,2,4,1,0,7,3,6,0,5)
            k=order[v["next"]%len(order)]
            v["next"]+=1
            v["stab"]=k
            if s.togo>16:
                blades*=.47 if mask>.48 else .67
            blades[k]=.72+.27*h.pitch
        if s.togo<16:
            blades[:min(8,1+int(max(0.,16-s.togo)//2))]=.99
        if s.calm>5 and s.togo>16:
            blades*=np.exp(-b/3)
        v["depth"]+=(blades-v["depth"])*(1-np.exp(-b/.18))
    else:
        v["depth"][:]=max(0.,1-(age/.83)**2)
    # Burgundy doors with narrow gold beading. The hinge travels from
    # centre to edge. A snare turns the cabinet and shows the side panels.
    i=v["post"]
    y,x=v["y"][i],v["x"][i]
    wave=.13*np.sin(.78*t+x*1.5)
    # One door at a time is turned edge-on. Across the long intro the
    # moving hinge shifts from the left stile to the right and then both.
    hinge=(x>0)==bool(flip)
    fold=.27+.17*np.cos(np.pi*t/4)
    slit=.24+.45*mask-.11*bass+hinge*fold*(1-mask)
    if act==1:
        wave+=.29*x*(1-mask)
    if act==2:
        slit+=.16*(1-mask)
    open_up=abs(y+wave)>slit
    add(rgb,i,c["wine"],open_up*(.52+.34*go)*(1-.74*mask))
    add(rgb,i,c["gold"],v["trim"][i]*open_up*(.53+.24*go)*(1-mask))
    i=v["side"]
    z=v["z"][i]
    lean=np.sin(t*np.pi/8)*v["x"][i]
    door=abs(z-.41*lean)<.11+.15*bass+.13*reveal
    add(rgb,i,c["wine"],door*(.41+.5*go))
    add(rgb,i,c["gold"],door*v["trim"][i]*(.58+.22*bass))
    a=v["clap"]
    sweep=abs(z-(.8-2.06*a)*np.sign(v["x"][i])*(1-2*flip))
    add(rgb,i,c["steel"],(sweep<.24)*max(0.,1-a)*go)
    add(rgb,i,c["edge"],(sweep<.08)*max(0.,1-a)*go)
    # The two heavy locks slap together on the front sill. The bass
    # separates the ruby and its gold setting between kicks.
    i=v["foot"]
    d=abs(v["x"][i])
    k=v["kick"]
    lock=abs(d-.73*min(1.,k*1.48)**.65)
    add(rgb,i,c["gold"],(lock<.205)*max(0.,1-k)*go)
    jewel=abs(d-.22-.35*bass)
    add(rgb,i,c["wine"],(jewel<.16)*(.52+.47*go))
    add(rgb,i,c["leaf"],(abs(jewel-.15)<.036)*(.42+.42*go))
    # Silver on just one stringer until a blade rings free. The last
    # glint runs back to the hilt on all eight at the drop.
    i,bank=v["slot"],v["bank"]
    u=v["u"]
    if act in (1,3):
        u=np.where(bank%2==0,1-u,u)
    depth=v["depth"][bank]*f.knob["blade"]
    cut=depth-u
    inside=(cut>0) & (depth>.035)
    silver=(.49+.29*go)*(1-.62*mask if age>1 else 1.)
    add(rgb,i,c["steel"],inside*v["bevel"]*silver)
    glint=inside & (cut<.135+.055*call)
    rgb[i[glint]]*=.26
    add(rgb,i,c["edge"],glint*(.43+.62*(bank==v["stab"])+.36*reveal))
    if age<1.2:
        add(rgb,i,c["steel"],(abs(u-(1-age))<.17)*(.98-.63*age))
    # Gold mask. Its brows meet over the bridge, a pair of pointed
    # cheeks open around the pitch of the voice. The dark eye closes
    # to a thread and a pale lid appears on the last fraction of a wink.
    i=v["lintel"]
    d=abs(v["x"][i])
    bridge=abs(d-.18-.29*mask)
    add(rgb,i,c["wine"],(d>.43+.19*np.sin(.78*t))*(1-mask)*.61)
    brow=((bridge<.29*f.knob["brow"]) | (d<.10))
    add(rgb,i,c["gold"],brow*(.06+.89*mask+.14*reveal))
    add(rgb,i,c["leaf"],(abs(bridge-.21)<.051)*call*mask)
    i=v["corner"]
    upper=v["y"][i]>0
    catch=((v["x"][i]>0)==bool(flip)) ^ upper
    add(rgb,i,c["wine"],(~v["diag"][i])*(catch | (k<.43))*(.35+.45*go)*(1-.74*mask))
    add(rgb,i,c["gold"],v["diag"][i]*(upper | (k<.48))*(.46+.48*mask))
    add(rgb,i,c["leaf"],upper*(~v["diag"][i])*mask*(.46+.53*call))
    rgb*=s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    i=v["post"]
    tilt=.15*x*np.sin(.63*t) if act%2 else 0.
    bow=.31*np.sin(.78*t) if act in (1,2) else .09*np.sin(t*.78)
    height=.36-.26*v["pitch"]+tilt+bow
    off=y-height
    wink=max(float(f.pad["wink"].held),max(0.,1-abs(v["note"]-.14)*3.8))
    lid=.18+.09*h.level-.172*wink*(x*v["eye"]>0)
    cheek=(off>-.42-.22*bass) & (off<.52)
    eye=abs(off)<lid
    gilt=cheek & ~eye
    rgb[i[eye]]*=1-.96*mask
    power=max(mask,.26*call)*s.hero_light
    add(rgb,i,c["gold"],gilt*power*(.84+.27*reveal))
    add(rgb,i,c["leaf"],(abs(off-lid)<.08)*max(mask,call)*s.hero_light)
    rgb*=min(1.,.13+3.5*f.energy)
