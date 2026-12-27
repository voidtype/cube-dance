"""Auralphase. Two giant centipedes walk on opposite surfaces of the truss.
Each copper foot stays planted while the knee swings past it. The upper
animal gains a fraction of a step each beat. Notes make the feelers on
the front posts touch and recoil. In the long break, feet tuck in pairs
until just the feelers are left. The drop reverses both tides of legs,
in perfect register, then the stride splits front to back."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Auralphase - Cid Inc vs. Darin Epsilon Remix",
        "artist":"Robert Babicz, Cid Inc., Darin Epsilon", "bpm":123.0, "seconds":437}
SWATCHES = {"copper":"#ff5207", "rust":"#b42a01", "oil":"#008898",
            "sensor":"#27ffe6", "joint":"#ffda9c"}
KNOBS = {"stride":Knob(1.,.2,1.6), "slip":Knob(1.,-1.5,2.)}
PADS = {"lock":Pad("hold","joint"), "turn":Pad("toggle","sensor")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    rail = np.flatnonzero(cube.rails)
    p = np.flatnonzero(cube.posts)
    q = np.flatnonzero(cube.corners)
    # Give the two animals identical foot numbers along corresponding rails.
    # Each truss rod is a different part of the same bent leg.
    a,b = x[rail],z[rail]
    u = np.where(abs(a)<abs(b),np.where(b>0,1+a,5-a),np.where(a>0,3-b,7+b))
    outside = np.maximum(abs(a),abs(b))
    high = abs(y[rail])>.91
    row = np.where(high & (outside>.91),0,np.where(high,1,2))
    upper = y[rail]>0
    depth = np.where(b>.72,1.,np.where(b<-.72,.0,.63)).astype(np.float32)
    legs = []
    for m in (7,9,6,8):
        step = (u%2-.17)*m/1.66
        cell = np.floor(step).astype(int)
        leg = np.clip(cell,0,m-1)+(u//2).astype(int)*m
        legs.append((leg+upper*(4*m),step-cell-.5,np.arange(4*m),m))
    return dict(score=Score(),hero=Hero("lead",325,1340), rail=rail, posts=p,
                ends=q, front=z[p]>0, side=np.sign(x[p]), y=y[p], row=row,
                legs=legs, depth=depth, upper=upper, u=u, diag=cube.diagonals[q],
                up=y[q]>0,left=x[q]<0,near=z[q]>0, t=0.,phase=0.,drift=0.,
                step=8.,snap=9.,note=9.,pitch=.5,hand=1,base=0,head=1,fold=0.)


def put(rgb,i,colour,power):
    j = np.flatnonzero(power>.012)
    rgb[i[j]] += colour*power[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,1340),phase=0.,drift=0.,t=0.,base=0,
                 step=8.,snap=9.,note=9.,fold=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats,phase=0.,drift=0.,fold=0.)
    n=e.beats-v["base"]
    act=s.scene%4
    flip=n//8%2
    split=n//16%2
    v["t"]+=b
    t=v["t"]
    v["step"]=0. if e.kick or s.drop else v["step"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"]*=-1
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.27):
        v.update(note=0.,pitch=h.pitch,head=-v["head"])
    note=max(h.level*.62,np.exp(-v["note"]/.36))
    lock = s.since<16 or f.pad["lock"].held
    big = max(0.,min(1.,(12-s.since)*.5))
    go = max(big,s.drive)
    v["fold"] += (float(s.calm>4)-v["fold"])*(1-np.exp(-b/3))
    rest=v["fold"]
    direction=(-1 if bool(s.drops)^f.pad["turn"].active else 1)
    # The sub advances the wave in short steps. Slip is measured in cycles.
    v["phase"]+=direction*b*(.072+go*(.16+.17*e.rumble+.27*e.thump))
    v["drift"]+=b*(.018+.049*e.rumble)*f.knob["slip"]*(-1 if split else 1)
    if lock:
        v["drift"]=0.
    i,u,top,row = v["rail"],v["u"],v["upper"],v["row"]
    idx,local,j,m=v["legs"][act]
    tilt = (1 if flip else -1)*.22
    phase = (j if not split else np.minimum(j,4*m-j))*(.16 if act<2 else .24)
    low = phase-v["phase"]
    high = low if lock else low+v["drift"]+tilt
    if act==3 and not lock:
        high = phase+v["phase"]+v["drift"]
    cycle = np.concatenate((low,high))*6.283185
    lift = .5+.5*np.cos(cycle)
    swing = np.sin(cycle)*.29*f.knob["stride"]
    # Toe rolls forward only on the return stroke, knee leads, hip stays put.
    shift = np.where(row==0,swing[idx]*np.maximum(0.,2*lift[idx]-1),
                     np.where(row==1,swing[idx],-.38*swing[idx]))
    step = v["step"]
    k = max(0.,1-step*2.25)
    stance = 1-lift[idx]*(1-.68*k)
    planted = (row!=0) | (stance>.42)
    width = .078+.086*stance+.03*go+.082*big
    mark = (abs(local-shift)<width) & planted
    # In the break lose one foot, then a pair, from every four.
    pair = ((idx%m)//2%2)==flip
    active = (rest<.55) | (pair & (row!=0))
    seen = v["depth"]*(.42+.52*go+.24*big)*(1-.36*rest)
    if not s.drops and s.opened<16:
        seen = seen*np.where(top,.06 if s.opened<8 else .48,1.)
    # A moving rest in each group of feet shows which way the tide is going.
    spaces = (lift[idx] < .81) | (big>.15) | ((row==0)&(k>.55))
    leg = mark*active*seen*spaces
    put(rgb,i,c["copper"],leg*(.49+.52*stance+.19*k))
    put(rgb,i,c["joint"],leg*(row==0)*(.16+.75*k))
    put(rgb,i,c["oil"],(abs(local+.27)<.095)*(row==2)*seen*(.44+.65*e.rumble)*(1-rest))
    # A clap combs through the legs, front first. Hats pick out the lifted toes.
    d = u-1
    if v["snap"]<1.2:
        gap = (abs(d-8*np.rint(d/8)) if not split else (d*v["hand"]+1)%4)
        cut = abs(gap-3.55*v["snap"])<.34
        put(rgb,i,c["sensor"],cut*(top==bool(v["hand"]>0) if not lock else 1)*seen)
    hat=max(0.,1-5*abs(f.audio.beat-.5))*min(1.,e.air*3.4)
    put(rgb,i,c["joint"],(row==0)*(stance<.42)*(abs(local)<.17)*hat*seen)

    # The feet clench the corner braces. At impact both ranks bite together.
    i = v["ends"]
    choose = (v["left"] == (n%2==0)) ^ (v["up"] & (not lock))
    power = np.where(v["near"],1.,.06*big)*go
    put(rgb,i,c["copper"],(choose|lock)*power*(.36+.44*k+.36*big))
    put(rgb,i,c["sensor"],(~choose)*v["diag"]*power*(.02+.88*e.crack))
    rgb*=s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.19*note)

    # Segmented antennae bend in towards a shared pitch. On the call one
    # grows from below, the answer descends on the opposite post.
    i,y,front=v["posts"],v["y"],v["front"]
    side=v["side"]*v["head"]
    target=(v["pitch"]-.5)*.98+.13*np.sin(.65*t)
    reach=.16+.59*note+.18*e.rumble+.32*big
    end=side*(y-target)
    tip=end+np.where(side>0,1.,.82)*(1-reach)
    fingers=(tip<.05)&(np.cos(tip*22) > -.24)
    reply=abs(end-(.78-.47*e.rumble))<.097+.15*k
    weight=np.where(front,1.,.05*go)*s.hero_light
    put(rgb,i,c["oil"],fingers*weight*(.85+.48*note))
    put(rgb,i,c["rust"],reply*weight*(.46+.83*go))
    put(rgb,i,c["sensor"],(abs(tip)<.11+.11*note)*weight*(.62+.49*note))
    put(rgb,i,c["joint"],(abs(tip)<.07)*weight*note)
    rgb*=.18+.82*min(1.,f.energy*3.2)
