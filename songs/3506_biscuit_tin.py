"""REACHUPDONTSTOP. A chair, a box, three books and an upturned pan
teeter under the cupboard. The clap adds a layer. Four fingertips creep
along the shelf on each call, just shy of the royal blue tin. At the drop
the lid spins off, the tower falls the other way and butter biscuits rain
down the posts. The next avalanche bounces up from the floor instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "REACHUPDONTSTOP", "artist": "Baauer", "bpm": 127.96, "seconds": 240}
SWATCHES = {"tin": "#182bff", "gilt": "#ff9809", "butter": "#ffdb55",
            "pyjamas": "#ff3014", "tips": "#ffe5bc"}
KNOBS = {"wobble": Knob(1,0,1.8), "gravity": Knob(1,.55,1.7)}
PADS = {"reach": Pad("hold","tips"), "spill": Pad("fire","butter")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The shelf folds around both front corners, with room for the lid to
    # spin off down one side and a stack of books to fly down the other.
    a = np.where(cube.rails & (abs(z)<abs(x)),(2-z)*np.sign(x),x)
    layers = np.array([0,.4,.78,.94,1.12,1.31,1.54],np.float32)
    p = np.flatnonzero(cube.posts | cube.corners)
    hi = np.flatnonzero((y>.72)&~cube.posts)
    lo = np.flatnonzero((y<-.72)&~cube.posts)
    return dict(score=Score(),hero=Hero("voice",325,845),hi=hi,lo=lo,
                a=a[hi],road=a[lo],back=z[lo]<.04,
                rim=z[hi]>-.38,lip=y[hi]>.91,p=p,side=np.sign(x[p]),up=1+y[p],
                post=(x[p]>0).astype(int)+2*(z[p]<0),front=z[p]>0,
                layers=layers,grain=cube.rng.random(len(p)).astype(np.float32),
                t=0.,tap=9.,kick=9.,word=9.,pitch=.5,sway=0.,pile=0,
                clock=0.,spill=99.,turn=0,start=0,low=0.,hand=0.,claps=0,chorus=False)


def paint(rgb,i,col,m):
    j = np.flatnonzero(m>.008)
    rgb[i[j]] += m[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,tap=9.,kick=9.,word=9.,sway=0.,pile=0,clock=0.,spill=99.,
                 start=0,low=0.,turn=0,hand=0.,claps=0,chorus=False,hero=Hero("voice",325,845))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    # A heavy pickup can fool the ear. With phrases, wait for the actual chorus.
    tr = f.track
    tagged = tr is not None and tr.phrase is not None
    chorus = tagged and tr.phrase.kind=="chorus"
    land = (chorus and not v["chorus"] and f.energy>.12) or (
        s.drop and (not tagged or chorus or s.togo<.3) and v["spill"]>12)
    v["chorus"] = chorus
    if (land and v["spill"]>2) or f.pad["spill"].pressed:
        v.update(spill=0.,start=e.beats,turn=v["turn"]+1,pile=6,clock=0.)
        if land and tagged:
            v["turn"] = max(1,sum(p.kind=="chorus" and (not j or tr.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(tr.phrases) if p.time<=(tr.elapsed or 0)+.15*s.span))
    else:
        v["spill"] += b
    n,age = e.beats-v["start"], v["spill"]
    second = v["turn"]%2==0 and v["turn"]>0
    act = (n//32+v["turn"])%3
    t = v["t"]
    flood = max(0.,min(1.,(12-age)/4))
    go = max(s.drive,flood)
    rain = max(flood, go*(.97 if v["turn"] else 0.)*(s.togo>16))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    bass = v["low"]
    v["tap"] += b
    if e.snap:
        v["claps"] += 1
        v["tap"] = 0.
        if age>6 and (v["claps"]%2 or s.togo<16):
            v["pile"] = 1+v["pile"]%6 if s.togo>16 else min(6,v["pile"]+1)
    if age<6 and v["pile"]:
        v["pile"] = min(v["pile"],max(0,6-int(age*3)))
    v["kick"] = 0. if land or e.kick else v["kick"]+b
    if h.note:
        v.update(word=0.,pitch=h.pitch)
    else:
        v["word"] += b
    call = max(h.level,np.exp(-v["word"]/.39),float(f.pad["reach"].held))
    v["hand"] += (call-v["hand"])*(1-np.exp(-b/.11))
    v["sway"] += ((1-2*(v["claps"]%2))-v["sway"])*(1-np.exp(-b/.36))
    v["clock"] += b*f.knob["gravity"]*(.6+.34*go+.28*bass)
    way = -1 if second else 1
    tap,k = v["tap"],v["kick"]
    # A lopsided tower. Each new piece drops into place and compresses the rest.
    i,y,side = v["p"],v["up"],v["side"]
    front = v["front"]
    layers = v["layers"]
    size = v["pile"]
    wobble = f.knob["wobble"]*(.095*v["sway"]+.058*np.sin(t*2))
    squeeze = 1.+side*wobble-.14*e.thump
    bottom = y/squeeze+min(1.7,age**2*.24) if age<6 else y/squeeze
    j = np.clip(np.searchsorted(layers,bottom)-1,0,5)
    within = (bottom-layers[j])/(layers[j+1]-layers[j])
    primary = side==way
    high = np.where(primary,size,max(0,size-2))
    stack = (j<high)&(within>.08)&(within<.86)&front
    weight = (1-.98*rain)*np.where(primary,.87,.56)
    paint(rgb,i,c["tin"],stack*((j==0)|(j==1)|(j==4))*weight)
    paint(rgb,i,c["gilt"],stack*((j==2)|(j==5))*weight)
    paint(rgb,i,c["pyjamas"],stack*(j==3)*weight)
    # A small child in red reaches from the last book towards the lid.
    shoulder = np.minimum(1.84,layers[high]*squeeze+.17+.23*call)
    arm = y-shoulder
    paint(rgb,i,c["pyjamas"],(abs(arm)<.17)*front*(1-.98*rain)*.95)
    paint(rgb,i,c["tips"],(abs(arm-.23)<.083)*front*(.35+.54*call)*(1-.98*rain))
    if tap<1.1 and rain<.65:
        plank = 2.04-(2.1-layers[size])*min(1.,tap*1.83)**2
        paint(rgb,i,c["gilt"], (abs(y-plank)<.18)*front*max(0.,1-tap)*(.6+.35*go))
    # The lid rolls edge-on, showing an ellipse of blue between two gold rims.
    r,a = v["hi"],v["a"]
    reach = min(1.,max(0.,(28-s.togo)/23))
    centre = -.19*way+.15*np.sin(t*.56)
    width = .35+.12*bass
    if age<12:
        centre = -way*(.18+1.46*np.sin(age*1.42))
        width = .14+.65*abs(np.cos(age*3.3))
    elif rain>.3:
        centre = .6*np.sin(t*(.9 if act==1 else .43))
    d = abs(a-centre)
    rim = v["rim"]
    enamel = (d<width-.065)&rim
    gold = (abs(d-width)<.085)&rim
    paint(rgb,r,c["tin"],enamel*(.76+.22*e.thump))
    paint(rgb,r,c["gilt"],(gold | (enamel & v["lip"]))* (.42+.29*e.air))
    # Four unequal fingertips. The last fraction of the reach is held back until contact.
    dist = way*(a-centre)-width
    nearness = .06+.13*(1-reach)+.10*(1-v["hand"])+.07*(1-v["pitch"])
    if age<.6 or f.pad["reach"].held:
        nearness = -.1
    finger = (dist-nearness)*8.6
    touch = (finger>0)&(finger<4)&((finger%1)<.59)&rim
    paint(rgb,r,c["tips"],touch*(.49+.55*call)*s.hero_light)
    # The clap flings the stack opposite the lid and fans out flour.
    split = abs(a*way-(.26+tap*2.8))
    paint(rgb,r,c["pyjamas"],(split<.4)*rim*(~touch)*go*max(0.,1-tap))
    # Several streams leave the tin, accelerating separately. The returning
    # wave has a parabolic bounce. Bass changes the diameter, hats chip crumbs off.
    if rain>.04:
        rate = (1.16,1.39,1.04,1.23)
        lane = v["post"]
        tempo = np.array(rate,np.float32)
        phase = v["clock"]*tempo + np.array([0.,.41,.68,.13],np.float32)
        if n//8%2:
            phase[[0,1]] = phase[[1,0]]
        coord = y if not second else 2-y
        if n//16%2:
            coord = np.where(side<0,2-coord,coord)
        count = 4 if flood or act==1 else 3
        near = np.full_like(y,4.)
        for m in range(count):
            fraction = ((phase+m)/count)%1.
            centre_y = 2.25-2.64*fraction**2
            if act==2 and age>8:
                centre_y = .08+7.2*fraction*(1-fraction)
            near = np.minimum(near,abs(coord-centre_y[lane]))
        power = rain*np.where(front,.75,.24)
        radius = .09+.055*bass+.026*flood
        paint(rgb,i,c["gilt"], (near<radius)*power)
        paint(rgb,i,c["butter"], (near<radius*.63)*power*.56)
        paint(rgb,i,c["tips"], (near<radius*1.65)*(v["grain"]>.89)*power*e.air)
    # Biscuit halves ricochet from the two front feet on every kick.
    j,a = v["lo"],v["road"]
    roll = abs(abs(a)-abs(1.-k*2.28))
    force = np.where(v["back"],.035,1.)*(.33+.67*go)
    paint(rgb,j,c["butter"],(roll<.19)*force*max(0.,.96-k))
    paint(rgb,j,c["pyjamas"],(abs(roll-.28)<.078)*force*max(0.,1.23-k))
    wedges = abs(np.sin(a*5+v["sway"]+np.sin(t*1.4)))<.23+.27*bass
    paint(rgb,j,c["tin"],wedges*force*(.63+.37*bass))
    # Keep the highlights on the lacing from piling up as a round hits a corner.
    np.minimum(rgb, np.array([.87,.68,.94],np.float32), out=rgb)
    rgb *= (1. if age<1 else s.light)*(.24+.76*min(1.,max(0.,s.togo/8)))*min(1.,.17+3*f.energy)
