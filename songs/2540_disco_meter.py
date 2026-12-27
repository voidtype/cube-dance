"""Feel My Needs, the coin meter with the cover off. Each sung syllable
sends a spinning coin along the front slot and down into the silver disc.
Its red mark skips ahead on contact. The kick works the violet ratchet,
the clap flings the change doors wide and the bass racks up the till.
At the drop the meter tips face-on like a disco record and pays out.
Then it splits into two counterturning reflections, then runs in reverse."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Feel My Needs - Purple Disco Machine Remix", "artist":"WEISS, Purple Disco Machine", "bpm":122.0, "seconds":230}
SWATCHES = {"motor":"#6000fa", "glass":"#cd16ff", "slot":"#ff008a",
            "index":"#ff1012", "disc":"#abd8ff", "coin":"#ffe4a2"}
KNOBS = {"torque":Knob(1,.35,1.8), "bounce":Knob(1,0,1.5)}
PADS = {"payout":Pad("fire","coin"), "brake":Pad("hold","index")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    front=(z>.74)&(cube.posts|cube.corners|(np.abs(x)<.78))
    turn=np.flatnonzero(front)
    # A continuous coordinate for the coin from the slot to the disc.
    chute=np.where(cube.posts,1.78-y,np.where(y>0,np.abs(x),9.))[turn]
    post=np.flatnonzero(cube.posts)
    top=np.flatnonzero(cube.rails & (y>0)&(np.abs(x)>.78))
    till=np.flatnonzero((cube.rails|cube.corners)&(y<0)&(z>-.75))
    floor=np.where(np.abs(x)<.78,x,np.sign(x)*(1.87-z))[till]
    return dict(score=Score(),hero=Hero("voice",300,1250),
                turn=turn,angle=(np.arctan2(y[turn],x[turn])/(2*np.pi)).astype(np.float32),
                outer=(z[turn]>.9),chute=chute,side=np.sign(x[turn]),
                post=post,up=y[post],fore=(z[post]>0),
                theta=(np.arctan2(z[post],x[post])/(2*np.pi)).astype(np.float32),
                top=top,door=z[top],hand=np.sign(x[top]),till=till,floor=floor,
                center=np.flatnonzero(front&(y>.74)),x=x,
                coins=[],speed=0.,turns=0.,clink=0.,charge=.5,angle_up=0.,
                kick=9.,clap=9.,pay=99.,note=9.,pitch=.5,way=1,start=0,drop=0)


def add(rgb,i,tone,a):
    j=np.flatnonzero(a>.01)
    rgb[i[j]]+=tone*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,1250),coins=[],speed=0.,turns=0.,clink=0.,
                 charge=.5,angle_up=0.,kick=9.,clap=9.,pay=99.,
                 note=9.,pitch=.5,way=1,start=0,drop=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("kick","clap","pay","note"):
        v[key]+=b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,turns=.125,clink=1.)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["drop"]=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                          for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.05)
    block=e.beats-v["start"]
    swap=(block//8)%2
    scene=(s.scene+v["drop"])%3
    call=h.note or (h.on and v["note"]>.32 and abs(h.pitch-v["pitch"])>.19)
    if call:
        v["way"]=-v["way"]
        v.update(note=0.,pitch=h.pitch)
        v["coins"].append([0.,v["way"],h.pitch,False])
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v["clap"]=0.
    if s.drop or f.pad["payout"].pressed:
        v["pay"]=0.
        v["coins"]=[]
        v["charge"]=1.
        for j in range(4):
            v["coins"].extend([[-j*.47,sign,.78,True] for sign in (-1,1)])
    v["coins"]=[q for q in v["coins"] if q[0]<1.36][-12:]
    v["clink"]*=np.exp(-b/.36)
    for q in v["coins"]:
        if q[0]<.85<=q[0]+b:
            v["clink"]=1.
            v["charge"]=min(1.,v["charge"]+.24)
        q[0]+=b
    k,clap=v["kick"],v["clap"]
    age=v["pay"]
    hit=np.exp(-k/.37)
    accent=np.exp(-v["note"]/.43)
    opening=max(0.,min(1.,(10-age)/2))
    drive=max(s.drive,opening)
    empty=max(0.,1.-s.togo/12)
    v["charge"]=max(.09,v["charge"]-b*(.044+.24*empty))
    charge=v["charge"]*(1-empty)
    # The marked wheel normally turns edge-on. During the chorus it
    # flips up on its spindle for two bars and rocks back onto its edge.
    up=max(opening,float(s.storm>.64 and swap==0 and v["drop"]>0))
    v["angle_up"]+=(up-v["angle_up"])*(1-np.exp(-b/(.26 if up else .7)))
    face=v["angle_up"]
    torque=.058+.082*charge+.12*drive+.16*face+.23*v["clink"]
    target=0. if f.pad["brake"].held else torque*f.knob["torque"]
    v["speed"]+=(target-v["speed"])*(1-np.exp(-b/.28))
    rev=(v["drop"]>=3) ^ bool(block//16%2) ^ f.reverse
    v["turns"]=(v["turns"]+(-1 if rev else 1)*v["speed"]*b)%1
    t=v["turns"]
    # Two counterweights. The kick pushes the pawls into the teeth.
    i,y=v["post"],v["up"]
    bias=np.where(v["fore"],1.,.38*(v["x"][i]*(-1 if swap else 1)>0))
    bar=np.abs(y)
    pawl=.74-.62*min(1.,k*2.2)
    teeth=bar*(4+scene)+v["theta"]*2+t*(1-2*swap)
    engaged=(np.abs(teeth-np.rint(teeth))<.128)&(bar<.23+.54*charge)
    add(rgb,i,c["motor"],engaged*bias*(.32+.57*drive))
    add(rgb,i,c["glass"],(np.abs(bar-pawl)<.124)*bias*drive*max(0.,1-k))
    # Clap opens the two coin returns. Hats pick out their front lips.
    i=v["top"]
    swing=np.sin(np.pi*min(1.,clap)**.65)
    door=.8-1.5*swing+.18*v["hand"]*(-1 if swap else 1)
    add(rgb,i,c["slot"],(np.abs(v["door"]-door)<.235)*(.18+.81*drive)*((v["hand"]==v["way"]) | (opening>.5)))
    hat=max(0.,1.-abs(f.audio.beat-.51)*5)*min(1.,e.air*3.2)
    add(rgb,i,c["disc"],(np.abs(v["door"]-.62)<.11)*hat)
    # Count credit in discrete blocks. Bass pushes them out from the
    # centre and the red index is reflected on the bezel below.
    i=v["till"]
    d=v["floor"]
    width=.27+1.18*e.rumble+.58*opening
    cell=np.abs(d)*3.4+.42*hit
    add(rgb,i,c["motor"],(np.abs(d)<width)*(cell-np.floor(cell)<.56)*(.49+.46*drive))
    add(rgb,i,c["index"],(np.abs(d-.78*np.cos(2*np.pi*t))<.185)*(.8+.23*hit)*(1-.85*face))
    # A fan of hot pink facets spreads around the rim as it tips up.
    i=v["turn"]
    a=v["angle"]-t
    delta=np.abs(a-np.rint(a))
    sectors=delta*(6 if scene==1 else 8)
    fan=(sectors-np.floor(sectors)<.39)&~v["outer"]
    add(rgb,i,c["glass"],fan*face*(.7+.29*e.rumble))
    rgb*=s.light*(1-.82*empty)*(1-.3*accent)
    # The disc and its red calibration mark.
    i=v["post"]
    pitch=.23*np.sin(2*np.pi*(v["theta"]-t))*face
    rim=np.abs(y-pitch)
    arc=v["theta"]-t
    add(rgb,i,c["disc"],(rim<.095+.038*v["clink"])*bias*(.73-.58*face)*s.hero_light)
    mark=(np.abs(arc-np.rint(arc))<.12)&(rim<.16)
    rgb[i[mark]]=c["index"]*(1.-.78*face)*s.hero_light
    i=v["turn"]
    if face>.025:
        ring=delta<.148
        if v["drop"]>=2:
            reflected=v["angle"]+t-.5
            ring|=np.abs(reflected-np.rint(reflected))<.081
        add(rgb,i,c["disc"],ring*v["outer"]*face*s.hero_light*.87)
        add(rgb,i,c["slot"],(delta<.096)*face*s.hero_light)

    # A vocal coin slides along the lintel, tips into the slot, then
    # recoils from the spinning disc. Payout coins fly the other way.
    i=v["turn"]
    for age,side,p,paid in v["coins"]:
        if age<0:
            continue
        if age<.42:
            pos=.16+.77*age/.42
        elif age<.85:
            pos=.93+.85*((age-.42)/.43)**2
        else:
            pos=1.78-.28*f.knob["bounce"]*np.sin(np.pi*(age-.85)/.51)
        if paid:
            pos=1.79-1.74*min(age/.96,1.)**.72
        gap=pos-v["chute"]
        size=.104+.052*p
        fade=min(1.,max(0.,(1.36-age)*3))*s.hero_light
        disk=(v["side"]==side)&(np.abs(gap)<size)
        rgb[i[disk]]=c["coin"]*fade
        tail=gap*(-1 if paid else 1)
        add(rgb,i,c["slot"],(v["side"]==side)*(tail>size)*(tail<size+.15)*fade*.85)
    i=v["center"]
    add(rgb,i,c["coin"],(np.abs(v["x"][i])<.08+.32*h.pitch)*accent*s.hero_light)
    if face>.1:
        # A single red fiducial with a black keyline, even during payout.
        i=v["turn"]
        rgb[i[delta<.052]]*=1-face
        rgb[i[delta<.031]]+=c["index"]*face*s.hero_light
    rgb*=min(1.,.14+3.2*f.energy)
