"""Four fingers drum on walnut. Each tap dents a different part of the edge,
the red thumb sneaks underneath, and the rings knock brass off the corners.
The palm slaps the table to the floor. A glass, spoon and ashtray fly up the
legs with three different weights. The second slap turns gravity upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Adrians Rhythm","artist":"Two Fingers","bpm":119.98,"seconds":253}
SWATCHES = {"walnut":"#b2410c","thumb":"#ff1909","brass":"#ffb009","ivory":"#fff2ce"}
KNOBS = {"bounce":Knob(1,.42,1.28),"fingers":Knob(1,.6,1.36)}
PADS = {"slap":Pad("fire","ivory"),"rings":Pad("hold","brass")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    rails=[]
    for sign in [1,-1]:
        i=np.flatnonzero((y*sign>.76)&(z>.76)&(np.abs(x)<.83))
        cell=np.clip(((x[i]+.84)/.42).astype(int),0,3)
        rails.append((i,cell,(x[i]+.63-.42*cell).astype(np.float32),x[i],y[i]*sign))
    legs=[]
    for j in (5,1,0,4):
        i=np.flatnonzero(cube.posts & ((x>0)==bool(j&4)) & ((z>0)==bool(j&1)))
        legs.append((i,y[i],a.lane[i].astype(np.float32)))
    ends=np.flatnonzero(cube.corners)
    side=np.flatnonzero(cube.rails & (np.abs(x)>.78) & (np.abs(z)<.81))
    return dict(hero=Hero("lead",350,860),score=Score(),rails=rails,legs=legs,
                ends=ends,near=a.near[ends],cross=cube.diagonals[ends],grain=a.grain[ends],
                side=side,z=z[side],x=x[side],y=y[side],lane=a.lane[side].astype(np.float32),
                hit=np.full(4,10.),jump=np.full(4,9.),height=np.ones(4),
                tap=-1,clock=0.,thumb=9.,snap=9.,slap=99.,base=0,low=0.,flip=1,
                finger=0,pitch=.5,kick=9.,act=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,860),tap=-1,slap=99.,thumb=9.,snap=9.,kick=9.,base=0,act=0,low=0.)
        v["hit"][:]=v["jump"][:]=9
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats,act=s.drops)
        if f.track and f.track.phrases:
            v["act"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)
    slap=s.drop or f.pad["slap"].pressed
    v["slap"]=0. if slap else v["slap"]+b
    age=v["slap"]
    punch=max(0.,min(1.,(12-age)*.5))
    up=max(s.drive,punch)
    live=.27+.73*min(1.,f.energy*3)
    v["clock"]+=b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.16))
    low=v["low"]
    n=e.beats-v["base"]
    loud=(s.storm>.64 and v["act"]>0) or age<10
    scene=(s.scene+v["act"])%4
    reverse=bool(n//8%2)
    invert=loud and ((v["act"]>=2) ^ (scene==3 and n%32>=16))
    # The opening is just the roll. Give the fingers a few bars before the thumb joins.
    joined=min(1.,max(0.,(v["clock"]-10)/12)) if not v["act"] else 1.
    v["hit"]+=b
    v["jump"]+=b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["kick"]=0. if e.kick or slap else v["kick"]+b
    if e.snap:
        v["flip"]*=-1
    if e.kick or (e.snap and f.audio.beat>.27):
        v["thumb"]=0.
    else:
        v["thumb"]+=b
    # The pitched knocks have priority. Fill holes with the drum transients.
    if h.note or ((e.snap or e.kick) and min(v["hit"])>.19):
        v["tap"]+=1
        order=((0,1,2,3),(0,2,1,3),(3,2,0,1),(1,0,3,2))[(n//16+scene)%4]
        j=order[v["tap"]%4]
        j=3-j if reverse else j
        v["finger"],v["pitch"]=j,h.pitch
        v["hit"][j]=0
        if loud and n//16%2:
            v["hit"][3-j]=.11
    if slap:
        v["hit"][:]=0.
        v["jump"][:]=-.32
        v["height"][:]=1.
    elif age>2.45:
        # Glass lifts to the lead, spoon to the snare, ashtray to the low drum.
        for j,force in enumerate((h.note,e.snap,e.kick,e.beat and n%2)):
            if force and v["jump"][j]>.66:
                v["jump"][j]=0.
                v["height"][j]=(.73+.26*up)*(.85+.15*h.pitch if j==0 else 1.)
        if loud and e.kick and scene==2 and n%4==0:
            v["jump"][:]=[0.,-.19,-.38,-.57]
            v["height"][:]=1.
    t=v["snap"]
    k=v["kick"]
    rings=max(float(f.pad["rings"].held),joined*(.32+.68*up))
    hand,under=v["rails"][::(-1 if invert else 1)]
    i,cell,d,x,y=hand
    # A black dent fills back in from the sides, then an ivory nail lifts off it.
    old=v["hit"][cell]
    nail=np.exp(-old/.57)
    width=(.16-.046*cell/3)*f.knob["fingers"]
    dent=(np.abs(d)<width*np.clip(1.3-old*.58,0,1))
    wood=(~dent)*((.43+.24*low+.21*(y>.93))*(np.abs(d)<.174))
    wood*=1-.73*min(1.,age*3)*max(0.,1-age/1.3)
    rgb[i]+=wood[:,None]*c["walnut"]
    tap=(np.abs(d)<width)*nail
    tap=np.maximum(tap,(cell==v["finger"])*(np.abs(d)<width*.68)*h.level)
    rgb[i]+=c["ivory"]*tap[:,None]*1.18
    rgb[i]+=c["brass"]*((np.abs(np.abs(d)-width)<.027)*rings*(.28+.7*nail))[:,None]
    # Under the lip the thumb slides into the finger's shadow, then recoils.
    i,cell,d,x,y=under
    center=(v["finger"]-1.5)*.34
    reach=.17+.36*low+.22*np.exp(-v["thumb"]/.38)
    dx=np.abs(x-center*(1-.65*e.thump))
    rgb[i]+=c["thumb"]*((dx<reach)*joined*(.48+.53*low))[:,None]
    rgb[i]+=c["brass"]*((np.abs(dx-reach)<.07)*joined*max(0.,1-k))[:,None]
    if age<1.42:
        rgb[i]+=c["walnut"]*(min(1.,age*3)*min(1.,(1.42-age)*2))
    # Bending table legs and flying objects. Different outlines survive the bounce.
    for j,(i,y,lane) in enumerate(v["legs"]):
        if invert:
            y=-y
        strength=(1. if j<2 else .53 if loud else .28)*joined
        if strength==0:
            continue
        span=(1.84,1.27,1.04,1.59)[j]
        u=v["jump"][j]/span
        fall=1. if u>=1 else max(0.,u)
        arc=4*fall*(1-fall)
        if loud and scene in (0,3) and 1<u<1.64:
            rebound=(u-1)/.64
            arc=1.86*rebound*(1-rebound)
        high=v["height"][j]*f.knob["bounce"]*arc
        anchor=-.76 if loud or j>0 else  .42
        height=anchor+(1.52 if anchor<0 else .32)*high
        if not loud and j==1:
            height+=.32+.24*np.sin(v["clock"]*.78)
            height=min(.68,height)
        gap=y-height
        if j==0:  # the open glass, with a shivering rim
            gap=gap+.046*np.sin(34*v["clock"])*e.air
            shape=((np.abs(gap)<.22)&(lane<.53)) | (np.abs(np.abs(gap)-.205)<.045)
        elif j==1:  # a spoon flips end for end
            r=gap*(1 if fall<.5 else -1)
            shape=(np.abs(r-.14)<.151)|((np.abs(r+.21)<.19)&(lane<.37))
        else:
            shape=(np.abs(gap)<.155+.105*low)
        rgb[i]+=c["brass"]*(shape*strength*(.54+.43*arc))[:,None]
        rgb[i]+=c["ivory"]*((np.abs(gap)<.085)*strength*arc)[:,None]
        bow=y-(.87-1.88*min(1.,(age if age<1.3 else k)*2.65))
        band=(np.abs(bow)<.26+.17*low)*max(0.,1-k*1.23)
        rgb[i]+=c["thumb"]*(band*strength)[:,None]
        if age<.62:
            rgb[i]+=c["ivory"]*((np.abs(bow)<.29)*max(0.,1-age))[:,None]
        if loud:
            rgb[i]+=c["walnut"]*((gap<-.22)&(gap>-.83)&(lane>.4))[:,None]*strength
    # Rings skid along the depth rails. Hats pick little chips off their trailing edge.
    i,z,x,y=v["side"],v["z"],v["x"],v["y"]
    knock=z-(.92-1.92*t)
    side=(x*v["flip"]>0)|(punch>.1)
    spark=(np.abs(knock)<.33)*side*max(0.,1-t*.83)
    rgb[i]+=c["brass"]*(spark*rings)[:,None]
    chip=(np.abs(np.sin(11*z+v["clock"]*3))>.79)&(y>0)&(v["lane"]<.64)
    rgb[i]+=c["ivory"]*(chip*rings*min(1.,e.air*2))[:,None]
    # Bass shakes the diagonal braces, moving to the other pair every two bars.
    i,near=v["ends"],v["near"]
    pair=((near//4==near//2%2)^reverse)
    trim=((near%2==1) | (punch>.2)) & pair
    rgb[i]+=c["thumb"]*(trim*v["cross"]*joined*(.37+.62*low))[:,None]
    rgb[i]+=c["brass"]*((~pair)*((near%2==1)|loud)*(v["grain"]<.73)*rings*max(0.,1-t*1.16))[:,None]
    rgb[i]+=c["walnut"]*((~v["cross"])*trim*joined*(.4+.44*up))[:,None]
    rgb*=live*s.light*(.17+.83*min(1.,max(0.,s.togo/9)))
