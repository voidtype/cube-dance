"""The black bundles from the Prolix edition are in a kerbside newsrack.
The rap punches out a blood-red price plate. The kick crushes two steel
springs under the stacks, the bass winds them tighter and the snare works
the catches. On the drop the window flies open. Editions are thrown up
in pairs, then one spring jams, then the whole machine bucks sideways."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Dawn of a Dark Day - Receptor Remix", "artist": "Black Sun Empire, Foreign Beggars, Receptor", "bpm": 172.0, "seconds": 398}
SWATCHES = {"ink":"#ff1005", "dawn":"#ff4706", "steel":"#647990", "cord":"#ffe9cb", "glass":"#9fcae1"}
KNOBS = {"recoil":Knob(1,.4,1.45), "copies":Knob(1,.6,1.55)}
PADS = {"release":Pad("fire","cord"), "jam":Pad("hold","ink")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    beams=cube.rails
    along=np.where(abs(z)>abs(x),x,z).astype("f")
    return dict(score=Score(),hero=Hero("voice",300,960),x=x,y=y,z=z,u=along,
                post=np.flatnonzero(cube.posts), top=np.flatnonzero(beams&(y>0)),
                floor=np.flatnonzero(beams&(y<0)), corner=np.flatnonzero(cube.corners),
                cross=cube.diagonals, near=np.where(z>.71,1.,.34).astype("f"),
                outside=(abs(x)+abs(z)>1.9), first=0, edition=0, kick=9.,snap=9.,
                shot=99.,punch=9.,word=0,pitch=.5,low=0.,latch=1, feed=0.,
                pile=np.array([.5,.5]), velocity=np.zeros(2), count=0)


def put(rgb,i,tone,a):
    j=np.flatnonzero(a>.01)
    rgb[i[j]]+=tone*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,960),first=0,edition=0,kick=9.,snap=9.,shot=99.,
                 punch=9.,word=0,pitch=.5,low=0.,feed=0.,count=0)
        v["pile"][:],v["velocity"][:]=.5,0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats,edition=s.drops,feed=0.,count=0)
        if f.track and f.track.phrase:
            v["edition"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n=e.beats-v["first"]
    switch=n//8%2
    double=n//16%2
    act=(v["edition"]+n//32-1)%5
    v["kick"]+=b
    v["snap"]+=b
    v["punch"]+=b
    v["shot"]+=b
    release=s.drop or f.pad["release"].pressed
    if release:
        v["shot"]=0.
        v["pile"][:]=.23
        v["velocity"][:]=2.9*f.knob["recoil"]
    if e.kick and v["shot"]>.45:
        v["count"]+=1
        v["kick"]=0.
        v["velocity"][v["count"]%2]=-1.67*f.knob["recoil"]
        v["velocity"][1-v["count"]%2]=-.63 if not double else -1.5
    if e.snap or release:
        v["snap"]=0.
        v["latch"]*=-1
    if h.note or (h.on and v["punch"]>.32 and abs(v["pitch"]-h.pitch)>.19):
        v.update(punch=0.,word=v["word"]+1,pitch=h.pitch)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.13))
    k,sl,age,low=v["kick"],v["snap"],v["shot"],v["low"]
    burst=np.clip((11-age)/3,0,1)
    drive=max(s.drive,burst)
    loose=max(burst,s.storm if s.drops else 0.)
    jam=f.pad["jam"].held or (act==1 and loose>.55)
    # Two damped pistons. A compression from the low end changes the
    # rest length, impacts change velocity, the floor is a hard stop.
    for j in range(2):
        goal=.59-.34*low-.17*e.lift+.22*loose
        if jam and j==switch:
            goal=.14
        vel=v["velocity"][j]
        d=min(.10,b)
        vel+=(20*(goal-v["pile"][j])-4.7*vel)*d
        v["pile"][j]=np.clip(v["pile"][j]+vel*d,.10,.94)
        v["velocity"][j]=vel
    v["feed"]+=b*(.23+.73*low+.51*e.thump+.34*burst)*f.knob["copies"]
    i=v["post"]
    x,z=v["x"][i],v["z"][i]
    u=(v["y"][i]+.78)/1.56
    front=z>0
    a=v["near"][i]*(front|(v["outside"][i] & (loose>.5))|(burst>.1))
    lift=v["pile"][(x>0).astype(int)]
    coil=4*u/(lift+.018)+.41*v["outside"][i]
    wind=abs(coil-np.rint(coil))
    put(rgb,i,c["steel"],(u<lift)*(wind<.21)*a*(.56+.41*drive))
    put(rgb,i,c["dawn"],(abs(u-lift)<.073)*a*(.68+.49*e.thump))
    # The blank pages between the two strings leave the print black.
    tied=abs(u-lift-.16)
    put(rgb,i,c["cord"],(abs(tied-.074)<.026)*a*(1-.86*loose)*(.57+.45*drive))
    # Break the window seal and throw the released editions over the top.
    if loose>.08:
        feed=v["feed"]
        speed=1.+.23*double
        flight=u*speed-.07*z
        if act==1 or jam:
            flight+=np.where((x>0)==switch, .78*feed, -.23*feed)
        elif act==2:
            flight+=x*(.21+.23*np.sin(feed*1.92))
        elif act==3:
            flight=abs(u-.5)*1.55+.15*x
        elif act==4:
            flight=np.where(x>0,1.-u,u)+.16*z
        phase=flight-feed*.76+switch*.13
        page=phase-np.floor(phase)
        size=.19+.11*low+.09*burst
        put(rgb,i,c["ink"],(page<size)*a*loose*(.76+.48*drive))
        put(rgb,i,c["cord"],(page<.051)*a*loose)
        put(rgb,i,c["steel"],(abs(page-size-.076)<.027)*a*loose)
    # The price window flips end over end through the opening bars.
    # A single broad red lip passes through both posts, wiping the
    # fine springs out behind it. Later editions hinge on alternating sides.
    if burst:
        swing=age*.95
        tilt=.21*x*np.sin(swing) if act in (1,2,3) else 0.
        lid=abs(u-.5+.53*np.cos(swing)+tilt)
        mask=front & (lid<.24)
        rgb[i[mask]]*=.05
        put(rgb,i,c["ink"],mask*burst*1.12)
        put(rgb,i,c["cord"],(lid<.043)*front*burst*.88)
    # The snare knocks out diagonally opposite catches. The other two
    # hold the window until the dark of the last bar.
    i=v["corner"]
    x,y,z=v["x"][i],v["y"][i],v["z"][i]
    latch=x*y*v["latch"]>0
    face=(z>.94) | ((z>0)&(burst>.05))
    grill=v["cross"][i]
    put(rgb,i,c["ink"],latch*face*grill*(.28+.48*low+.39*burst))
    put(rgb,i,c["glass"],(~latch)*face*(~grill)*(.18+.71*e.crack+.32*burst))
    if age<2.1:
        put(rgb,i,c["cord"],face*grill*(abs(y+.92-age)<.58)*.86)
    i=v["floor"]
    d=v["u"][i]
    # Kick punches the bundle down on two string marks, then the two
    # ends unspool in opposite directions across the kerb.
    off=abs(d)-(.18+.50*min(1.,k*1.5))
    if switch:
        off=abs(d+.17*v["latch"])-(.58-.42*min(1.,k*1.7))
    power=np.where(v["z"][i]>.72,1.,.48*drive*((v["z"][i]>0)|(burst>.05)))
    put(rgb,i,c["dawn"],(abs(off)<.14+.12*low)*power*(.58+.5*e.thump))
    put(rgb,i,c["cord"],(abs(off)<.055)*power*(.4+.68*e.thump))
    put(rgb,i,c["ink"],(abs(d)<.12+low*.54)*(v["y"][i]<-.95)*power*(.31+.58*drive))
    i=v["top"]
    d=v["u"][i]
    cut=abs(abs(d)-.72*min(1.,1.46*sl))
    put(rgb,i,c["glass"],(cut<.21)*max(0.,1-sl)*(.42+.55*drive))
    hat=max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    put(rgb,i,c["steel"],(np.sin(d*31)>.2)*(v["z"][i]<.7)*hat*drive)
    if burst:
        put(rgb,i,c["ink"],(v["z"][i]>.72)*burst*(abs(d)>.26)*.94)
    dim=.14+.86*np.clip(s.togo/8,0,1)
    rgb*=s.light*dim
    # Each syllable stamps a distinct price. The black counters of the
    # digits swap rows with the pitch. A held vowel stretches the plate.
    step=v["word"]
    centre=(-.44,.14,.44,-.14)[step%4]*(1-2*double)
    width=.24+.16*h.level+.14*burst
    distance=d-centre
    box=(abs(distance)<width)&(v["z"][i]>.7)
    hole=(abs(distance)<.09)&((v["y"][i]>.93)==(v["pitch"]>.43))
    level=max(h.level,np.exp(-v["punch"]/.47))
    rgb[i[box]]*=.05
    put(rgb,i,c["ink"],box*(~hole)*(.58+.68*level)*s.hero_light)
    put(rgb,i,c["cord"],box*(abs(distance)>width-.083)*level*s.hero_light)
    rgb*=min(1.,.15+3*f.energy)
