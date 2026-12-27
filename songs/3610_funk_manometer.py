"""Could U? A glass U full of spearmint soda answers the bass. Push down
on one end and the other rises. Each pitched chop blows a violet bubble
round the bend. Claps rattle the stoppers until the drop blows both out.
The next U hangs upside down. At the last drop both colours squeeze a
black air pocket between them, passing it back and forth across the front."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Could U","artist":"GRiZ","bpm":124.0,"seconds":263}
SWATCHES = {"soda":"#00f89b","shade":"#007e76","grape":"#9220ff","fizz":"#e5fff6"}
KNOBS = {"pressure":Knob(1,.35,1.6),"bubbles":Knob(1,.52,1.7)}
PADS = {"pop":Pad("fire","fizz"),"invert":Pad("toggle","grape")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    i=np.flatnonzero(z>.79)
    across=np.abs(x[i])<np.abs(y[i])
    sign=np.sign(x[i])
    # Signed distance along the pipe, zero at the middle of the bend.
    def pipe(way):
        v=way*y[i]
        return np.where(across, np.where(v<0,x[i],sign*5), sign*(2+v))
    # Jets continue round the two shoulders, away from the audience.
    j=np.flatnonzero((np.abs(x)>.78)&(z<=.79)&(np.abs(y)>.78))
    return dict(score=Score(),hero=Hero("lead",270,720),front=i,left=sign,x=x[i],
                y=y[i],pipe=(pipe(1),pipe(-1)),across=across,
                line=((np.abs(x[i])>1)|(z[i]>1)|(np.abs(y[i])>1)),
                side=j,sg=np.sign(x[j]),up=np.sign(y[j]),depth=1-z[j],
                noise=cube.rng.random(len(j)).astype(np.float32),beat=0,
                high=0.,speed=0.,age=99.,kick=9.,snap=9.,tick=0.,flip=1,
                gas=[],tap=9.,note=0,pitch=.5,low=0.,act=0)


def render(f,rgb):
    st,c=f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",270,720),gas=[],high=0.,speed=0.,age=99.,
                  kick=9.,snap=9.,tap=9.,act=0,beat=0,low=0.)
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        st.update(beat=e.beats,act=s.drops)
        if f.track and f.track.phrases:
            st["act"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2)
    pop=s.drop or f.pad["pop"].pressed
    n=e.beats-st["beat"]
    swing=(n//8)%2
    echo=(n//16)%2
    act=st["act"]
    st["age"]=0. if pop else st["age"]+b
    age=st["age"]
    burst=max(0.,min(1.,(12-age)/3))
    go=max(s.drive,burst)
    live=.19+.81*min(1.,3.4*f.energy)
    strong=(act and s.storm>.65) or burst>.05
    twin=strong and (act>=3 or s.scene%3==2)
    invert=bool(strong and (act==2 or (act==1 and s.scene%3==1))) ^ f.pad["invert"].active
    which=int(invert)
    liquid=c["grape"] if invert else c["soda"]
    air=c["soda"] if invert else c["grape"]
    st["tick"]+=b
    st["snap"]=0. if e.snap else st["snap"]+b
    st["kick"]=0. if e.kick or pop else st["kick"]+b
    st["low"]+=(e.rumble-st["low"])*(1-np.exp(-b/.12))
    low=st["low"]
    phase=st["tick"]
    # Incompressible liquid. One displacement shared by the two columns.
    if e.kick or pop:
        st["flip"]*=-1
        st["speed"]=st["flip"]*(1.3+2.3*go)
    target=st["flip"]*(.12+.58*low)*(.58+.42*go)
    target+=.16*np.sin(phase*(.56+go*.68))
    dt=min(b,.105)
    st["speed"]+=(target-st["high"])*dt*(12+24*go)
    st["speed"]*=np.exp(-dt*(2.9+go))
    st["high"]+=dt*st["speed"]
    pressure=f.knob["pressure"]
    high=.84*np.tanh(st["high"]*pressure*1.4)
    build=max(0.,min(1.,1-s.togo/12))
    st["tap"]+=b
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.21 and st["tap"]>.23):
        st.update(tap=0.,note=st["note"]+1,pitch=h.pitch)
        direction=1 if (st["note"]+swing)%2 else -1
        st["gas"]=st["gas"][-3:]+[[direction,0.,h.pitch]]
    if pop:
        st["gas"]=[[1,0.,.85],[-1,0.,.85]]
    i=st["front"]
    u=st["pipe"][which]
    side=st["left"]
    y=st["y"]*(-1 if invert else 1)
    # The jet blows the cork past the end of the gauge, then settles into a rocking U.
    push=max(0.,1-age/1.84)
    head=1.52+.31*go+.19*float(strong)+.12*low+side*high*(1-build)+1.08*push
    gap=head-np.abs(u)
    line=st["line"]
    core=(gap>0)
    shade=(.27+.28*go+.16*low+.18*float(strong))*np.where(line,1.,.61)
    # Pockets travel with the liquid, closer together on the answering eight.
    q=u-high*(.75+.42*echo)
    holes=(np.abs(np.sin(q*(3.45+1.4*swing)))<.29)&(np.abs(u)<1.66)&(~line)
    a=core*shade*(1-.89*holes)
    kick=st["kick"]
    hit=np.abs(np.abs(u)-min(3.,kick*3.62))
    band=np.clip((.48-hit)*8,0,1)*max(0.,1-kick)
    a+=band*.52
    # A bright meniscus with a black space and an isolated ring above it.
    rim=(np.abs(gap)<.086)|((np.abs(gap+.24)<.052) & (not twin))
    col=a[:,None]*liquid+((rim*(.52+.26*go)+.55*band)[:,None])*c["fizz"]
    if twin:
        opposite=st["pipe"][1-which]
        back=1.27+.12*low-side*high*(1-build)-np.abs(opposite)
        col+=((back>0)*(.55+.22*go))[:,None]*air
        col+=((np.abs(back)<.069)*.87)[:,None]*c["fizz"]
    # Stoppers turn end on, alternating with the clap. Tiny calibration marks
    # are confined to the dry part of the tube.
    clap=st["snap"]
    stop=2.76+.21*e.crack*side*st["flip"]+.31*build
    cork=(np.abs(np.abs(u)-stop)<.14+.12*e.crack)
    if age>2. and not twin:
        col+=cork[:,None]*air*(.58+.37*e.crack)
    ticks=(np.abs(np.sin(y*14.2))<.29)&(gap<-.15)&(np.abs(u)<2.82)&line
    col+=ticks[:,None]*c["shade"]*(.57+.37*go)
    # Short pressure shock on the clap. During the build both caps shudder together.
    cap=st["pipe"][1-which]
    strike=np.abs(np.abs(cap)-1.02+min(1.6,clap*2.15))
    col+=((strike<.27+.15*go)*max(0.,1-clap*1.25)*(.28+.46*go))[:,None]*air
    rgb[i]=col
    j=st["side"]
    z=st["depth"]
    upper=st["up"]==(-1 if invert else 1)
    jet=z-(age%2)*1.28
    if burst:
        # The stoppers tumble inwards over the top, then bounce apart.
        flying=(age%2)/2
        loc=abs(1-4*flying*(1-flying))
        tip=(np.abs(np.abs(cap)-loc)<.20)&(np.abs(cap)<1.18)
        rgb[i[tip]]=c["fizz"]*burst
    throw=np.clip((.68-np.abs(jet))*8,0,1)*burst
    rgb[j]+=liquid*(throw*(upper|twin))[:,None]
    rgb[j]+=air*((np.abs(jet+.49)<.26)*burst*(~upper))[:,None]
    # Rearward surge on the kick and broken spray on the off-beat hats.
    slug=np.abs(z-kick*2.6)<.32+.13*low
    rgb[j]+=liquid*(slug*(~upper)*go*max(0.,1-kick))[:,None]
    mist=(st["noise"]<.38)&(np.abs(z-2.34*clap)<.53)
    rgb[j]+=air*(mist*upper*(.28+.64*go))[:,None]
    hat=max(0.,1-abs(f.audio.beat-.52)*5)*min(1.,3*e.air)
    comb=(np.cos(14*z+3*swing)>.18)&(st["sg"]==st["flip"])
    rgb[j]+=c["fizz"]*(comb*hat*go)[:,None]
    rgb*=s.light*(1-.79*build)*(1-.21*h.shine)
    if twin:
        pocket=(gap<-.09)&(back<-.09)&(np.abs(u)<3.)
        rgb[i[pocket]]=0.
    # Each chop carves its own black cavity with a luminous leading edge.
    for bubble in st["gas"]:
        sign,t,pitch=bubble
        bubble[1]+=b
        speed=1.54+1.28*pitch+.51*go
        pos=-.64+speed*t
        if pos>3.48:
            continue
        width=(.19+.18*pitch)*f.knob["bubbles"]
        off=u*sign-pos
        inside=np.abs(off)<width+.073
        if twin:
            inside &= ~pocket
        near=np.flatnonzero(inside)
        if near.size:
            fill=off[near]
            color=air*(np.abs(fill)<width)[:,None]+c["fizz"]*(np.abs(fill-width*.56)<.083)[:,None]
            rgb[i[near]]=color*s.hero_light*(1-.5*build)*min(1.,max(0.,3.55-pos)*2)*(.75+.25*float(strong))
    st["gas"]=[a for a in st["gas"] if a[1]<2.76]
    rgb*=live
