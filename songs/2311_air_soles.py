"""Pumped Up Kicks. A big orange valve on the right tongue gets thumbed on
every kick. Air fills the cream uppers between turquoise seams. The bass flexes
the treads and each sung or whistled note pulls a tipped lace through another
eyelet overhead. The chorus lets the air out through crossed laces. Two soles
spring off the floor, first together, then in a running stride. Next time they
cross feet, skip, and finally run right up to the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Pumped Up Kicks", "artist":"Foster The People", "bpm":127.72, "seconds":240}
SWATCHES = {"pump":"#ff5700", "mesh":"#00e9bf", "welt":"#008e85", "rubber":"#fff3d9"}
KNOBS = {"air":Knob(1.,.45,1.55), "jump":Knob(1.,.55,1.4)}
PADS = {"release":Pad("fire","mesh"), "skip":Pad("hold","pump")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    across=cube.rails & (abs(x)<abs(z))
    length=cube.rails & ~across
    arch=(cube.posts | (across & (y<0))) & (z>0)
    shoe=np.flatnonzero(arch)
    roof=np.flatnonzero(across & (y>0) & (z>0))
    tongue=np.flatnonzero(cube.posts & (x>0) & (z>0))
    sew=np.flatnonzero(cube.corners & (z>0))
    flank=np.flatnonzero(length & (z>0))
    bottom=np.flatnonzero(across & (y<0) & (z<0))
    outer=(abs(cube.xyz)>1.25).sum(axis=1)>=2
    # Two feet share the floor. Measure distance up each leg from
    # the centre of the rail, so the soles can bend round the heel.
    d=np.where(cube.posts,2+y,abs(x))
    return dict(score=Score(),hook=Hero("voice",300,1230),low=Hero("bass",64,252),
                shoe=shoe,roof=roof,tongue=tongue,sew=sew,flank=flank,bottom=bottom,
                x=x,y=y,z=z,d=d[shoe],outer=outer,diag=cube.diagonals,
                clock=0.,start=0,kick=9.,clap=9.,press=0.,gas=.28,flex=0.,
                leap=99.,trip=0,note=9.,pitch=.5,tip=1,eye=0.,old=0.,steps=0)


def ink(rgb,j,col,v):
    k=np.flatnonzero(v>.01)
    rgb[j[k]]+=col*v[k,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hook=Hero("voice",300,1230),low=Hero("bass",64,252),clock=0.,
                 start=0,kick=9.,clap=9.,press=0.,gas=.28,flex=0.,leap=99.,
                 trip=0,note=9.,pitch=.5,tip=1,eye=0.,old=0.,steps=0)
    h,m=a["hook"],a["low"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    m.hear(f.audio,e,f.dt,s.span)
    a["clock"]+=b
    a["note"]+=b
    if s.drop:
        a.update(start=e.beats,trip=s.drops,clock=0.)
        if f.track and f.track.phrase:
            q=f.track.phrases
            a["trip"]=max(s.drops,sum(p.kind=="chorus" and (not k or q[k-1].kind!="chorus")
                                      for k,p in enumerate(q) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    release=s.drop or f.pad["release"].pressed
    a["leap"]=0. if release else a["leap"]+b
    a["kick"]=0. if e.kick else a["kick"]+b
    a["clap"]=0. if e.snap else a["clap"]+b
    if e.kick:
        a["gas"]=min(1.,a["gas"]+.21)
        a["steps"]+=1
    if release:
        a["gas"]=0.
    a["gas"]*=np.exp(-b/(6.4 if s.drive>.4 else 3.))
    a["flex"]+=(m.level-a["flex"])*(1-np.exp(-b/.15))
    a["press"]+=(e.thump-a["press"])*(1-np.exp(-b/.074))
    if h.note or (h.on and a["note"]>.27 and abs(h.pitch-a["pitch"])>.16):
        a["tip"]*=-1
        a.update(note=0.,pitch=h.pitch,old=a["eye"],eye=(.13+.54*h.pitch)*a["tip"])
    n=e.beats-a["start"]
    half=n//8%2
    act=(s.scene+a["trip"])%4
    t,age=a["clock"],a["leap"]
    big=np.clip((11-age)/3,0,1)
    run=max(big,float(f.pad["skip"].held),min(1.,s.storm*1.13) if a["trip"] and s.storm>.58 else 0.)
    go=max(big,s.drive,run)
    press,low=a["press"],a["flex"]
    gas=min(1.,a["gas"]*f.knob["air"]+.27*low)
    x,y,z=a["x"],a["y"],a["z"]
    orange,teal,cream=c["pump"],c["mesh"],c["rubber"]
    # Air bags along the sides, separated by very dark notches.
    j=a["flank"]
    tilt=np.sign(x[j]*y[j])
    u=z[j]+.12*tilt*np.sin(t*.63)
    panel=abs(abs(u)-(.46+.12*tilt*(1 if half else -1)))
    width=.035+.13*gas+.055*press
    if age<3:
        width*=.12+.88*(age/3)**2
    volume=(.30+.34*go+.14*gas)*np.where(y[j]>0,.58,1.)
    ink(rgb,j,c["welt"],(panel<width)*volume)
    ink(rgb,j,cream,(panel<width*.78)*a["outer"][j]*volume)
    ink(rgb,j,teal,(abs(panel-width)<.05)*volume)
    # Air hisses into the seams from the valve. Snare sends the
    # stitches snapping back along alternate sides.
    seam=abs(z[j]-(1.04-a["clap"]*2.48))
    ink(rgb,j,teal,(seam<.19)*(tilt==(1 if half else -1))*go*.69)
    if big:
        vent=abs(z[j]-1.04+.97*(age%2))
        ink(rgb,j,cream,(vent<.24)*big*.83)

    i,d=a["shoe"],a["d"]
    foot=np.sign(x[i])
    left=foot<0
    # Volumes on the tongue, opening out from their centre seam.
    high=d-2
    centre=.18*np.sin(t*.8)+.22*low
    rib=abs(high-centre)
    leather=.12+.30*gas+.09*press
    stitch=(np.cos(17*high+1.7*low)>.15)
    laced=left | (d>2.54) | (d<1.4)
    panel=laced & (rib<leather)
    ink(rgb,i,c["welt"],panel*a["outer"][i]*(.43+.33*go)*(1-run))
    ink(rgb,i,cream,panel*stitch*(.52+.18*go)*(1-run))
    ink(rgb,i,teal,laced*(abs(rib-leather)<.059)*(.44+.4*go))
    # The sole is a curved strip with black tread cuts. First a long
    # exhale, then a simultaneous jump, then alternate on the beat.
    stride=age if age<11 else t
    step=(stride+left)%2
    if age<3 and a["trip"]%4==1:
        step=np.full_like(d,max(0.,age-.61))
    elif a["trip"]%4==2:
        step=(stride+left*.5)%2
    elif act==3 or f.pad["skip"].held:
        step=(stride*1.5+left*.38)%2
    if n//16%2:
        step=2-step
    jump=np.clip(step/1.42,0,1)
    spring=4*jump*(1-jump)
    height=(1.21+.50*(a["trip"]%4==0)+.35*low+.14*half)*f.knob["jump"]
    heel=.49+(.29*press+.15*low)*(1-run)+height*spring*run
    span=.22+.115*low+.17*big
    delta=d-heel
    tread=np.cos(24*delta+.8*foot)>-.18
    shoe=abs(delta)<span
    edge=abs(abs(delta)-span)<.054
    ink(rgb,i,teal,shoe*(tread | a["outer"][i])*(.39+.33*go+.23*big))
    ink(rgb,i,cream,shoe*tread*(.47+.28*low+.22*big))
    ink(rgb,i,orange,edge*(.4+.46*press+.42*run))
    j=a["bottom"]
    ink(rgb,j,c["welt"],(abs(x[j])<.17+.59*low)*(.25+.52*go)*big)
    # Crossed laces: a pair at rest, all pulled tight at release.
    j=a["sew"]
    diag=a["diag"][j]
    under=y[j]<0
    ink(rgb,j,teal,diag*(under | (age<8))*(.42+.5*go))
    ink(rgb,j,cream,(~diag)*under*(.48*press+.59*big)*run)
    ink(rgb,j,orange,(~under)*diag*(x[j]*a["tip"]>0)*(.22+.61*h.level))
    rgb*=(1+.25*big)*s.light*(.18+.82*np.clip(s.togo/8,0,1))
    # The rubber pump is deliberately solid. Finger pressure flattens
    # its dome down to an orange coin with a narrow white rim.
    j=a["tongue"]
    anchor=.16+.10*np.sin(t*.42)-.26*press
    r=abs(y[j]-anchor)
    radius=(.43-.27*press)*(.88+.12*gas)*(1-.55*big)
    power=s.hero_light*(.83+.17*press)
    rgb[j]*=(1-.91*(r<radius+.11)[:,None])
    ink(rgb,j,orange,(r<radius)*power)
    ink(rgb,j,cream,(abs(r-radius)<.037)*power)
    ink(rgb,j,cream,(r<.05)*a["outer"][j]*power*.86)
    # Two lace tips; the new tip pulls the last through its eyelet.
    j=a["roof"]
    q=x[j]
    pull=min(1.,a["note"]/.54)
    eye=a["eye"]
    loose=a["old"]+(eye-a["old"])*pull*.76
    voice=max(h.level,np.exp(-a["note"]/.46))
    tail=(q-eye)*(q-loose)<0
    hat=max(0.,1-abs(f.audio.beat-.5)*6)*e.air
    ink(rgb,j,teal,((tail & (q*eye>0)) | (a["outer"][j] & (abs(q)<.61+.3*run)))*(.39+.37*voice+.23*big)*s.hero_light)
    ink(rgb,j,orange,(abs(q-loose)<.128)*(.60+.35*voice)*s.hero_light)
    ink(rgb,j,cream,(abs(q-eye)<.119+.073*voice)*(.72+.45*voice)*s.hero_light)
    ink(rgb,j,cream,(np.cos(27*q)>.4)*hat*s.hero_light)
    rgb*=min(1.,.16+3.3*f.energy)
