"""Reachin. A chrome aerial clicks out sleeve by sleeve. A pink station
keeps slipping away through the hiss. The hook pushes a lemon needle
across the tuning scale, and at the drop the aerial locks, flares at its
tip and runs with clear hot pink signal. The next station comes in stereo.
The last one sends a call across the roof and gets an answer back up the
other mast. The kick drives the speaker cones, the clap splits the carrier,
and the hats tick off little divisions between stations.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"BANANA GROOVZ - REACHIN (ORIGINAL MIX)", "artist":"", "bpm":128.0, "seconds":365}
SWATCHES = {"chrome":"#9baad4", "tip":"#fff745", "signal":"#ff0874",
            "hiss":"#8245ba", "live":"#ff9fcb"}
KNOBS = {"tuning": Knob(0,-.56,.56), "extension": Knob(1,.36,1.3)}
PADS = {"lock": Pad("fire","tip"), "stereo": Pad("toggle","signal")}


def setup(cube):
    p=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    posts=np.flatnonzero(cube.posts & (z>0))
    dial=np.flatnonzero(cube.rails & (z>.78) & (abs(x)<abs(z)))
    ends=np.flatnonzero(cube.corners & (z>0))
    sides=np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    # Three decreasing diameters, from all the rods to just the outside one.
    wide=abs(x[posts])+z[posts]
    return dict(hero=Hero("voice",298,765),score=Score(),posts=posts,
                up=(y[posts]+.86)/1.72,hand=np.sign(x[posts]),wide=wide,
                noise=p.grain[posts],dial=dial,scale=x[dial]/.86,sky=y[dial]>0,
                ends=ends,corner=np.sign(x[ends]),upper=y[ends]>0,web=cube.diagonals[ends],
                sides=sides,z=z[sides],high=y[sides]>0,right=np.sign(x[sides]),
                tick=0.,age=999.,start=0,station=0,sleeve=.19,stereo=0.,
                message=9.,pitch=.5,needle=0.,aim=0.,pulse=9.,clap=9.,
                side=1,low=0.,phase=0.,peak=0.,tune=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",298,765),tick=0.,age=999.,start=0,station=0,
                 message=9.,needle=0.,aim=0.,sleeve=.19,stereo=0.,pulse=9.,clap=9.,
                 phase=0.,low=0.,peak=0.,tune=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["age"]+=b
    v["tick"]+=b
    if s.drop or f.pad["lock"].pressed:
        station=max(1,s.drops)
        if s.drop and f.track and f.track.phrase:
            P=f.track.phrases
            station=max(station,sum(p.kind=="chorus" and (j==0 or P[j-1].kind!="chorus")
                                    for j,p in enumerate(P) if p.time<=(f.track.elapsed or 0)+.1))
        v.update(age=0.,start=e.beats,station=station,sleeve=1.,phase=0.)
    a,t=v["age"],v["tick"]
    n=e.beats-v["start"]
    mirror=n//8%2
    act=(n//32)%4
    station=v["station"]
    burst=np.clip((11-a)/3,0,1)
    locked=max(burst,np.clip((s.storm-.47)*2,0,1)*s.drive if station else 0.)
    go=max(s.drive,burst)
    pair=f.pad["stereo"].active or (station==2 and locked>.4) or (n//16%2 and go>.6)
    v["stereo"]+=(float(pair)-v["stereo"])*(1-np.exp(-b/.38))
    v["pulse"]=0. if e.kick else v["pulse"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.snap:
        v["side"]*=-1
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.14))
    bass,k,r=v["low"],v["pulse"],v["clap"]
    v["message"]+=b
    if h.note or (h.on and v["message"]>.22 and abs(h.pitch-v["pitch"])>.16):
        v.update(message=0.,pitch=h.pitch,aim=.29*(round(h.pitch*6)-3),peak=1.)
    v["peak"]=max(v["peak"]*np.exp(-b/.44),.74*h.level)
    note=v["peak"]
    # Tuning cord. When a voice gets through, the needle snaps to its
    # pitch. Without one it hunts back and forth over the scale.
    hunt=.72*np.sin(t*.63)+.15*np.sin(t*1.72)
    aim=v["aim"] if v["message"]<1.45 or h.on else hunt
    target=np.clip(aim+f.knob["tuning"],-.9,.9)
    v["needle"]+=(target-v["needle"])*(1-np.exp(-b/.095))
    needle=v["needle"]
    v["tune"]+=(needle-v["tune"])*(1-np.exp(-b/.46))
    build=np.clip(1-s.togo/48,0,1)
    sections=1+int(4*build) if s.togo<48 else 1+(n//4)%4
    height=1. if locked>.42 else .18*sections+.085*note
    v["sleeve"]+=(height-v["sleeve"])*(1-np.exp(-b/.33))
    length=np.clip(v["sleeve"]*f.knob["extension"],.16,1.08)
    if not f.freeze:
        v["phase"]+=b*(.28+.36*bass+.22*e.thump)*(-1 if f.reverse else 1)
    phase=v["phase"]
    # Masts. When searching, the tip changes rods and the four sections
    # retract into the thick one at the bottom. Lock sends a single solid
    # pulse down the tube before the separate wave packets arrive.
    i=v["posts"]
    u,side=v["up"],v["hand"]
    main=side==(1 if (station==2) ^ bool(mirror and a>10) else -1)
    both=np.where(main,1.,v["stereo"]).astype(np.float32)
    L=length*(.54+.46*both)
    off=u-L
    lean=v["wide"]+side*.08*v["tune"]
    tube=(off<-.045)&(lean>1.60+.33*u)&(abs(u*4-np.rint(u*4))>.068)
    metal=tube*both*(.41+.19*note)*(1-.78*locked)
    head=abs(off)<.066+.05*note
    # The weak station breaks into short fragments at the far post.
    fringe=abs(u-.48-.33*needle)
    fuzz=(v["noise"]>.48)&(fringe<.18+.21*e.air)
    reply=fuzz*(1-both)*(.47+.38*note)*(1-locked)
    body=np.zeros((len(i),3),np.float32)
    body+=c["chrome"]*metal[:,None]
    body+=c["hiss"]*reply[:,None]
    body+=c["signal"]*((fringe<.112)*note*(1-both))[:,None]
    distance=1-u
    if station>=3 or act==2:
        distance=np.where(main,1-u,u+.44)
    elif station==2:
        # Stereo: lock to the same pitch, then slip into opposite phases.
        distance=np.where(main,1-u,abs(u-.5)*1.6)
    elif station==1:
        distance=distance+.31*(~main)
    if act==3:
        distance=abs(u-.5)*1.65
    if a<2.4:
        pos=distance-.68*a
        wave=(pos<.21)&(pos>-.68)
        seam=abs(pos)<.092
    else:
        waves=1.45 if act in (0,3) else 2.24
        pos=distance*waves-phase+(~main)*(.5 if mirror else .18)
        thick=abs(pos-np.rint(pos))
        wave=thick<.158+.11*bass
        seam=thick<.056
    body+=c["signal"]*(wave*locked*(.72+.28*both))[:,None]
    body+=c["live"]*(seam*locked*.72)[:,None]
    # Clap breaks vertically into two bands. On the alternate eight
    # one half reflects and the other is swallowed by the chrome.
    split=abs(abs(u-.50)-.74*r)
    crack=(split<.106)*go*max(0.,1-r)*np.where(main|bool(mirror),.73,.42)
    body+=c["live"]*crack[:,None]
    body+=c["tip"]*(head*both*(.53+.42*note))[:,None]
    rgb[i]=body
    # The radio scale across the top. The bass shakes two broad cones
    # on the lower beam, compressing together then pulling apart.
    i=v["dial"]
    d,sky=v["scale"],v["sky"]
    notch=abs(d*6-np.rint(d*6))
    div=(notch<.139)&sky
    line=abs(d-needle)
    if pair:
        line=np.minimum(line,abs(d+needle))
    face=np.zeros((len(i),3),np.float32)
    face+=c["chrome"]*(div*(.33+.38*e.air))[:,None]
    band=abs(d-v["tune"])
    face+=c["signal"]*((band<.32+.29*note)*sky*(.48+.5*note))[:,None]
    face[sky & (line<.17)]=0
    cones=abs(abs(d)-(.29+.36*bass-.21*e.thump))
    speaker=(cones<.14+.15*bass)&~sky
    face+=c["signal"]*(speaker*(.41+.59*go))[:,None]
    kick=(abs(abs(d)-min(1.3,k*1.55))<.23)&~sky
    face+=c["tip"]*(kick*go*max(0.,.96-.85*k))[:,None]
    if station>=3 and locked>.1:
        carry=abs(d+1-(phase*1.5)%2)
        face+=c["live"]*((carry<.29)*sky*locked*.82)[:,None]
    rgb[i]=face
    # Depth rails are the wires from the set. Hat teeth show in the
    # space behind the speaker stroke.
    i=v["sides"]
    z,top=v["z"],v["high"]
    tooth=abs(z*3-np.rint(z*3))<.14
    hat=min(1.,e.air*2.1)*max(0.,1-abs(f.audio.beat-.5)*4)
    wire=abs(z-v["right"]*.51*np.sin(phase*2.6))<.162+.124*bass
    rgb[i]+=c["hiss"]*(wire*(.27+.54*go))[:,None]
    rgb[i]+=c["chrome"]*(tooth*hat*.68)[:,None]
    rgb[i]+=c["signal"]*((abs(z-.92+2.45*k)<.34)*~top*go*.85)[:,None]
    rgb[i]+=c["live"]*((abs(z-.95+2.65*r)<.27)*top*go*.56)[:,None]
    i=v["ends"]
    top,wire=v["upper"],v["web"]
    active=(v["corner"]==v["side"])
    rgb[i]+=c["signal"]*(~top*(wire|active)*(.4+.5*bass))[:,None]
    # The tip reaches a single corner while searching. Stereo lights
    # both. The last refrain passes the spark between them on the clap.
    selected=v["corner"]==(1 if (station==2) ^ bool(mirror and a>10) else -1)
    if station>=3 and locked>.4:
        selected=active
    aerial=np.where(selected,1.,v["stereo"])
    contact=max(locked,float(np.clip((length-.65)*3.3,0,1)))
    rgb[i]+=c["chrome"]*(top*~wire*(.24+.38*note)*aerial)[:,None]
    rgb[i]+=c["tip"]*(top*wire*(.30*note+.64*locked+.23*burst)*aerial*contact)[:,None]
    rgb*=s.light*(.24+.76*np.clip(s.togo/8,0,1))
    # The tuning needle is the last light on the set to go out.
    pointer=v["dial"][sky&(line<.082+.062*note)]
    rgb[pointer]=c["tip"]*(.63+.36*note)*max(.30,s.hero_light)
    rgb*=min(1.,.12+3*f.energy)
