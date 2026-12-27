"""D# Fat. A violet fuzz pedal the size of the stage. Skinny lime notes
plug in on the left. The kick stomps a chrome switch, the clap spins
a knurled gain dial overhead. At the drop the pilot light locks on and
the same notes emerge as fat flat-topped bars bristling with fuzz.
Successive stomps fold in the lower octave and cross the leads. In the
break the foot lifts and the thin clean signal plays on its own."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "D# Fat - Original Mix", "artist": "Armin van Buuren, W&W", "bpm": 128.0, "seconds": 328}
SWATCHES = {"case":"#6500fa", "fuzz":"#a21aff", "signal":"#9eff00", "chrome":"#ecffb9"}
KNOBS = {"gain":Knob(1.,.42,1.48), "octave":Knob(.48,.16,.74)}
PADS = {"stomp":Pad("fire","signal"), "feedback":Pad("hold","fuzz")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    across=abs(x)<abs(z)
    along=np.where(across,x,z)
    grain=cube.rng.random(cube.n).astype(np.float32)
    ribs=np.zeros(cube.n,np.float32)
    for run in cube.runs:
        ribs[run]=cube.rng.uniform(-1.,1.)
    return dict(score=Score(),hero=Hero("lead",320,775),
                x=x,y=y,z=z,u=along,noise=grain,rib=ribs,
                rail=np.flatnonzero(cube.rails & (y>0)), base=np.flatnonzero(cube.rails & (y<0)),
                jacks=np.flatnonzero(cube.posts), lamp=np.flatnonzero(cube.corners & (z>0)),
                depth=np.where(z>.7,1.,np.where(z<-.7,.34,.68)).astype(np.float32),
                t=0.,kick=9.,clap=9.,note=9.,pitch=.5,key=0.,old=0.,
                bass=0.,notch=0.,dial=0.,turn=1,steps=0,age=99.,act=0,origin=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,kick=9.,clap=9.,note=9.,bass=0.,steps=0,age=99.,act=0,
                 notch=0.,dial=0.,key=0.,old=0.,origin=0,hero=Hero("lead",320,775))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    for name in ("kick","clap","note","age"):
        v[name]+=b
    if s.drop or f.pad["stomp"].pressed:
        v.update(age=0.,origin=e.beats,kick=0.,steps=0,act=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            parts=f.track.phrases
            v["act"]=max(1,sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                         for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+s.span*.35))
    n=e.beats-v["origin"]
    flip=n//8%2
    swap=n//16%2
    scene=n//32%3
    act,age,t=v["act"],v["age"],v["t"]
    hit=min(1.,max(0.,(12-age)/4))
    go=max(s.drive,hit)
    wet=max(hit, min(1.,s.storm*1.35)*go if act else 0.,float(f.pad["feedback"].held))
    fold=(act in (2,3,5) or scene==1) and wet>.25
    back=(act>=4 and wet>.32) or f.pad["feedback"].held
    if e.kick:
        v["kick"]=0.
    if e.snap:
        v["clap"]=0.
        v["turn"]=1 if flip else -1
        v["notch"]+=v["turn"]*(.16+.18*e.air)
    v["dial"]+=(v["notch"]-v["dial"])*(1-np.exp(-b/.155))
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.135))
    low=v["bass"]
    k,j=v["kick"],v["clap"]
    # Sample a pitch on the attack. A new pitch in an unbroken lead
    # must strike the jacks too. Repeats alternate the bright contact.
    if h.note or (h.on and v["note"]>.22 and abs(h.pitch-v["pitch"])>.155) or s.drop:
        v["steps"]+=1
        v.update(old=v["key"],pitch=h.pitch,note=0.)
        v["key"]=.19*round(6*h.pitch-3)
    amp=max(np.exp(-v["note"]/.54),h.shine)
    way=-1 if swap else 1
    x,y,z,u=(v[g] for g in ("x","y","z","u"))
    depth=v["depth"]
    # The boot. A central stud disappears below a pair of purple jaws.
    # On the break the two return springs extend and hold it up.
    i=v["base"]
    a=abs(u[i])
    press=max(0.,1-k/.94)**2
    gap=.56-.42*press-.12*low
    steel=(a<.095+.26*(1-press))&(z[i]>.7)
    foot=(abs(a-gap)<.11+.087*go+.075*hit)&(z[i]>.18)
    toe=foot&(a<gap-.052)
    rgb[i[foot]]+=c["case"]*((.61+.71*press+.33*wet)*depth[i[foot]])[:,None]
    rgb[i[toe]]+=c["fuzz"]*(.5+.45*press)
    rgb[i[steel]]+=c["chrome"]*(.37+.26*press+.14*wet)
    if hit or back:
        contact=(a<.15+.22*press)&(z[i]>.77)
        rgb[i[contact]]=c["signal"]*(.61+.21*hit)
    # The knurled rim turns a notch with each clap. Hat
    # transients expose the leading teeth on the depth rails only.
    i=v["rail"]
    a=u[i]*way
    knob=.37*np.sin(v["dial"]*3.6)
    r=abs(a-knob)
    groove=(a*4.7-v["dial"]*2.8)
    ridge=abs(groove-np.rint(groove))
    grip=(r<.33+.34*low+.12*wet)&(ridge<.30)&(z[i]>.18)
    rgb[i[grip]]+=c["fuzz"]*((.44+.53*go+.4*e.crack)*depth[i[grip]])[:,None]
    line=(r<.061+.055*e.crack)&(z[i]>.72)
    rgb[i[line]]=c["chrome"]*(.62+.52*e.crack)
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1.
    hat=e.air*max(0.,1-abs(phase-.5)*5.5)
    rasp=(ridge>.397)&(abs(z[i])<.71)
    rgb[i[rasp]]+=c["signal"]*(hat*.94)
    # The four sockets. The active lamp is always on the output side.
    i=v["lamp"]
    lit=(x[i]*way>0)&(y[i]>0)
    pilot=lit & (f.cube.diagonals[i] | (wet>.55))
    rgb[i[pilot]]+=c["signal"]*(.31+.75*wet)
    screws=~lit & f.cube.diagonals[i] & ((y[i]<0) | (flip==1))
    rgb[i[screws]]+=c["case"]*(.24+.37*go+.19*e.thump)
    # Input, output. Bass squeezes two shoulders into the posts. The
    # clap throws a pair of counter-rotating arcs off the dial.
    i=v["jacks"]
    a=y[i]
    output=x[i]*way>0
    level=depth[i]
    offset=.06*v["rib"][i]
    bulk=abs(abs(a+offset)-(.69-.42*low))
    rails=(bulk<.078+.091*low+.052*hit)&(z[i]>0)
    fuzz=rails*(.43+.58*go)*level
    if j<1.25:
        arm=np.where(output,a,-a) if flip else a
        brush=(abs(arm-.8+1.55*j)<.15)&((z[i]>0)|output)
        fuzz+=brush*level*go*(1-j/1.25)
    rgb[i]+=c["case"]*fuzz[:,None]
    build=min(1.,max(0.,s.togo/8))
    rgb*=s.light*(.22+.78*build)
    # Narrow clean pulses turn into square waves. The second jack folds
    # them down, then another pair of bars comes back inverted.
    both=back and (flip or act==5 or f.pad["feedback"].held)
    hot=output|both
    # Give repeated pitches a visible stroke on opposite sides of the
    # same contact, even if the sound holds between them.
    accent=1 if v["steps"]%2 else -1
    centre=v["key"]+.078*accent*np.exp(-v["note"]/.24)
    if scene==2:
        centre*=np.where(output,1.,-1.)
    d=abs(a-centre-offset*.48)
    width=(.058+.044*amp)+hot*(.05*go+wet*(.18+.086*low)*f.knob["gain"])
    if fold:
        echo=abs(a-v["key"]+np.sign(v["key"]+.001)*f.knob["octave"])
        d=np.where(output,np.minimum(d,echo+.085),d)
    if both:
        d=np.minimum(d,abs(a+v["old"])+.12)
    envelope=(.45+.33*amp+.07*hit)*s.hero_light*(.45+.55*build)
    clean=(d<width)&(z[i]>0)
    ragged=(d>width+.045)&(d<width+.10+.13*v["noise"][i])&hot&(z[i]>0)
    spike=(abs(a-centre-.54*accent*width)<.034+.022*np.exp(-v["note"]/.17))&(z[i]>0)
    glow=level*wet*ragged*(.6+.4*amp)*s.hero_light
    rgb[i[ragged]]+=c["fuzz"]*glow[ragged,None]
    rgb[i[clean]]=c["signal"]*envelope
    rgb[i[spike]]=c["chrome"]*max(envelope,1.34*np.exp(-v["note"]/.25)*s.hero_light)
    rgb*=min(1.,.22+3.5*f.energy)
