"""Do You Mind. Two people on a back seat share one pair of earphones.
The cable splits at the floor. Kick beads race to both ears, the voice
picks one ear at a time, and the short wire draws the listeners together.
They touch in rose on the chorus, nod in time, then lean away. The second
time the colour follows them home and their reflections nod in canon."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Do You Mind - Remix", "artist": "Kyla, DJ Paleface, Crazy Cousinz", "bpm": 127.0, "seconds": 209}
SWATCHES = {"left": "#ff8519", "right": "#00d7bc", "wire": "#fff3df",
            "rose": "#ff275c", "beat": "#ff80aa"}
KNOBS = {"lean": Knob(1., .35, 1.4), "nod": Knob(1., 0., 2.2)}
PADS = {"share": Pad("hold", "rose"), "send": Pad("fire", "wire")}


def setup(cube):
    x,y,z = (2*cube.xyz01-1).T
    # Two paths from the splitter to the shared point over the crowd.
    # Keep the distance continuous through the lacing at the four bends.
    side = cube.rails & (abs(x)>abs(z))
    d = np.where(abs(x)>abs(y),2+y,np.where(y<0,abs(x),4-abs(x)))
    outer = (z>.96) & ((abs(x)>.96)|(abs(y)>.96))
    faces=[]
    for right in (False,True):
        i=np.flatnonzero((x>0)==right)
        m=i[~side[i] & (z[i]>0)]
        r=i[~side[i] & (z[i]<0)]
        a=i[side[i]]
        faces.append((m,d[m],outer[m],r,d[r],a,(1-z[a])*.5,y[a]>0))
    return dict(hero=Hero("voice",280,740),score=Score(),faces=faces,
                t=0.,calls=0,ear=0,voice=[0.,0.],kick=8.,snap=8.,low=0.,
                near=0.,start=0,manual=9.,flip=0,second=False)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,740),kick=8.,snap=8.,voice=[0.,0.],
                 manual=9.,near=0.,start=0,low=0.,calls=0,second=False)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,near=1.,second=s.drops>1)
        if f.track and getattr(f.track,"phrases",None) and f.track.elapsed is not None:
            v["second"]=sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.25*s.span)>1
    v["t"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["manual"]=0. if f.pad["send"].pressed else v["manual"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"]^=1
    if h.note:
        v["calls"]+=1
        v["ear"]=(0,1,0,0,1,0,1,1)[v["calls"]%8]
        v["voice"][v["ear"]]=1.
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.21))
    bass=v["low"]
    n=e.beats-v["start"]
    second=v["second"]
    act=(s.scene+int(second))%4
    opposite=(n//8)%2
    lead=(n//16)%2
    together=f.pad["share"].held
    union=max(float(together),np.clip((11-s.since)/3,0,1))
    go=max(s.drive,union)
    # The question gets closer with each reply, then the cable pulls taut.
    chorus=s.drops and s.storm>.62
    near=.1+.30*h.held+.34*e.lift
    if chorus:
        near=(.57,.28,.67,.38)[act]+.19*np.cos(np.pi*s.since/4)
    v["near"]+=(max(near,union)-v["near"])*(1-np.exp(-b/.65))
    join=v["near"]
    blush=max(union, .81*join if chorus else .12*join)
    dim=s.light*(.24+.76*min(1,max(0,s.togo/8)))
    beat=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["kick"]%1
    hat=max(0,1-abs(beat-.51)*5)*e.air
    for j,(m,d,wire,r,back,a,depth,high) in enumerate(v["faces"]):
        v["voice"][j]*=np.exp(-b/.57)
        call=max(v["voice"][j],h.level if v["ear"]==j else 0.)
        answer=max(call,union*h.level)
        trade=second and (union or opposite)
        col=c["right" if bool(j)!=bool(trade) else "left"]
        shade=col*(1-blush)+c["rose"]*blush
        # Their nods start out of phase, settling on a shared downbeat.
        offset=(j^lead)*(1-union)*(.6 if opposite else .31)
        k=v["kick"]-offset
        nod=max(0,1-abs(k-.23)*2.65)
        tilt=np.sin(v["t"]*(.95 if j else 1.22)+j*2)
        lean=join*f.knob["lean"]
        ear=2.29+1.38*lean+.26*tilt*(1-join)+.25*answer*(1-union)
        ear=min(3.8,ear)-(.16+.26*go)*nod*f.knob["nod"]
        if second and not union and act in (1,3):
            ear-=.32*(j^opposite)
        radius=.49+.18*bass+.11*union
        dist=abs(d-ear)
        shell=np.clip((radius-dist)*18,0,1)*np.clip((dist-.14)*20,0,1)
        part=(.56+.24*go+.22*nod+.27*union)
        # One strand winds up to the ear, with a visible gap around the
        # earpiece. Every low hit and pad press sends a bead up each half.
        strand=wire & (d<ear-.14)
        ball=np.zeros_like(d)
        for age in (v["kick"],v["manual"]):
            if age<1:
                gap=d-ear*min(1,age*1.52)
                ball=np.maximum(ball,np.clip((.245-abs(gap))*10,0,1)*min(1,(1-age)*4))
        plug=np.clip((.086+.091*answer-dist)*30,0,1)
        # The splitter rides up behind the beads on the downbeat.
        fork=np.clip((.17-abs(d-join**3*(ear-.24)))*24,0,1)
        band=(.164+.105*go+.14*e.thump)*strand*(dist>radius)
        body=shell*part*(1-.76*ball)*(1-.78*plug)
        pink=ball*(.56+.57*go)+fork*.62
        for channel in range(3):
            rgb[m,channel]+=dim*(body*shade[channel]+band*c["wire"][channel]+pink*c["beat"][channel])
            rgb[m,channel]+=s.hero_light*plug*(.48+.9*answer)*c["wire"][channel]
        # Bass compresses the seat from both ends, leaving a gap at the fork.
        seat=(d>.28)&(d<.42+.56*bass+.14*e.thump)
        rgb[m]+=((seat*(.28+.48*bass)*dim)*(1-ball))[:,None]*col
        # The back window holds their reflections. The second chorus
        # separates them vertically and trades the two colours every 8 beats.
        mirror=ear-.46+.38*tilt
        if second:
            mirror=4-ear if j==opposite else 1.95+.78*tilt
        shadow=np.clip((.35+.08*go-abs(back-mirror))*13,0,1)*(j==lead or union>.2)
        if second and union:
            # After the kiss the colours of the two plugs run down the
            # opposite wires. They meet at the floor, then climb back.
            target=.22+3.3*abs(1-s.since%4*.5)
            echo=np.clip((.34-abs(d-target))*18,0,1)
            rgb[m]+=(echo*dim*union)[:,None]*col
        rgb[r]+=(shadow*(.07+.24*go)*dim)[:,None]*shade
        # Clap tugs the cable on the two sides in opposite directions.
        # Hats leave two silver crimps on the upper return wire.
        q=depth if j==v["flip"] else 1-depth
        loop=np.clip((.16-abs(q-v["snap"]*1.36))*18,0,1)
        loop*=high | (j==v["flip"])
        foot=(~high)&(depth<.15+.28*bass)&(depth>.09)
        crimp=high & (abs(abs(depth-.5)-.21)<.07)
        rgb[a]+=(loop*dim*(.35+.61*go))[:,None]*c["beat"]
        rgb[a]+=(foot*dim*(.14+.47*bass))[:,None]*col
        rgb[a]+=(crimp*hat*dim)[:,None]*c["wire"]
    rgb*=min(1.,.18+3*f.energy)
