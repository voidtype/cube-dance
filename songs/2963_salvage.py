"""The water stays level. The row of lit cabins tips away from it, and the
voice calls from one window at a time. Cargo skids to the low end and lamps
go green, then out, under the water. At the drop the whole ship stands on
end. An invisible hand hoists it over the audience, water streaming off.
Next time the hull breaks in two and both halves dangle from the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "All Is Lost - Telekinesis Remix", "artist": "Black Sun Empire, Thomas Oliver, Youthstar, Telekinesis", "bpm": 174.3, "seconds": 297}
SWATCHES = {"sea": "#009877", "foam": "#96ffed", "cabin": "#ff9917",
            "silt": "#637e00", "signal": "#fff3b0"}
KNOBS = {"list": Knob(1.,.45,1.44), "swell": Knob(1.,.25,1.75)}
PADS = {"hoist": Pad("fire","cabin"), "scuttle": Pad("hold","sea")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T.astype(np.float32)
    scale=np.maximum(abs(x),abs(y))
    u,v=x/scale,y/scale
    # Distance along the frame from the centre of the roof, in half edges.
    rail=np.where(abs(v)>=abs(u),np.where(v>0,u,4-u),np.where(u>0,2-v,6+v))
    i=np.flatnonzero(z>.76)
    j=np.flatnonzero(cube.posts)
    k=np.flatnonzero((y<-.76)&~cube.posts)
    m=np.flatnonzero((abs(z)<.76)&(y>.76))
    lane=np.empty(cube.n,np.float32)
    for run in cube.runs:
        lane[run]=cube.rng.uniform()
    return dict(score=Score(),hero=Hero("voice",340,1260),x=x,y=y,z=z,
                front=i,posts=j,keel=k,rope=m,rail=rail[i],lane=lane,
                frame=scale[i]>.97,deep=np.where(z>.74,1.,np.where(z>-.68,.44,.095)).astype(np.float32),
                clock=0.,age=99.,kick=9.,slap=9.,word=9.,call=3,first=0,
                tide=0.,tip=0.,cargo=0.,voyage=0,side=1,drift=0.,snare=1)


def light(rgb,i,col,amount):
    j=np.flatnonzero(amount>.012)
    w=amount[j].astype(np.float32)
    idx=i[j]
    for k in range(3):
        rgb[idx,k]+=col[k]*w


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",340,1260),clock=0.,age=99.,kick=9.,slap=9.,
                 word=9.,first=0,tip=0.,cargo=0.,voyage=0,side=1,tide=0.)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for name in ("clock","age","word","slap","kick"):
        a[name]+=b
    if h.note:
        window=min(7,int(h.pitch*8))
        a.update(word=0.,call=window if window!=a["call"] else (window+1)%8)
    if s.drop or e.kick:
        a["kick"]=0.
    if e.snap:
        a.update(slap=0.,snare=-a["snare"])
    if s.drop or f.pad["hoist"].pressed:
        v=max(0,s.drops-1)
        if f.track and f.track.phrase:
            v=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                  for j,p in enumerate(f.track.phrases) if p.time<f.track.phrase.time)
        a.update(age=0.,first=e.beats,voyage=v,side=1-2*(v%2))
    t,age=a["clock"],a["age"]
    n=e.beats-a["first"]
    burst=min(1.,max(0.,10-age))
    go=max(burst,s.drive)
    lift=age<10 or (s.drops and s.calm<5 and s.togo>20)
    two=lift and (a["voyage"]%2 or (age>12 and n//16%2))
    k,slap=a["kick"],a["slap"]
    call=max(h.level,np.exp(-a["word"]/.47))
    a["tide"]+=(e.rumble-a["tide"])*(1-np.exp(-b/.23))
    bass=a["tide"]
    a["drift"]+=b*(.36+.74*go+.45*bass)
    # List by one window at a time, with a little roll between stops.
    sink=max(min(1.,(s.opened+t)/152)*.66,1-min(1.,s.togo/48))
    if f.pad["scuttle"].held:
        lift=two=False
        sink=1.
    if lift:
        if age<9:
            # A two-beat hold on end, then the bow clears the rail.
            up=min(1.,max(0.,(age-2)/5))
            a["tip"]=2.-2.*up*up*(3-2*up)
        else:
            sway=.5-.5*np.cos(np.pi*(age-9)/(8 if s.scene%2 else 4))
            a["tip"]=(1.84 if n//8%2 else 1.05)*sway+.14*e.thump
    else:
        target=.09+.24*int(sink*8)+.12*np.sin(t*.27)
        a["tip"]+=(min(2.48,target*f.knob["list"])-a["tip"])*(1-np.exp(-b/2.3))
    roll=a["tip"]
    way=a["side"]
    sea=-.32+.31*bass+.058*np.sin(.41*t)+.16*sink
    if f.pad["scuttle"].held:
        sea=.5
    # On the kick the waterline kicks up a second, detached green crest.
    i=a["posts"]
    y=a["y"][i]
    x=a["x"][i]
    z=a["z"][i]
    w=a["deep"][i]
    d=y-sea
    crest=np.clip(1.5-abs(d)*17,0,1)
    below=(d<-.085)&(d>-.29-.31*bass)
    surge=np.clip(1.3-abs(d-(.04+1.18*k))*5.3,0,1)*max(0.,1-k)
    light(rgb,i,c["sea"],(below*(.4+.48*bass)+surge*(.57+.58*go))*w)
    light(rgb,i,c["foam"],crest*(.54+.24*go)*w)
    # A snare slaps spray up one side. After the rescue each rod drains
    # at a different speed, with the white head of each drop leading it.
    splash=abs(d-1.16+1.54*(slap-.35)**2)<.24
    light(rgb,i,c["foam"],splash*(x*a["snare"]>0)*max(0.,1-slap)*w)
    if lift:
        strand=(y*1.73+a["drift"]*(.58+.26*a["lane"][i])+a["lane"][i])%1
        stream=np.clip(1.2-strand*2.75,0,1)*(d>-.06)
        light(rgb,i,c["foam"],stream*w*(.39+.49*burst+.16*bass))
    # Reflection breaks into independent slats on the bottom beams.
    i=a["keel"]
    x,z=a["x"][i],a["z"][i]
    phase=6.4*x-5*z+2.4*np.sin(z*4.3+x*2+t*.36)+a["drift"]*2
    ripple=np.clip(2.7*np.sin(phase)*f.knob["swell"],0,1)
    echo=np.clip(1.3-abs(abs(x)-min(1.,k*1.82))*4.2,0,1)*max(0.,1-k)
    light(rgb,i,c["sea"],(ripple*(.52+.42*bass)+echo*go)*(.12+.88*a["deep"][i]))
    light(rgb,i,c["foam"],echo*a["deep"][i]*go*.67)
    # The running rigging snaps taut on the backbeat.
    i=a["rope"]
    cord=abs(a["z"][i]*a["snare"]-.78+1.9*slap)<.32
    beads=np.cos(13*a["z"][i]-a["drift"]*3)>.52
    light(rgb,i,c["sea"],(cord*.94+beads*(.23+.57*burst))*(.19+.81*go)*(.53+.47*(a["z"][i]>0)))
    rgb*=s.light*(.28+.72*min(1.,max(0.,s.togo/8)))
    # Eight cabins and one loose crate. Each syllable comes from a cabin,
    # even after it goes under. The glass changes colour at the waterline.
    i=a["front"]
    q=a["rail"]*way
    if two:
        q=abs((q+4)%8-4)
        roll=.58+.81*roll
    along=(q-roll+4)%8-4
    cell=(along+1.34)/.335
    which=np.floor(cell)
    pane=abs(cell-which-.5)<(.204+.05*go+.052*burst)
    hull=(cell>=0)&(cell<8)
    wet=a["y"][i]-sea
    if lift:
        wet=wet+1.36
    lamp=pane & hull
    # Keep the windows distinct where the drenched side passes the sea.
    rgb[i[hull & (wet>0)]]*=.13
    bright=(.62+.18*go+.27*burst)*s.light*(.36+.64*min(1.,max(0.,s.togo/6)))
    light(rgb,i,c["cabin"],lamp*(wet>0)*bright)
    light(rgb,i,c["silt"],lamp*(wet<=0)*(wet>-.61)*bright)
    # The thin handrail glints under the windows as the deck tips.
    light(rgb,i,c["cabin"],hull*a["frame"]*(wet>-.35)*(.09+.031*bass)*bright)
    a["cargo"]+=((1.13*np.sin(t*.81) if lift else min(1.14,roll*1.3)-.57*e.crack)-a["cargo"])*(1-np.exp(-b/.42))
    crate=abs(along-a["cargo"])<.105+.12*e.crack
    light(rgb,i,c["foam"],crate*(.37+.32*go)*s.hero_light)
    port=a["call"]
    if two:
        port=max(port, int(np.ceil((1.34-roll)/.335-.5)))
    voice=(abs(cell-port-.5)<.26+.17*call)&hull
    light(rgb,i,c["signal"],voice*(.27+.93*call)*s.hero_light)
    rgb*=min(1.,.18+3*f.energy)
