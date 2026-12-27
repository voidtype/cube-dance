"""Two comb jellies drift in the dark. A sung note rolls along eight teeth
of one belly and the other plays it back one beat later. In the build the
delay closes. At the drop they mesh like a zip and swim as one. Then they
part around the corners, trading colours on the way through each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Stay With Me","artist":"Anile","bpm":174.0,"seconds":251}
SWATCHES = {"violet":"#8c22ff","lime":"#a7ff18","deep":"#2421c9","pearl":"#eaffde"}
KNOBS = {"lag":Knob(1.,.22,2.), "fins":Knob(1.,.52,1.45)}
PADS = {"together":Pad("hold","lime"), "call":Pad("fire","pearl")}


def setup(cube):
    x,y,z=(cube.xyz/1.30).T
    # Equal distances round the front window, from twelve o'clock.
    q=np.where(abs(x)>abs(y),np.sign(x)*(2-y),np.where(y>=0,x,np.sign(x)*(4-abs(x))))
    glass=np.flatnonzero(z>.77)
    rim=np.flatnonzero((z<=.77)&(z>-.8))
    far=np.flatnonzero(z<=-.8)
    return dict(hero=Hero("voice",275,690),score=Score(),front=glass,loop=q[glass],
                weight=0.,diag=cube.diagonals[glass],
                sides=rim, depth=z[rim], high=y[rim]>0, right=x[rim]>0,
                far=far, echo=q[far], clock=0., drift=0., pulse=9., clap=9.,
                bass=0., calls=[], swing=1, since=99., start=0, sync=0.,
                turn=0., push=0., rounds=0, last=.5, note=9.)


def gap(d):
    return d-8*np.rint(d*.125)


def paint(rgb, k, tone, mask):
    i=np.flatnonzero(mask>.008)
    rgb[k[i]]+=tone*mask[i,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(calls=[],swing=1,weight=0.,since=99.,start=0,sync=0.,pulse=9.,
                 clap=9.,bass=0.,push=0.,rounds=0,note=9.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        v.update(since=0.,start=e.beats,sync=1.,drift=0.,rounds=s.drops,calls=[])
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["rounds"]=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0))
    if e.kick or s.drop:
        v["pulse"]=0.
    if e.snap:
        v.update(clap=0.,swing=-v["swing"])
    for k in ("since","clock","pulse","clap","note"):
        v[k]+=dt
    b,t=v["since"],v["clock"]
    n=e.beats-v["start"]
    reverse=v["rounds"]>0 and v["rounds"]%2==0
    act=(s.scene+int(reverse))%3
    bind=max(0.,min(1.,(10-b)/2))
    # In the near-silent opening even a little rumble can fool the beat
    # detector. Keep the current out until the music has some real weight.
    wave=f.audio.wave
    rms=float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    v["weight"]+=(min(1.,rms*7)-v["weight"])*(1-np.exp(-dt/.85))
    weight=v["weight"]
    go=max(s.drive*weight,bind)
    close=min(1.,max(0.,(16-s.togo)/14))
    target=max(close,bind,.51*s.storm,float(f.pad["together"].held))
    v["sync"]+=(target-v["sync"])*(1-np.exp(-dt/.83))
    link=v["sync"]
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    low=v["bass"]
    # Store each call with its own delay and pitch. Even a short call is
    # answered, independently of what the first animal is singing now.
    if h.note or (h.on and v["note"]>.37 and abs(h.pitch-v["last"])>.23) or f.pad["call"].pressed or s.drop:
        v.update(note=0.,last=h.pitch,push=.22+.15*h.pitch)
        v["calls"]=v["calls"][-5:]+[[0.,(1-link)*f.knob["lag"],h.pitch]]
    v["calls"]=[event for event in v["calls"] if event[0]<event[1]+1.5]
    for event in v["calls"]:
        event[0]+=dt
    step=v["push"]*(1-np.exp(-dt/.29))
    v["push"]-=step
    if not f.freeze:
        way=-1 if f.reverse else 1
        v["drift"]+=way*(dt*(.077+go*(.21+.23*low))+step)
        v["turn"]+=way*dt*(.27+low*.52)
    drift=v["drift"]
    centre=drift if act!=2 else 2.32*np.sin(drift*.68)
    if reverse:
        centre=-centre+4
    span=(1.78+.51*np.sin(t*.38))*(1-link)+.31*link
    if n//8%2 and not bind:
        span*=np.cos(drift*.93)
    if b<8 and reverse:
        span+=1.35*np.sin(b*np.pi/2)
    kick=v["pulse"]
    clap=v["clap"]
    strong=min(1.,.40+.85*weight+.38*bind)
    i,u=v["front"],v["loop"]
    # Each bass swell pushes a broad eddy out behind the pair. On the
    # kick the eddy splits and two pressure fronts run round to meet it.
    aft=gap(u-centre-4)
    current=(abs(aft)<.38+1.03*low)*(abs(aft)>.14)
    paint(rgb,i,c["deep"],current*(.07+.64*go)*(.55+.45*low))
    if kick<1.4:
        bow=abs(abs(aft)-3.25*kick)
        paint(rgb,i,c["violet"],(bow<.29+.12*low)*go*min(1.,1.4-kick))
    # Backbeat parts the water in the opposite direction. The eddies
    # run down the depth rails in alternation with the bass.
    if clap<1.3:
        slash=abs(gap(u-centre-v["swing"]*(2.75-3.1*clap)))
        paint(rgb,i,c["lime"],(slash<.42)*min(1.,1.3-clap)*go*.93)
    j,z=v["sides"],v["depth"]
    bank=v["high"] if n//16%2 else v["right"]
    crest=np.where(bank,z,-z)
    keel=abs(crest-.5*np.sin(.81*t))<.08+.16*low
    paint(rgb,j,c["deep"],keel*go*(.44+.55*low))
    if clap<1.1:
        paint(rgb,j,c["violet"],(abs(z-.79+clap*1.77)<.23)*go*(1.1-clap))
    # A dim refraction goes the other way across the back glass.
    j=v["far"]
    reflected=abs(gap(v["echo"]+centre))
    paint(rgb,j,c["deep"],(abs(reflected-1.64)<.21)*go*(.16+.25*e.air))
    fade=min(1.,max(.1,s.togo/8))
    rgb*=s.light*fade
    # Eight paired rows of cilia. When meshed, alternate teeth belong to
    # different animals, so the dark between them stays sharp.
    for k,sign in enumerate((-1,1)):
        swap=reverse and n//8%2
        tone=c["lime"] if k!=swap else c["violet"]
        pos=centre+span*sign
        size=(.79+.21*go+.19*low+.67*link)*f.knob["fins"]
        a=gap(u-pos)/size
        roll=sign*(a*3.9-v["turn"])+.31*v["diag"]
        comb=abs(roll-np.rint(roll))<.276
        if link>.79:
            mesh=gap(u-centre)*2.75-v["turn"]*.73-.5*k
            comb=abs(mesh-np.rint(mesh))<.176
        body=np.clip((1-abs(a))*9,0,1)
        spine=(abs(a)<.27)&(link<.77)
        force=body*(.052+(.64+.22*go+.25*bind)*comb)
        force+=spine*.23
        paint(rgb,i,tone,force*s.light*fade)
        # A discrete white pearl sweeps through the comb from tail to lip.
        recent=next(((age-k*lag,pitch) for age,lag,pitch in reversed(v["calls"])
                     if 0<=age-k*lag<1.45),None)
        if recent:
            age,pitch=recent
            pearl=abs(a-sign*(min(1.,age*(.88+.45*pitch))*1.9-.91))
            flash=np.clip((.163-pearl)*21,0,1)*min(1.,(1.45-age)*2)
            paint(rgb,i,c["pearl"],flash*s.hero_light*(.66+.34*fade))
        eye=abs(a+.65*sign)<.065
        paint(rgb,i,c["pearl"],eye*s.hero_light*(.34+.42*h.level))
    rgb*=strong
