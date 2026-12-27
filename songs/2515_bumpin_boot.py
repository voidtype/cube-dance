"""The back of a candy turquoise lowrider faces the crowd. Every kick
bounces the boot just far enough to see a yellow slit. The plate rattles
on the snare and each vocal throws another piece of beach gear at the lid.
The first chorus pops it open on twin subs. On the second the luggage gets
out and the subs trade punches until the boot drops shut."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cruising California (Bumpin' In My Trunk)", "artist": "The Offspring", "bpm": 124.0, "seconds": 210}
SWATCHES = {"paint":"#00ecbb", "shadow":"#008c82", "lamp":"#ff1260",
            "slot":"#ffdd0b", "chrome":"#c8fff1"}
KNOBS = {"bounce":Knob(1.,.4,1.65), "woofer":Knob(1.,.46,1.43)}
PADS = {"pop":Pad("fire","slot"), "lowride":Pad("hold","paint")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # Front bumper, split taillights and the two rams lifting the lid.
    post=np.flatnonzero(cube.posts)
    sides=np.flatnonzero(cube.rails & (abs(z)<.76))
    front=np.flatnonzero(cube.rails & (z>.76))
    trim=np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("voice",480,1230),x=x,y=y,z=z,
                post=post,sides=sides,front=front,trim=trim,diag=cube.diagonals,
                time=0.,kick=9.,slap=9.,bass=0.,hatch=0.,velocity=0.,pop=99.,
                count=0,beat=0,call=0,gear=[],side=1,again=False,turn=0.,tilt=0.)


def add(rgb,i,a,c):
    q=np.flatnonzero(a>.012)
    if q.size:
        rgb[i[q]]+=a[q,None]*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",480,1230),time=0.,kick=9.,slap=9.,bass=0.,hatch=0.,
                 velocity=0.,pop=99.,count=0,beat=0,call=0,gear=[],side=1,again=False,turn=0.,tilt=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    v["time"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    if e.snap:
        v["side"]*=-1
    if s.drop or f.pad["pop"].pressed:
        v.update(pop=0.,beat=0,again=not v["again"],velocity=3.4)
        if s.drop and f.track and f.track.phrase:
            # A cue into the last chorus must still let the gear escape.
            choruses=sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                         for m,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
            if choruses:
                v["again"]=choruses==1
        v["gear"]=[]
    else:
        v["pop"]+=b
        if e.beat:
            v["beat"]+=1
    d,t,n,k,a=v["pop"],v["time"],v["beat"],v["kick"],v["slap"]
    later=not v["again"]
    salute=min(1.,max(0.,(12-d)/3))
    go=max(s.drive,salute)
    open_boot=max(salute,min(1.,max(0.,(s.storm-.57)*2.7)) if s.drops else 0.)
    # Short damped travel while locked. A full stroke, overshoot and
    # recoil on release. The suspension tips to the other side each bar.
    if e.kick and d>.4:
        v["velocity"]+=(1.55+1.20*go)*f.knob["bounce"]
    lowride=f.pad["lowride"].held
    target=.90*open_boot+.04 if not lowride else .07
    for _ in range(3):
        dt=min(.24,b)/3
        v["velocity"]+=(64*(target-v["hatch"])-10*v["velocity"])*dt
        v["hatch"]+=v["velocity"]*dt
    lid=min(1.,max(0.,v["hatch"]))
    v["bass"]+=(max(e.rumble,f.audio.bass)-v["bass"])*(1-np.exp(-b/.10))
    low=v["bass"]
    v["tilt"]+=((1 if n//4%2 else -1)-v["tilt"])*(1-np.exp(-b/.38))
    rock=v["tilt"]*(.13+.19*lowride)*go
    x,y,z=v["x"],v["y"],v["z"]
    # The bumper sinks left then right, and two cones throw a bright
    # surround out from the dust cap. At rest only the bottom rims show.
    i=v["post"]
    X,Y,Z=x[i],y[i],z[i]
    facing=np.where(Z>0,1.,.105*go)
    seam=-.54+1.20*lid+X*rock
    gap=Y-seam
    add(rgb,i,(abs(gap)<.095)*facing*.89,c["paint"])
    add(rgb,i,(gap<-.13)*(gap>-.18-.24*lid)*facing*(.48+.51*e.thump),c["slot"])
    add(rgb,i,(gap>.14)*(gap<.46)*(abs(X)>.94)*facing*(.29+.39*go),c["shadow"])
    # The cone's inner and outer edges are on separate chords. Every
    # eight beats change from a matched pair to push-pull.
    alternate=bool(n//8%2)^bool(later and d<32)
    hit=np.where(X*v["side"]>0,1.,.39) if alternate else 1.
    radius=(.16+.26*low+.14*np.sin(min(1.,k*1.48)*np.pi))*f.knob["woofer"]
    centre=-.12+rock*X+.14*np.sin(t*1.56)*X*(n//16%2)
    r=abs(Y-centre)
    rim=abs(r-radius*hit)
    sub=(.2+.43*go+.37*open_boot)*facing
    add(rgb,i,(rim<.079+.035*low)*sub,c["paint"])
    add(rgb,i,(rim<.042)*sub*hit*(.36+.56*e.thump),c["chrome"])
    add(rgb,i,(r<.08+.11*low)*(abs(X)<.88)*sub*hit,c["lamp"])
    add(rgb,i,(r<.064+.08*e.thump)*open_boot*facing,c["slot"])
    # Taillights split horizontally on the kick. The top hinges flex
    # on the backbeat. Only their cross-braces show before the release.
    j=v["trim"]
    front=z[j]>.75
    lens=(y[j]<0)&front
    stripe=abs(y[j]+.88)
    add(rgb,j,lens*(stripe<.047+.075*e.thump)*(.55+.4*go),c["lamp"])
    add(rgb,j,lens*v["diag"][j]*(.28+.50*go),c["lamp"])
    hinge=(y[j]>0)&front
    add(rgb,j,hinge*v["diag"][j]*(.29+.61*e.crack+.20*go),c["paint"])
    add(rgb,j,hinge*(~v["diag"][j])*salute*.86,c["slot"])
    # The plate is a yellow row of cutouts in a chrome lip. It breaks
    # loose on the snare, then rattles with diminishing amplitude.
    i=v["front"]
    X,Y=x[i],y[i]
    plate=X-.21*v["side"]*np.exp(-a*3.2)*np.cos(a*22)
    slot=(abs(plate)<.34)&(abs(plate*6-np.rint(plate*6))<.31)
    add(rgb,i,(Y<0)*slot*(.43+.48*e.crack+.15*go),c["slot"])
    add(rgb,i,(Y<0)*(abs(plate)<.36)*(Y<-.94)*(.09+.49*e.crack),c["chrome"])
    bumper=abs(X)-.59+.27*e.thump
    add(rgb,i,(Y<0)*(abs(bumper)<.128)*(.57+.39*go),c["paint"])
    # Split lid. During a build it locks down to a single chrome latch.
    seam=abs(X)-.14-.43*lid
    add(rgb,i,(Y>0)*(seam>0)*(z[i]>.94)*((Y>.9)|(lid>.48))*(.41+.34*go),c["paint"])
    add(rgb,i,(Y>0)*(abs(seam)<.08)*(.34+.55*e.thump),c["chrome"])
    add(rgb,i,(Y>0)*(seam<0)*(Y<.87)*lid*.89,c["slot"])
    # The two pairs of struts telescope in depth.
    j=v["sides"]
    spring=np.where(y[j]>0,a,k)
    ram=.77-1.38*np.minimum(1.,spring*1.4)
    band=abs(z[j]-ram)
    add(rgb,j,(band<.20)*np.clip(1.04-spring,0,1)*go,c["paint"])
    add(rgb,j,(band<.065)*np.clip(1.1-spring,0,1)*go,c["chrome"])
    add(rgb,j,(y[j]>0)*(abs(x[j])>.94)*(z[j]>.7-1.35*lid)*open_boot*.66,c["shadow"])
    rgb*=s.light*(.18+.82*min(1.,s.togo/8))
    # Voice packs the car. The board has a long pink nose and a racing
    # stripe. The sandals are two short soles. The cooler has a pale lid.
    if h.note or s.drop:
        v["call"]+=1
        kind=v["call"]%3
        sign=1 if v["call"]%2 else -1
        v["gear"]=v["gear"][-2:]+[[0.,kind,sign,h.pitch,lid>.58 or s.drop]]
    for item in v["gear"]:
        age,kind,sign,pitch,free=item
        item[0]+=b
        progress=min(1.,age/(1.32 if free else .87))
        height=4*progress*(1-progress)
        roof=free and (not later or kind==0)
        u=sign*(.57-1.14*progress) if free else sign*(.60-.64*height)
        delta=(X-u)*sign
        shape=(abs(delta)<.26) if kind==0 else (abs(abs(delta)-.105)<.063) if kind==1 else (abs(delta)<.19)
        trim=abs(delta+.12)<.04 if kind!=1 else abs(abs(delta)-.105)<.024
        mask=(Y>0) if roof else (Y<0)
        level=(1-progress**2)*s.hero_light*(.83+.24*h.level)
        # Leave dark gaps ahead of the two sandals so they stay separate
        # from the plate as they bounce against the bumper.
        rgb[i[mask & (abs(delta)<.29)]]*=1-.90*level
        add(rgb,i,mask*shape*level,c["lamp"] if kind!=2 else c["paint"])
        add(rgb,i,mask*trim*level,c["chrome"])
        if (free and (later or kind==0)) or (not free and kind==0):
            j=v["post"]
            board=(z[j]>0)&(x[j]*sign>0)
            rise=abs(y[j]+.71-height*((1.04 if free else .57)+.39*pitch))
            add(rgb,j,board*(rise<.21)*level,c["lamp"])
            add(rgb,j,board*(rise<.072)*level,c["slot"])
    v["gear"]=[item for item in v["gear"] if item[0]<(1.32 if item[4] else .87)]
    # Keep overlapping luggage, chrome and cone rims from making a
    # white pulse when several of them hit one corner together.
    np.minimum(rgb,1.,out=rgb)
    rgb*=.82*min(1.,.21+3*f.energy)
