"""All they have left is love. A patchwork balloon rocks over a cobalt sea, a
wicker gondola swinging on two ropes. Syllables throw sand, an anchor, a parcel,
then two boots overboard. The basket falls away at the drop, the burner opens
and the silk flies out through the roof. It returns as two billowing sails,
then a flotilla of little balloons whose envelopes open on the vocal."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Love Is All I Got", "artist": "Feed Me, Crystal Fighters", "bpm": 130.0, "seconds": 185}
SWATCHES = {"rose":"#ff0057","patch":"#ff576d","fire":"#ff8000","gold":"#ffe695","sea":"#0829cc","foam":"#27adc9"}
KNOBS = {"wind":Knob(1.,0.,2.), "silk":Knob(1.,.65,1.3)}
PADS = {"ballast":Pad("fire","gold"), "burner":Pad("hold","fire")}


def setup(cube):
    x,y,z=cube.xyz01.T
    # A pair of arches meet along the lintel. Measure down from the crown
    # along each one, turning the bend and ending at the waterline.
    u=np.where(cube.posts,1.5-y,np.where(y>.5,abs(x-.5),2-abs(x-.5)))
    front=z>.79
    arch=np.flatnonzero(front & (cube.posts | (y>.5)))
    sea=np.flatnonzero((y<.5)&~cube.posts)
    post=np.flatnonzero(cube.posts&(z>.5))
    high=np.flatnonzero((y>.5)&~front&~cube.posts)
    return dict(hero=Hero("voice",300,1100),score=Score(),arch=arch,sea=sea,post=post,high=high,
                u=u.astype(np.float32),side=np.sign(x-.5),front=front,y=y,z=z,x=x,
                rim=abs(x-.5)>.47, seam=cube.diagonals, grain=cube.rng.random(cube.n).astype(np.float32),
                along=np.where(abs(x-.5)<abs(z-.5),abs(x-.5)+(z<.5),1-z).astype(np.float32),
                t=0.,gust=0.,k=9.,snap=9.,note=9.,count=0,voyage=0,load=[],start=0,heat=0.,bass=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,1100),t=0.,gust=0.,k=9.,snap=9.,note=9.,
                 count=0,voyage=0,load=[],start=0,heat=0.,bass=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,heat=1.,load=[])
        v["voyage"]=s.drops
        if f.track and f.track.phrase:
            seq=f.track.phrases
            v["voyage"]=sum(p.kind=="chorus" and (j==0 or seq[j-1].kind!="chorus")
                            for j,p in enumerate(seq) if p.time<=f.track.elapsed)
    v["t"]+=b
    t=v["t"]
    n=e.beats-v["start"]
    v["k"]=0. if s.drop or e.kick else v["k"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["note"]+=b
    k,slap=v["k"],v["snap"]
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low=v["bass"]
    leap=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,leap)
    flying=max(leap,s.storm*go)
    v["gust"]+=b*(.21+.27*go)*f.knob["wind"]
    wind=v["gust"]
    heel=np.sin(wind)*.096+np.sin(.37*wind)*.043
    v["heat"]=max(v["heat"]*np.exp(-b/.41),e.thump*go,float(f.pad["burner"].held))
    heat=v["heat"]
    if h.note or f.pad["ballast"].pressed:
        v["note"]=0.
        v["count"]+=1
        if flying<.64 or f.pad["ballast"].pressed:
            v["load"]=v["load"][-3:]+[[0.,v["count"]%4,(-1)**v["count"],.35+.16*h.pitch]]
    voice=max(np.exp(-v["note"]/.37),h.level*.74)
    ready=np.clip(s.togo/8,0,1)
    gain=s.light*(.22+.78*ready)
    def paint(i,colour,w):
        j=np.flatnonzero(w>.017)
        if j.size:
            a,amount=i[j],w[j].astype(np.float32)
            for ch,scale in enumerate(c[colour]):
                rgb[a,ch]+=scale*amount

    # The envelope bulges under pressure. A cut basket plummets while
    # the two sides of the envelope lift off the posts in opposite arcs.
    i=v["arch"]
    side=v["side"][i]
    u=v["u"][i]+side*heel
    rise=min(1.,s.since/1.75)**2
    lift=4*rise*(1-rise) if s.since<1.75 else 0.
    sag=.15*(1-ready)+.056*np.sin(.29*t)
    reach=(.665+sag+.13*low+.07*voice+.08*heat)*f.knob["silk"]
    edge=reach-.65*lift
    if v["voyage"]==2:
        edge+=flying*side*.19*np.sin(.89*t)
    # Gores, with black piping and a bright stitched patch travelling on the voice.
    seam=u*(3.15+.62*(n//16%2))+.16*np.sin(wind)+.31*e.crack*side
    fold=np.abs(seam-np.rint(seam))
    width=.262+.05*low
    silk=(u<edge)&(fold<width)
    if flying>.57:
        # One big balloon divides in two, then into a whole fleet.
        size=.41 if v["voyage"]<3 and s.scene%2==0 else .284
        lobe=(u+.21*np.sin(wind*1.8)*side+.14*heat)/size
        fold=abs(lobe-np.rint(lobe))
        silk=(fold<(.24+.077*voice))&(u<edge+.25)
    patch=(np.floor(seam+.5)+v["count"])%3==0
    paint(i,"rose",silk*~patch*(.56+.31*flying+.12*low))
    paint(i,"patch",silk*patch*(.45+.25*voice))
    paint(i,"gold",silk*patch*(fold<.036)*voice*.63)
    paint(i,"rose",(abs(u-edge)<.037)*(.64+.25*heat))

    # Two cords lead to a woven basket. They fray from the top on release.
    i=v["post"]
    y,side=v["y"][i],v["side"][i]
    basket=.28+.076*np.sin(.43*t)+side*.52*heel-.13*(1-ready)
    if s.since<3:
        basket=.31-.49*min(1.,s.since)**2+side*.08*s.since
    line=(y>basket)&(y<1.5-reach)&v["rim"][i]
    wicker=abs(y-basket)<.079
    remaining=max(1-flying,1-min(1.,s.since*1.6))
    paint(i,"fire",line*.24*remaining)
    paint(i,"gold",wicker*(np.cos(126*y)>.0)*.76*max(remaining,float(s.since<1)))
    # Twin tongues seen through the mouth, then a single blast across the crown.
    flame=abs(y-(.53+.20*heat+.22*lift+side*heel))
    lick=.042+(.086+.13*flying)*heat+.13*lift
    paint(i,"fire",(flame<lick)*(.17+.57*heat)*max(.19*go,heat,leap)*(.58+.42*flying))
    paint(i,"gold",(flame<lick*.32)*heat*(.23+.42*flying))
    if leap:
        i=v["arch"]
        opening=abs(v["u"][i]-.84*(1-min(1.,s.since/1.32)))
        paint(i,"fire",(opening<.214)*leap*.74)
        paint(i,"gold",(opening<.071)*leap*.63)

    # Hanging clouds shear apart on the snare. Beyond them the far side
    # of the canopy tugs back a beat later.
    i=v["high"]
    d=v["along"][i]
    rip=abs(d-1.56*slap)
    paint(i,"patch",(rip<.12)*max(0.,1-slap)*(.36+.52*go))
    paint(i,"rose",(np.sin(17*d-wind)>.64)*(.18+.18*flying)*(d<.54+.2*go))
    # Sea and kick ripples, cresting from the splash point outwards.
    i=v["sea"]
    d=v["along"][i]
    turn=1 if n//8%2 else -1
    water=np.sin(d*(12+4*(s.scene%2))+wind*turn*1.3+.84*v["side"][i])
    sea=(water>.59-.22*low)*np.where(v["front"][i],1.,.095)
    paint(i,"sea",sea*(.42+.46*low))
    paint(i,"foam",(abs(d-k*1.5)<.078)*max(0.,1-k)*go*.65)
    paint(i,"foam",(water>.88)*v["front"][i]*(v["grain"][i]<.36)*(.26+.65*e.air))
    rgb*=gain

    # Discarded objects accelerate, then send two little arcs off the water.
    for item in v["load"]:
        age,kind,hand,origin=item
        item[0]+=b
        i=v["post"]
        dy=v["y"][i]-origin-.18*age+.66*age**2
        if kind==0:
            mark=(abs(dy)<.12)&(v["grain"][i]>.51)
        elif kind==1:
            mark=(abs(dy)<.112)&((dy<-.047)|v["rim"][i]|(dy>.066))
        elif kind==2:
            mark=(abs(dy)<.084)&(abs(dy)>.013)
        else:
            mark=abs(abs(dy)-.076)<.032
        paint(i,"gold",mark*(v["side"][i]==hand)*s.hero_light*.83)
        if age>.81:
            i=v["sea"]
            ring=abs(v["along"][i]-(age-.81)*.85)
            paint(i,"foam",(v["side"][i]==hand)*(ring<.053)*s.hero_light*max(0.,1.66-age))
    v["load"]=[a for a in v["load"] if a[0]<1.68]
    # Aloft, each sung syllable lights a new panel, spreading from its seam.
    if flying>.3:
        i=v["arch"]
        center=(.15+.26*(v["count"]%4))
        gleam=abs(v["u"][i]-center-.08*np.sin(wind))
        paint(i,"gold",(gleam<.096)*voice*.78*s.hero_light*(v["side"][i]==(-1)**v["count"]))
    # Soft shoulder where flame and cloth touch on a corner.
    np.minimum(rgb,.78,out=rgb)
    rgb*=min(1.,.24+f.energy*3)
