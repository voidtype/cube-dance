"""Abandon. A bell swings just beneath the skin of a reservoir. Each kick peals
down both sides of a pointed arch, bending its reflection in the water.
A black cross breaks the surface, then the spire, then banks of red lancet
windows. Each high note picks one out in silver. At the fourth toll the lake
drains away through the floor, leaving the whole nave dripping in the dark."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Abandon - Original Mix", "artist": "Ophidian", "bpm": 174.94, "seconds": 567}
SWATCHES = {"glass":"#ff1016", "wine":"#ab0017", "pewter":"#80a0bf", "silver":"#dce6fa"}
KNOBS = {"tide": Knob(0., -.55, .55), "swing": Knob(1., 0., 1.55)}
PADS = {"toll": Pad("fire","silver"), "drain": Pad("hold","glass")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance from the keystone down either half of an arch. Continue
    # round the foot to let the two waves meet under the bell.
    u = np.where(y > .79, abs(x), np.where(y < -.79, 4-abs(x), 2-y))
    return dict(score=Score(), hero=Hero("lead", 335, 770), x=x,y=y,z=z,
                face=np.flatnonzero(z>.75), posts=np.flatnonzero(cube.posts),
                roof=np.flatnonzero(cube.rails & (y>0)), floor=np.flatnonzero(cube.rails & (y<0)),
                arch=u.astype(np.float32), depth=(1-z)*.5, diag=cube.diagonals,
                flat=np.minimum(abs(x),abs(z)), lane=g.lane.astype(np.float32),
                tick=0., stage=0, anchor=0, toll=9., clap=9., pitch=.5, note=9.,
                swing=0., velocity=0., hand=1, side=1, weight=0., fall=0., tide=.76)


def band(d, w):
    return np.clip((w-abs(d))*32+.5,0,1)


def paint(rgb,i,tone,power):
    j=np.flatnonzero(power>.006)
    if j.size:
        lit=i[j]
        a=power[j].astype(np.float32)
        for k in range(3):
            rgb[lit,k] += a*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,770), tick=0.,stage=0,anchor=0,toll=9.,clap=9.,
                 swing=0.,velocity=0.,note=9.,weight=0.,fall=0.,tide=.76)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or not v["tick"]:
        v.update(stage=s.drops, anchor=e.beats)
        if f.track and f.track.phrases:
            v["stage"]=sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
            v["stage"]=max(s.drops,v["stage"])
    stage=min(4,v["stage"])
    n=e.beats-v["anchor"]
    turn=n//8%2
    answer=n//16%2
    act=(stage+s.scene)%4
    surge=max(0.,min(1.,(12-s.since)/3))
    go=max(s.drive,surge)
    v["tick"]+=b
    t=v["tick"]
    v["weight"]+=(e.rumble-v["weight"])*(1-np.exp(-b/.18))
    bass=v["weight"]
    strike=e.kick or s.drop or f.pad["toll"].pressed
    v["toll"]=0. if strike else v["toll"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if strike:
        v["hand"]*=-1
        v["velocity"]+=v["hand"]*(.47+.51*go)
    # Damped clapper, driven by impacts. The direction reverses at each strike.
    v["velocity"]-=b*(2.7*v["swing"]+1.1*v["velocity"])
    v["swing"]+=b*v["velocity"]
    v["note"]+=b
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.17):
        v.update(pitch=h.pitch,note=0.,side=-v["side"])
    voice=max(h.level,np.exp(-v["note"]/.46))
    clapper=.55*np.tanh(v["swing"]+.28*np.sin(t*.44))*f.knob["swing"]
    # The lake loses a storey per chorus. Its surface tilts in response to the bass.
    level=(.74,.36,-.04,-.48,-1.25)[stage]+f.knob["tide"]
    if f.pad["drain"].held:
        level=-1.26
    v["tide"]+=(level-v["tide"])*(1-np.exp(-b/(1.22 if surge else 3.)))
    v["fall"]+=b*(.11+.24*go+.42*surge)
    i=v["posts"]
    x,y,z=v["x"][i],v["y"][i],v["z"][i]
    depth=np.where(z>0,1.,.42 if surge or (stage and answer and go>.5) else .095)
    ripple=.05*np.sin(t*.65+z*2)+(.03+.26*bass)*np.sin(t*1.65+x*1.4)*go
    water=v["tide"]+ripple
    below=water-y
    lane=v["lane"][i]
    # High water mark, then ripples of reflected red, broken by black troughs.
    pool=band(below,.065+.065*bass)
    waves=band(np.sin(below*9-1.8*t+.7*lane),.41)*(below>.16)*(below<1.13)
    paint(rgb,i,c["pewter"],depth*(pool*(.55+.28*e.thump)+waves*(.19+.21*bass)))
    # Paired lancets. On the third drop they open from their centres like shutters.
    fold=abs(y) if act==3 else y
    panes=(fold*.5+.5)*(3+answer)+(.12+.16*bass)*np.sign(x)*(-1 if turn else 1)
    glass=band(panes-np.rint(panes),.145+.06*bass+.06*surge)
    reveal=np.clip(-below*12,0,1)
    paint(rgb,i,c["glass"],depth*glass*reveal*(.45+.35*go+.2*surge))
    drip=(y+v["fall"]*(.73+.5*lane)+3*lane)%1
    paint(rgb,i,c["pewter"],depth*(drip<.125)*reveal*(.22+.40*surge))
    if stage==4 and s.since<8:
        # Drain the last water in a single bright accelerating front, then
        # leave four staggered falls of spray running down the mullions.
        edge=.92-1.95*min(1.,s.since/3.6)**2
        spray=(y+.83*s.since+lane*1.7)%1
        paint(rgb,i,c["silver"],depth*(.79*band(y-edge,.17)+.46*(spray<.14)*(y>edge)))
    # Snare flings the slate roof apart in courses from its central ridge.
    i=v["roof"]
    x,z=v["x"][i],v["z"][i]
    run=abs(x)+.82*(1-z)
    if answer:
        run=np.where(z<-.78,abs(x),run)
    slate=band(np.sin(run*9.42+.6*t),.48)*(run<.95+.44*go+.72*surge)
    hat=min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    paint(rgb,i,c["wine"],slate*(.55+.43*go+hat*.53))
    slap=v["clap"]
    if slap<1.25:
        cut=band(run-2.6*slap,.34+.15*surge)
        paint(rgb,i,c["pewter"],cut*(.24+.44*go)*min(1.,(1.25-slap)*3))
    # Iron cross in negative, with silver on the exposed lacing.
    i=v["face"]
    x,y=v["x"][i],v["y"][i]
    cross=(y>.72)&((abs(x)<.068)|(abs(y-.91)<.036)&(abs(x)<.36))
    u=v["arch"][i]
    toll=v["toll"]
    if toll<1.45:
        r=.22+toll*3.94
        if act==2 or (stage==4 and turn):
            u=4-u
        d=u-r
        ring=band(d,.34+.15*surge)+.45*band(d+.65,.12)
        paint(rgb,i,c["glass"],ring*(.52+.59*go))
        paint(rgb,i,c["silver"],band(d,.075)*(.39+.31*go))
    trim=v["diag"][i]
    paint(rgb,i,c["glass"],trim*(y>v["tide"])*(.43+.49*e.crack+.3*surge))
    # Bass pulls the two halves of the submerged foundation away from the drain.
    i=v["floor"]
    a=v["flat"][i]
    gap=.15+.56*bass
    foot=band(a-gap,.165+.08*surge)
    front=np.where(v["z"][i]>.72,1.,.09+.44*surge+.28*answer*go)
    paint(rgb,i,c["wine"],foot*front*(.53+.63*bass+.38*go))
    if (stage>=3 and turn) or surge:
        paint(rgb,i,c["pewter"],band(a-gap+.18,.057)*front*(.34+.6*surge))
    rgb*=s.light*(.12+.88*min(1.,s.togo/10))*(1-.23*voice)*(1+.17*surge)
    # One pitch, one storey. The opposite post answers in reflection.
    i=v["face"]
    key=round(v["pitch"]*5)*.25-.61
    target=np.where(x*v["side"]>0,key,-key if answer else key)
    window=band(y-target,.13+.075*voice)*(abs(x)>.76)
    paint(rgb,i,c["silver"],window*voice*.86*np.where(x*v["side"]>0,1.,.48)*s.hero_light)
    bell=band(x-clapper,.17+.12*voice)*(y>.76)
    paint(rgb,i,c["silver"],bell*(.45+.39*voice+.09*e.thump)*s.hero_light)
    rgb[i[cross]]*=.025
    rgb*=min(1.,.26+3*f.energy)
