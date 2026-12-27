"""Cross-laid beech blocks with daylight between them. The growl picks a loose
end, taps it out and lifts it to the top. The missing pieces stay missing.
The bottom one goes on the drop. The stack twists in mid-air then breaks
into orange tumbling blocks, rebounding from the floor on the kick. On the
next collapse opposing piles fall through one another in a scissor motion."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The End Is Near, Pt. 1 - Dirtyphonics Remix",
        "artist": "12th Planet & Flinch, 12th Planet, Flinch, Dirtyphonics", "bpm": 175.0, "seconds": 318}
SWATCHES = {"beech":"#ffda8d", "honey":"#ca6915", "coal":"#bb2202",
            "furnace":"#ff4b00", "end":"#fff7ce"}
KNOBS = {"lean":Knob(1.,0.,1.8), "bounce":Knob(1.,.35,1.5)}
PADS = {"pull":Pad("fire","end"), "topple":Pad("fire","furnace")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero(cube.posts)
    bank = (x[i]>0).astype(int)+2*(z[i]<0)
    # Eight courses, four exposed ends per course, crossed grain on alternate levels.
    lane = np.where(abs(x[i])>.95,1,0)+2*(abs(z[i])>.95)
    ledges=[]
    for sign in (1,-1):
        j=np.flatnonzero(~cube.posts & (y*sign>0))
        a=np.where(abs(x[j])<abs(z[j]),x[j],np.sign(x[j])*(2-z[j]))
        a=np.where(z[j]<-.74, np.sign(x[j]+.001)*(4-abs(x[j])),a)
        ledges.append((j,a,z[j],(np.abs(a*3)-np.floor(np.abs(a*3)))<.61))
    # Each loose block has a different delay and rebound. The same table
    # maps the original courses to their compact resting order on the ground.
    delay=cube.rng.uniform(0,.43,(4,8))
    return dict(hero=Hero("bass",54,238),score=Score(),post=i,bank=bank,lane=lane,
                h=(.5+y[i]*.58)*8, decks=ledges, holes=np.zeros((4,8),bool),
                delay=delay, order=np.arange(8,dtype=np.float32)[None,:],
                slope=np.array([-1.,1.,1.,-1.])[:,None], clock=0., note=99.,
                fall=99., kick=9., clap=9., low=0., pick=0, count=0, hand=0,
                level=2, start=0, drops=0, tilt=0., raised=0)


def tint(rgb, i, colour, amount):
    j=np.flatnonzero(amount>.01)
    rgb[i[j]]+=colour*amount[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(note=99.,fall=99.,kick=9.,clap=9.,low=0.,count=0,raised=0,start=0,drops=0,tilt=0.)
        v["holes"].fill(False)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop or f.pad["topple"].pressed:
        v.update(fall=0.,start=e.beats,drops=s.drops,raised=0)
        if s.drop and f.track and f.track.phrase:
            ph=f.track.phrases
            v["drops"]=sum(p.kind=="chorus" and (not k or ph[k-1].kind!="chorus")
                           for k,p in enumerate(ph) if p.time<=(f.track.elapsed or 0))
        v["holes"].fill(False)
        v["holes"][:2,0]=True
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v["clap"]=0.
        v["hand"]=1-v["hand"]
    if h.note or f.pad["pull"].pressed:
        v["note"]=0.
        v["count"]+=1
        if v["count"]%7==0:
            v["holes"].fill(False)
        v["pick"]=1-v["pick"]
        v["level"]=1+int((5*h.pitch+v["count"]*3)%5)
        v["holes"][v["pick"],v["level"]]=True
        v["raised"]=min(6,v["raised"]+1)
    for a in ("note","kick","clap","clock","fall"):
        v[a]+=dt
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-dt/.11))
    t,age,low=v["clock"],v["fall"],v["low"]
    n=e.beats-v["start"]
    other=v["drops"]%2==0
    act=(s.scene+v["drops"])%3
    crash=min(1.,max(0.,(11-age)/2))
    go=max(crash,s.drive)
    rubble=age<11 or (s.storm>.61 and s.togo>16 and age<200)
    power=min(1.,.22+3*f.energy)
    tension=min(1.,max(0.,(18-s.togo)/15))
    tap=max(0.,1-v["note"]*.92)
    lift=min(1.,v["note"]*.89)
    kick=max(0.,1-v["kick"]*1.08)
    slap=max(0.,1-v["clap"]*1.14)
    i,y,bank=v["post"],v["h"],v["bank"]
    front=bank<2
    left=bank%2
    above=v["order"]
    # Position the centre of every beam, then find the closest one on
    # each post. The stack first hangs for one beat, with no bottom course.
    v["tilt"]+=(np.sin(.55*t)*(.14+.53*tension+.20*low)-v["tilt"])*(1-np.exp(-dt/.37))
    lean=v["tilt"]*f.knob["lean"]
    loose=v["note"]
    if rubble:
        # Ballistic flight, hard impact, then two successively lower bounces.
        direction=v["slope"]*(-1 if n//8%2 else 1)
        delay=v["delay"]+.095*above
        if other:
            delay=delay+.33*direction*(-1)**above
        a=np.maximum(0.,age-1-delay)
        wobble=np.sin(age*1.9)*np.maximum(0.,1.-a*.6)
        high=above+.5+direction*(.83*wobble+.16)*((above+2)/9)
        floor=.34+above*.29
        flight=np.sqrt(np.maximum(0.,high-floor)/2.65)
        after=np.maximum(0.,a-flight)
        bounce=np.maximum(0.,1-np.square((after-.73)/.73))*1.89
        bounce+=np.maximum(0.,1-np.square((after-1.92)/.46))*.66
        centres=np.maximum(floor,high-2.65*a*a)+bounce*f.knob["bounce"]
        # Broken beams are thrown back up in staggered volleys by the drums.
        fire=np.clip((v["kick"]-delay*.32)/1.45,0,1)
        launch=4*fire*(1-fire)
        scatter=(above+1)*(.63+.24*direction*(1-2*(n//16%2)))
        if act==2:
            scatter=7.7-scatter*.74
        rise=launch*scatter*f.knob["bounce"]+.92*low*np.sin(above*2+t)
        centres+=np.clip((age-3)/2,0,1)*rise
        if other:
            centres=np.where((above%2==1)&(age>1),8-centres,centres)
    else:
        centres=above+.48+lean*v["slope"]*(above/7)**2
    # Resolve the small stack on a one-dimensional strip per post.
    grid=np.arange(128,dtype=np.float32)/16
    gaps=np.abs(grid[:,None]-centres[:,None,:])
    nearest=np.argmin(gaps,axis=2)
    which=np.minimum(127,np.maximum(0,(y*16).astype(int)))
    row=nearest[bank,which]
    delta=y-centres[bank,row]
    end=(v["lane"]//2==row%2)
    show=(row<min(8,5+v["raised"]//2)) & ~v["holes"][bank,row]
    if rubble:
        show=(row>0) | (age>2)
    timber=show & (abs(delta)<(.25+.045*low if rubble else .30))
    rear=np.where(front,1.,.09+.06*go)
    tone=rear*(.52+.22*go+.22*crash)
    tint(rgb,i,c["furnace" if rubble else "honey"],timber*~end*tone)
    tint(rgb,i,c["beech" if not rubble else "coal"],timber*end*tone)
    # A cut face flips toward the crowd on every backbeat.
    shard=(abs(y-(1+6*slap))<.92)&(left==v["hand"])
    tint(rgb,i,c["end"],shard*front*go*min(.74,slap*2))
    if not rubble:
        # A finger feels its way along the joints in the quiet passages.
        test=3.55+2.64*np.sin(.38*t)+.47*e.voice
        feel=(abs(y-test)<.42)&(bank==int(np.cos(.19*t)>0))
        tint(rgb,i,c["end"],feel*(.54+.4*e.voice)*(1-.8*go))
    # Pulled piece travels independently of the remaining courses.
    position=(v["level"]+.45)*(1-lift**2)+8.2*lift**2
    hand=(bank==v["pick"]) & (abs(y-position)<.63+.27*h.level)
    if rubble:
        hand=(bank==v["pick"]) & (abs(y-(.72+6.55*tap))<.91)
    top,bottom=v["decks"]
    j,u,z,slats=top
    load=(abs(u)<.29+.13*v["raised"]) & slats
    tint(rgb,j,c["honey"],load*(.44+.29*go)*(1-.9*float(rubble)))
    split=abs(abs(u)-1.69*(1-slap))<.46
    tint(rgb,j,c["beech"],split*go*slap)
    if rubble:
        # A gap opens overhead and the two ends teeter on the corners.
        rim=abs(abs(u)-1-.33*np.sin(t*1.3))<.26+.11*low
        tint(rgb,j,c["furnace"],rim*(.49+.5*crash))
    j,d,z,slats=bottom
    # The last supporting beam slides bodily off the front of the board.
    base=(abs(d-.95*tension)<.84)&(z>.7)
    if not rubble:
        tint(rgb,j,c["honey"],base*(.44+.28*low))
    else:
        wave=abs(abs(d)-.92-.65*np.sin(age*1.55))<.39
        tint(rgb,j,c["furnace"],wave*(.58+.42*crash))
    feet=abs(abs(d)-1.52*(1-kick))<.32
    tint(rgb,j,c["beech"],feet*go*kick*.82)
    tint(rgb,j,c["coal"],slats*(abs(d)<.33+1.48*low)*(.53+.47*go))
    rgb *= s.light*min(1.,max(.12,s.togo/8))
    tint(rgb,i,c["end"],hand*max(h.level*.74,tap)*s.hero_light)
    j,u,z,slats=top
    lands=abs(u-(v["pick"]*2-1)*(.88-.86*min(1.,max(0.,loose-1))))<.26
    tint(rgb,j,c["end"],lands*max(0.,1-abs(loose-1.13))*s.hero_light)
    rgb *= power
