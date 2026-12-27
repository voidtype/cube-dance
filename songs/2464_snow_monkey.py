"""Nirvana. A red face sits perfectly still in the hot spring. Two black
slits stay closed while the bass shifts the waterline and kicks send rings
out from the bather. A clear note catches a snow crystal in the steam.
On the drop a second blizzard curls round the face. On the return the wind
blows back through the first storm and the crystals hang upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Nirvana","artist":"Reinier Zonneveld, HI-LO, Oliver Heldens","bpm":130.0,"seconds":260}
SWATCHES = {"skin":"#ff180b","spring":"#a3000c","steam":"#ff5848","snow":"#ffe9df"}
KNOBS = {"wind":Knob(1.,.38,1.75),"steam":Knob(1.,.35,1.8)}
PADS = {"squall":Pad("fire","snow"),"reverse":Pad("toggle","skin")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    r=np.sqrt((x+1)**2+(y+1)**2+(z-1)**2)
    face=np.flatnonzero(r<.64)
    # Split one small sphere across all three arms of the corner.
    # Two closed eyes in the red, a pair of warm ears on the outer rim.
    diagonal=cube.diagonals[face]
    # The front cross gives two short, downturned eyelids. Leave the
    # centre unlit so the hardware's X disappears into the face.
    high=y[face]+1
    wide=x[face]+1
    mask=diagonal & (z[face]>.94)
    eye=mask & (high>.137)&(high<.197)
    chin=mask & (high>.067)&(high<.10)
    border=(abs(wide-.115)<.075)|(abs(high-.115)<.075)
    cheek=(~diagonal)&(r[face]<.33)&border
    ear=(abs(r[face]-.386)<.055)&(z[face]>.85)
    bank=np.flatnonzero((y<-.76)&(r>.645))
    roof=np.flatnonzero((y>.77)&(r>.53))
    sky=np.flatnonzero((r>.65)&(y>-.82))
    # A cylinder of warm air splits the falling snow. Give each rail of
    # the truss a slightly different perspective on the same gust.
    lane=np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run]=cube.rng.random()
    fields=[]
    for sign in (1,-1):
        along=-y+.62*x*sign+.41*z
        curve=1.24/(.35+r*r)
        fields.append(((along+.21*lane)[sky],(along+curve*sign+.25*lane)[sky]))
    # Pitch can put the still crystal anywhere on the sheltered side,
    # from low on the right post up and over the front.
    crown=np.flatnonzero((z>.8)&((x>.81)|(y>.8)))
    walk=np.where(y> x,2-x,y)[crown]
    return dict(score=Score(),h=Hero("lead",295,680),cheek=face[cheek],ear=face[ear],
                eye=face[eye], chin=face[chin], fur=face[(r[face]>.565)&(z[face]>.77)], bank=bank,rad=r[bank],water=z[bank]>.73,rail=lane[bank],
                shade=np.flatnonzero(cube.corners & (r>.65)),roof=roof,side=x[roof],depth=z[roof],lace=cube.diagonals[roof],
                sky=sky,fields=fields,near=z[sky]>.76,lane=lane[sky],frost=cube.rng.random(len(sky)).astype("f"),
                crown=crown,walk=walk,age=99.,gust=0.,strike=9.,clap=9.,note=9.,pitch=.5,
                prev=.5,since=9.,first=0,turn=0,swirl=0.,bass=0.,slot=-1,count=0,act=0)


def add(rgb,i,c,a):
    j=np.flatnonzero(a>.012)
    rgb[i[j]]+=c*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",295,680),age=99.,gust=0.,strike=9.,clap=9.,note=9.,
                 pitch=.5,prev=.5,since=9.,first=0,turn=0,swirl=0.,bass=0.,slot=-1,count=0,act=0)
    h=v["h"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("age","strike","clap","note","since"):
        v[key]+=b
    if e.kick: v["strike"]=0.
    if e.snap:
        v["clap"]=0.
        v["turn"]^=1
    if s.drop or f.pad["squall"].pressed:
        v.update(age=0.,first=e.beats,clap=0.,strike=0.,gust=0.)
        if s.drop:
            v["act"]=s.drops
            if f.track and f.track.phrase:
                v["act"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1) or s.drops
    n=e.beats-v["first"]
    mirror=(n//8%2)^int(f.pad["reverse"].active)
    cross=n//16%2
    act=(s.scene+max(0,v["act"]-1))%3
    later=v["act"]>=2
    boost=max(0.,min(1.,(10-v["age"])/2))
    go=max(boost,s.drive)
    storm=max(boost,s.storm*go)
    build=max(.18,min(1.,s.togo/8))
    k,a=v["strike"],v["clap"]
    kick=max(0.,1-k/1.21)
    snap=max(0.,1-a/1.1)
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat=max(0.,1-abs(phase-.52)*5.3)*min(1.,e.air*3.7)
    # Each pulse between kicks pushes a ridge of water along the bank.
    slot=int(4*phase)
    if slot!=v["slot"] and slot and e.rumble>.18:
        v["swirl"]+=(1-2*mirror)*(.17+.42*e.rumble)
    v["slot"]=slot
    v["bass"]+=(v["swirl"]-v["bass"])*(1-np.exp(-b/.115))
    i,r=v["bank"],v["rad"]
    q=r*(1.42 if cross else 1.07)-v["bass"]-.14*v["rail"]
    water=(abs(q-np.rint(q))<.091+.105*e.rumble)
    air=(.34+.58*go)*np.where(v["water"],1.,.26)
    add(rgb,i,c["spring"],water*air*1.3)
    add(rgb,i,c["skin"],(abs(q-np.rint(q))<.082)*air)
    ring=abs(r-.48-2.6*k)
    add(rgb,i,c["skin"],(ring<.33)*kick*go*1.04)
    add(rgb,i,c["steam"],(ring<.115)*kick*go*.82)
    # The snare breaks a shelf of snow off the opposite top corner.
    # Offbeat hats pick out the windward tips of the icicles.
    i,x,z=v["roof"],v["side"],v["depth"]
    side=1-2*v["turn"]
    crack=abs(x*side+.45*z-1.38+2.8*a)
    add(rgb,i,c["skin"],(crack<.44)*snap*go)
    add(rgb,i,c["snow"],(crack<.14)*snap*go*.68)
    icicle=(x+z)*(2.7 if mirror else 3.6)
    add(rgb,i,c["snow"],((abs(icicle-np.rint(icicle))<.105)|v["lace"])*hat*go*.54)
    # Moving blades of snow. The second wind follows the warped
    # field, then the winds exchange places every eight bars.
    v["gust"]+=b*f.knob["wind"]*(.26+.53*go+.24*storm+.13*e.lift)
    i=v["sky"]
    straight,curled=v["fields"][mirror]
    u=curled if act==1 else straight
    q=u*(1.03 if cross else 1.34)-v["gust"]
    gap=q-np.floor(q)
    extent=.095+.054*go+.049*boost
    depth=np.where(v["near"],1.,.29)
    snow=(gap<extent)*(1-.7*np.minimum(1,gap/extent))
    add(rgb,i,c["snow"],snow*depth*(.38+.37*go+.24*boost))
    if storm>.13:
        u=v["fields"][1-mirror][1] if later else curled
        q=u*(1.72 if act==2 else 1.29)-v["gust"]*(1.36 if not later else -.92)
        q-=np.floor(q)
        add(rgb,i,c["steam"],(q<.086+.063*boost)*storm*depth*.9)
        add(rgb,i,c["snow"],(q<.061)*storm*depth*.51)
    # Steam hangs in the lee of the face, mostly visible in a lull.
    plume=abs(abs(curled-straight)-.74-.16*np.sin(v["gust"]*1.7))
    mist=(plume<.19)*(v["frost"]<.32)*v["near"]
    add(rgb,i,c["steam"],mist*(.26+.24*(1-go))*f.knob["steam"])
    rgb[v["shade"]]*=.26
    rgb*=s.light*build
    # Each new attack, including a pitch change in a connected line,
    # freezes one red crystal. The previous crystal melts to two flecks.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["note"]>.24):
        v.update(prev=v["pitch"],pitch=h.pitch,since=v["note"],note=0.,count=v["count"]+1)
    i,w=v["crown"],v["walk"]
    pitch=v["pitch"] if not later else 1-v["pitch"]
    place=-.48+3.02*pitch+.123*(1-2*(v["count"]%2))
    gap=abs(w-place)
    bright=max(h.level,np.exp(-v["note"]/.53))
    size=.18+.129*bright
    spokes=(gap<size)|(abs(gap-size-.117)<.047)
    rgb[i[spokes]]*=.26
    add(rgb,i,c["skin"],spokes*(.33+.78*bright)*s.hero_light)
    add(rgb,i,c["snow"],(gap<.1)*bright*s.hero_light)
    if v["note"]<.86:
        prev=v["prev"] if not later else 1-v["prev"]
        add(rgb,i,c["steam"],(abs(abs(w+.48-3.02*prev)-.38*v["note"])<.058)*(.86-v["note"])*s.hero_light)
    still=(.89+.11*storm)*(.38+.62*build)
    rgb[v["cheek"]]=c["skin"]*still
    rgb[v["ear"]]=c["steam"]*still*.78
    rgb[v["fur"]]=c["snow"]*still*.58
    rgb[v["eye"]]=c["steam"]*still
    rgb[v["chin"]]=c["skin"]*still*.73
    rgb*=min(1.,.12+3*f.energy)
