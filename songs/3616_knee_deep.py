"""A tobacco-coloured river reaches exactly to the knees. The feet wade along
the front sill, each kick planting a heel and pushing out a folding lilac ring.
A clap breaks the reflection, and the lead turns a silver leaf in the current.
At the drop both feet plant. The ridge splits in amber braids along the sides.
Later drops reverse the current, cross the wakes and send them back in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Knee Deep in Louise","artist":"Hot Since 82","bpm":120.0,"seconds":480}
SWATCHES={"mud":"#ae410a","eddy":"#932dff","wake":"#ff880e","skin":"#ffc794","leaf":"#fbe4ff"}
KNOBS={"Current":Knob(1,.3,2.),"Ripple":Knob(1,.4,1.6)}
PADS={"Wade":Pad("fire","eddy"),"Plant":Pad("hold","wake")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    edge=cube.rails & (y<0)
    i=np.flatnonzero(edge | (cube.corners & (y<0)))
    j=np.flatnonzero(cube.posts & (y<-.39))
    xx,zz=x[i],z[i]
    # Project the four chords onto the river bed. Keep the length of a
    # side independent of which strip carries the returning wave.
    scale=np.maximum(abs(xx),abs(zz))
    u,w=xx/scale,zz/scale
    along=np.where(w>=abs(u),u,np.where(u>=abs(w),2-w,
                   np.where(w<=-abs(u),4-u,6+w)))
    along=np.where(along>4,along-8,along).astype(np.float32)
    banks=np.where(abs(xx)>abs(zz),np.sign(xx),np.sign(zz))
    return dict(score=Score(),hero=Hero("lead",310,910),bed=i,legs=j,y=y[j],x=x[j],z=z[j],
                along=along,depth=(1-w)*.5,near=zz>0,
                strand=np.where(scale>.9,1.,-1.).astype(np.float32),
                lower=y[i]<-.9,banks=banks,grain=cube.rng.random(len(i)).astype(np.float32),
                lattice=cube.diagonals[i],foot=-1,step=9.,clap=9.,leaf=9.,flip=1,
                stream=0.,start=0,leaf_at=0.,bass=0.,chapter=0,pitch=.5,clock=0.)


def add(rgb,j,col,a):
    m=np.flatnonzero(a>.008)
    rgb[j[m]]+=col*a[m,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,910),foot=-1,step=9.,clap=9.,leaf=9.,
                 start=0,stream=0.,bass=0.,chapter=0,clock=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    if s.drop:
        v.update(start=e.beats,chapter=s.drops,stream=0.,foot=-1)
        if f.track and f.track.phrase:
            v["chapter"]=sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)) or s.drops
    n=e.beats-v["start"]
    chapter=v["chapter"]
    surge=max(0.,min(1.,(13-s.since)/4))
    still=surge>.1 or f.pad["Plant"].held
    go=max(s.drive,surge)
    scene=(n//32+chapter)%4
    direction=-1 if (chapter==2) ^ bool(n//16%2) else 1
    fast=chapter>=4 or scene==3
    if e.kick or s.drop or f.pad["Wade"].pressed:
        v.update(foot=-v["foot"],step=0.)
    else:
        v["step"]+=b
    if e.snap:
        v.update(flip=-v["flip"],clap=0.)
    else:
        v["clap"]+=b
    v["leaf"]+=b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.22 and v["leaf"]>.27):
        v.update(leaf=0.,pitch=h.pitch,leaf_at=(h.pitch-.5)*1.36)
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.14))
    bass=v["bass"]
    v["stream"]+=direction*b*(.33+go*(.9+.73*bass))*f.knob["Current"]
    current=v["stream"]
    k=v["step"]
    side=v["foot"]
    # A steady waterline. The planted foot is solid, the trailing one
    # lifts from the heel, shortening its reflection below the knee.
    j,y,x,z=v["legs"],v["y"],v["x"],v["z"]
    plant=(x*side>0) | still
    lift=np.sin(np.pi*min(1.,k))*(~plant)*go
    water=abs(y+.5)
    up=(y<-.51)&(y>-.91+.27*lift)&(z>0)
    add(rgb,j,c["skin"],up*(.21+.36*plant+.10*surge))
    add(rgb,j,c["mud"],(water<.086)*(.65+.28*bass))
    add(rgb,j,c["eddy"],(water<.052)*(.61+.38*e.crack))
    # A reflected ripple curls up the near posts to the waterline. At
    # the last drop the two violet curls overlap and run down together.
    height=(y+.91)/.43
    curl=1-min(1.,k*1.53) if chapter>=4 else min(1.,v["clap"]*1.73)
    reach=(abs(height-curl)<(.21+.20*surge)) & (z>0) & (plant | (v["flip"]*x>0))
    if chapter>=4 and surge:
        reach|=(height>.04)&(height<.99)&(z>0)
    rgb[j[reach]]*=1-.91*go
    add(rgb,j,c["eddy"],reach*go*(.78+.19*surge))
    reflection=(z<0)&(y<-.59)&(np.cos(32*y+current*3)>-.25)
    add(rgb,j,c["wake"],reflection*(.26+.47*bass)*go)
    # Flat water, broken into long patches. Bass lengthens each patch
    # and displaces the slower brown water with two faster amber streams.
    i,a,d=v["bed"],v["along"],v["depth"]
    front,near=abs(a)<1.09,v["near"]
    strand,lower=v["strand"],v["lower"]
    phase=(2.1+scene*.36)*a-current+.32*np.sin(6*a+current)+.49*strand
    colour=np.where(near,1.,.58)
    mud=(np.sin(phase)>.21-.56*bass)&(lower | v["lattice"])
    add(rgb,i,c["mud"],mud*colour*(.45+.31*go+.19*bass))
    weave=(d*(13 if fast else 8)-current*2+.85*v["banks"])
    if chapter==3 or scene==2:
        weave+=v["banks"]*np.sin(5*d-current)*2
    braid=(np.sin(weave)*strand> .57-.60*bass-.34*surge)
    stream=(~front)&(d<.54+.48*max(go,surge))
    rush=stream & braid & (lower | (go>.45))
    add(rgb,i,c["wake"],rush*(.30+.39*go+.29*surge)*colour)
    # Clap shears a pair of reflections, high hats turn the spray.
    slit=abs(a*v["flip"]-.88+v["clap"]*2.25)
    add(rgb,i,c["eddy"],front*(slit<.3)*go*(.43+.34*e.crack))
    foam=(v["grain"]>.82)&(abs(np.cos(weave))<.42)
    add(rgb,i,c["leaf"],foam*stream*e.air*go*.75)
    # The heel radiates across the front, folds at the opposite bank and
    # returns. Later the wave starts from both ankles.
    foot=.81-.54*np.sin(np.pi*min(1.,k))**2 if not still else .82
    gap=abs(a-side*foot)
    if still or n//8%2:
        gap=abs(abs(a)-foot)
    radius=2.35*(1-abs(1-min(2.,k*1.56)))
    ripple=abs(gap-radius)
    ring=(ripple<.19*f.knob["Ripple"])*(gap<2.48)*max(0.,min(1.,(1.27-k)*3))
    rgb[i[ring>.2]]*=.08
    add(rgb,i,c["eddy"],ring*(.55+.44*go))
    add(rgb,i,c["skin"],(gap<.145+.09*e.thump)*(.41+.22*go)*(1-.91*ring))
    # Upstream the current heaps into a glossy ridge with a dark trough
    # behind it. It splits on the downbeat and recoils on each bass hit.
    if still or (s.storm>.54 and go>.55):
        radius=.17+.65*(1-e.thump)
        ridge=abs(abs(a)-radius)
        crest=(ridge<.26+.13*bass)&front
        add(rgb,i,c["eddy" if chapter>=4 else "wake"],crest*(.65+.32*surge)*(1-.93*ring))
        add(rgb,i,c["skin"],crest*(ridge<.062)*.41)
        if chapter>=4:
            add(rgb,i,c["eddy"],stream*~braid*(np.cos(weave*2)>.45)*.52)
    rgb*=s.light*(.27+.73*min(1.,max(0.,s.togo/8)))*(1-.16*h.shine)
    # A little leaf turns its pale underside to the crowd on each note.
    age=v["leaf"]
    drift=.64*np.sin(.47*v["clock"])
    at=v["leaf_at"]*max(0.,1-age/3)+drift*min(1.,age/3)
    blade=abs(a-at+.08*strand*np.cos(6*age))
    shine=max(h.level,np.exp(-age/.45))
    add(rgb,i,c["leaf"],(blade<.075+.115*shine)*(.34+.59*shine)*s.hero_light)
    rgb*=min(1.,.24+3*f.energy)
