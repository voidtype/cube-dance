"""Otis demonstrates the safety lift. An iron stage ratchets up on
twisted hemp. A mint sword swings over the front, the riff plucks the
strands, and a pink audience holds its breath. The rope parts. The
stage slips a handbreadth and four brass pawls bite, leaving the hat
upright. The riff tips it to a cheering floor. On the next demonstration
the other cable goes, then the two blades cross over his head."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "No Drop (Shinichi Osawa Remix)", "artist": "Alex Gopher", "bpm": 125.0, "seconds": 281}
SWATCHES = {"iron":"#167d89", "hemp":"#c58a4a", "blade":"#80ffcb",
            "brass":"#ffae16", "silk":"#fff1ce", "crowd":"#ff0067"}
KNOBS = {"swing":Knob(1.,.4,1.5), "cheer":Knob(1.,.4,1.6)}
PADS = {"cut":Pad("fire","brass"), "bow":Pad("fire","silk")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    flat=abs(z)>abs(x)
    u=np.where(flat,x,z)
    upper=np.flatnonzero(cube.rails & (y>0))
    lower=np.flatnonzero(cube.rails & (y<0))
    post=np.flatnonzero(cube.posts|cube.corners)
    # The front of the roof has separate rods for the iron rail and
    # the silhouette above it. The blade continues down both uprights.
    rail=np.where((abs(x)>.93)&(abs(z)>.93),1.,.0).astype(np.float32)
    high=abs(y)>.92
    blade=np.flatnonzero((z>.76)&((y>.8)|cube.posts|cube.corners))
    arc=np.where(y[blade]>.8,x[blade],np.sign(x[blade])*(1+.8-y[blade]))
    row=(u[lower]+1)*5
    return dict(score=Score(),hero=Hero("lead",340,735),x=x,y=y,z=z,
                top=upper,feet=lower,post=post,high=high,outer=rail,
                u=u,flat=flat,blade=blade,arc=arc,
                front=np.where(z>.72,1.,np.where(z<-.72,.41,.69)).astype(np.float32),
                seat=np.floor(row).astype(int), head=abs(row-np.floor(row)-.5),
                t=0.,age=99.,hoist=0.,kick=9.,clap=9.,pluck=9.,bow=9.,pitch=.5,
                swing=4.,side=1.,notes=0,origin=0,load=0.,act=0,click=0)


def render(f,rgb):
    w,c=f.state,f.colour
    if f.discontinuity:
        w.update(t=0.,age=99.,hoist=0.,kick=9.,clap=9.,pluck=9.,bow=9.,swing=4.,
                 notes=0,origin=0,act=0,click=0,hero=Hero("lead",340,735))
    h=w["hero"]
    s=w["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    w["t"]+=b
    for key in ("kick","clap","pluck","bow","swing","age"):
        w[key]+=b
    if e.kick:
        w["kick"]=0.
        w["click"]+=1
    if e.snap:
        w["clap"]=0.
    if s.drop or f.pad["cut"].pressed:
        w.update(age=0.,hoist=1.,origin=e.beats,swing=9.,bow=.0)
        w["act"]=max(1,s.drops)
        if s.drop and f.track and f.track.phrase:
            parts=f.track.phrases
            w["act"]=max(1,sum(p.kind=="chorus" and (j==0 or parts[j-1].kind!="chorus")
                      for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    t,age=w["t"],w["age"]
    fan=min(1.,max(0.,(12-age)/4))
    n=e.beats-w["origin"]
    go=max(fan,s.drive)
    locked=age<56 or (s.storm>.66 and age<72)
    if s.togo<24 and age>24:
        locked=False
    if e.beat and n%4==0 and not locked:
        w["swing"]=0.
        w["side"]*=-1.
    if h.note or (h.on and abs(w["pitch"]-h.pitch)>.22 and w["pluck"]>.26):
        w["pluck"]=0.
        w["pitch"]=h.pitch
        w["notes"]+=1
        if locked:
            w["bow"]=0.
    if f.pad["bow"].pressed:
        w["bow"]=0.
    w["load"]+=(e.rumble-w["load"])*(1-np.exp(-b/.17))
    load=w["load"]
    if locked:
        w["hoist"]=1.
    elif s.togo<32:
        w["hoist"]=max(w["hoist"],min(1.,(32-s.togo)/16))
    elif s.calm>4 or age<65:
        w["hoist"]=max(.08,w["hoist"]-.064*b)
    elif e.kick:
        w["hoist"]=min(1.,w["hoist"]+.038)
    act=w["act"]
    x,y,z,u,front=(w[k] for k in ("x","y","z","u","front"))
    side=-1 if (act if locked else act+1)%2==0 else 1
    hush=max(0.,min(1.,(16-s.togo)/12))
    # The platform. Once the pawls have bitten the stage cannot move.
    slip=.147*min(1.,(age/.26)**2) if locked else 0.
    deck=-.48+1.17*w["hoist"]-slip
    i=w["post"]
    d=y[i]-deck
    across=front[i]
    band=abs(d)<.058+.019*go
    rgb[i[band]]+=c["iron"]*(across[band]*1.22)[:,None]
    if not locked:
        # Plucked helical fibres go slack one by one.
        twist=y[i]*5.4-.17*t+.25*np.sin(7*d)*np.exp(-w["pluck"]*3)
        fibre=(d>.09)&(x[i]*side>0)&(z[i]>0)&(np.cos(twist*6.28)>-.22+.64*hush)
        rgb[i[fibre]]+=c["hemp"]*(.76+.24*e.thump)
    else:
        # Exactly four catches. The little aftershock travels DOWN the
        # shaft, away from the stage, so its height remains unambiguous.
        jaw=(abs(d+.16)<.085+.032*fan)
        brass=across*(.74+.44*fan+.24*e.thump)
        click=(abs(d+.15)<.027)&(age<.74)
    # Kick ratchets the guides upwards, clap sends the teeth back out.
    k=w["kick"]
    j=w["clap"]
    step=abs(y[i]+.93-1.67*min(1.,k*1.26))
    run=(d<-.16)&(step<.112+.115*load)&(k<.94)&((z[i]>0)|(x[i]*side>0))
    rgb[i[run]]+=c["iron"]*((.27+go)*across[run])[:,None]
    shock=abs(d+.13+1.69*j)
    slap=(shock<.13+.035*fan)&(j<1.16)&((z[i]>0)|(x[i]*side<0))
    rgb[i[slap]]+=c["blade"]*((.18+.78*go)*across[slap])[:,None]
    # The audience. Heads are grouped in banks. Bass raises arms up
    # the posts, the feet bounce on kicks and the clap passes down a row.
    wave=(1 if n//8%2 else -1)*x[i]
    reach=-.85+(.19+.48*load+.16*np.sin(wave*2+t*1.57))*go+.29*fan
    hands=(y[i]<reach)&(d<-.26)&(z[i]>0)
    if locked and act>=3:
        reach=-.68+.52*load+.36*np.sin(t*2.5+wave*1.57)
        hands=(y[i]<reach)&(d<-.29)&(z[i]>0)
    fingers=(np.sin(y[i]*23+3*t+wave*3)>.12) | (w["outer"][i]>0)
    rgb[i[hands&fingers]]+=c["crowd"]*((.46+.49*go)*across[hands&fingers]*(1-hush))[:,None]
    i=w["feet"]
    seat=w["seat"]
    bank=seat if n//16%2==0 else abs(seat-5)
    bounce=.5+.5*np.cos(1.32*bank-2.5*t)
    roar=min(1.,fan+.68*go*locked+.3*go)
    radius=(.085+.112*load+.061*e.thump+.18*roar*bounce)*f.knob["cheer"]
    faces=(w["head"]<radius*(1-.61*hush))&((z[i]>.46)|((z[i]>-.5)&(seat%2==0)))
    rgb[i[faces]]+=c["crowd"]*((.52+.47*roar+.25*e.thump)*front[i[faces]])[:,None]
    passing=abs(bank-10*min(1.,j))<1.45
    teeth=faces&passing&(j<1.)&w["high"][i]
    rgb[i[teeth]]+=c["silk"]*go
    # Rail across the roof, broken by large black gaps between rivets.
    i=w["top"]
    a=u[i]
    rig=(abs(a)<.77)&(~w["high"][i])&((z[i]>.76)|((abs(a)<.08+.31*load)&(z[i]>.04)))
    rgb[i[rig]]+=c["iron"]*(.59+.38*go)
    bolt=(abs(a*4-np.rint(a*4))<.16)&w["high"][i]&(z[i]>.75)
    rgb[i[bolt]]+=c["brass"]*(.34+.56*e.air)
    rgb*=s.light*(1-.77*hush)
    # Sword's arc, then the two cut ends whipping away. Notes send a
    # sharp glint out ahead of the edge, even between complete swings.
    i=w["blade"]
    arc=w["arc"]*w["side"]
    ping=max(h.level,.98*np.exp(-w["pluck"]/.38))
    if not locked or age<1.45:
        if locked:
            dist=abs(abs(arc)-.18-1.63*age)
        else:
            tip=2.5*np.cos(np.pi*min(1.,w["swing"]*.58*f.knob["swing"]))
            dist=abs(arc-tip)
            if act>=2:
                dist=np.minimum(dist,abs(arc+tip))
        mint=(dist<.26+.11*load)&(locked or w["swing"]<2.3)
        rgb[i[mint]]+=c["blade"]*(.63+.32*go)*s.hero_light
        if not locked:
            note=abs(arc-(1.91-1.38*w["pitch"])*(-1 if w["notes"]%2 else 1))<.20
            rgb[i[note]]+=c["silk"]*ping*s.hero_light
    if locked:
        # The travelling sword and guide lights must leave a dark gap
        # around each pawl. Nothing can dislodge the stage.
        i=w["post"]
        rgb[i[abs(d+.16)<.18]]=0.
        rgb[i[jaw]]=c["brass"]*brass[jaw,None]*s.light
        rgb[i[click]]+=c["silk"]*s.light
    # White hatband above a black crown. The hat never follows the
    # falling rope. Each note tips it to another section of the floor.
    i=w["top"]
    bow=np.sin(min(1.,w["bow"])*np.pi)
    a=u[i]-.48*bow*(1 if w["notes"]%2 else -1)
    brim=(abs(a)<.34)&~w["high"][i]
    silk=(abs(a)<.17)&w["high"][i]
    hat=(brim|silk)&(z[i]>.76)
    rgb[i[hat]]=c["silk"]*((.56+.44*ping)*s.hero_light)
    rgb*=min(1.,.22+3.4*f.energy)
