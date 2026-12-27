"""A Highland cow in the road. The tune grows two curved horns over a
fringe of wet red hair. The bass moves the jaw, a kick juts the muzzle out
and the snare flicks the long locks a beat behind it. The drop throws them
over the roof, revealing two black eyes. The horns sweep down together and
shunt the mist away. Next she tosses sideways, then shakes twice."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Highlander", "artist":"Calibre", "bpm":180.52, "seconds":212}
SWATCHES = {"rust":"#b72104", "ginger":"#ff6208", "horn":"#ffdc93",
            "mist":"#6196ae", "glint":"#deffff", "nose":"#e94726"}
KNOBS = {"shag":Knob(1,.4,1.45), "chew":Knob(1,0,1.8)}
PADS = {"toss":Pad("fire","ginger"), "stare":Pad("hold","glint")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    front=(z>.74)&(cube.posts|cube.corners|(np.abs(x)<.78))
    lid=np.flatnonzero(front&cube.corners&(y>0))
    # Signed lock length from the brow. A negative length carries the
    # hair across the ceiling, away from the audience.
    locks=np.flatnonzero((cube.posts&(z>0)) | (cube.rails&(y>0)&(np.abs(x)>.78)))
    roots=np.where(cube.posts,.78-y,z-.78)[locks]
    # From the parting down either cheek to the chin.
    frame=np.flatnonzero(front)
    arc=np.where(cube.posts,1.78-y,np.where(y>0,np.abs(x),3.56-np.abs(x)))[frame]
    fog=np.flatnonzero((z<-.74) | (cube.rails&(np.abs(x)>.78)&(y<0)))
    chin=np.flatnonzero(front&(y<-.74)&~cube.posts)
    fringe=np.flatnonzero(front&cube.rails&(y>0))
    return dict(hero=Hero("lead",340,810),score=Score(),x=x,y=y,z=z,
                locks=locks,roots=roots,tuft=a.lane[locks].astype(np.float32),
                side=np.sign(x[locks]),frame=frame,arc=arc,
                lid=lid,outline=~cube.diagonals[lid]&(z[lid]>.94),
                dot=(np.abs(x[lid])>.945)&(y[lid]>.91)&(z[lid]>.93),
                chin=chin,fringe=fringe,fog=fog,
                haze=(.65*y+.28*x+.34*z)[fog],clock=0.,chew=0.,lag=0.,
                jaw=1,lip=9.,flick=9.,toss=99.,start=0,drop=0,sideways=1,
                note=9.,pitch=.5,horn=.4,wind=0.)


def draw(rgb,i,tone,level):
    j=np.flatnonzero(level>.01)
    rgb[i[j]]+=level[j,None]*tone


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",340,810),clock=0.,chew=0.,lag=0.,jaw=1,
                 lip=9.,flick=9.,toss=99.,start=0,drop=0,sideways=1,
                 note=9.,pitch=.5,horn=.4,wind=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("clock","flick","lip","toss","note"):
        v[key]+=b
    if s.drop:
        v.update(start=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["drop"]=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                          for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.05)
    if s.drop or f.pad["toss"].pressed:
        v["toss"]=0.
    if e.kick or s.drop:
        v["lip"]=0.
        v["jaw"]*=-1
    if e.snap:
        v["flick"]=0.
        v["sideways"]*=-1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.27):
        v.update(note=0.,pitch=h.pitch)
    n=e.beats-v["start"]
    act=(s.scene+v["drop"])%3
    age,t=v["toss"],v["clock"]
    second=v["drop"]==2
    double=v["drop"]>=3
    if double and 4<=age<11:
        age-=4
    big=min(1.,max(0.,(10-v["toss"])/2))
    drive=max(big,s.drive)
    fly=min(1.,age*1.8)*min(1.,max(0.,(8-age)/2.4))
    if double and age<4:
        fly*=min(1.,(4-age)*1.3)
    stare=max(float(f.pad["stare"].held),fly)
    kick=np.exp(-v["lip"]/.47)
    flick=np.sin(np.pi*min(1.,v["flick"]))**2
    accent=np.exp(-v["note"]/.55)
    tension=max(0.,1.-s.togo/10)
    v["wind"]+=b*(.071+.099*drive)
    v["chew"]+=(v["jaw"]*(.24+.76*e.rumble)-v["chew"])*(1-np.exp(-b/.36))
    v["lag"]+=(v["chew"]-v["lag"])*(1-np.exp(-b/.72))
    x,y,z=v["x"],v["y"],v["z"]
    # Mist trails past in two banks, forced backwards on a toss.
    i=v["fog"]
    field=v["haze"]+.11*np.sin(3*x[i]+v["wind"])+.31*np.sin(v["wind"]*1.71)
    bank=np.abs(field-.21*np.cos(.46*t+.4*z[i]))
    air=((bank<.092)|((bank>.4)&(bank<.456))) & (z[i]<.3-1.26*fly)
    draw(rgb,i,c["mist"],air*(.24+.26*e.air+.16*(1-drive)))
    # Two broad nostrils cut through the chewing muzzle. The low note
    # pulls the jaw sideways, the kick bunches both cheeks forward.
    i=v["chin"]
    mid=.26*v["chew"]*f.knob["chew"]
    d=np.abs(x[i]-mid)
    holes=np.abs(d-.235-.11*e.rumble)
    jaw=(d<.49+.29*e.rumble+.18*kick)&(holes>.098)
    draw(rgb,i,c["nose"],jaw*(.26+.28*drive+.3*kick)*(1-fly))
    draw(rgb,i,c["ginger"],(np.abs(d-.5-.38*kick)<.124)*(.27+.6*drive))
    # Independent locks. The clap kicks the hair back on one temple,
    # then on both, before it falls back under its own weight.
    i=v["locks"]
    tuft,side=v["tuft"],v["side"]
    side_toss=0.
    if second:
        side_toss=.46*side*np.sin(age*1.65)*fly
    drag=side*v["lag"]*(.29+.1*act)
    lift=flick*(.18+.29*drive)*np.where(side==v["sideways"],1.,.38+.58*(n//8%2))
    sway=.12*np.sin(1.4*t+6*tuft+side)+.07*np.cos(.68*t+tuft*4)
    length=(.47+.69*tuft)*f.knob["shag"]+drag+sway+.18*e.rumble+.3*tension
    tip=length*(1-stare)-stare*(.69+.76*tuft)-lift+side_toss
    strand=v["roots"]
    gap=tip-strand
    comb=(strand*tip>=0)&(np.abs(strand)<np.abs(tip))
    streak=.68+.22*np.sin(11*strand+9*tuft+2*v["lag"])
    # Gaps between clumps of hair travel down the lengths. Every eight
    # beats the wind catches a new side of the parting.
    seam=strand+.23*np.sin(t*.78+tuft*5)+.24*side*v["lag"]
    cuts=np.abs(seam-.43-.19*side*(1-2*(n//8%2)))<.126
    body=comb*streak*(.39+.51*drive+.43*big)*(~cuts | (stare>.25))
    draw(rgb,i,c["rust"],body)
    draw(rgb,i,c["ginger"],body*(.23+.69*(tuft>.54)))
    draw(rgb,i,c["horn"],(np.abs(gap)<.07)*(.31+.48*kick+.19*accent))
    if stare>0:
        # Short side locks flare out beneath the eyes as the long
        # hair goes over the top. Their ends kick back with the break.
        bend=.16*np.sin(age*3.2+side+tuft*3.5)+.13*side*v["chew"]
        tuft_end=.48+.43*tuft+.32*kick+bend
        curl=tuft_end-strand
        draw(rgb,i,c["ginger"],(strand>0)*(curl>0)*(curl<.58)*stare*.98)
        draw(rgb,i,c["horn"],(strand>0)*(np.abs(curl)<.083)*stare*.8)
        draw(rgb,i,c["ginger"],(strand<0)*comb*stare*.64)
    # The parting widens at each snare.
    i=v["fringe"]
    curl=np.sin(13*x[i]+v["lag"]*3+np.sign(x[i])*flick)
    draw(rgb,i,c["rust"],(curl>.03)*(np.abs(x[i])>.11+.2*flick)*(.54+.39*drive))
    i=v["lid"]
    draw(rgb,i,c["ginger"],(1-stare)*(.33+.46*drive)*(~v["outline"])*((z[i]>.88)|(x[i]*v["sideways"]>0)))
    rgb*=s.light*(1-.81*tension)*(1-.25*accent)
    # The tune grows the horn tips from a dark central cleft. On the
    # toss both slide down the face, becoming one continuous bar.
    length=.54+.47*v["pitch"]+.14*h.level+.22*accent
    v["horn"]+=(length-v["horn"])*(1-np.exp(-b/.15))
    i=v["frame"]
    u=v["arc"]
    down=fly*fly*(3-2*fly)
    tilt=.19*np.sign(x[i])*v["lag"]*(1-down)
    if second:
        tilt+=.29*np.sign(x[i])*np.sin(age*2.4)*fly
    end=v["horn"]*(1-down)+3.62*down+tilt
    behind=end-u
    root=.15+.23*flick+.11*(1-h.level)
    shaft=(behind>0)&(behind<.49+.16*drive+.43*big)&(u>root)
    shaft&=(z[i]>.9)|(down>.1)|(behind<.22)
    hot=.53+.18*drive+.22*big
    draw(rgb,i,c["horn"],shaft*hot*s.hero_light*(1-.45*tension))
    glint=np.abs(behind-.78*min(1.,v["note"]*1.6))
    draw(rgb,i,c["glint"],(glint<.138)*accent*s.hero_light)
    # Two black eyes, rim and one tiny wet reflection on each.
    if stare>.08:
        i=v["lid"]
        rgb[i]*=1-stare
        blink=1-min(1.,flick*max(0.,min(1.,age-1.)))
        draw(rgb,i,c["horn"],v["outline"]*stare*(.28+.58*blink))
        draw(rgb,i,c["glint"],v["dot"]*stare*blink)
    rgb*=min(1.,.15+3*f.energy)
