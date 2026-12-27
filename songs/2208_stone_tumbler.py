"""Reprise De Fonk. A rotary polisher faces the dance floor. Three stubborn
stones ride the wall until the backbeat tips the load over. Little by little
the brown grit gives way to jasper, turquoise and honey, a cut face catching
the light on each stab. The lid pops off and the stones bound down the rails.
On successive reprises they split, vault the drum backwards, then ricochet
between the two ends before being scooped back up."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Reprise De Fonk", "artist": "Art of Tones", "bpm": 119.0, "seconds": 345}
SWATCHES = {"jasper":"#ff3010","turquoise":"#00daa2","honey":"#ffad04",
            "clay":"#ae4d26","facet":"#fff0bd"}
KNOBS = {"Roll": Knob(1.,.4,1.9), "Carats": Knob(1.,.55,1.6)}
PADS = {"Spill": Pad("fire","turquoise"), "Reverse": Pad("toggle","jasper")}


def setup(cube):
    x,y,z=(cube.xyz.astype('f')/1.3).T
    a=np.arctan2(y,x)*(2/np.pi)
    grit=cube.rng.random(len(a)).astype('f')
    ends=[]
    for side in [1,-1]:
        i=np.flatnonzero(z*side>.78)
        ends.append((i,a[i],grit[i],y[i],x[i]))
    i=np.flatnonzero(abs(z)<=.78)
    lane=(x[i]>0)*2+(y[i]>0).astype(int)
    return dict(score=Score(), hero=Hero("stab",310,1450), ends=ends,
                rails=(i,z[i],lane), clock=0., roll=0., low=0.,
                flip=8., tap=8., stone=0, age=9., spill=50., start=0,
                polish=0., charge=0., reprise=0)


def put(rgb,i,col,v):
    j=np.flatnonzero(v>.012)
    if len(j):
        rgb[i[j]]+=v[j,None]*col


def render(f,rgb):
    st,c=f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("stab",310,1450),flip=8.,tap=8.,age=9.,spill=50.,
                  start=0,roll=0.,low=0.,polish=0.,charge=0.,reprise=0)
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    st["clock"]+=b
    t=st["clock"]
    st["spill"]+=b
    if s.drop or f.pad["Spill"].pressed:
        st.update(spill=0.,roll=0.,start=e.beats,polish=1.,reprise=s.drops)
        if f.track and f.track.phrase:
            phrases=f.track.phrases
            st["reprise"]=max(s.drops,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.12))
    reprise=st["reprise"]
    n=e.beats-st["start"]
    act=(s.scene+reprise)%4
    way=(-1 if f.pad["Reverse"].active else 1)*(1-2*((n//16+reprise//2)%2))
    spill=st["spill"]
    out=max(0.,min(1.,(12-spill)/3))
    go=max(s.drive,out)
    st["tap"]=0. if e.kick or s.drop else st["tap"]+b
    st["flip"]=0. if e.snap else st["flip"]+b
    st["age"]+=b
    st["low"]+=(e.rumble-st["low"])*(1-np.exp(-b/.12))
    bass=st["low"]
    if h.note:
        st["age"]=0.
        st["stone"]=(st["stone"]+1+int(h.pitch>.54))%3
        st["charge"]+=.089*way
    if e.kick:
        st["charge"]+=.117*way
    push=st["charge"]*(1-np.exp(-b/.13))
    st["charge"]-=push
    st["roll"]+=push+way*b*f.knob["Roll"]*(.075+go*(.22+.28*bass)+.33*out)
    roll=st["roll"]
    st["polish"]+=b*((.039+.036*bass)*go if s.calm<3 else -.133)
    polish=st["polish"]=min(1.,max(0.,st["polish"]))
    entry=1. if reprise else min(1.,.22+s.opened/39)
    polish*=entry
    shine=max(.54*h.level,np.exp(-st["age"]/.43))
    kick=max(0.,1-st["tap"]*1.7)
    slap=min(1.,st["flip"]*1.26)
    # On the backbeat the top stone comes loose, tumbles over the axle
    # and bounces twice. A second stone starts to tip on the answer.
    flop=1-slap*slap if slap<1 else 0.
    flop+=.20*abs(np.sin(11*st["flip"]))*max(0.,1.6-st["flip"])
    hues=[c["jasper"],c["turquoise"],c["honey"]]
    size=f.knob["Carats"]
    build=.23+.77*min(1.,max(0.,s.togo/8))
    for rear,(i,a,grit,y,x) in enumerate(st["ends"]):
        power=(.65+.35*go) if not rear else (.20+.32*go+.19*out)
        power*=entry if rear else .54+.46*entry
        ring=roll if not rear else .50-roll
        # A toothed brass lip with a missing section where the lid opens.
        tooth=(a-ring)*2
        lip=(abs(tooth-np.rint(tooth))<.108)*(abs(y+.12)>.32)
        put(rgb,i,c["clay"],lip*(1-out)*power*(not rear)*(.40+.48*bass))
        # The release catches fly out along the front lip. Each reprise
        # unhooks a different pair, then clears the space for the gems.
        if out and not rear:
            latch=(y,-x,-y,x)[(reprise-1)%4]
            along=(x,y,x,y)[(reprise-1)%4]
            near=abs(abs(along)-.95*min(1.,spill*1.3))
            put(rgb,i,c["turquoise"],(latch>.8)*(near<.25)*max(0.,1-spill/2))
        # The three hunks are separated by unequal dark gaps. One rolls
        # free of the batch, then the others catch it from behind.
        for k,col in enumerate(hues):
            if rear and not out and k==(n//8)%3:
                continue
            leader=(k-n//8)%3
            pos=ring+1.31*k
            if act==0 and not out:
                pos=-1+way*((.56*k-.51)+.94*np.sin(ring*1.45))
            elif act==2:
                pos+=.32*np.sin(t*1.5+2.13*k)
            if out and reprise%2==0:
                pos=1.33*k+(-ring if k==1 else ring)
            pos+=way*(flop*(.69 if leader==0 else -.28 if leader==1 else 0.)
                      +.18*kick*(leader-1))
            d=a-pos
            d-=4*np.rint(d*.25)
            star=k==st["stone"]
            rad=size*(.148+.064*bass+.035*kick+.060*out+.062*star*shine)
            dist=abs(d)/rad
            body=np.clip((1-dist)*4,0,1)
            rough=1-(1-polish)*grit*.71
            gem=c["clay"]+(col-c["clay"])*(.27+.73*polish)
            put(rgb,i,gem,body*rough*power*(.82+.31*out+.15*bass))
            # The bright face changes sides when the drum turns.
            facet=abs(d/rad+.41*way)<(.18+.22*shine*star)
            put(rgb,i,c["facet"],facet*power*(.21*polish+.88*star*shine+.20*out))
        # The cradle kicks the drum up from underneath. The snare sends
        # a falling counterweight down the outside of both front posts.
        gap=abs(x)-.71+.49*kick
        put(rgb,i,c["honey"],(y<-.79)*(abs(gap)<.12+.12*kick)*power*(.42+.71*kick))
        put(rgb,i,c["turquoise"],(abs(x)>.79)*(abs(y-.89+1.8*slap*slap)<.21)*
            (1-slap**5)*power)
    # Edge-on view down the barrel. Bass separates two heaps of stones.
    # When the lid flies off they bounce at four different rates.
    i,z,lane=st["rails"]
    if out:
        offsets=(.0,.13,.44,.57) if reprise%2 else (.5,.0,.0,.5)
        rates=np.array([.46,.55,.38,.62],dtype='f')
        p=(spill*rates+np.array(offsets,dtype='f'))%1
        centre=(.72-1.48*4*p*(1-p))[lane]
        if reprise%4==3:
            centre=-centre
    else:
        centre=.53-.86*bass+.14*np.sin(roll*3+lane*1.57)
    d=z-centre
    wide=(.082+.083*bass+.18*out)*size
    col=hues[(n//8+1)%3]
    put(rgb,i,col,np.clip((wide-abs(d))*19,0,1)*(.2+.59*go+.27*out)*entry)
    if out:
        put(rgb,i,c["facet"],(abs(d-.08)<.062)*out)
        put(rgb,i,hues[(n//8+2)%3],(abs(z+centre)<.15)*out*.8)
    # Hats chip flecks off the stones that spill through to the other end.
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else st["tap"]%1
    chip=max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3)
    put(rgb,i,c["facet"],(abs(z-.62+.33*lane)<.068)*chip)
    rgb*=s.light*build*min(1.,.16+3*f.energy)
