"""Dusk on the island. The front branch bows under folded flying foxes.
The growl opens a pair of apricot-edged wings, then the whole roost
lets go into the peach sky. Air shows between individual wing bones,
with the dark bodies cutting out the sunset. The flock skims the sea
and returns in the second drop as two columns flying into each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Island, Pt. II (Dusk)", "artist": "Pendulum", "bpm": 126.0, "seconds": 249}
SWATCHES = {"haze": "#ac1b69", "peach": "#ff7341", "plum": "#660650", "rim": "#ffdfab"}
KNOBS = {"wingspan": Knob(1,.6,1.35), "wind": Knob(1,.42,1.58)}
PADS = {"scatter": Pad("fire","peach"), "roost": Pad("hold","haze")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    depth = cube.rails & (np.abs(x)>.8)
    i = np.flatnonzero(~depth & (z>0))
    # Distance round the silhouette, in edges, from the centre of the branch.
    # Curve around corners so the wing never breaks at the end of a beam.
    u = np.arctan2(x[i],y[i])*np.float32(2/np.pi)
    inner = np.maximum(abs(x[i]),abs(y[i]))
    lane = np.clip((inner-.91)*12,-1,1)
    return dict(score=Score(), call=Hero("lead",355,987), low=Hero("bass",55,245),
                face=i,u=u,lane=lane,y=y,x=x,z=z,
                sea=np.flatnonzero(depth & (y<0)), wood=np.flatnonzero(depth & (y>0)),
                back=np.flatnonzero(cube.posts & (z<0)), 
                grain=cube.rng.random(cube.n).astype(np.float32),
                start=0,passage=0,age=99.,t=0.,flight=0.,wing=0.,kick=9.,snap=9.,
                pitch=.5,note=9.,sign=1,open=0.,sweep=0.,bass=0.)


def paint(rgb,i,c,w):
    j=np.flatnonzero(w>.008)
    rgb[i[j]]+=c*w[j,None].astype(np.float32)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(start=0,passage=0,age=99.,flight=0.,t=0.,wing=0.,snap=9.,kick=9.,note=9.,
                 open=0.,sweep=0.,bass=0.,call=Hero("lead",355,987),low=Hero("bass",55,245))
    h=v["call"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    low=v["low"].hear(f.audio,e,f.dt,s.span)
    if s.drop or f.pad["scatter"].pressed:
        if s.drop:
            v["passage"]=s.drops
            if f.track and f.track.phrases:
                sections=f.track.phrases
                v["passage"]=sum(p.kind=="chorus" and (j==0 or sections[j-1].kind!="chorus")
                                 for j,p in enumerate(sections) if p.time<=(f.track.elapsed or 0)+.2*s.span)
        v.update(start=e.beats,age=0.,flight=0.,open=1.,sweep=0.)
    else:
        v["age"]+=b
    v["t"]+=b
    t=v["t"]
    n=e.beats-v["start"]
    act=(s.scene+max(0,v["passage"]-1)*2)%4
    fly=np.clip((11-v["age"])/3,0,1)
    go=max(s.drive,fly)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["bass"]+=(max(e.rumble,low.level*.83)-v["bass"])*(1-np.exp(-b/.145))
    bass=v["bass"]
    v["note"]+=b
    if h.note or (low.note and v["note"]>.32) or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.27):
        v.update(note=0.,pitch=h.pitch,sign=-v["sign"])
    call=max(np.exp(-v["note"]/.42),h.level*.61)
    # The wing beats faster as the bass opens up. Claws unlock on the
    # backbeat. With no drums the flock settles on the branch again.
    released=max(fly,s.storm if s.drops else .0,.64*go if s.drops and s.calm<3 else 0.)
    target=released*(not f.pad["roost"].held)
    v["open"]+=(target-v["open"])*(1-np.exp(-b/(.32 if target>.5 else 2.4)))
    flock=v["open"]
    v["wing"]+=b*(.49+.47*low.pitch+.35*bass)
    v["flight"]+=b*f.knob["wind"]*(.15+.31*go+.23*bass)*(-1 if n//16%2 else 1)
    v["sweep"]+=b*f.knob["wind"]*(.035+.11*go)
    travel=v["flight"]
    # A ribbon of sunset long enough to wrap under the floor. The second
    # flock folds around both posts, exposing a plum seam between the two.
    i,u,lane=v["face"],v["u"],v["lane"]
    d=abs(u)
    both=act in (2,3)
    centre=.56*np.sin(1.2*v["sweep"])+.27*np.sin(t*.41)
    arc=abs(d-.96-.24*np.cos(v["sweep"])) if both else abs(u-centre)
    if not both:
        arc=np.minimum(arc,4-arc)
    reach=(.56 if both else 1.18)+(.14 if both else .27)*fly
    sky=np.clip((reach-arc)*11,0,1)
    # Each truss strip sees the wing at a different height. A black elbow
    # between two pointed feathers stays legible from across the dance floor.
    beat=np.sin(6.283*v["wing"]+u*2.2)
    path=(d if both else u)*(.98 if act%2 else 1.27)-travel
    bend=.083*lane*beat+.055*lane*lane
    phase=path+bend
    gap=abs(phase-np.rint(phase))
    span=(.143+.056*beat+.063*bass)*f.knob["wingspan"]
    silk=np.clip((gap-span)*48,0,1)
    rim=np.clip(1-abs(gap-span-.022)*37,0,1)
    warmth=np.clip(.51+.37*v["y"][i]+.33*np.sin(3*u-v["sweep"]),0,1)
    sun=flock*sky*(.81+.42*fly+.12*bass)
    paint(rgb,i,c["peach"],sun*silk*warmth)
    paint(rgb,i,c["haze"],sun*silk*(1-warmth))
    paint(rgb,i,c["rim"],sun*rim*(.45+.42*call))
    # Branch rebounds as each parcel falls. The back of each folded
    # wing is dark, the fingers alone catch light.
    swing=.05*np.sin(3*t)+.095*e.crack
    hang=d+swing*lane+.11*np.sin(t*.69)*u
    parcel=abs(3.25*hang-np.rint(3.25*hang))
    roost=(1-flock)*np.clip((.59+.22*go-hang)*14,0,1)
    paint(rgb,i,c["haze"],roost*(parcel>.26)*(.59+.33*bass))
    paint(rgb,i,c["peach"],roost*(abs(parcel-.24)<.046)*(.67+.3*call))
    # The kick skips across the water under the flock. Bass stretches
    # the reflection, in ragged, separate bars that slide towards shore.
    k=v["kick"]
    water=abs(2-d-min(.92,1.55*k))
    paint(rgb,i,c["peach"],(water<.18)*max(0.,1-k)*go)
    paint(rgb,i,c["plum"],(d>1.82-.16*bass)*(np.sin(21*u+travel)>.14)*(.37+.56*go)*(1-.76*flock))
    j=v["sea"]
    z=v["z"][j]
    reflection=(np.cos(z*11+3*travel+v["x"][j])>-.22) & (z>.74-1.17*bass)
    paint(rgb,j,c["haze"],reflection*(.35+.57*go))
    paint(rgb,j,c["peach"],(abs(z-.79+2.18*k)<.32)*go*max(0.,1-k))
    # A snap shakes loose the next pair from the roof. Beyond them
    # the last stragglers are still wheeling over the far beach.
    j=v["wood"]
    snap=v["snap"]
    z=v["z"][j]
    paint(rgb,j,c["peach"],(abs(z+.71-2.28*snap)<.39)*max(0.,1-snap)*go)
    paint(rgb,j,c["haze"],(np.sin(z*13+t)>.25)*(.28+.41*go)*(z>.17))
    paint(rgb,j,c["rim"],(v["grain"][j]<.09)*e.air*.92)
    j=v["back"]
    off=abs(v["y"][j]-.54*np.sin(2.6*travel+v["x"][j]*2))
    paint(rgb,j,c["haze"],(off>.10)*(off<.22+.11*bass)*flock*.67)
    rgb*=s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # A single close pass on the synth. Two hooked wingtips spring from
    # the shoulders and close back into a little dark parcel on the branch.
    side=v["sign"]*(-1 if n//8%2 else 1)
    centre=side*(.32+.48*v["pitch"]+.72*min(1.,v["note"]*.85))
    if v["note"]>1.2:
        centre*=max(.24,1-(v["note"]-1.2)*.4)
    radius=abs(u-centre+.075*lane*np.sin(v["wing"]*6.28))
    spread=(.11+.24*call)*f.knob["wingspan"]
    body=radius<spread
    rgb[i[body]]*=.09
    paint(rgb,i,c["peach"],(abs(radius-spread)<.092)*(.37+.71*call)*s.hero_light)
    paint(rgb,i,c["rim"],(abs(radius-spread)<.041)*call*1.15*s.hero_light)
    rgb*=min(1.,.14+3.6*f.energy)
