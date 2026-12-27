"""A line of crabs on a turquoise beach takes two steps left and two right.
The kick sends a breaker after their feet and the mallet line plays the two
pincers. A searchlight picks them out from above. First drop they swarm up
the truss and grab the roof. Next time the ceiling crabs dance upside down
and the two lines meet in the middle, claw to claw."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Crab Rave","artist":"Noisestorm","bpm":125.0,"seconds":161}
SWATCHES = {"shell":"#ff2504","claw":"#ff7512","surf":"#00e8ca",
            "deep":"#006bce","beam":"#ffffcb"}
KNOBS = {"stride":Knob(1,.25,1.7),"tide":Knob(1,.25,1.6)}
PADS = {"pinch":Pad("fire","claw"),"invasion":Pad("hold","shell")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    # Sideways across each beach. The feet use the lower string of the truss.
    u=np.where(abs(x)<abs(z),x,z)
    outer=abs(x)+abs(z)>1.80
    return dict(hero=Hero("lead",315,820),score=Score(),x=x,y=y,z=z,u=u,
                beach=np.flatnonzero(cube.rails & (y<0)),
                sky=np.flatnonzero(cube.rails & (y>0)),post=np.flatnonzero(cube.posts),
                star=np.flatnonzero(a.corner & (z>0)),lace=cube.diagonals,
                angle=np.arctan2(x,z),outer=outer,t=0.,kick=9.,snap=9.,splash=9.,
                note=9.,pitch=.45,claws=np.zeros(2),side=0,stride=0.,water=0.,start=0)


def light(rgb,i,col,m):
    on=np.flatnonzero(m>.01)
    a=m[on].astype(np.float32)
    which=i[on]
    for k in range(3):
        rgb[which,k]+=col[k]*a


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,820),kick=9.,snap=9.,note=9.,splash=9.,start=0,stride=0.,water=0.)
        v["claws"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,splash=0.)
    else:
        v["splash"]+=b
    n=e.beats-v["start"]
    v["t"]+=b
    t=v["t"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["note"]+=b
    v["claws"]*=np.exp(-b/.44)
    if h.note or (h.on and v["note"]>.21 and abs(h.pitch-v["pitch"])>.12):
        v.update(note=0.,pitch=h.pitch,side=1-v["side"])
        v["claws"][v["side"]]=1.
    if f.pad["pinch"].pressed:
        v["claws"][:]=1.
    run=v["splash"]
    flood=max(0.,min(1.,(10-run)/2))
    go=max(s.drive,flood)
    party=max(float(f.pad["invasion"].held),flood,s.storm if s.drops and s.calm<4 else 0.)
    second=s.drops>=2
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["kick"]%1
    off=max(0.,1-abs(phase-.53)*4.5)*min(1.,e.air*4)
    v["stride"]+=((0,1,0,-1)[n%4]-v["stride"])*(1-np.exp(-b/.10))
    step=v["stride"]*f.knob["stride"]*(.11+.055*go)
    v["water"]+=(e.rumble-v["water"])*(1-np.exp(-b/.18))
    bass=v["water"]
    pinch=max(0.,1-v["snap"]*1.9)
    call=max(h.level*.8,np.exp(-v["note"]/.42))
    x,y,z=v["x"],v["y"],v["z"]
    # The helicopter banks across the top, its reflection moving across the water.
    angle=v["angle"]-1.12*np.sin(t*.61)-.4*np.cos(t*.23)
    spot=np.maximum(0,1-abs(angle)*2.85)
    i=v["sky"]
    light(rgb,i,c["beam"],spot[i]*(.42+.52*call))
    # Each clap closes a pair of claws on the roof. Each note moves the bite.
    jaw=abs(abs(v["u"][i])-(.21+.42*v["pitch"]))
    tooth=abs(jaw-(.04+.15*(1-pinch)))
    light(rgb,i,c["shell"],(tooth<.092)*party*(z[i]>.1)*(.7+.3*pinch))
    light(rgb,i,c["claw"],(jaw<.155)*pinch**1.35*(.26+.74*go)*(z[i]>.45))

    i=v["beach"]
    u=v["u"][i]
    near=z[i]>.04
    shore=np.where(z[i]>.75,1.,.57)
    depth=.45+.55*np.sin(5*u+1.38*t+3*x[i])
    crest=abs(abs(u)-(.03+v["kick"]*1.32))
    surf=(y[i]<-.9)&near
    light(rgb,i,c["deep"],surf*(.39+.38*depth)*shore)
    light(rgb,i,c["surf"],(crest<.17)*near*go*(.52+.48*e.thump))
    light(rgb,i,c["beam"],surf*spot[i]*.22)
    # A wide red shell and two separate orange pincers on each animal.
    q=(u-step*np.where((z[i]>.74)|(n//8%2==0),1,-1))*(1.72 if s.scene%2==0 else 2.24)
    q-=np.rint(q)
    legs=(y[i]<-.9)
    body=(abs(q)<.18+.028*bass)&(~legs | (abs(q)<.075))
    tips=abs(abs(q)-(.335-.10*pinch))<(.055+.036*off)
    group=near*shore*(.65+.35*go)
    light(rgb,i,c["shell"],body*group*1.3)
    light(rgb,i,c["claw"],tips*group*(.58+.4*off+.42*call))
    # Water surges up the pilings, kicking up a separate crest.
    i=v["post"]
    up=(y[i]+.8)/1.6
    right=(x[i]>0).astype(int)
    front=z[i]>0
    swell=.08+(.22*bass+.06*np.sin(2.1*t+x[i]*2))*f.knob["tide"]
    surge=.74*v["kick"]
    water=up-swell
    light(rgb,i,c["deep"],(water<0)*(.36+.54*bass)*front)
    light(rgb,i,c["surf"],(abs(water)<.043)*front*(.48+.44*bass))
    light(rgb,i,c["surf"],(abs(water-surge)<.089)*go*front*max(0.,1-v["kick"])*.84)
    # At the drop columns take the shore pattern with them. The rear row
    # starts a step late, and the second drop has a row coming down to meet it.
    climb=run*1.22-.16*(~front)
    rise=np.where(front,1.,.60)
    if party>.08:
        drift=.26*(run-1)+2.074+.19*step
        if n//8%2:
            drift=drift*np.where(right==1,-1.,1.)
        p=up if not second else np.minimum(up,1-up)
        p=p*(2.45 if n//16%2==0 else 1.78)-(climb*1.7 if run<1 else drift)
        p-=np.rint(p)
        mass=(up<climb+.13) | (second & (up>1-climb-.13))
        light(rgb,i,c["shell"],(abs(p)<.146)*mass*rise*party)
        light(rgb,i,c["claw"],(abs(abs(p)-.32)<.064)*mass*front*rise*party*(.6+.5*off))
        light(rgb,i,c["beam"],(abs(up-climb)<.11)*rise*flood)
    i=v["star"]
    catch=(y[i]>0) if run>1 else (y[i]<0)
    # Two luminous eyes on the outside points of the corner, above a scarlet shell.
    eyes=(abs(x[i])>.94)&(abs(y[i])>.93)
    light(rgb,i,c["beam"],eyes*catch*party*(.6+.4*off))
    light(rgb,i,c["shell"],catch*(abs(y[i])<.89)*party*(.76+.24*pinch))
    light(rgb,i,c["surf"],(~catch)*(abs(y[i])>.944)*go*(.35+.48*bass))
    rgb*=s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # Mallet notes lift one great pincer each. The gap snaps shut on the attack.
    i=v["post"]
    response=v["claws"][right]
    centre=.32+.40*v["pitch"]+.095*np.sin(t*.85+right*2)+.09*off
    gap=abs(up-centre)
    finger=abs(gap-(.168-.142*response))
    power=(.35+.25*call+.65*response+.2*flood)*front*s.hero_light
    rgb[i[(finger<.105)&front]]*=.16
    light(rgb,i,c["shell"],(finger<.077)*power*1.34)
    light(rgb,i,c["claw"],(finger<.036)*power*.65)
    light(rgb,i,c["beam"],(gap<.071)*response*power)
    rgb*=min(1.,.22+f.energy*3.6)
