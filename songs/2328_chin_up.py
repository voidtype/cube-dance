"""Pull Up. Two fists shift their grip on a chalked bar with each call.
The middle bows onto the lower rod. Elbows fold, heels kick and a black
chin between the arms strains for the bar, then slips in the break.
At the drop the chin clears it, the bar springs straight and chalk pours
down the uprights. On the return, the athlete swings from hand to hand."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Pull Up", "artist": "HUGEL, Mydoz", "bpm": 122.0, "seconds": 131}
SWATCHES = {"chalk": "#fff9e8", "tan": "#ff923c", "hide": "#ec4710", "tape": "#13afa3"}
KNOBS = {"grip": Knob(1, .5, 1.5), "flex": Knob(1, .35, 1.65)}
PADS = {"pull": Pad("fire", "tan"), "dust": Pad("hold", "chalk")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T.astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",280,720), g=g, x=x,y=y,z=z,
                bar=np.flatnonzero(cube.rails & (z>0) & (y>0) & (g.edge==10)),
                posts=np.flatnonzero(cube.posts), feet=np.flatnonzero(cube.rails & (y<0)),
                ends=np.flatnonzero(cube.corners), sides=np.flatnonzero(cube.rails & (y>0) & (abs(x)>.98) & (g.edge!=10)),
                lane=g.lane.astype(np.float32), along=np.where(abs(x)<abs(z),x,z),
                age=99., dust=99., push=99., kick=99., slap=99., count=0, start=0,
                grip=.54, target=.54, height=-.6, time=0., bass=0.)


def ink(rgb,i,c,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    v,c,k = f.state,f.colour,f.knob
    if f.discontinuity:
        v.update(hero=Hero("voice",280,720),age=99., dust=99.,push=99.,kick=99.,
                 slap=99.,count=0,start=0,height=-.6,bass=0.)
    h,g = v["hero"],v["g"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for a in ("age","push","slap","kick","dust","time"):
        v[a] += b
    if s.drop or f.pad["pull"].pressed:
        v.update(push=0.,dust=0.,start=e.beats)
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v["slap"]=0.
    if h.note:
        v["count"]+=1
        v["target"]=.3+.37*h.pitch+.16*(v["count"]%2)
        v["age"]=0.
    v["grip"] += (v["target"]-v["grip"])*(1-np.exp(-b/.09))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    bass,hit,snap,t = v["bass"],v["kick"],v["slap"],v["time"]
    n=e.beats-v["start"]
    swing=n//8%2
    act=(s.scene+int(s.drops>0))%3
    high=max(0.,min(1.,(10-v["push"])/2))
    drive=max(s.drive,high,min(1.,bass*1.25)*.68)
    pull=np.exp(-v["age"]/.55)
    # Each repetition takes four beats, then two, then an alternating one-arm lift.
    cycle=(n+f.audio.beat)/(4 if act==0 else 2)
    rep=.5-.5*np.cos(6.283*cycle)
    rest=-.57+.18*np.sin(t*.61)
    load=rest+(.78*rep+.24*pull+.23*e.thump)*drive*k["flex"]
    if s.togo<12:
        load=.63-.05*s.togo+.046*np.sin(21*t)
    top=max(0.,min(1.,(2.6-v["push"])*1.4))
    goal=min(.72,load)*(1-top)+1.16*top
    v["height"] += (goal-v["height"])*(1-np.exp(-b/(.06 if top else .21)))
    chin=v["height"]
    tilt=.32*np.sin(t*1.56)*drive*(swing or act==2)*(1-top)
    tension=min(1.,max(0.,(chin+.6)*.75+.22*pull))*(1-top)
    grip=min(.79,max(.25,v["grip"]*k["grip"]))
    # A bent bar switches rods directly beneath the load.
    i=v["bar"]
    x=abs(v["x"][i])
    low=v["y"][i]<1.15
    bow=.68*tension
    rod=(low==(x<bow)) | (abs(x-bow)<.052)
    hand=abs(x-grip)
    ink(rgb,i,c["chalk"],rod*(hand>.24)*(.54+.39*top))
    # Two deltoids around a moving black gap. Teal wrist wraps hinge at the elbows.
    i=v["posts"]
    y=v["y"][i]
    front=v["z"][i]>0
    sign=np.sign(v["x"][i])
    joint=chin+tilt*sign
    gap=y-joint
    arm=(gap>.14)&(gap<.55+.43*drive)
    shoulder=(gap<-.14)&(gap>-.46-.10*bass)
    muscle=np.where(front,1.,.53*drive*(n//16%2)*(abs(v["x"][i])>1.15))
    ink(rgb,i,c["tan"],arm*(gap>.31)*muscle*(.38+.31*drive))
    ink(rgb,i,c["hide"],shoulder*muscle*(.71+.31*e.thump))
    ink(rgb,i,c["tape"],(abs(gap-.22)<.095)*muscle*(.63+.36*pull))
    # Scissor kick. Behind the feet a pair of weights slide apart with the bass.
    foot=-1.04+1.02*np.sin(min(1.,hit*1.32)*np.pi)
    shoe=abs(y-foot-.18*sign*(1-2*swing))<.16
    ink(rgb,i,c["tape"],shoe*(hit<.76)*drive*np.where(front,1.,.56))
    i=v["feet"]
    x=abs(v["along"][i])
    d=abs(x-(.17+.57*bass))
    near=np.where(v["z"][i]>.9,1.,.49*drive*(v["z"][i]>.04))
    ink(rgb,i,c["hide"],(d<.16+.08*bass)*near*(.52+.5*drive))
    ink(rgb,i,c["tape"],(abs(d-.23)<.057)*near*(.42+.48*e.thump))
    # Snare knocks a plume sideways, the drop empties the whole chalk bag.
    i=v["sides"]
    trail=1-v["z"][i]
    plume=np.clip(1-abs(trail-3.8*snap)/.66,0,1)
    ink(rgb,i,c["chalk"],plume*drive*(.34+.65*(g.grain[i]>.4)))
    i=v["ends"]
    upper=v["y"][i]>0
    face=v["z"][i]>0
    catch=(upper & face & f.cube.diagonals[i])
    ink(rgb,i,c["tan"],catch*(.46+.44*drive))
    ink(rgb,i,c["hide"],(~upper)*face*f.cube.diagonals[i]*(hit<.42)*(.42+.56*drive))
    if high or v["dust"]<6 or f.pad["dust"].held:
        i=v["posts"]
        fall=v["dust"] if not f.pad["dust"].held else t%4
        line=1-v["y"][i]-.86*fall*(.66+.74*v["lane"][i])
        grain=g.grain[i]
        cloud=(line<.19)&(line>-1.64)&(grain>.29)
        speck=(np.sin(19*line+grain*3)>.22)&(grain>.64)
        ink(rgb,i,c["chalk"],np.maximum(cloud*.93,speck*.72*max(high,float(f.pad["dust"].held))))
        i=v["ends"]
        ink(rgb,i,c["chalk"],face*upper*(~f.cube.diagonals[i])*high*(.55+.32*e.crack))
        i=v["sides"]
        ink(rgb,i,c["tape"],(abs(v["along"][i])<.33+.22*bass)*high*.84)
    rgb *= s.light*(.26+.74*max(0,min(1,s.togo/8)))*(1+.21*high)
    i=v["bar"]
    fingers=(hand<.164+.041*pull)
    ink(rgb,i,c["hide"],fingers*(.72+.31*h.level)*s.hero_light)
    ink(rgb,i,c["chalk"],fingers*((hand<.035)|(hand>.139))*(.23+.76*pull)*s.hero_light)
    if top:
        ink(rgb,i,c["hide"],(abs(v["x"][i])<.27)*low*top)
    rgb *= min(1.,.13+3.5*f.energy)
