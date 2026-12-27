"""Get the party started. Five penguins on a ledge above a hot pink sea.
Each syllable shoves one forward, a clap sticks a foot out, then they all
back away. The chorus tips the first over the edge. One splash, a beat of
indecision, then a waterfall of white bibs. They swim round and climb back
up the other way. Later choruses split the queue and race down both posts."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Get The Party Started", "artist": "Pink", "bpm": 128.93, "seconds": 191}
SWATCHES = {"bib": "#edffff", "ice": "#568bff", "toe": "#ffab20",
            "sea": "#fa0061", "foam": "#ff9bcc"}
KNOBS = {"waddle": Knob(1., .1, 1.8), "surf": Knob(1., .4, 1.55)}
PADS = {"shove": Pad("fire","toe"), "race": Pad("toggle","bib")}


def setup(cube):
    x,y,z = cube.xyz.T
    front = z>.98
    along = abs(x)<.999
    def ids(mask):
        return np.flatnonzero(mask)
    return dict(hero=Hero("voice", 410, 1490), score=Score(), x=x, y=y, z=z, side=np.sign(x), out=(abs(x)>1.14), brim=ids(cube.corners & front & (y>0)),
                line=ids(cube.rails & front & along & (y>0)),
                plank=ids(cube.rails & ~along & (y>0)),
                post=ids(cube.posts & front), pool=ids(cube.rails & (y<0)),
                toes=ids(cube.corners & front & (y<0)),
                coast=np.where(along,x,np.sign(x)*(2.0-z)).astype(np.float32),
                t=0., kicks=9., clap=9., bird=0, shove=0.,
                leap=99., wave=0., left=-1., race=False, start=0, cue=False,
                move=np.zeros(5,np.float32), count=0)


def light(rgb,i,tone,w):
    j = np.flatnonzero(w>.009)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",410,1490), leap=99., count=0, start=0, cue=False,
                 kicks=9., clap=9., left=-1., race=False, shove=0.)
        v["move"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["leap"] += b
    v["kicks"] = 0. if e.kick else v["kicks"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    # Catch the very short call-and-answer choruses as well as the long ones.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    cue = chorus and not v["cue"] and f.energy>.1 and v["leap"]>6
    v["cue"] = chorus
    if (s.drop and v["leap"]>2) or cue or f.pad["shove"].pressed:
        v["count"] += 1
        if chorus:
            p = f.track.phrases
            v["count"] = max(1,sum(q.kind=="chorus" and (j==0 or p[j-1].kind!="chorus")
                                   for j,q in enumerate(p) if q.time <= (f.track.elapsed or 0)+.1*s.span))
        v.update(leap=0., start=e.beats, left=(-1 if v["count"]%2 else 1),
                 race=v["count"]%3!=1, kicks=0., bird=4)
    n = e.beats-v["start"]
    t,age,way = v["t"],v["leap"],v["left"]
    race = v["race"] or f.pad["race"].active
    burst = np.clip((11-age)/3,0,1)
    go = max(s.drive,burst)
    swim = age<10 or age<96 and (chorus or s.storm>.64) and n//16%2==0
    shove = min(1.,max(0.,(16-s.togo)/12))
    if h.note:
        v["bird"] = (v["bird"]+(2 if n//8%2 else 1))%5
        v["move"][v["bird"]] = 1.
        v["shove"] = min(1.,v["shove"]+.5)
    v["move"] *= np.exp(-b/.56)
    v["shove"] *= np.exp(-b/.66)
    v["wave"] += b*(.22+.44*e.rumble)*(-1 if n//8%2 else 1)
    clap = max(0.,1-v["clap"]*1.45)
    beat = v["kicks"]
    # Separate launch times leave a very conspicuous pause after number one.
    launches = np.array([0,2.2,2.85,3.5,4.15])
    if race:
        launches = np.array([0,0,2,2,2.8])
    if swim and age>=7:
        launches = 7 + 4*int((age-7)/4) + np.array([0,.72,1.44,2.16,2.88])
    elapsed = age-launches
    bank = way*np.where(race & (np.arange(5)%2==1),-1,1)
    # White fronts, gold feet on a lower row, and a black cap cut into each bird.
    i = v["line"]
    x = v["x"][i]*way
    upper = v["y"][i]>1.15
    near = v["z"][i]>1.15
    waddle = f.knob["waddle"]
    for j in range(5):
        d = elapsed[4-j]
        if swim and 0<=d<5.6 and age<7:
            continue
        hop = v["move"][j]
        shift = .06*np.sin(t*np.pi+2.7*j)*waddle + .085*v["shove"]+.09*shove
        if swim and d<0:
            shift += max(0.,1+d)*(.86-.39*(j-2))
        if swim and age>=7:
            shift += .14*np.sin(np.pi*age+j)
        u = x-((j-2)*(.36-.045*shove)+shift)
        belly = (abs(u)<.098+.045*hop) & (upper | (~near & (hop>.32)))
        toe = (abs(u-.052-.09*clap)<.082+.038*clap) & ~upper & near
        light(rgb,i,c["bib"],belly*(.38+.18*go+.69*hop))
        light(rgb,i,c["ice"],(abs(u+.08)<.09)*hop*(~upper)*.97)
        light(rgb,i,c["toe"],toe*(.64+.36*clap))
    # Last pair of feet dangles over the corner on a snare. Cracks
    # shoot back under the ice from that corner and stop at the dark gaps.
    i = v["brim"]
    foot = (v["side"][i]==way) | race
    light(rgb,i,c["toe"],foot*(v["y"][i]<1.14)*(.22+.78*clap))
    light(rgb,i,c["ice"],f.cube.diagonals[i]*(.24+.58*clap))
    i = v["plank"]
    z = v["z"][i]
    cracks = (abs(z-.94+v["clap"]*2.7)<.28) | (abs(z-.5+v["clap"]*2.7)<.105)
    light(rgb,i,c["ice"],cracks*(.35+.55*go)*(v["clap"]<.79))
    # The first plunge trails foam. Late in the party the birds porpoise
    # back out in the opposite lane. The vocal points out a single swimmer.
    i = v["post"]
    y,side = v["y"][i],v["side"][i]
    splash = np.zeros_like(y)
    if swim:
        # Bubbles on the outside rails show the trail behind each dive.
        for j,d in enumerate(elapsed):
            if not 0<=d<2.1:
                continue
            fall = 1.04-2.12*(d/.91)**1.75
            rise = -.91+1.8*(d-.96)
            gap = np.where(side==bank[j], y-fall, y-rise if d>.96 else 5)
            trail = (side==bank[j]) & v["out"][i] & (gap>.29) & (gap<1.28)
            light(rgb,i,c["ice"],trail*(np.cos(19*gap)>.05)*.85)
            light(rgb,i,c["bib"],(abs(gap)<.185+.08*h.level)*(.8+.27*burst))
            light(rgb,i,c["toe"],(abs(gap+.27)<.055)*.95)
            if d>.81:
                u = d-.81
                splash = np.maximum(splash, (side==bank[j])*(abs(y+1-3.8*u+3.2*u*u)<.34)*max(0.,1-u*.72))
    surf = f.knob["surf"]
    tide = -1.02 + surf*(.52*e.rumble+.14*np.sin(v["wave"]*3.5+side*1.6)+.23*burst)
    lip = tide+.56*np.maximum(0.,1-abs(beat-.24)*3)*go
    light(rgb,i,c["sea"],(y<tide)*(.61+.31*go))
    light(rgb,i,c["foam"],np.maximum(splash,(abs(y-lip)<.085)*(.44+.42*go)))
    light(rgb,i,c["sea"],(abs(y-lip+.14)<.1)*.9)
    if not swim:
        toe = .95-.68*clap-.36*v["shove"]
        light(rgb,i,c["toe"],(side==way)*(abs(y-toe)<.135)*(.41+.59*clap))
    i = v["toes"]
    light(rgb,i,c["sea"],(v["out"][i] | f.cube.diagonals[i])*(.32+.46*e.rumble+.26*burst))
    # A kick parts the sea down the middle. The bass drives the two banks
    # sideways and the voice lights the breaking edge nearest the crowd.
    i = v["pool"]
    coast = v["coast"][i]
    q = abs(coast) if n//16%2 else coast
    ribbon = np.sin(q*(4.7 if s.scene%2 else 3.8)+3*v["wave"])
    wave = (ribbon>.47-.39*e.rumble-.4*burst)
    kick = abs(abs(coast)-beat*3.27)
    light(rgb,i,c["sea"],wave*(.48+.4*go+.16*burst))
    light(rgb,i,c["foam"],(kick<.17+.15*burst)*go*(beat<1.1)*.83)
    light(rgb,i,c["bib"],(abs(coast-(v["bird"]-2)*.41)<.18)*v["move"][v["bird"]])
    rgb *= (.24+.76*min(1.,3*f.energy))*(1-.67*shove)*s.light*(.86+.24*burst)
