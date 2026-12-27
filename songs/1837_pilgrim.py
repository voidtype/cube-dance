"""9,000 Miles. A pilgrim measures the road in body lengths. The maroon
robe sinks to its knees, lies flat across the front sill and rises on
the far post. Each clear note flicks a flame from the hood. Saffron
marks accumulate below a distant blue ridge. At the drop the marks
lift into a staircase and the traveller walks on the sky. The second
ascent has a second traveller descending to meet the first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "9,000 Miles", "artist": "Pendulum", "bpm": 173.98, "seconds": 389}
SWATCHES = {"robe": "#bb0734", "fold": "#fa2447", "mark": "#ff8506",
            "snow": "#aaaaff", "ridge": "#5244d3", "lamp": "#fff1bb"}
KNOBS = {"bow": Knob(1.,.48,1.42), "scarf": Knob(1.,.35,1.65)}
PADS = {"summit": Pad("fire","snow"), "turn": Pad("toggle","mark")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Road in edge lengths. At a bend all the lacing is part of
    # the same turn. Project it onto the centre line of the path.
    road = []
    for sign in (1,-1):
        select = (z>.73) & (cube.posts | (sign*y<0))
        i = np.flatnonzero(select)
        ax, ay = x[i], y[i]*sign
        d = np.where(cube.posts[i],np.sign(ax)*(1+.5*ay),ax*.5)
        d[cube.corners[i]] = np.sign(ax[cube.corners[i]])*.50
        road.append((i,d.astype('f'),cube.diagonals[i],cube.corners[i]))
    rail = np.flatnonzero(cube.rails)
    return dict(s=Score(), h=Hero("lead",360,990), road=road, x=x, y=y, z=z,
                post=np.flatnonzero(cube.posts), rail=rail,
                corner=np.flatnonzero(cube.corners & (z>.73)), diag=cube.diagonals,
                along=np.where(np.abs(x[rail])<.79,x[rail],z[rail]),
                ripple=(cube.xyz[:,0]+cube.xyz[:,2]*.65).astype('f'),
                clock=0., step=0., stamp=9., clap=9., note=9., low=0.,
                marks=np.zeros(8,'f'), pick=0, begin=0, wind=1., pitch=.5,
                rise=99., act=0, light=0.)


def lay(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    if len(j):
        rgb[i[j]] += tone*a[j,None]


def ease(u):
    a = max(0.,min(1.,u))
    return a*a*(3.-2.*a)


def pilgrim(v,rgb,c,sky,phase,back,level,scarf,shine,echo=False):
    # The hem waits for the head at each bend. When the head is
    # halfway across the floor the body is shortest, kneeling.
    i,d,lace,corner = v["road"][sky]
    if back:
        d = -d
    hood = -1.38+.46*ease(phase/.21)+1.42*ease((phase-.21)/.32)+.88*ease((phase-.61)/.28)
    hem = -.50 + ease((phase-.36)/.28)
    start, end = min(hood,hem),max(hood,hem)
    # Pull the hem clear of the corner when the head crosses it.
    if phase>.28 and phase<.61:
        start = min(start,hood-.30)
    dist = np.abs(d-hood)
    robe = (d>=start-.042)&(d<=end+.042)&(~corner | ~lace)
    lay(rgb,i,c["ridge" if echo else "robe"],robe*(dist>.068)*level)
    fold = np.sin(24*(d-hem)+3*phase)>.46
    lay(rgb,i,c["snow" if echo else "fold"],fold*robe*(dist>.11)*level*.53)
    # A single pale face under the saffron hood, and a scarf
    # snapped by the lead, pointing back down the road.
    wake = (hood-d)*v["wind"]
    length = scarf*(.13+(.17+.30*v["pitch"])*v["light"])
    silk = (wake>.10)&(wake<length)&(~corner | lace)
    lay(rgb,i,c["mark"],silk*level*(.46+.6*v["light"]))
    lay(rgb,i,c["mark"],(dist<.121)*level)
    lay(rgb,i,c["lamp"],(dist<.052)*shine*(.45+.86*v["light"]))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",360,990),clock=0.,step=0.,stamp=9.,clap=9.,note=9.,
                 low=0.,pick=0,begin=0,rise=99.,act=0,light=0.,wind=1.)
        v["marks"].fill(0)
    h = v["h"]
    s = v["s"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["summit"].pressed:
        v.update(begin=e.beats,rise=0.,step=.83,act=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            v["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
        v["marks"].fill(1.)
    n, age = e.beats-v["begin"],v["rise"]
    v["rise"] += b
    v["clock"] += b
    t = v["clock"]
    v["note"] += b
    v["stamp"] = 0. if e.kick or s.drop else v["stamp"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.34):
        v.update(note=0.,pitch=h.pitch,wind=-v["wind"],light=1.)
        v["pick"] = (v["pick"]+3)%8
        v["marks"][v["pick"]] = 1.
    v["light"] = max(v["light"]*np.exp(-b/.47),h.level*.63)
    above = age < 12 or (v["act"] and s.storm>.52 and s.calm<6)
    double = v["act"]>=2 and above
    blast = 1-ease((age-8)/3)
    go = max(s.drive,blast)
    low = v["low"]
    kick, snap = v["stamp"], v["clap"]
    act = s.scene%3
    # Allow the long instrumental opening a full eight beats to bow.
    # The breaks double the pace and the two sides answer each other.
    prev = v["step"]
    pace = .25 if above and (act!=1 or n//16%2) else .125
    v["step"] += b*pace*f.knob["bow"]
    if int(prev+.47)!=int(v["step"]+.47):
        v["marks"][(int(v["step"])*5)%8] = 1.
    v["marks"] *= np.exp(-b/48)
    phase = v["step"]%1
    back = bool(int(v["step"])%2) ^ f.pad["turn"].active
    sky = int(bool(above) and age>.76)
    tension = ease(1-s.togo/12)
    x,y,z = v["x"],v["y"],v["z"]
    # Each step leaves two short bars with a dark break between them.
    # On the summit the same pattern is cut into the ceiling.
    i = v["rail"]
    u = v["along"]*.61+.5
    cell = np.clip((u*8).astype(int),0,7)
    ink = v["marks"][cell]
    road = (y[i]>0)==bool(sky)
    near = z[i]>.74
    active = near | ((z[i]>.05)&(blast>.1))
    bars = np.abs(u*8-cell-.5)<.16+.11*low
    weight = np.where(near,1.,.48*blast)
    lay(rgb,i,c["mark"],bars*road*active*weight*(.23+.67*ink))
    # A far indigo ridge, snow blowing off the crest on the clap.
    ridge = np.sin(9*u+.6*t)+.64*np.cos(17*u-.38*t)
    lay(rgb,i,c["ridge"],(~road)*(ridge>.22)*weight*(.55+.3*go))
    # A second ridge in perspective. The low notes bring out a
    # succession of peaks down the two side beams, with a snow line
    # at their tips. Keep the point nearest the pilgrim in shadow.
    slope = (~road) & (np.abs(x[i])>.74) & (np.abs(z[i])<.72)
    crest = np.cos((3+act)*np.pi*u + 1.2*np.sign(x[i]) - 3.1*low - .41*t)
    lay(rgb,i,c["ridge"],slope*(crest>.23)*(.47+.37*low))
    lay(rgb,i,c["snow"],slope*(crest>.91)*(.18+.5*e.crack)*go)
    if snap<1.25:
        drift = np.abs(u-.5) if n//8%2 else .5-u
        spray = np.abs(drift+.48*(n//8%2==0)-.81*snap)
        lay(rgb,i,c["snow"],(~road)*(spray<.21)*weight*(1-.75*snap))
    if kick<.86:
        gap = np.abs(np.abs(u-.5)-.61*kick)
        lay(rgb,i,c["fold"],(gap<.14)*road*active*(1-.85*kick)*(.42+.65*go))
    # The black mountain comes through in tiers. Bass exposes fresh
    # rock beneath the ridge, kicks break its foothills loose.
    i = v["corner"]
    uphill = (y[i]>0)!=bool(sky)
    lean = (x[i]>0) ^ bool(n//8%2)
    high = np.abs(y[i])-.76
    stone = (high<.08+.17*low) & ~v["diag"][i]
    lay(rgb,i,c["ridge"],uphill*lean*stone*(.55+.24*go))
    lay(rgb,i,c["snow"],uphill*v["diag"][i]*(lean | (blast>.25) | (snap<.4))*(.33+.62*e.crack+.38*blast))
    lay(rgb,i,c["mark"],(~uphill)*v["diag"][i]*(~lean | (kick<.34))*(.39+.52*e.thump))
    lay(rgb,i,c["robe"],(~uphill)*(kick<.4)*stone*(.55+.45*go))
    # The road rises one mark after another. In the second ascent
    # half of them descend. Once built, the stairs heave with the bass.
    i = v["post"]
    side = x[i]>0
    climb = np.where(side & bool(double),-y[i],y[i])*.5+.5
    stack = np.clip(climb*8,0,7.99).astype(int)
    crest = 1.25*age-.28*side
    lit = np.where(z[i]>0,1.,.48*blast*(side==bool(n//16%2)))
    wave = .085*np.sin(1.6*t+v["ripple"][i]*2)
    tile = climb*8+wave+.31*low
    stair = np.abs(tile-np.rint(tile))<.107+.12*blast
    power = np.where(above,.66+.39*blast,0.)
    lay(rgb,i,c["mark"],stair*lit*power*(stack<crest)*((stack%2==int(n//8%2)) | (blast>.12) | (side==back)))
    if age<8:
        lay(rgb,i,c["lamp"],(np.abs(stack-crest)<.85)*lit)
        lay(rgb,i,c["ridge"],(stack<crest)*(~stair)*lit*.59)
    if above and age>=8:
        # Climbing kicks echo a half step behind the front pair.
        echo = np.abs(climb-.87*(kick-.16))
        lay(rgb,i,c["robe"],(z[i]<0)*(echo<.15)*go*max(0.,1.-.83*kick))
    if kick<.82:
        foot = np.abs(climb-.95*kick)
        lay(rgb,i,c["fold"],(foot<.16)*lit*(1-kick)*go)
    rgb *= s.light*(1-.82*tension)
    lamp = s.hero_light*(1-.56*tension)
    if double or (above and act==2):
        pilgrim(v,rgb,c,1-sky,(phase+.5)%1,not back,.73*lamp,.54,.63*lamp,True)
    pilgrim(v,rgb,c,sky,phase,back,lamp,f.knob["scarf"],lamp)
    rgb *= min(1.,.25+3*f.energy)
