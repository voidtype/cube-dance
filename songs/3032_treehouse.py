"""Former Friends. Two children race along the grass and climb the swaying
rope ladder to a honey window. A new face appears upstairs. The ladder winds
up rung by rung and a plank slams over the hatch. Left behind, orange kicks
the tree. Violet rushes out along the roots and knocks acorns off the roof.
On the big reprise the split climbs both trunks and the canopy tears in two."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Former Friends", "artist": "Great Dane", "bpm": 170.0, "seconds": 161}
SWATCHES = {"leaf": "#92ff04", "moss": "#00954a", "friend": "#ff4900", "honey": "#ffb235",
            "wood": "#cc540c", "rage": "#8906ff", "bud": "#ff8edb"}
KNOBS = {"swing": Knob(1.,0.,2.), "stride": Knob(1.,.5,1.5)}
PADS = {"pull up": Pad("hold","honey"), "kick tree": Pad("fire","rage")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = (z>.74)&~(cube.rails&(abs(z)<abs(x)))
    path = np.where(cube.posts,3+y,np.where(y<0,x+1,5-x))
    tree = np.where(cube.posts,y+1,np.where(y<0,1-x,3-x))
    deep = cube.rails & (abs(z)<abs(x))
    tree[deep] = (1-z+2*(y>0))[deep]
    limbs = (front & ~(cube.posts & (x>0))) | (deep & (z>-.13)) | (cube.posts & (z<0) & (x<0))
    i = np.flatnonzero(limbs)
    weight = np.where(front[i],1.,np.where(deep[i],.62,.34)).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead",320,820),
                path=path, tree=tree, x=x,y=y,z=z, deep=deep, front=front,
                road=np.flatnonzero(front&(~cube.posts|(x>0))),
                trunk=np.flatnonzero(cube.posts&(x>0)&front),
                branches=i, weight=weight,
                house=np.flatnonzero(front&(x>.73)&(y>.73)),
                lane=a.lane.astype(np.float32), crosses=cube.diagonals, 
                time=0., snap=9., kick=9., age=999., last=None, stride=0., hop=9.,
                lead=0, wind=0., pitch=.4, low=0., events=0, waiting=False, start=0)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    where = i[j]
    power = a[j].astype(np.float32,copy=False)
    for k in range(3):
        rgb[where,k] += power*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,820), age=999., kick=9., snap=9., last=None,
                 stride=0.,hop=9.,lead=0,wind=0.,events=0,waiting=False,start=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["age"] += b
    v["hop"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["hop"]>.30):
        v.update(hop=0.,lead=v["lead"]+1,pitch=h.pitch)
    # No marked choruses here. Listen for the return out of each bridge,
    # the fourth verse and the double verse where the low end comes back.
    song = f.track
    phrase = song.phrase if song else None
    togo = s.togo
    if phrase:
        before = phrase.name in ("Bridge","Verse 4") or (phrase.name=="Verse 5" and
                 song.next_phrase and song.next_phrase.name=="Verse 5")
        if before and song.next_phrase_in is not None:
            togo = song.next_phrase_in/s.span
        if phrase.time != v["last"]:
            v["waiting"] = v.get("before",False) and v["last"] is not None
            v["last"] = phrase.time
        v["before"] = bool(before)
    elif s.calm>5:
        togo = max(1.,20-s.calm)
    land = v["waiting"] and (e.kick or e.beat or h.note) and f.energy>.08
    if land or s.drop or f.pad["kick tree"].pressed:
        v.update(age=0.,events=v["events"]+1,start=e.beats,waiting=False)
    age = v["age"]
    n = e.beats-v["start"]
    split = v["events"]>=3 or f.pad["kick tree"].pressed
    hurt = np.clip((26-age)/10,0.,1.) if split else np.clip((18-age)/6,0.,1.)
    go = max(s.drive,hurt)
    hide = np.clip(1-togo/16,0.,1.)
    up = max(hide,hurt,float(f.pad["pull up"].held))
    v["wind"] += (up-v["wind"])*(1-np.exp(-b/.48))
    wound = np.floor(v["wind"]*9)/8
    t,low = v["time"],v["low"]
    step = v["kick"]
    beat = np.exp(-step/.38)
    jump = np.exp(-v["hop"]/.42)
    v["stride"] += b*(.17+.10*go+.19*beat)*f.knob["stride"]
    # Bass bends branches toward the window. Leave holes between clusters
    # of leaves. The roots thicken at each bass hit and uncoil on the kick.
    i = v["branches"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    u = v["tree"][i]
    lane = v["lane"][i]
    trunk = f.cube.posts[i]
    side = v["deep"][i]
    bottom = (y<0)&~trunk
    weight = v["weight"]
    branch = (x<0)&trunk
    swish = .43*np.sin(1.2*t+2*y)+.5*low+.17*lane
    buds = np.sin(10*u+swish*3+2*lane + (n//8%2)*np.pi)
    leaves = ((y>0)&~trunk&((x<.54)|side))|(branch&(y>-.7))
    crown = leaves & (buds>.54-.55*low)&(z>-.7)
    grass = bottom & (buds>.35-.52*low)&(z>.04)
    paint(rgb,i,c["moss"],(grass|crown)*weight*(.47+.39*go)*(1-.91*hurt))
    wood = (branch & (lane<.39)&(y<.5+low*.5)&(z>0)) | (bottom & side & (z>.67))
    paint(rgb,i,c["wood"],wood*weight*(.23+.33*low))
    root = abs(u-2.42*step)
    paint(rgb,i,c["honey"],(root<.27)*bottom*(.25+.51*go)*(1-hurt))
    # Snare knocks a row of golden acorns off the top. Their shadows
    # run down the far trunk, fall faster, hit and bounce.
    p = v["snap"]
    d = 1-2.4*p*p if p<.92 else -1+max(0.,.61-4*(p-1.31)**2)
    nuts = (abs(y-d+.22*lane)<.23)&trunk&(p<1.7)
    scatter = ((np.cos(17*u+3*t+lane*2)>.14)&(y>0)&~trunk)
    paint(rgb,i,c["honey"],(nuts|(scatter&(p<.30)))*weight*(.25+.74*go))
    # The orange foot hits at the fork. Each limb has its own travel
    # distance, so the canopy ignites a little after the roots.
    if hurt:
        dist = np.where(branch&~split,3+y,u)
        flow = age*3.2-dist
        rings = (flow+lane*.34)%2.4
        swell = (rings<.54+.59*low)|(abs(dist-step*4)<.32)
        main = (flow>-.45)&(swell | (flow<1.5))
        paint(rgb,i,c["rage"],main*hurt*(.64+.38*low)*(.56+.44*weight))
        paint(rgb,i,c["bud"],main*(rings<.16)*hurt*weight*.8)
        paint(rgb,i,c["rage"],bottom*(z>0)*np.exp(-age/1.4))
    # The ladder has two cords and eight discrete rungs. The bass bows
    # the cords apart, the lead lifts a foot and picks out one rung.
    i = v["trunk"]
    y,lane = v["y"][i],v["lane"][i]
    wave = np.sin(t*.72+.8*y)*(1-y)*f.knob["swing"]
    row = (y+1+.055*wave*(lane-.5))*4
    shown = row>=8*wound
    rung = (row%1<.36+.12*low)&shown
    cord = (np.abs(v["x"][i])>.96)&shown
    paint(rgb,i,c["wood"],cord*(.21+.19*low))
    paint(rgb,i,c["honey"],rung*(.73+.25*jump))
    paint(rgb,i,c["honey"],(abs(row-8*wound)<.26)*(wound>0)*.88)
    if hurt:
        bark = (row+age*3+lane)%4
        paint(rgb,i,c["rage"],(bark<2.6+low)*hurt)
        paint(rgb,i,c["bud"],(bark<.44)*hurt*.71)
    # At the window a pink stranger takes orange's place.
    i = v["house"]
    paint(rgb,i,c["honey"],(.4+.42*h.level)*(~v["crosses"][i]))
    paint(rgb,i,c["bud"],v["crosses"][i]*up)
    i = v["road"]
    a = v["path"][i]
    paint(rgb,i,c["wood"],(abs(a-4.32)<.38)*min(1.,wound**3))
    rgb *= s.light*(1-.74*hide)
    # Two children take the same route a little apart, turn around,
    # then race back down. With the hatch shut only orange moves.
    travel = v["stride"]
    green = .14+abs((travel+1.25)%9.6-4.8)
    orange = .14+abs(travel%9.6-4.8)
    if abs(green-orange)<.72:
        # Pause at the turn until the other child has cleared the rung.
        orange = green+.72 if green<2.5 else green-.72
    if up>.01:
        approach = .22+1.56*min(1.,hide*2.6)
        if hurt:
            approach = 1.76+.33*np.exp(-age/.27)-.37*np.sin(min(1.,age/3)*np.pi)
        blend = min(1.,up*3)
        green += (4.61-green)*blend
        orange += (approach-orange)*blend
    for j,(pos,tone) in enumerate(((green,"leaf"),(orange,"friend"))):
        active = (v["lead"]%2==j or (hurt and j==1))
        leap = jump*active
        gap = abs(a-pos-.18*leap*(1-up))
        radius = .19+.095*leap+.045*h.level
        body = np.clip((radius-gap)*42,0.,1.)
        rgb[i] *= (1-np.clip((radius+.145-gap)*40,0,1))[:,None]
        paint(rgb,i,c[tone],body*(.84+.24*leap))
        paint(rgb,i,c["honey"],(gap<.055)*leap*.76)
    np.minimum(rgb,.91,out=rgb)
    rgb *= (.12+.88*min(1.,3*f.energy))*s.hero_light
