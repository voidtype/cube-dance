"""Youth In Trouble. Three pairs of white shoes sneak up to a doorbell.
On each vocal jab the bell rings. The shoes bolt and a slab of hall
light catches a black silhouette. In the break they tiptoe past the
sleeping houses. All doors open together on the drop and the culprits
scramble up to the roof. The second time they vault down the other
side, then the whole street turns upside down for the last escape."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Youth In Trouble", "artist": "The Presets", "bpm": 130.0, "seconds": 380}
SWATCHES = {"night": "#3024ff", "bell": "#65a6ff", "hall": "#ff880e", "laces": "#f6fbff"}
KNOBS = {"stride": Knob(1.,.55,1.4), "shadow": Knob(1.,.35,1.65)}
PADS = {"ding": Pad("fire","bell"), "rooftop": Pad("hold","laces")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance from the middle of the pavement along the front, up
    # either post and in again to the middle of the roof, in edge lengths.
    street = np.where(cube.posts,1+y*.5,np.where(y>0,2-np.abs(x)*.5,np.abs(x)*.5))
    street = np.where(cube.corners,np.where(y>0,1.5,.5),street)
    depth = cube.rails & (np.abs(x)>np.abs(z))
    doors = (x>0).astype(int)+2*(z<0)
    return dict(score=Score(), hero=Hero("voice",290,1150), x=x,y=y,z=z,
                front=np.flatnonzero((z>.76)&~depth), path=street*np.sign(x),
                post=np.flatnonzero(cube.posts), doors=doors,
                road=np.flatnonzero(cube.rails), side=depth,
                kerb=np.where(depth,z,x), trim=np.flatnonzero(cube.corners),
                cross=cube.diagonals, clock=0., kick=9., smack=9., ring=9.,
                target=0, face=1, start=0, bell=np.full(4,9.), visits=0,
                run=0., angle=0., low=0., last=0., act=0)


def paint(rgb, i, ink, amount):
    use = np.flatnonzero(amount>.01)
    rgb[i[use]] += ink*amount[use,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9., smack=9., ring=9., visits=0, run=0., start=0,
                 hero=Hero("voice",290,1150), bell=np.full(4,9.), act=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["smack"] = 0. if e.snap else v["smack"]+b
    v["ring"] += b
    v["bell"] += b
    if s.drop:
        v.update(start=e.beats, run=.47, face=1, act=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+s.span*.3))
        v["bell"][:] = 0.
    n = e.beats-v["start"]
    pair, across, block = n//8%2, n//16%2, s.scene%4
    t, act = v["clock"], v["act"]
    open_all = min(1.,max(0.,(11-s.since)/3))
    drive = max(open_all,s.drive)
    v["low"] += (min(1.,1.45*e.rumble)-v["low"])*(1-np.exp(-b/.13))
    bass, k, clap = v["low"],v["kick"],v["smack"]
    thud = np.exp(-k/.34)
    v["angle"] += b*(.54+1.65*drive)
    # Repeated syllables hammer the same button until they have got away.
    ding = h.note or f.pad["ding"].pressed
    if ding and v["ring"]>.95:
        v["visits"] += 1
        v["target"] = int(v["run"]>0)
        v["face"] = 1 if v["target"] else -1
        v["ring"] = 0.
    if ding:
        v["bell"][v["target"]] = 0.
        if across or open_all:
            v["bell"][3-v["target"]] = 0.
    if e.snap:
        v["bell"][(n//2+pair)%2+2] = 0.
    # The escape uses an unwrapped coordinate, so they can turn the
    # corner without disappearing. The next verse starts at street level.
    roof = f.pad["rooftop"].held or (act and s.storm>.64 and s.since<(20 if act==2 else 60))
    side = v["face"]
    if roof:
        goal = 2+.39*np.sin(v["angle"]*.69)
        if act==2 and s.since>8 and not f.pad["rooftop"].held:
            goal = 2-1.94*min(1.,(s.since-8)/4)
        elif act>=3 and not f.pad["rooftop"].held:
            goal = 1+.96*np.cos(.78*s.since)
    else:
        goal = -side*(.42+.12*np.sin(t*.84)) if v["ring"]<1.8 else .46*np.sin(v["angle"]*.55)
    distance = (goal-v["run"]+2)%4-2
    speed = (.18+.33*drive+.54*(v["ring"]<1.2)+.37*open_all)*f.knob["stride"]
    v["run"] = (v["run"]+np.clip(distance,-speed*b,speed*b)+2)%4-2
    # Doors are slabs with an unlit head and shoulders moving across
    # them. The bass stretches the shadow. The snare throws open a door.
    i = v["post"]
    d, y, z = v["doors"][i],v["y"][i],v["z"][i]
    age = v["bell"][d]
    lit = np.clip((age-.14)*5,0,1)*np.clip((1.62-age)/.92,0,1)
    resident = ((d%2)==((n//4+pair)%2)) ^ ((d>1)&bool(across))
    clapdoor = np.clip(1.3-clap*1.7,0,1)*resident
    gap = np.maximum(open_all,np.maximum(lit,clapdoor))
    gap = np.maximum(gap,drive*(.14+.58*resident))
    phase = v["angle"]*.61+np.where(d%2,2.4,0)+block
    shift = .49*np.sin(phase)+.22*(1-2*pair)*thud
    line = np.abs(y-shift)
    shade = (line<(.07+.19*bass)*f.knob["shadow"]) | (np.abs(y-shift-.32)<.065)
    upside = (act>=3 and open_all) or block==2
    height = -y if upside else y
    porch = (height<-.77+gap*1.69)&~shade
    weight = np.where(z>0,1.,.44*open_all+.24*clapdoor*pair)*(.55+.45*drive)
    paint(rgb,i,c["hall"],porch*gap*weight*(.71+.32*open_all))
    paint(rgb,i,c["night"],(line<.075+.076*thud)*(.44+.49*drive)*(z>0))
    button = np.abs(y-.16-.18*np.sin(.29*t))
    paint(rgb,i,c["bell"],(button<.047+.32*np.exp(-age/.31))*(.32+.78*np.exp(-age/.69))*weight)

    # Pools of sodium light slide across the street from the doorways.
    # Each kick stamps a pair of blue heel prints into the reflected light.
    i = v["road"]
    u, z = v["kerb"][i],v["z"][i]
    above = v["y"][i]>0
    floor = above if upside else ~above
    depth = v["side"][i]
    cast = np.abs(u-.42*np.sin(v["angle"]*.7+depth*1.3))
    stripe = np.abs(np.abs(u)-(.13+min(.65,k*1.24)))
    gain = np.where(z>.72,1.,depth*(.39+.13*open_all)*(v["x"][i]*side>0))*(.23+.77*drive)
    paint(rgb,i,c["hall"],floor*(cast<.12+.28*bass)*gain*(.29+.44*bass))
    paint(rgb,i,c["night"],floor*(stripe<.16)*max(0.,1.3-1.6*k)*gain)
    # A clap swings the lintel across, turning into a pair on the roof.
    bar = np.abs((np.abs(u) if pair else u*side)-(.79-1.93*clap))
    windows = (np.cos((10+block*3)*u+v["angle"])>.67)&~floor&((z>.76)|(depth&(v["x"][i]*side<0)))
    paint(rgb,i,c["night"], windows*(.37+.48*drive)*np.where(depth,1.,.64))
    paint(rgb,i,c["bell"], (~floor)*(bar<.23)*max(0.,1.18-clap*1.4)*gain)
    i = v["trim"]
    age = v["bell"][v["doors"][i]]
    lamp = (v["y"][i]>0) if not upside else (v["y"][i]<0)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*4)
    paint(rgb,i,c["hall"],lamp*(v["z"][i]>0)*(~v["cross"][i])*np.maximum(open_all,np.exp(-age/.61))*.74)
    paint(rgb,i,c["bell"],v["cross"][i]*(v["z"][i]>0)*np.maximum(open_all*.86,hat*drive))
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.25*h.shine)

    # Three children, alternating left and right feet. On the roof the
    # outer two swing their legs over opposite upper corners.
    i = v["front"]
    path = v["path"][i]
    stride = (.14+.039*drive)*f.knob["stride"]
    feet = np.zeros_like(path)
    for j in (-1,0,1):
        swing = np.sin(v["angle"]*3+2*j)
        centre = v["run"]+j*stride+.022*swing
        if roof and j and s.since>2 and act==1:
            centre = j*(1.49+.25*np.sin(v["angle"]*1.4+j))
        lag = np.abs((path-centre+2)%4-2)
        feet = np.maximum(feet,np.clip((.048+.012*swing-lag)*80,0,1)*(.82+.18*swing))
    rgb[i] *= (1-np.minimum(1.,feet*1.7))[:,None]
    paint(rgb,i,c["laces"],feet*s.hero_light*1.22)
    rgb *= min(1.,.2+3*f.energy)
