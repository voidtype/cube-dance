"""Gnar. The lime board drops from the centre of a cornice, carves down
one of two gullies and skids across the foot. Each growl digs in an edge.
Kicks throw up blue powder, snares split the snowpack along the roof.
The fracture closes on the rider in the build. At the drop the whole
cornice follows the board down and breaks up into tilting rafts of snow.
On the return both gullies go at once and the rafts fold into a V."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gnar", "artist": "Bassnectar/The Upbeats", "bpm": 174.0, "seconds": 228}
SWATCHES = {"board": "#abff00", "wax": "#ecff91", "snow": "#c7edff",
            "glacier": "#175aff", "fault": "#00beff"}
KNOBS = {"carve": Knob(1., .5, 1.7), "slab": Knob(1., .55, 1.45)}
PADS = {"jump": Pad("fire", "board"), "split": Pad("hold", "fault")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    # Two half-perimeters, continuous through the crossed truss at each turn.
    path = np.where(abs(x)>abs(y), 2-y, np.where(y>0,abs(x),4-abs(x)))
    front = np.flatnonzero(z>.76)
    rails = cube.rails | cube.corners
    return dict(score=Score(), bass=Hero("bass", 48, 245), x=x, y=y, z=z,
                path=path, front=front, left=np.sign(x[front]), side=np.sign(x),
                floor=np.flatnonzero(rails & (y<0)), roof=np.flatnonzero(rails & (y>0)),
                across=np.where(abs(x)>abs(z),z,x), grain=cube.rng.random(cube.n).astype(np.float32),
                face=np.clip(.66+.39*z,.26,1), seams=cube.diagonals,
                run=0., drift=0., fall=0., bank=1., bite=9., kick=9., snap=9.,
                skid=0., jump=9., launch=1, start=0)


def add(rgb, colour, level, ids=None):
    k = np.flatnonzero(level>.008)
    if k.size:
        rgb[k if ids is None else ids[k]] += level[k,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(bass=Hero("bass",48,245), run=0., drift=0., fall=0., bite=9.,
                 kick=9., snap=9., jump=9., start=0, skid=0., launch=1)
    h = v["bass"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(run=.08,fall=0.,start=e.beats,launch=1 if s.drops%2 else -1)
    n = e.beats-v["start"]
    act = (s.scene+s.drops)%4
    fork = f.pad["split"].held or (s.drops>0 and s.drops%2==0 and s.since<32)
    loose = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,loose)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    v["jump"] = 0. if f.pad["jump"].pressed else v["jump"]+b
    v["bite"] += b
    if h.note or s.drop or f.pad["jump"].pressed:
        v["bite"],v["bank"] = 0.,-v["bank"]
        v["skid"] += .24
    bite = np.exp(-v["bite"]/.36)
    step = v["skid"]*(1-np.exp(-b/.19))
    v["skid"] -= step
    v["run"] += f.knob["carve"]*(b*(.14+.27*drive+.29*s.storm)+step)
    v["drift"] += b
    v["fall"] += b*(.053+.23*drive+.24*s.storm+.22*h.level)+step
    t = v["drift"]
    x,y,z = v["x"],v["y"],v["z"]
    # The snow lies still before it breaks. The snare twists the fracture
    # while the open vowels in the bass lever whole plates out of line.
    tilt = (.45+.22*np.sin(t*.45)+.24*e.crack)*(1-2*(n//8%2))
    slope = abs(x) if fork or act==3 else x
    q = y + tilt*slope + (.34+.2*h.pitch)*z
    width = f.knob["slab"]*(.095+.052*drive+.072*h.level+.056*loose)
    if s.storm>.55 and s.drops:
        if act==2:
            q = y + .61*abs(x+.34*np.sin(t*.85))-.49*z
        elif act==0:
            q = y*np.sign(x)+.52*z+.41*x
        q += (.21+.32*h.pitch)*np.sin(2.9*x-1.7*z+t*.83)
    gap = (q+v["fall"]) % (1.52 if n//16%2 else 1.86)
    plate = np.clip((width-gap)*35,0,1)
    p = v["face"]*(.51+.30*drive+.32*loose)
    add(rgb,c["glacier"], plate*p)
    add(rgb,c["snow"], (gap<width*.42)*p*(.65+.24*h.level))
    # Crest rips away, picking up more snow with each bounce.
    if s.since<9:
        r = v["path"]+.56*(1-z)
        wake = .95+1.43*s.since-r
        if fork:
            wake = .91+1.6*s.since-np.minimum(r,4.7-r)
        foam = (wake>=0)*(wake%3.6<.65)*(.48+.52*v["grain"])*(z>-.35)
        add(rgb,c["snow"],foam*loose*(.76+.24*z))

    # Kick up a fan on the ground. The spray changes ends every two bars.
    i = v["floor"]
    u = v["across"][i]
    k = v["kick"]
    spread = min(1.3,1.58*k)
    d = abs(u) if act!=2 else abs(u-.35*v["launch"])
    plume = np.clip((.22-abs(d-(1-spread if n//8%2 else spread)))*15,0,1)*(z[i]>-.12)
    add(rgb,c["fault"], plume*max(0.,1-k)*(.35+.9*drive),i)
    add(rgb,c["glacier"], (d<.08+.44*e.rumble)*(.13+.61*drive)*(z[i]>.76),i)
    # The roof crack forks out towards the front posts.
    i = v["roof"]
    u = v["across"][i]
    tip = min(1.,.14+1.6*v["snap"])
    seam = abs(u) if n//16%2==0 else .5+.5*u*v["launch"]
    edge = (seam<max(tip,e.lift))*(seam>.035)*(z[i]>.75)*(seam>max(tip,e.lift)-.44)
    add(rgb,c["fault"], edge*(.95*e.crack+.68*e.lift+.23*drive)*(.63+.37*z[i]),i)
    add(rgb,c["snow"], (abs(seam-tip)<.14)*max(0.,1-v["snap"])*(.4+.75*drive),i)
    add(rgb,c["snow"], v["seams"]*(y>0)*(v["grain"]>.6)*e.air*.84)
    rgb *= s.light*(.20+.8*min(1.,max(0.,s.togo/8)))*(1-.21*bite)

    # A cutback changes which outside edge catches the light. A jump
    # pulls the board uphill briefly and sends a second track downhill.
    i = v["front"]
    r = v["run"]
    hand = v["launch"]*(1-2*(int(r/4)%2))
    leap = np.sin(np.pi*min(1.,v["jump"]/1.6))
    d = v["path"][i]
    along = np.where(v["left"]==hand,d,8-d)
    trail = (r%4+.26-.76*leap-along+4)%8-4
    if fork or leap>.001:
        trail = max(.16,r%4+.26-.76*leap)-d
    band = .25+.16*bite+.12*h.level
    cut = np.clip((band-abs(trail-.1))*18,0,1)
    bank = (x[i]*y[i]*v["bank"]>0)
    track = np.clip(1-trail/(.88+.38*drive),0,1)*(trail>.15)
    rgb[i] *= (1-.86*cut[:,None])
    add(rgb,c["board"], (cut+track*(.26+.37*bank))*(.72+.38*h.level)*s.hero_light,i)
    add(rgb,c["wax"],(abs(trail)<.15+.15*bite)*(.48+.64*bite)*s.hero_light,i)
    # Keep overlapping white plates below the board when they collide.
    np.minimum(rgb, .83, out=rgb)
    rgb *= min(1.,.22+3*f.energy)
