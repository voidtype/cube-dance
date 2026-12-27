"""On & on, with a broken return gear. The escalator forks at the crowd's feet.
Apricot steps carry each sung syllable up one side and fold in under the roof.
A kick shoves the comb open, the bass spins the side rollers, a snare knocks
the top step loose. With the motor stopped the singer takes the stairs alone.
On the drop one flight tears backwards, spitting mint steps down to the floor.
Next time both run out from halfway up and the landings slam together instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "on & on - Sudley Remix", "artist": "piri/Tommy Villiers/Sudley/piri & tommy",
        "bpm": 174.0, "seconds": 272}
SWATCHES = {"tread": "#ff4609", "shoe": "#ffb325", "return": "#00efc3",
            "heel": "#fff2c9", "gear": "#007bac"}
KNOBS = {"speed": Knob(1, .35, 1.8), "tread": Knob(1, .55, 1.5)}
PADS = {"skip": Pad("fire", "shoe"), "reverse gear": Pad("toggle", "return")}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T / 1.3
    ax, ay = np.abs(x), np.abs(y)
    # A flight takes half the bottom, one post and half the top.
    # Normalise each strip to keep the treads square across the truss.
    scale = np.maximum(ax, ay)
    u = np.where(ax > ay, 2 + y/scale, np.where(y < 0, ax/scale, 4-ax/scale))
    side = np.abs(z) < .80
    face = slice(None)
    rollers = np.flatnonzero(side)
    return dict(score=Score(), hero=Hero("voice", 270, 950),
                u=u[face]*2, lane=(x>0).astype(np.int32), rear=z<0, face=~side,
                rim=(scale>.955), diag=cube.diagonals, shift=(.45*(z<0)+.10*(scale<=.955)).astype(np.float32),
                j=rollers, z=z[rollers], high=y[rollers]>0, east=x[rollers]>0,
                marks=np.zeros((2,16), np.float32), motion=np.zeros(2),
                speed=np.zeros(2), walk=0, kick=9., snap=9., start=0, low=0.,
                clutch=0., phase=0., turn=0, pitch=.4)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,950), kick=9., snap=9., walk=0, start=0,
                 clutch=0., low=0., turn=0)
        for key in ("marks","motion","speed"):
            v[key].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, clutch=1.3, kick=0., snap=0.)
        v["turn"] = s.drops
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind == "chorus" and (not k or f.track.phrases[k-1].kind != "chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n = e.beats-v["start"]
    rush = min(1., max(0., (11-s.since)/3))
    go = max(rush, s.drive)
    split = s.drops and (s.storm>.58 or rush)
    act = (s.scene + (0,1,3,1)[(v["turn"]-1)%4])%4 if split else 0
    switch = n//8%2
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.kick or f.pad["skip"].pressed:
        v["clutch"] += 1.4 if f.pad["skip"].pressed else .36*go
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    low = min(1.,v["low"])
    way = 0 if f.freeze else -1 if f.reverse ^ f.pad["reverse gear"].active else 1
    jerk = v["clutch"]*(1-np.exp(-b/.17))
    v["clutch"] -= jerk
    motor = (.25 + .35*low + .18*s.storm)*go
    if s.calm>3:
        motor = 0.
    # Which flight has the broken gear changes on the answer.
    sign = np.ones(2)
    if split:
        sign[switch] = -1
        if act == 1:
            sign[:] = 1 if not switch else -1
        elif act == 2:
            sign[:] *= -1
    v["speed"] += (motor*sign-v["speed"])*(1-np.exp(-b/.23))
    v["motion"] = (v["motion"] + way*f.knob["speed"]*(v["speed"]*b+jerk*sign))%16
    v["phase"] += way*b*(.09 + 1.55*low)*go
    u, lane, back = v["u"], v["lane"], v["rear"]
    flight = u
    if act == 1:
        flight = np.abs(u-4)
    elif act == 3:
        flight = np.where(lane, 8-u, u)
    q = flight-v["motion"].astype(np.float32)[lane]+v["shift"]
    cell = np.floor(q+.5).astype(np.int32)
    d = q-cell.astype(np.float32)
    # Stamp the actual moving tread. Leave an amber footprint on it for two beats.
    marks = v["marks"]
    marks *= np.exp(-b/(1.15 if split else 2.4))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and h.since>.1) or f.pad["skip"].pressed:
        v["walk"] += 1
        v["pitch"] = h.pitch
        foot = v["walk"]%2
        step = 1+(v["walk"]//2)%6 if s.calm>3 else 2+round(h.pitch*4)
        if act == 1:
            step = abs(step-4)
        slot = round(step-v["motion"][foot])%16
        marks[foot,slot] = 1.
    hot = marks[lane,cell & 15]*(~back)*v["face"]
    size = (.142+.022*go+.032*rush+.125*hot)*f.knob["tread"]
    tread = np.clip((size-np.abs(d))*24+.5,0,1)
    new = sign[lane]<0
    if act==1:
        new ^= u<4
    depth = np.where(back,.39 if go>.45 else .095,1.).astype(np.float32)
    weight = (.39+.23*go+.19*rush)*depth
    # The kick opens the landing comb outwards. The snare folds it back from above.
    k, snap = v["kick"], v["snap"]
    comb = (u<2.3)*(np.abs(u-2.8*min(k,.85))<.62)*(np.abs(d)>.21)
    brake = (u>4.3)*(np.abs(8-u-3.7*snap)<.84)
    landing = np.where(v["diag"],.35,1.).astype(np.float32)
    bright = (1-.35*h.shine)*weight*tread
    up = bright*~new + comb*go*max(0.,1-k)*landing
    down = bright*new + brake*go*max(0.,1-.8*snap)*landing
    if rush:
        # For the first eight beats both return rails are exposed.
        down += (~v["rim"])*(np.abs(d)>.387)*rush*.61*(~back)
    dim = s.light*(.22+.78*np.clip(s.togo/8,0,1))
    for channel in range(3):
        rgb[:,channel] = (up*c["tread"][channel]+down*c["return"][channel])*dim
    j, z = v["j"], v["z"]
    gear = z*(1.7+.55*(n//16%2))+np.where(v["east"],1.,-1.)*v["phase"]
    teeth = np.abs(gear-np.rint(gear))<(.08+.15*low)
    hit = np.where(v["high"], e.crack, e.thump)
    rgb[j] = (teeth*(.19+.61*low+.31*hit)*go*dim)[:,None]*c["gear"]
    rgb[j] += ((np.abs(z-.69+1.72*np.where(v["high"],snap,k))<.29)*go*dim)[:,None]*c["return"]
    # A punched-out dark gap around the bright shoe, with a pale heel.
    shoe = tread*hot*s.hero_light
    lit = np.flatnonzero(shoe>.01)
    rgb[lit] = rgb[lit]*(1-shoe[lit,None]) + shoe[lit,None]*(c["shoe"]+(d[lit]<-.025)[:,None]*c["heel"]*.85)
    rgb *= min(1.,.27+f.energy*3)
