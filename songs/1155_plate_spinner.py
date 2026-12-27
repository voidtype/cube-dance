"""Harmonize. Apple-green plates tilt on flexing bamboo, losing speed at different rates.
The synth sends a white-gold flick across to whichever plate needs it. The canes buckle
on the kick and the rims fly off at the snare. They all catch the same spin on the drop,
then the lower four turn upside down and counter-rotate on the return.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Harmonize", "artist": "ShockOne", "bpm": 175.0, "seconds": 311}
SWATCHES = {"apple": "#87e600", "leaf": "#16ab29", "bamboo": "#e08307",
            "china": "#fff5bb", "tangerine": "#ff3703"}


def setup(cube):
    a = Place(cube)
    x, y, z = cube.xyz.T/1.3
    # Each disc can reach out from its own hub onto three beams.
    hub = a.near
    dx, dy, dz = (1-np.abs(cube.xyz/1.3)).T
    radius = np.sqrt(dx*dx+dy*dy+dz*dz)
    disc = np.flatnonzero(radius<.74)
    theta = np.arctan2((dx-dz)*.866, dy-.5*(dx+dz))
    shaft = np.flatnonzero(a.post)
    rim = np.flatnonzero((~a.post)&(z>.75))
    # Three strands of each cane take turns carrying the bend.
    lane = ((abs(x[shaft])<.9)*2+(abs(z[shaft])<.9)).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead",395,1210), disc=disc,
                hub=hub[disc], radius=radius[disc], cos=np.cos(theta[disc]), sin=np.sin(theta[disc]),
                shaft=shaft, y=y[shaft], pole=hub[shaft], strand=lane*2.0944,
                rim=rim, x=x[rim], high=y[rim]>0, diag=cube.diagonals[disc],
                start=np.arange(8)*2.4, rate=np.array([.61,.29,.39,.52,.34,.47,.57,.36]),
                spin=np.zeros(8), hot=np.zeros(8), age=4., kick=4., crack=4., time=0.,
                target=3, tick=0, bass=.1, anchor=0)


def put(rgb, where, tone, amount):
    lit = np.flatnonzero(amount>.006)
    if lit.size:
        i = where[lit]
        val = amount[lit]
        for k in range(3):
            rgb[i,k] += val*tone[k]


def render(f, rgb):
    d, c = f.state, f.colour
    if f.discontinuity:
        d.update(hero=Hero("lead",395,1210), age=4., kick=4., crack=4., time=0.,
                 target=3, tick=0, bass=.1, anchor=0)
        d["hot"].fill(0)
        d["spin"].fill(0)
    h = d["hero"]
    s = d["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    d["time"] += dt
    d["kick"] = 0. if e.kick or s.drop else d["kick"]+dt
    d["crack"] = 0. if e.snap else d["crack"]+dt
    d["bass"] += (e.rumble-d["bass"])*(1-np.exp(-dt/.25))
    if s.drop:
        d["anchor"] = e.beats
    block = (e.beats-d["anchor"])//8 % 4
    act = s.scene%3
    second = s.drops>1
    burst = min(1.,max(0.,(13-s.since)/4))
    go = max(s.drive,burst)
    bass = d["bass"]
    live = min(1.,3*f.energy)
    curtain = max(.24,min(1.,s.togo/8)) if s.since>16 else 1.
    # Each attack gives one of the four front plates a shove and restarts its free spin.
    d["age"] += dt
    d["hot"] *= np.exp(-dt/1.36)
    if h.note:
        d["age"] = 0.
        d["tick"] += 1
        d["target"] = 1+2*int(h.pitch>.44)+4*((d["tick"]+block//2)%2)
        d["hot"][d["target"]] = 1.
        if go>.55:
            d["hot"][d["target"]^1] = .57
    speed = d["rate"]*(.23+.73*go)+.53*d["hot"]
    d["spin"] += dt*speed*6.283
    loose = d["start"]+d["spin"]
    ids = np.arange(8)
    lower = (ids&2)==0
    front = (ids&1)>0
    # Catch the plates in pairs. At the second drop the floor is a ceiling too.
    if s.since<16:
        sync = np.ones(8)*min(1.,(16-s.since)/4)
    else:
        sync = np.clip((28-s.togo)/4-ids%4,0,1)*.9
    lock = (s.since if s.since<16 else -s.togo)*np.pi
    angle = loose + sync*np.arctan2(np.sin(lock-loose),np.cos(lock-loose))
    if second or act==2:
        angle = np.where(lower, -angle, angle)
    D, r, j = d["disc"], d["radius"], d["hub"]
    tilt = d["cos"]*np.cos(angle).astype(np.float32)[j]+d["sin"]*np.sin(angle).astype(np.float32)[j]
    active = np.where(front,1.,go*(.23+.22*burst))
    if s.calm>4:
        active *= np.where(lower,.04,1.)
    elif not burst:
        active *= np.where(lower==(block in (0,3)),1.,.52+.29*go)
    active = active.astype(np.float32)[j]
    flick = d["hot"].astype(np.float32)[j]
    # The projected ellipse breaks into a dark hub, a green bowl and a narrow lip.
    radius = .236+.075*go+.078*burst+.11*flick+.157*tilt
    bowl = np.clip((radius-r)*32,0,1)*np.clip((r-.077)*35,0,1)
    glaze = np.clip(1.4-abs(radius-r)*23,0,1)
    # A missing wedge spins across the X lacing so the discs read even edge on.
    spoke = np.clip((tilt+.32)*9,0,1)
    put(rgb,D,c["apple"],bowl*spoke*active*(.43+.21*tilt+.19*burst+.16*flick))
    put(rgb,D,c["bamboo"],glaze*active*(.66+.26*go))
    put(rgb,D,c["china"],glaze*active*(.87*burst+.48*flick))
    # The snare launches a second, widening rim from the foremost pair.
    a = d["crack"]
    if a<1.04:
        ring = np.clip((.126-abs(r-.12-.77*a))*32,0,1)
        bank = ((j&2)>0)==((block<2) != (act==1))
        put(rgb,D,c["tangerine"],ring*active*bank*(.43+.74*go))
    # Bass bends the canes. The brightest strand changes part way up, like a crook.
    P, y, pole = d["shaft"], d["y"], d["pole"]
    arch = .5*(1+np.cos(y*4.2+angle.astype(np.float32)[pole]+d["strand"]))
    reach = .15+.47*bass+.17*burst
    bend = np.clip((reach-abs(y+.17*np.sin(d["time"]*np.pi/2)))*19,0,1)
    near = np.where(pole%2,1.,.24*go+.18*burst)
    put(rgb,P,c["leaf"],(arch>.49)*bend*near*(.6+.68*bass)*(.5+.5*go))
    k = d["kick"]
    if k<1.1:
        pos = .8-1.86*k
        offset = y-pos if block%2==0 else abs(y)-abs(pos)
        buckle = np.clip((.24-abs(offset))*17,0,1)
        put(rgb,P,c["tangerine"],buckle*near*(.42+.61*go))
    if burst:
        put(rgb,D,c["china"],d["diag"]*active*spoke*.62*burst)
    rgb *= s.light*curtain*live*(.81+.19*burst)*(1-.21*h.level)
    # A runner darts under the chosen plate, china trails behind the leading hand.
    hand = d["target"]
    x = d["x"]*(1 if hand&4 else -1)
    age = d["age"]
    gap = min(.95, -1.+age*4.35)-x
    beam = d["high"]==bool(hand&2)
    spark = max(np.exp(-age/.61),h.level)
    streak = np.clip((.23-abs(gap))*24,0,1)+.48*np.clip((.63-abs(gap-.36))*6,0,1)
    hero = live*s.hero_light*curtain
    put(rgb,d["rim"],c["china"],beam*streak*hero*(.29+spark))
    put(rgb,D,c["china"],(j==hand)*np.clip((radius+.09-r)*24,0,1)*hero*(.13+.9*spark))
