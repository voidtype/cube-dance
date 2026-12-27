"""A paraglider from below. Each breath inflates a scallop of turquoise silk.
A rose harness skips under the rising wing, leaning opposite its bank.
The long chorus pulls it off the hill. Air streams through the cells, the
suspension lines snap taut and the wing sails overhead on successive thermals."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Believe I Can Fly", "artist": "R. Kelly", "bpm": 120.51, "seconds": 321}
SWATCHES = {"sky": "#411bc8", "silk": "#00d4c4", "lip": "#aaffef",
            "seat": "#ff3482", "cord": "#9762fe"}
KNOBS = {"span": Knob(1., .6, 1.35), "bank": Knob(1., 0., 1.7)}
PADS = {"soar": Pad("fire","lip"), "brake": Pad("hold","seat")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Unroll the front arch in metres either side of the centre cell.
    front = z>.98
    sign = np.sign(x)
    distance = np.where(cube.posts, 2.3-y, np.where(y>0,abs(x),4.6-abs(x)))
    arch = np.flatnonzero(front & ((y>0) | cube.posts))
    lines = np.flatnonzero(cube.posts & front & (abs(x)<1.1))
    ground = np.flatnonzero(front & (y<-.99) & ~cube.posts)
    sky = np.flatnonzero(cube.rails & (abs(z)<.997))
    return dict(hero=Hero("voice",285,985), score=Score(), x=x,y=y,z=z, arch=arch,
                along=(distance*sign)[arch], ribs=(((abs(y)>1.2)&~cube.posts) | ((abs(x)>1.2)&cube.posts))[arch],
                lines=lines, ground=ground, sky=sky, posts=np.flatnonzero(cube.posts),
                time=0., pitch=.48, note=9., toe=9., snap=9., air=9., wing=0., sway=0.,
                voice=0., climb=0.,  bank=0., low=0., step=1, wind=0., puffs=[])


def dab(rgb,i,tone,value):
    j = np.flatnonzero(value>.01)
    rgb[i[j]] += tone*value[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,985),time=0.,note=9.,toe=9.,snap=9.,air=9.,
                 wing=0.,sway=0.,voice=0.,climb=0.,bank=0.,low=0.,step=1,wind=0.,puffs=[])
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    v["time"] += db
    t = v["time"]
    v["note"] += db
    v["toe"] = 0. if e.kick else v["toe"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    v["air"] = 0. if s.drop or f.pad["soar"].pressed else v["air"]+db
    if e.kick:
        v["step"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.36):
        v.update(note=0.,pitch=h.pitch)
        v["puffs"] = v["puffs"][-2:]+[[0.,h.pitch]]
    opening = min(1.,max(0.,(11-v["air"])/3))
    airborne = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    fly = max(opening, s.storm if s.drops else 0., .8*airborne*s.drive)
    go = max(opening,s.drive)
    small = (1-go)*max(0.,1-s.opened/24) if not s.drops else 0.
    pull = float(f.pad["brake"].held)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.3))
    v["voice"] += (max(h.level,.71*h.shine)-v["voice"])*(1-np.exp(-db/.44))
    low,voice = v["low"],v["voice"]
    # Run, raise the wing, then reverse the banking turn every eight bars.
    act = s.scene%4
    v["wind"] += db*(.12+.24*go+.18*fly)
    wind = v["wind"]
    bank = np.sin(wind*.57) + .28*np.sin(wind*1.3)
    if act%2:
        bank *= -1
    v["bank"] += (bank-v["bank"])*(1-np.exp(-db/1.2))
    lean = v["bank"]*f.knob["bank"]*(.33+.4*go+.38*fly)
    # A slack canopy is draped down one side. The lift goes centre first.
    start = min(1.,t/28) if not s.drops else 1.
    # Fold one tip in on alternating runs, then let it fill out again.
    tuck = .5*(1-np.cos(.39*t)) if act in (1,3) else 0.
    target = (1-start)*2.16 + lean + (.5-v["pitch"])*.61 + (.68 if act==1 else -.68)*tuck
    v["sway"] += (target-v["sway"])*(1-np.exp(-db/.54))
    v["climb"] += (fly-v["climb"])*(1-np.exp(-db/.45))
    lift = v["climb"]
    spread = (.79+.59*go+.47*voice+.44*lift+.48*opening-.31*small-.45*pull)
    spread *= (.56+.44*start)*(1-.27*tuck)
    v["wing"] += (spread*f.knob["span"]-v["wing"])*(1-np.exp(-db/(.21 if opening else .78)))
    span = max(.38,v["wing"])
    i = v["arch"]
    d = abs(v["along"]-v["sway"])
    # Six double-skinned cells on either side of the central rib.
    cell = d*5.5/span
    rib = abs(cell-np.rint(cell))
    canopy = (d<span)&(rib<.37+.05*lift)
    lip = (d<span)&v["ribs"]&(rib<.29)
    power = (.39+.26*voice+.16*go+.23*opening)
    dab(rgb,i,c["silk"],canopy*power)
    dab(rgb,i,c["lip"],lip*(.13+.21*voice+.24*opening))
    dab(rgb,i,c["seat"],(abs(d-span)<.105+.12*e.crack)*(.58+.34*go))
    # The leading edge of a new breath ripples out through the cloth.
    white = np.zeros_like(d)
    for puff in v["puffs"]:
        puff[0] += db
        age,pitch = puff
        dist = abs(d-age*(1.0+pitch))
        white = np.maximum(white, (dist<.14+.11*pitch)*(d<span)*max(0.,1-age/2.3))
    v["puffs"] = [p for p in v["puffs"] if p[0]<2.3]
    # On a snare both brake lines tug. A following ripple runs up the slack.
    i = v["lines"]
    y,x = v["y"][i],v["x"][i]
    height = y+.94-.28*lean*np.sign(x)
    cord = (height>0)&(height<2.24-span+.45+np.sign(x)*v["sway"])
    dab(rgb,i,c["cord"],cord*(.25+.32*low+.22*lift))
    dab(rgb,i,c["lip"],(abs(height-2.42*v["snap"])<.24)*(.41+.44*go))
    # The pink seat swings against the wing. Feet take off one by one.
    i = v["ground"]
    x = v["x"][i]
    seat = -.63*np.tanh(v["sway"])+.19*np.sin(.52*t)
    foot = np.exp(-v["toe"]/.48)
    # Seat swings clear of the ground, following the opposite side to the high tip.
    # Unroll the floor and both uprights so it can turn a corner without jumping.
    altitude = lift*(1.52+.92*voice+.28*np.sin(.68*t))
    seat = seat*(1-lift) - altitude*np.tanh(2.8*v["bank"])
    belt = abs(x-seat)
    j = v["posts"]
    j = j[v["z"][j]>.98]
    hanging = abs(np.sign(v["x"][j])*(2.3+v["y"][j])-seat)
    dab(rgb,j,c["seat"],(hanging<.22+.23*low)*lift*.96)
    dab(rgb,j,c["lip"],(abs(hanging-.29)<.064)*lift*.8)
    dab(rgb,i,c["seat"],(belt<.16+.25*low)*(.57+.32*voice))
    dab(rgb,i,c["lip"],(abs(belt-.21-.32*foot)<.065)*(.31+.67*foot))
    dab(rgb,i,c["sky"],(abs(x-v["step"]*.92)<.16+.27*foot)*(.21+.68*go)*(1-.79*lift))
    # Air rolling up the posts. A fresh thermal catches both sides at takeoff.
    i = v["posts"]
    y = v["y"][i]
    side = np.sign(v["x"][i])
    climb = (wind+.16*side+.22*(v["z"][i]<0))%1
    if v["air"]<1.6:
        climb = v["air"]*.63
    up = y+1-2*climb
    air = (abs(up)<.17+.22*low+.23*opening)
    dab(rgb,i,c["sky"],air*(.16+.61*go+.32*opening)*np.where(v["z"][i]>0,1.,lift))
    # At takeoff the wing goes over our heads and its coloured tips stream aft.
    i = v["sky"]
    along = (1-v["z"][i])*.5
    upper = v["y"][i]>0
    reach = .13+.28*low+.31*lift+.21*side_of_bank(v["x"][i],lean)
    if v["air"]<2:
        reach = .18+.81*min(1.,v["air"])
    trail = (along<reach)&((along*5-wind)%1<.54)
    dab(rgb,i,c["silk"],upper*trail*(.24+.44*go+.27*opening))
    dab(rgb,i,c["cord"],(~upper)*(abs(along-(wind%1))<.16)*go)
    rgb *= s.light*(.25+.75*min(1.,max(0.,s.togo/8)))
    dab(rgb,v["arch"],c["lip"],white*s.hero_light*.94)
    rgb *= min(1.,.23+3*f.energy)*(.43+.57*start if not airborne else 1.)


def side_of_bank(x,lean):
    return np.sign(x)*np.tanh(lean)
