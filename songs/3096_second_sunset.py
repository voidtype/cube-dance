"""Catch a sunset twice. The last apricot strip narrows on the beach and a
runner, a black cut in a gold window, takes the lighthouse stairs a syllable
at a time. Kicks part the surf and snares send spray up the glass.
On the roof the sun comes back in one piece. The rotating lantern cuts it
into beams, then two half suns trade places in the glass and the water."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Golden Hour", "artist": "Mitekiss;Charlotte X;Subten", "bpm": 174.0, "seconds": 201}
SWATCHES = {"apricot": "#ff5410", "honey": "#ffac19", "sun": "#fff4b6",
            "heather": "#733aff", "sea": "#2236bf", "foam": "#86baff"}
KNOBS = {"stride": Knob(1, .5, 2), "beam": Knob(1, .45, 1.55)}
PADS = {"leap": Pad("fire", "sun"), "lantern": Pad("hold", "honey")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    post = np.flatnonzero(cube.posts)
    depth = np.abs(z) < np.abs(x)
    bank = np.where(depth, z, x)
    rim = np.where(depth, np.sign(x)*(2-z), np.where(z>0,x,4-x))
    def shore(top):
        j = np.flatnonzero(cube.rails & ((y>0)==top))
        return j, rim[j], bank[j], (z[j]>.78), depth[j]
    trim = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice", 300, 880), score=Score(), sea=shore(False), sky=shore(True),
                stair=(post, y[post], x[post]>0, z[post]>0, np.sign(x[post]*z[post])),
                trim=(trim, x[trim]>0, y[trim]>0, z[trim]>0, cube.diagonals[trim]),
                step=0., clock=0., kick=9., spray=9., side=False, glint=9., beacon=0., start=0)


def lay(rgb, j, col, w):
    idx = np.flatnonzero(w>.006)
    rgb[j[idx]] += w[idx,None]*col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,880), clock=0., kick=9., spray=9., glint=9., step=0., start=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, beacon=0.)
    count = e.beats-v["start"]
    scene = (s.scene + max(0,s.drops-1))%4
    flare = max(0., min(1., (10-s.since)/2))
    go = max(flare, s.drive)
    t = v["clock"] = v["clock"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["spray"] = 0. if e.snap else v["spray"]+b
    if e.snap:
        v["side"] = not v["side"]
    leap = f.pad["leap"].pressed
    if h.note or leap:
        v["step"] += (3 if leap else 1)*f.knob["stride"]
        v["glint"] = 0.
    else:
        v["glint"] += b
    voice = max(np.exp(-v["glint"]/.56), .72*h.level)
    low = min(1., e.rumble)
    lift = max(0.,1-s.togo/32)
    dusk = (1-min(1.,t/32)) if not s.drops else min(1.,s.calm/8)
    roof = max(flare, float(f.pad["lantern"].held), s.storm if s.drops and s.calm<4 else 0.)
    v["beacon"] += b*(.22+.62*go)*(-1 if count//16%2 else 1)
    sun = v["beacon"]
    split = scene in (1,3) or s.drops%2==0 and s.drops>0

    # The beach. Break the reflected image into strips running toward the crowd.
    j, r, d, front, side = v["sea"]
    tide = np.abs(d+.08*np.sin(t*.56))
    width = .09+.58*dusk+.19*low
    ripples = np.cos(18*d+2.1*t+np.sin(5*r-t*.53))>.54
    lay(rgb,j,c["apricot"], (tide<width)*(~side)*(.18+.58*front)*(front | (dusk>.5))*(1-.45*roof))
    lay(rgb,j,c["honey"], (tide<.65*width)*front*(.36+.46*voice))
    lay(rgb,j,c["heather"], ripples*((side & (r<2.4)) | (front & (tide>width+.09)))*(.24+.52*low+.18*roof))
    k = v["kick"]
    if k<1.3:
        wake = np.abs(tide-(.08+.86*k))
        lay(rgb,j,c["foam"], (wake<.16)*(.23+.55*go)*(side | front)*min(1.,(1.3-k)*2))
    if roof and split:
        lay(rgb,j,c["honey"], (np.abs(d+.52*np.sin(sun))<.38)*front*roof)

    # The lantern. A wide unbroken slit first, then the shutters turn.
    j, r, d, front, side = v["sky"]
    ray = np.abs((r-sun+2)%4-2)
    aim = np.abs(np.abs(d) - .54-.13*np.sin(t)) if split else np.abs(d-.36*np.sin(sun))
    broad = max(.0,1-s.since/5)
    disc = aim < (.22+.19*voice+.23*roof+.66*broad)*f.knob["beam"]
    lay(rgb,j,c["apricot"], (ray<.26+.32*roof)*(.22+.54*go)*(.12+.88*roof))
    lay(rgb,j,c["honey"], front*disc*roof)
    lay(rgb,j,c["sun"], front*(aim<.10+.23*broad)*roof*(.46+.43*voice))
    if v["spray"]<1.1:
        lash = np.abs(np.abs(r)-(.8+1.95*v["spray"]))
        lay(rgb,j,c["foam"], (lash<.34)*(.28+.67*go)*(1-v["spray"]/1.1))

    # Blue landings wrap the four posts at different heights. A dark gap
    # between two bright jambs climbs the two nearest sets of stairs.
    j, y, right, front, turn = v["stair"]
    phase = .18*np.sin(.26*t)+.22*turn+.06*e.thump
    stairs = (y*2.65+phase + (0.2*t if scene==2 else 0))%1
    runner = (v["step"]%10)
    high = -.72+.32*(runner//2)
    high += (.74-high)*lift
    if roof>.7:
        high = .67-.26*(runner//2)
    gap = np.abs(y-high)
    active = (right == bool(int(runner)%2)) & front
    if count//8%2 or flare:
        active = front
        gap = np.where(right, gap, np.abs(y+high) if not lift else gap)
    window = active & (gap<.235+.062*voice)
    blue = (stairs< .16+.21*low)*(~window)
    lay(rgb,j,c["heather"],blue*(.40+.36*go)*(.10+.90*front))
    lay(rgb,j,c["sea"], (stairs>.88)*(y<high)*front*(~window)*(.34+.48*low))
    if v["spray"]<1.2:
        spray = np.abs(y+.85-1.68*v["spray"])
        lay(rgb,j,c["foam"], (spray<.28)*front*(right==v["side"])*(~window)*(.28+.62*go))
    if roof:
        beam = np.abs(y-(.52*turn*np.sin(sun)))<.105+.115*flare
        lay(rgb,j,c["apricot"],beam*roof*(~window)*(.46+.35*low))
    p, east, top, near, crossed = v["trim"]
    lay(rgb,p,c["sea"], (~top)*crossed*(.36+.66*low)*(.12+.88*near))
    lay(rgb,p,c["heather"], (east==v["side"])*top*near*(~crossed)*(.24+.68*e.crack)*go)
    lay(rgb,p,c["honey"], top*near*(crossed | (flare>.5))*roof*(.57+.39*voice))
    rgb *= s.light*(1-.74*lift**4)
    bright = s.hero_light*(.38+.62*voice)*(1-.45*lift**5)
    lay(rgb,j,c["honey"],window*(gap>.074)*bright)
    lay(rgb,j,c["sun"],window*(gap>.175)*bright*.75)
    rgb *= min(1.,.18+3*f.energy)
