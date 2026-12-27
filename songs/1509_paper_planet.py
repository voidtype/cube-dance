"""Build A Better World. Long sea-blue and leaf-green gores unfold from the floor.
A voice draws a pearl seam through the loose paper, pauses, and starts a new one.
The last tip touches the roof at the drop and the globe lights from within and
turns. The world comes apart again in the break and returns on a tilted axis,
with a second, rose-coloured twilight moving over it from the other pole."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Build A Better World - Hugh Hardie Remix", "artist": "London Elektricity, Emer Dineen, Hugh Hardie", "bpm": 174.0, "seconds": 292}
SWATCHES = {"sea": "#0079f9", "leaf": "#78ee29", "deep": "#0022ad", "lagoon": "#00e5c9",
            "pearl": "#fffadb", "dawn": "#ff698d"}


def setup(cube):
    g = Place(cube)
    # Project the truss onto a sphere. Each chord cuts a slightly different
    # path through the atlas, so the gores have real thickness at the seams.
    p = cube.xyz / np.linalg.norm(cube.xyz, axis=1)[:,None]
    x,y,z = p.T.astype(np.float32)
    near = np.flatnonzero(cube.xyz[:,2] > .99)
    dist = np.hypot(cube.xyz[:,0],cube.xyz[:,2])
    sheet = np.flatnonzero((~g.corner & ((z>-.58) | g.post)) | (cube.diagonals & (z>0)) | (cube.xyz[:,2]>1.28))
    reach = np.flatnonzero((cube.xyz[:,1]<-.99) & (z>-.5) & (~g.corner | cube.diagonals))
    cap = np.flatnonzero((cube.xyz[:,1]>.99) & (z>-.5) & (~g.corner | cube.diagonals))
    return dict(score=Score(), voice=Hero("voice", 275, 800), 
                x=x[sheet], y=y[sheet], z=z[sheet], sheet=sheet, front=near, nx=x[near], ny=y[near],
                face=np.clip(.32+.8*z[sheet], .22, 1.), brush_x=x[cap], brush_z=z[cap],
                low=reach, high=cap,
                dist=dist, t=0., spin=0., roll=.14, kick=9., snap=9., power=0.,
                turns=0, lifts=np.array([.32,.06,.06,.06,.06,.06,.06,.32],np.float32),
                seams=[], notes=0, second=False, rise=0.)


def put(rgb, tone, a, where=None):
    sel = np.flatnonzero(a > .007)
    ix = sel if where is None else where[sel]
    weight = a[sel].astype(np.float32)
    for i in range(3):
        rgb[ix,i] += tone[i] * weight


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    bass = min(1., 1.16*f.audio.bass)
    if f.discontinuity:
        st.update(t=0., spin=0., roll=.14, kick=9., snap=9., power=0., turns=0,
                  seams=[], notes=0, second=False, rise=0.)
        st["lifts"][:] = .16
    st["t"] += dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if s.drop:
        st.update(kick=0., snap=0., spin=0., rise=1.)
        st["second"] = s.drops >= 2 or bool(f.track and f.track.phrase and any(
            p.kind == "chorus" and p.end < f.track.phrase.time for p in getattr(f.track,"phrases",())))
    if h.note:
        st["notes"] += 1
        side = 1 if st["notes"]%2 else -1
        arc = st["ny"] + np.float32(side*(.14+.42*h.pitch))*st["nx"] + .12*st["nx"]**2
        st["seams"] = st["seams"][-2:] + [[0., float(h.pitch), side, arc]]
    live = min(1., 3.5*f.energy)
    day = np.clip((12-s.since)/4, 0, 1)
    drive = max(day, s.drive)
    second = st["second"]
    time = st["t"]
    count = int(s.since+.07) if s.drops else e.beats
    flip = (count//8) % 2
    season = s.scene % 4
    st["power"] += (.62*e.rumble + .38*bass - st["power"])*(1-np.exp(-dt/.25))
    power = float(st["power"])
    # Eight gores. Alternate the two front tips first, then their neighbours.
    # A little curl stays on the loose ends until the last syllable is sung.
    if e.beat or h.note:
        st["turns"] += int(e.beat) + int(h.note)
    closed = s.drops and (s.calm < 5 or day > 0)
    st["rise"] += (float(bool(closed)) - st["rise"])*(1-np.exp(-dt/2.5))
    globe = float(st["rise"])
    order = np.array([0,2,4,6,7,5,3,1])
    goal = np.clip(.16 + (st["turns"] / 6 - order)*.23, .12, .83)
    if s.calm > 5:
        goal = .18 + .52*(.5+.5*np.sin(.38*time - order*1.38))
    goal = goal + .11*np.sin(.69*time+.83*order) + .12*h.level
    if s.drops:
        goal = np.where(order < 2, .7+.2*h.level, np.minimum(goal,.52))
    goal = goal*(1-globe) + globe*1.14
    st["lifts"] += (goal - st["lifts"])*(1-np.exp(-dt/(.12 if day else 1.6)))
    # Roll the axis in the picture plane. Yaw carries the printed surface past
    # the crowd. Each eight bars changes the inclination, rate and prevailing wind.
    tilt = ((-.52,.11,-.36,.43) if second else (.10,.43,-.14,.30))[season]
    tilt = tilt*globe + .16*np.sin(time*.20)*(1-globe)
    st["roll"] += (tilt-st["roll"])*(1-np.exp(-dt/2.1))
    st["spin"] += dt * (1 if not second else -1) * globe * (.072+.058*power+.036*flip+.052*day)
    x,y,z = st["x"],st["y"],st["z"]
    a,b = np.float32(np.cos(st["roll"])), np.float32(np.sin(st["roll"]))
    lat = y*a + x*b
    lon = np.arctan2(x*a-y*b, z) - np.float32(st["spin"])
    u = lon * (4/np.pi) + .21*np.sin(lat*4.1 + .24*time) + .10*power
    panel = np.floor(u)
    gap = abs(u-panel-.5)
    length = st["lifts"][panel.astype(np.int32) & 7]
    progress = .5 + .59*lat
    tip = length-progress
    # The pointed strips of paper meet over black space. The narrow glint on
    # their leading edge is the light inside, first seen through the paste.
    width = (.32-.23*lat**2) * np.clip(.28 + 5*tip,0,1)
    width += np.float32(.035*power - .036*globe + .008*day)
    mask = np.clip(18*(width-gap),0,1) * np.clip(tip*23,0,1)
    land = np.sin(3*lon+4*lat)+.58*np.cos(7*lat-2*lon)+.34*np.sin(10*lon+lat)
    coast = np.clip(land*5-.64,0,1)
    face, sheet = st["face"], st["sheet"]
    sun = np.float32(.53+.22*drive+.29*day) * face
    fill = mask*sun
    edge = np.clip(1-abs(gap-width+.047)*16,0,1) * (tip>0)
    shine = edge*sun*(.65+.42*globe)
    tip_light = np.clip(1-abs(tip-.04)*14,0,1) * (gap < .235)*face
    # Bass bows the equator, carrying lagoon light through the open seams.
    equator = lat - .15*np.sin(2*lon+.6*time)
    tide = np.clip((.035+.19*power-abs(equator))*19,0,1) * face
    water = tide * np.float32(drive*(.36+.65*bass))
    if second:
        shine += np.clip(1-abs(equator+.39)*11,0,1)*sun*globe
    # Combine the layers before scattering the finished atlas to the strips.
    coast_colour = c["leaf"] - c["sea"]
    rim_colour = c["dawn" if second else "lagoon"]
    for j in range(3):
        rgb[sheet,j] = (fill*(c["sea"][j] + coast_colour[j]*coast) + shine*rim_colour[j]
                        + c["lagoon"][j]*water + c["pearl"][j]*tip_light)
    # A kick sends a circular ripple through the flat sheets and lifts both
    # edges of the next gore. The snare sweeps the glue brush across the roof.
    k = min(1., st["kick"]/.92)
    sn = min(1., st["snap"]/.74)
    floor, roof = st["low"], st["high"]
    wave = abs(st["dist"][floor] - (1.02+.85*k))
    put(rgb, c["deep"], (wave < .23)*(.42+.58*drive)*(1-k**2), floor)
    put(rgb, c["leaf"], (wave < .11)*(1-k)*drive, floor)
    brush = abs(st["brush_x"]*(1 if flip else -1)+.19*st["brush_z"] + .87 - 1.8*sn)
    put(rgb, c["lagoon" if second else "pearl"], (brush < .32)*(1-sn**2)*drive*.83, roof)
    build = .29+.71*min(1., s.togo/8)
    rgb *= s.light * build * (1-.32*h.shine) * (.85+.17*drive+.36*day)
    # Each vocal attack draws a bowed, pearly seam on the front. The pole
    # alternates, the final latitude comes from the singer and the stitch holds.
    for stitch in st["seams"]:
        stitch[0] += dt
        age, pitch, side, v = stitch
        tail = np.exp(-age/.95)
        strength = max(tail,h.level) if stitch is st["seams"][-1] else tail*.44
        if strength < .03:
            continue
        sweep = (1-min(1.,age/1.12))**2
        delta = abs(v - side*(.98*sweep + (.88*pitch-.38)*(1-sweep)))
        light = float(strength*s.hero_light*(.63+.37*build))
        put(rgb, c["dawn" if second else "lagoon"], np.clip(2-delta*10,0,1)*light,st["front"])
        put(rgb, c["pearl"], np.clip(1.65-delta*19,0,1)*light*1.17,st["front"])
    rgb *= live
