"""Everlasting Days. A honey coin from the oculus of a lapis temple travels
down a pillar, across the threshold and back to the roof. Each syllable
casts a new bright rim. The break leaves dust suspended in the light.
The drop runs through days in seconds, morning chasing evening down the
walls. The next one splits the sun in two and the two mornings collide."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Everlasting Days", "artist": "Nu:Logic/Lifford", "bpm": 174.0, "seconds": 295}
SWATCHES = {"lapis": "#126797", "tile": "#12c6ca", "honey": "#ff7604",
            "clay": "#ff4b05", "sun": "#ffefac"}
KNOBS = {"day length": Knob(1., .5, 2.), "aperture": Knob(1., .55, 1.55)}
PADS = {"dawn": Pad("fire", "sun"), "twin suns": Pad("toggle", "honey")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Four units per circuit, zero in the middle of the lintel.
    u = np.where(abs(y)>abs(x), np.where(y>0, x*.5, 2-x*.5),
                 np.where(x>0, 1-y*.5, 3+y*.5))
    rail = np.where(abs(x)<abs(z), x, z)
    return dict(hero=Hero("voice", 285, 960), score=Score(),
                front=np.flatnonzero(z>.80), u=u, x=x, y=y, z=z,
                roof=np.flatnonzero((y>.79)&(z>-.38)&(~cube.corners|cube.diagonals)), floor=np.flatnonzero((y<-.79)&(z>-.38)&(~cube.corners|~cube.diagonals)),
                post=np.flatnonzero(cube.posts), rail=rail, lace=cube.diagonals,
                dust=cube.rng.random(cube.n).astype(np.float32),
                orbit=0., time=0., start=0, note=5., kick=5., snap=5.,
                ring=5., pitch=.5, bass=0., side=1)


def paint(rgb, i, tone, power):
    j = np.flatnonzero(power>.008)
    a, b = i[j], power[j].astype(np.float32)
    for k in range(3):
        rgb[a,k] += tone[k]*b


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 285, 960), orbit=0., start=0, note=5.,
                 kick=5., snap=5., ring=5., bass=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    for name in ("note", "kick", "snap", "ring"):
        v[name] += dt
    if h.note:
        v.update(note=0., pitch=h.pitch)
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["snap"], v["side"] = 0., -v["side"]
    if s.drop or f.pad["dawn"].pressed:
        v.update(ring=0., orbit=0., start=e.beats)
    n, t = e.beats-v["start"], v["time"]
    act = s.scene%3
    sunrise = min(1., max(0., (10-v["ring"])/2))
    drive = max(s.drive, sunrise)
    v["bass"] += (min(1., e.rumble)-v["bass"])*(1-np.exp(-dt/.16))
    low = v["bass"]
    # At first the stone hardly moves in the sun. The breakbeat shortens the day.
    speed = (.038+.095*drive+.10*low*drive)
    if s.drops and s.storm>.57:
        speed = (.50, .32, .63)[act]*(.84+.32*low)
    if sunrise:
        speed = .5
    direction = -1 if (n//16+s.drops)%2 else 1
    v["orbit"] += dt*speed*direction/f.knob["day length"]
    day = v["orbit"]
    twins = f.pad["twin suns"].active or (s.drops>=2 and s.storm>.55) or n//8%4==3
    k, snap = v["kick"], v["snap"]
    # Sunken square coffers. A snare opens the skylight from the centre out.
    i = v["roof"]
    r = v["rail"][i]
    near = np.where(v["z"][i]>.7, 1., .43)
    tile = np.abs(r*3.3-np.rint(r*3.3))
    sky = np.abs(r + .14*v["side"]*np.sin(.36*t))
    hole = .14+.12*h.level+.16*sunrise
    paint(rgb,i,c["lapis"], (tile<.205)*(sky>hole)*near*(.32+.38*drive))
    paint(rgb,i,c["honey"], (abs(sky-hole)<.062)*near*(.62+.38*h.level))
    if snap<1.15:
        cut = abs(abs(r)-.08-.95*snap)
        paint(rgb,i,c["tile"], (cut<.21)*near*(.26+.74*drive)*min(1.,2.5*(1.15-snap)))
    # Bass lifts courses of stone up the columns. Bright slivers between them
    # pick out dust. An answering patch of light crosses the far wall.
    i = v["post"]
    y, x, z = v["y"][i], v["x"][i], v["z"][i]
    step = (y+1)*3.5
    face = np.where(z>0, 1., .42*sunrise)
    high = .09+.48*drive+.68*low*drive+.36*sunrise
    cut = (step%1 < .36+.13*low) & (y+1<high+.23*x*np.sin(day*3.14))
    paint(rgb,i,c["lapis"], cut*face*(.38+.55*low))
    paint(rgb,i,c["tile"], (abs(y+1-high)<.10)*drive*face)
    dust = v["dust"][i]
    mote = np.maximum(0., np.sin(33*dust+.76*t+3*y))
    paint(rgb,i,c["sun"], (dust>.90-.09*e.air)*mote**3*face*.77)
    if drive>.18:
        echo = abs((v["u"][i]+day+.5)%4-2)
        paint(rgb,i,c["clay"], (z<0)*(echo<.42)*drive*.62)
    # Kick strikes the threshold and races out to its two ends.
    i = v["floor"]
    r, z = v["rail"][i], v["z"][i]
    depth = np.where(z>.7, 1., .55)
    blocks = (abs(r*3-np.rint(r*3))<.21) & ~v["lace"][i]
    paint(rgb,i,c["lapis"], blocks*depth*(.12+.58*drive))
    if k<1.2:
        d = abs(abs(r)-min(1., k*1.26))
        power = depth*(.32+.68*drive)*min(1., (1.2-k)*3)
        paint(rgb,i,c["clay"], (d<.26)*power)
        paint(rgb,i,c["honey"], (d<.115)*power)
    # The roof and floor become successive exposures of the same sunrise.
    if sunrise:
        for i in (v["roof"],v["floor"]):
            q = v["rail"][i]
            band = abs(q-.73*np.sin(np.pi*day+v["y"][i]*1.57))
            paint(rgb,i,c["honey"], (band<.47)*sunrise*.89)
            paint(rgb,i,c["sun"], (abs(band-.5)<.06)*sunrise)
    build = max(.17, min(1., s.togo/8))
    rgb *= s.light*build*(1-.23*h.shine)
    # Project the coin round the front corners. A sung attack peels a
    # separate concentric ring off the rim, pitched by the singer.
    i = v["front"]
    u = v["u"][i]
    age = v["note"]
    radius = (.19+.062*drive+.058*h.level+.12*sunrise)*f.knob["aperture"]
    gap = abs((u-day+2)%4-2)
    if twins:
        gap = np.minimum(gap, abs((u+day+(0 if s.drops>=2 else 2))%4-2))
    light = s.hero_light*(.38+.62*build)
    paint(rgb,i,c["honey"], np.clip((radius-gap)*38,0,1)*light*(.73+.27*h.level))
    paint(rgb,i,c["sun"], (gap<radius*(.19+.22*h.level))*light*(.63+.37*h.level))
    rim = radius+.055+min(1.,age)*(.18+.36*v["pitch"])
    paint(rgb,i,c["sun"], (abs(gap-rim)<.065)*max(0.,1-age)*light)
    rgb *= min(1., .16+3.5*f.energy)
