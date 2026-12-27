"""The magic eye of a walnut wireless. Each breath pries the black sector apart,
a handclap makes the tube wince, and the bass moves the amber dial beneath it.
The first chorus catches the station, sharp and green. Later the one eye splits
into two vanes and organ notes send them hunting for the station again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Time of the Season (Mono Version)", "artist": "The Zombies, Odessey and Oracle",
        "bpm": 123, "seconds": 214}
SWATCHES = {"phosphor": "#28ff76", "jade": "#00ab65", "ghost": "#91ffd9",
            "dial": "#ffb548", "wood": "#903b19", "filament": "#ffdd97"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    face = np.flatnonzero(z>.79)
    theta = np.arctan2(x[face],y[face]).astype(np.float32)
    # Separate the inner and outer lip of the valve. Keep the crossed
    # corner lacing on the glass even where the housing curves away.
    edge = np.maximum(abs(x[face]),abs(y[face]))
    inner = (edge<np.median(edge))|cube.diagonals[face]
    cabinet = np.flatnonzero((z<=.79)&(z>-.81))
    grain = z[cabinet]+.14*x[cabinet]*y[cabinet]
    grain += .053*np.sin(19*grain+.8*y[cabinet])
    dial = np.flatnonzero((y<-.79)&(z>.8))
    return dict(score=Score(), singer=Hero("voice",325,970), organ=Hero("lead",740,1490),
                face=face, theta=theta, inner=inner, depth=z[face],
                glass=g.grain[face], dial=dial, scale=x[dial],
                wood=cabinet,grain=grain, right=x[cabinet]>0,
                trace=np.zeros((cube.n,3),np.float32),
                aperture=1.5, dial_pos=0., heat=0., clap=9., kick=9., breath=9., note=9., centre=0.,
                pitch=.5, drift=0., polarity=1, time=0., station=0., yaw=0.)


def light(rgb,ids,tone,gain):
    for k in range(3):
        rgb[ids,k] += tone[k]*gain


def render(f,rgb):
    p,c = f.state,f.colour
    voice,organ = p["singer"],p["organ"]
    s = p["score"].follow(f,voice)
    e,dt = s.ear,f.dt/s.span
    organ.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        p["trace"].fill(0.)
        p.update(aperture=1.5,dial_pos=0.,heat=0.,clap=9.,kick=9.,breath=9.,note=9.,centre=0.,
                 pitch=.5,drift=0.,polarity=1,time=0.,station=0.,yaw=0.)
    for key in ("clap","kick","breath","note","time"):
        p[key] += dt
    if voice.note:
        p["breath"] = 0.
        p["yaw"] = (voice.pitch-.5)*1.38
    if e.snap:
        p["clap"] = 0.
        p["polarity"] *= -1
    if e.kick or s.drop:
        p["kick"] = 0.
    if organ.note:
        p["pitch"] = organ.pitch
        p["note"] = 0.
    if s.drop:
        p["time"] = 0.
    p["heat"] += (min(1.,3.8*f.energy)-p["heat"])*(1.-np.exp(-dt/.63))
    t = p["time"]
    first = max(0.,1.-s.since/10.)
    lock = min(1.,max(0.,(9.-s.since)*.4))
    second = s.drops>=2
    drive = max(s.drive,lock)
    # A drum kick opens the glowing cathode behind the glass. The wooden
    # sides pick up a travelling reflection, with the bass note as its width.
    k = max(0.,1.-p["kick"]/.92)
    clap = max(0.,1.-p["clap"]/.48)**1.6
    air = max(0.,e.air-.53*e.voice)*(1.-clap)
    syllable = max(0.,1.-p["breath"]/.66)
    key = max(0.,1.-p["note"]/.64)
    p["station"] += (e.rumble-p["station"])*(1.-np.exp(-dt/.14))
    bass = p["station"]
    phrase = e.beats//8
    p["drift"] += dt*(.13+.3*bass)
    grain = p["grain"]
    wave = grain+.1*np.sin(p["drift"]*3+p["right"]*np.pi)
    veneer = (np.abs(wave-.21)<.17+.25*bass)&((grain%.19)<.128)
    light(rgb,p["wood"],c["wood"],veneer*(.45+.47*drive))
    reflection = np.abs(grain-(1.24*k-.51))
    light(rgb,p["wood"],c["dial"],(reflection<.21)*k*(.4+.48*drive))
    # Start the tuning vane at twelve o'clock. As the organ takes over,
    # each key pulls the aperture off centre before the spring pulls it back.
    hunt = min(1.,1.7*organ.held+.29*second)*(.45+.55*drive)
    bias = (.46 if phrase%2 else -.46)*np.sin(.39*t)
    turn = np.pi*.5 if s.scene%3==2 else 0.
    if phrase%4==3:
        turn *= -1
    want = (p["yaw"]+bias)*(1.-hunt)+hunt*(p["pitch"]-.5)*4.65+turn
    p["centre"] += (want-p["centre"])*(1.-np.exp(-dt/(.23 if key>.4 else .52)))
    centre = p["centre"]+p["polarity"]*.24*clap
    opening = 1.52-.94*drive+.65*voice.level+.52*syllable+.62*air
    opening += .39*key*hunt+.57*clap
    p["aperture"] += (opening-p["aperture"])*(1.-np.exp(-dt/.22))
    opening = p["aperture"]*(1.-.96*lock)
    twin = second and (s.scene%2==0 or phrase%2==1)
    if twin:
        opening *= .52
    a = p["theta"]-centre
    angle = np.abs((a+np.pi)%(2*np.pi)-np.pi)
    if twin:
        angle = np.minimum(angle,np.pi-angle)
    ids = p["face"]
    inside = p["inner"]
    # Slight parallax between two arcs of phosphor. A sharp bright line
    # on each cut edge survives even when the rest of the valve is dim.
    gap = angle-opening+(.94-p["depth"])*1.6+(.12+.16*k)*inside
    field = np.clip(gap*13.,0.,1.)
    speck = .85+.15*p["glass"]
    glow = (.43+.26*drive+.17*lock)*speck*(1.-.39*clap)
    rim = np.where(inside,.46+.54*k,.9)
    light(rgb,ids,c["jade"],field*glow*rim)
    # The kick sets a green ring expanding across the width of the tube.
    halo = np.abs(p["depth"]-(.82+.2*k))<.07
    light(rgb,ids,c["phosphor"],field*halo*k*(.23+.26*drive))
    if s.drops:
        light(rgb,ids,c["phosphor"],field*inside*(.15*drive+.38*first))
    if clap:
        # The fast clap pinches the middle out of the phosphor and
        # throws two small white reflections sideways against the glass.
        glint = np.abs(angle-(.61 if twin else 1.6))
        light(rgb,ids,c["ghost"],(glint<.35)*clap*(.36+.24*drive))
    # Amber tuning scale with a single sliding pointer below the valve.
    dial,x = p["dial"],p["scale"]
    dest = (.22+.53*bass)*p["polarity"] if phrase%2 else 1.34*bass-.72
    p["dial_pos"] += (dest-p["dial_pos"])*(1.-np.exp(-dt/.29))
    pointer = np.abs(x-p["dial_pos"])
    ticks = ((x+.047)%.21)<.082
    rgb[dial] *= .31+.59*lock
    light(rgb,dial,c["dial"],ticks*(.31+.52*bass)*(1.-lock))
    light(rgb,dial,c["filament"],(pointer<.108)*(.66+.46*e.thump)*(1.-lock))
    rgb *= s.light*min(1.,.26+.084*max(0.,s.togo))*(1.+.26*first)
    lips = np.abs(gap)<(.12+.10*syllable+.06*key)
    light(rgb,ids,c["ghost"],lips*(.42+.22*voice.level+.16*key)*s.hero_light)
    if twin:
        # The twin valve has an amber filament opposite the green one.
        vane = (np.cos(a)<0)&(np.abs(gap)<.17+.28*lock)
        rgb[ids[vane]] *= .25
        light(rgb,ids,c["dial"],vane*(.57+.39*lock)*s.hero_light)
    rgb *= p["heat"]
    # The tube takes time to discharge. Keep the leading edge on a new
    # station, but let the phosphor integrate fast reflections between hits.
    np.minimum(rgb,.81,out=rgb)
    trace = p["trace"]
    response = 1. if s.drop else 1.-np.exp(-dt/.235)
    trace += (rgb-trace)*response
    rgb *= .12
    rgb += trace*.88
