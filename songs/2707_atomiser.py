"""Sex Sells. A cut-glass bottle on the front left foot, a raspberry bulb at
the other end of a gold hose. Each stab turns a facet into the light. The snare
squeezes the bulb and the spray hangs over the crowd. On the drop the last
thimble of gold atomises. The next bottle sprays from both necks at once."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "01 Sex Sells", "artist": "", "bpm": 172.0, "seconds": 248}
SWATCHES = {"velvet":"#b3084d", "glass":"#ac52ff", "bulb":"#ff0e60",
            "gold":"#ff9004", "peach":"#ffad78", "glint":"#fff0d3"}
KNOBS = {"cut":Knob(1.,.55,1.75), "mist":Knob(1.,.4,1.7)}
PADS = {"puff":Pad("fire","peach"), "twin":Pad("toggle","glass")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    front = z>.76
    # The bottle extends down the post and turns along the two feet.
    foot = (y<-.76) & ((x<.14)&front | (x<-.76)&(z>-.24))
    bottle = (front & (x<-.76) & (y<.86)) | foot
    bulb = (x>.74)&front&(y>-.75)
    left = np.hypot(x+.91,y-.92) + .73*(1-z)
    right = np.hypot(x-.91,y-.92) + .73*(1-z)
    return dict(score=Score(), hero=Hero("stab",285,1660), t=0., angle=0., turn=0.,
                x=x, y=y, left=left, right=right, grain=a.grain,
                lane=a.lane.astype(np.float32), bottle=bottle, bulb=bulb,
                facets=(y-.64*np.maximum(0.,x+.78)+.49*z).astype(np.float32),
                hem=np.where(abs(x)<abs(z),x,z), low=(y<-.79)&~foot,
                hose=front&(y>.76)&(abs(x)<.76), cap=(left<.32),
                sparkle=(a.grain*24).astype(np.float32), far=np.where(front,1.,.48).astype(np.float32),
                shade=np.flatnonzero(cube.corners & ~cube.diagonals), press=9., kick=9., hit=9., puffs=[], burst=99.,
                loud=0., armed=True, peak=.001, count=0, origin=0, note=0, filled=1.)


def add(rgb, tone, light):
    for k in range(3):
        rgb[:,k] += tone[k]*light


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0., puffs=[], press=9., kick=9., burst=99., loud=0., armed=True,
                 peak=.001, count=0, origin=0, hit=9., filled=1., hero=Hero("stab",285,1660))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y = v["x"],v["y"]
    v["t"] += b
    t = v["t"]
    # With no phrase grid, wait for sustained pressure in the bulb.
    # Use hysteresis to ignore short accents. Leave the bottle time to refill between eruptions.
    w = f.audio.wave
    loud = float(np.sqrt(np.mean(w*w))) if w is not None and len(w) else f.energy*.16
    v["loud"] = float(np.sqrt(v["loud"]**2*np.exp(-b/1.85)+loud**2*(1-np.exp(-b/1.85))))
    if v["loud"]<.33:
        v["armed"] = True
    v["peak"] = max(v["peak"]*np.exp(-b/160),v["loud"])
    surge = v["armed"] and v["loud"]>(.37 if v["count"] else .398) and t>3
    burst = s.drop or (not (f.track and f.track.phrase) and surge and v["burst"]>36)
    if burst:
        v.update(burst=0.,armed=False,count=v["count"]+1,origin=e.beats,filled=0.)
    v["burst"] += b
    age = v["burst"]
    storm = min(1.,max(0.,(13-age)/4))
    force = max(0.,min(1.,(v["loud"]-.16)*3.16))
    go = max(storm, s.drive*(.29+.71*force),.76*force)
    if age>24 and (s.calm>3 or v["loud"]<.69*v["peak"]):
        v["filled"] = min(1.,v["filled"]+b*.28)
    n = e.beats-v["origin"]
    scene = n//32%3
    twin = f.pad["twin"].active or (v["count"]>=2 and storm>0) or (scene==2 and go>.64)
    squeeze = e.snap or f.pad["puff"].pressed or burst
    v["press"] = 0. if squeeze else v["press"]+b
    v["kick"] = 0. if e.kick or burst else v["kick"]+b
    v["hit"] += b
    if h.note:
        v["turn"] += (-1 if n//8%2 else 1)*(.16+.13*h.pitch)
        v["hit"],v["note"] = 0.,(v["note"]+2)%5
    v["angle"] += float((v["turn"]-v["angle"])*(1-np.exp(-b/.11)))
    phase = v["angle"]+.037*t
    # A prismatic shoulder and foot. Different faces of the truss take
    # turns catching the key light. One cut goes white for each chord.
    fold = v["facets"]*f.knob["cut"]*(1.7 if scene==1 else 1.28) + .31*v["lane"] + phase
    d = abs(fold-np.rint(fold))
    cut = v["bottle"] & (d<.18+.07*e.rumble)
    add(rgb,c["glass"],cut*(.56+.38*go)*(1-.64*storm))
    add(rgb,c["glint"],v["bottle"]*(d<.045)*(.38+.36*h.level))
    add(rgb,c["gold"],v["bottle"]*(y<-.69)*(v["facets"]> -1.07)*v["filled"]*.85)
    add(rgb,c["gold"],v["cap"]*(.56+.34*h.level))
    # The hose, rubber bulb and tassels. Compression flattens the bulb
    # and flings the fringes down the right post on the backbeat.
    p = v["press"]
    shut = max(float(np.exp(-p/.37)),min(1.,max(0.,3-age)))
    belly = .48+.17*e.rumble
    g = abs(y-.36-.17*shut)
    rim = belly*(1-.79*shut)
    add(rgb,c["bulb"], v["bulb"]*(g<rim)*(.56+.44*go))
    add(rgb,c["peach"],v["bulb"]*(abs(g-rim)<.067)*(.43+.56*shut))
    fringe = y+.41+shut*.31+.37*v["lane"]+.11*np.sin(t*1.8+8*v["lane"])
    add(rgb,c["velvet"],v["bulb"]*(abs(fringe)<.19)*(.63+go*.4))
    add(rgb,c["gold"],v["hose"]*(v["lane"]<.29)*.55)
    add(rgb,c["bulb"],v["hose"]*(abs(x-(.86-p*2.32))<.32)*.93)
    # Bass swirls the reflection in the plinth. The kick knocks a bright
    # bevel out from the foot, with its direction reversed every four bars.
    u = v["hem"]*(1 if n//16%2 else -1)
    base = v["low"]*v["far"]
    add(rgb,c["velvet"],base*(np.cos(7*u+phase*5)>.63-.64*e.rumble)*(.38+.62*go))
    add(rgb,c["gold"],base*(abs(u+.94-2.4*v["kick"])<.30)*go)
    # Refract the moving bevel up the front of the bottle. Bass widens
    # the reflection, leaving the glass behind it almost black.
    k = v["kick"]
    refraction = abs(y+.76-k*1.64)
    add(rgb,c["gold"],v["bottle"]*(refraction<.11+.19*e.rumble)*max(0.,1.12-k)*go)
    # A cone breaks up into droplets, widening then hanging in the air.
    if squeeze:
        v["puffs"] = v["puffs"][-2:]+[[0.,1. if f.pad["puff"].pressed else .38+.62*go]]
    mist = np.zeros_like(y)
    reach = np.minimum(v["left"],v["right"]) if twin else v["left"]
    for q in v["puffs"]:
        a = q[0]
        q[0] += b
        r = float(3.5*(1-np.exp(-a*.89)))
        width = (.11+.072*r)*f.knob["mist"]
        spray = (abs(reach-r+.26*v["lane"])<width)&(v["grain"]>.42+.115*r)
        np.maximum(mist,spray*(q[1]*max(0.,1-a/3.1)),out=mist)
    v["puffs"] = [q for q in v["puffs"] if q[0]<3.1]
    add(rgb,c["peach"],mist*v["far"])
    if storm>0:
        # The gold comes out in a great cloud with a shifting hollow centre.
        cloud = np.sin(3.7*reach-2.5*age+v["lane"]*3.4)
        flash = v["grain"]>.76-.23*cloud*f.knob["mist"]
        add(rgb,c["gold"],flash*storm*v["far"]*.97)
        add(rgb,c["glint"],(cloud>.3)*(np.sin(v["sparkle"]+age*4)>.8)*storm*v["far"]*.78)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    facet = abs(v["facets"]-(-.63+.30*v["note"]))
    add(rgb,c["glint"],v["bottle"]*(facet<.19)*max(np.exp(-v["hit"]/.4),.64*h.level)*s.hero_light)
    rgb[v["shade"]] *= .075
    rgb *= (.38+.62*max(force,storm))
    rgb *= (.19+.81*min(1.,f.energy*3))
