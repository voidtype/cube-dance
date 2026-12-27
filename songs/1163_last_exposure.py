"""Pale Blue Dot. Four dusty stripes of sunlight wheel about one blue LED as a probe
looks home. Synth notes close the camera sights on that fixed speck. At the first drop
the engines fire through a planet's limb, at the second a black disc cuts across twin
red arcs. Even when the shutter closes the pale blue pixel is still there.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pale Blue Dot", "artist": "The Prototypes", "bpm": 174.0, "seconds": 296}
SWATCHES = {"earth": "#5abfff", "dust": "#a54517", "sun": "#ffab42",
            "probe": "#ffddb1", "fuel": "#ff1804", "mars": "#c50a13"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    dot = int(np.argmin((x-.065)**2+(y-1)**2+(z-1)**2))
    dx,dy,dz = x-x[dot],y-y[dot],z-z[dot]
    front = z>.75
    # Map a view from the camera onto the four forward trusses. The back sees the penumbra.
    screen = np.where(front,1.,np.where(z>-.74,.41,.09)).astype(np.float32)
    glass = np.flatnonzero((y>.74)&front)
    lower = np.flatnonzero((y<-.72)|(g.post&(z>0)))
    jet = np.where(g.post, y+1, np.where(abs(z)>.74,1-abs(x),1-z))
    return dict(hero=Hero("lead",338,801), score=Score(), g=g,
                dot=dot, shield=(abs(dx)<.235)&(y>.74)&front, dx=dx, dy=dy, dz=dz,
                screen=screen, glass=glass, scale=abs(dx[glass]),
                lower=lower, jet=jet[lower], side=x[lower]>0,
                flow=15*jet[lower]+4*g.lane[lower].astype(np.float32),
                scan=x+.54*y+.26*z, bits=g.grain>.47, t=0., swing=0.,
                target=.55, focus=.55, note=5., kick=5., snap=5., left=True,
                polarity=1, anchor=0, pressure=0., second=False)


def stripe(d,width):
    return np.clip((width-np.abs(d))*32+.5,0.,1.)


def add(rgb,tone,amount):
    for k in range(3):
        rgb[:,k] += tone[k]*amount


def render(f,rgb):
    d,c = f.state,f.colour
    if f.discontinuity:
        d.update(hero=Hero("lead",338,801), t=0., swing=0., target=.55, focus=.55,
                 note=5., kick=5., snap=5., left=True, polarity=1, anchor=0,
                 pressure=0., second=False)
    h,g = d["hero"],d["g"]
    s = d["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        d["anchor"] = e.beats
        # Recover the second exposure if the DJ cued straight into the later build.
        elapsed = getattr(f.track, "elapsed", None)
        d["second"] = s.drops>=2 or bool(elapsed is not None and any(
            q.kind=="chorus" and q.end < elapsed-8*s.span
            for q in (getattr(f.track,"phrases",()) or ())))
    if e.kick or s.drop:
        d["left"] = not d["left"]
        d["kick"] = 0.
    else:
        d["kick"] += dt
    if e.snap:
        d["polarity"] *= -1
        d["snap"] = 0.
    else:
        d["snap"] += dt
    d["note"] += dt
    if h.note:
        d["target"] = .66-.31*h.pitch
        d["note"] = 0.
    d["focus"] += (d["target"]-d["focus"])*(1-np.exp(-dt/.12))
    d["pressure"] += (e.rumble-d["pressure"])*(1-np.exp(-dt/.28))
    bass = float(d["pressure"])
    blast = min(1.,max(0.,(12-s.since)/3))
    drive = max(blast,s.drive)
    block = (e.beats-d["anchor"])//8 % 4
    scene = s.scene%4
    double = d["second"]
    d["t"] += dt
    d["swing"] += dt*(.12+.32*drive+.23*bass)
    t,w = d["t"],d["swing"]
    x,y,z = g.x,g.y,g.z
    alive = min(1.,3.6*f.energy)
    exposure = max(.09,min(1.,s.togo/8)) if s.since>16 else 1.
    gain = alive*exposure*(.75+.25*blast)
    # Stray sunlight on the lens. The innermost ray always goes through Earth.
    angle = .71+.47*np.sin(.37*w)+.12*np.sin(t*.52)
    angle = np.pi-angle if scene in (1,3) else angle
    p = d["dx"]*np.cos(angle)+d["dy"]*np.sin(angle)+.42*d["dz"]
    spacing = .48+.097*np.sin(.51*w)
    narrow = .05+.012*drive+.018*blast
    rays = stripe(p,narrow)+.64*stripe(p-spacing,.059)+.83*stripe(p+spacing,.067)+stripe(p+2*spacing,narrow)
    chroma = stripe(p-.082,.018)+stripe(p+spacing-.116,.026)
    screen = d["screen"]
    add(rgb,c["dust"],rays*screen*(.84-.29*drive))
    add(rgb,c["sun"],chroma*screen*(.49+.3*e.air))
    # A planet rolls through the field. The bass moves its bright limb and the shadow behind.
    if drive>.05 or s.storm>.1:
        phase = w*(.61 if block<2 else .87)
        cx = (.79 if scene%2 else -.79)*np.cos(phase)
        cy = -.78+.48*np.sin(phase*.5)
        if double:
            cx,cy = cy,-cx
        radius = .68+.48*bass+.22*blast
        limb = np.sqrt((x-cx)**2+(y-cy)**2+.23*d["dz"]**2)-radius
        if double:
            rgb *= (1-.94*np.clip(-limb*18,0,1))[:,None]
        crust = stripe(limb-.055,.145+.08*drive+.063*blast)
        rim = stripe(limb+.096,.053+.029*blast)
        if double or scene==2:
            rim += .79*stripe(limb-.48,.074)
        glow = screen*drive
        add(rgb,c["mars"],crust*glow*(.55+.59*bass))
        add(rgb,c["sun"],rim*glow*(.63+.36*bass))
    # Alternating rocket bells. The exhaust splits up the posts and away along the floor.
    k = d["kick"]
    if k<1.55:
        j = d["jet"]
        banks = np.where(d["side"]==d["left"],1.,.19+.56*blast)
        if block==3:
            banks = np.maximum(banks,.77)
        start = k*1.76
        offset = j-start
        plume = stripe(offset,.32+.09*blast)
        ribs = .55+.45*np.cos(d["flow"]-k*11)
        exhaust = plume*banks*(.29+.74*drive)
        idx = d["lower"]
        hot = stripe(offset-.29,.092)*exhaust
        for i in range(3):
            rgb[idx,i] += c["fuel"][i]*exhaust*(.47+.53*ribs)+c["sun"][i]*hot
    # A crack of interference cuts out one half of the image and leaves a moving fringe.
    a = d["snap"]
    if a<1.2:
        scan = d["polarity"]*d["scan"]+1.54-2.96*a
        notch = stripe(scan,.22)
        rgb *= (1-.86*notch*drive)[:,None]
        snow = stripe(scan+.42,.175)*(.14+.86*d["bits"])
        add(rgb,c["probe"],snow*screen*(.26+.47*drive))
        add(rgb,c["fuel"],stripe(scan+.18,.043)*screen*(.51+.44*drive))
    if blast:
        # The ignition runs from the telescope down to the engines.
        fire = (1-y)+.48*(1-z)+.31*x
        if double:
            fire = 1-x+.27*y+.39*(1-z)
        launch = stripe(fire-(s.since%2)*1.62,.237)
        add(rgb,c["fuel"],launch*blast*screen)
    rgb *= s.light*gain*(1-.21*h.level)
    # The rangefinder brackets frame just one emitter. They never pass through it.
    age = d["note"]
    peak = max(h.level,np.exp(-age/.36))
    reach = d["focus"]+.13*np.exp(-age/.21)
    I,r = d["glass"],d["scale"]
    bars = stripe(r-reach,.067+.063*peak)
    ticks = stripe(r-reach-.225,.025)
    sight = (bars+.6*ticks)*s.hero_light*alive*(.25+.75*exposure)*(.33+.87*peak)
    for i in range(3):
        rgb[I,i] += c["probe"][i]*sight
    rgb[d["shield"]] = 0.
    rgb[d["dot"]] = c["earth"]
