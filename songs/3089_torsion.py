"""Resonate. A suspension bridge projected on the front truss, the rear span rocking in sympathy.
The lead strikes a porcelain insulator and sends a wave back along the cable. Bass twists the two
vermilion towers, the kick bends the yellow road markings, snares shake loose the rivets.
The roadway breaks in the middle and flies up both towers. On the next break the two halves
windmill past each other and on the last one the far carriageway comes over the top too."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Resonate", "artist": "Metrik, ShockOne", "bpm": 174.0, "seconds": 307}
SWATCHES = {"steel": "#fa2509", "oxide": "#a51108", "paint": "#ffb600",
            "wire": "#17acfa", "china": "#ccfaff"}
KNOBS = {"twist": Knob(1, 0, 1.6), "span": Knob(1, .5, 1.45)}
PADS = {"rupture": Pad("fire", "paint"), "crosswind": Pad("hold", "wire")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Measure from the centre crack along either half of the road, up the tower and back along the cable.
    axis = np.abs(cube.xyz).argmin(1)
    road = np.where(axis == 1, 2+y, np.where(y < 0, abs(x), 4-abs(x)))
    face = (axis != 2) | cube.corners
    i = np.flatnonzero(face & ((z>0) | cube.posts))
    j = np.flatnonzero(~face & (abs(y)>.92))
    return dict(score=Score(), hero=Hero("lead",365,1050), i=i, j=j, u=road[i],
                side=np.sign(x[i]), depth=np.sign(z[i]), diag=cube.diagonals[i],
                near=z[i]>0, beam=z[j], high=y[j]>0, right=x[j]>0,
                rim=(z[i]>.92) | cube.diagonals[i],
                t=0., phase=0., bass=0., hit=9., snap=9., angle=0., tear=99., start=0,
                note=9., pick=1, fret=3.5, ripple=0., pitch=.5, wind=0.)


def line(x, r):
    return np.clip((r-abs(x))*35+.5, 0, 1)


def lay(rgb, i, col, amount):
    k = np.flatnonzero(amount > .012)
    rgb[i[k]] += col*amount[k,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hit=9., snap=9., tear=99., note=9., start=0, bass=0., hero=Hero("lead",365,1050))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, phase=0., angle=0.)
    v["tear"] = 0. if s.drop or f.pad["rupture"].pressed else v["tear"]+b
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    n, age = e.beats-v["start"], v["tear"]
    act, swap = (s.scene+s.drops)%4, 1-2*(n//8%2)
    split = min(1.,max(0.,(10-age)/2))
    go, low = max(s.drive,split), v["bass"]
    v["wind"] += (float(f.pad["crosswind"].held)-v["wind"])*(1-np.exp(-b/.45))
    v["t"] += b
    v["phase"] += b*(.53+go*(.62+low*.55)+v["wind"])
    v["angle"] += b*(.26+.43*go)
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.32):
        v.update(note=0., pick=-v["pick"], fret=2.22+1.6*h.pitch, pitch=h.pitch)
    v["ripple"] += b*(.4+go)
    pre = .23+.77*min(1.,max(0.,s.togo/8))
    i, u, side, depth = v["i"],v["u"],v["side"],v["depth"]
    front = v["near"]
    weight = np.where(front, v["rim"] | (split>.5), .06+.38*split).astype(np.float32)
    kick, snap = v["hit"],v["snap"]
    # The bridge goes out of true. One half slumps as the opposite one stretches.
    swing = (.14+.43*go+.22*v["wind"])*f.knob["twist"]*np.sin(v["phase"])
    twist = swing*side*depth
    height = 1.82+twist+.49*low+.26*np.sin(v["angle"]+side*swap)
    if act == 2:
        height += .29*np.cos(v["phase"]*1.5)*depth
    leg = (u>.88) & (u<height)
    braces = np.sin(13*(u-height)+side*swap)>-.19
    steel = leg*(braces | v["diag"] | (u<1.21))
    lay(rgb,i,c["steel"],steel*weight*(.54+.42*go+.28*low))
    lay(rgb,i,c["paint"],line(u-height,.072+.092*low)*weight*(.54+.46*go))
    # The kick drives a buckle from midspan to the abutments. In the break the white
    # expansion joints are the only parts of the road left visible.
    d = u if act != 3 else abs(u-.82)
    crest = .09+min(1.6,1.9*kick)
    dash = np.cos(16*d + 2.9*twist + .8*swap) > .0
    road = (u<1.04)*dash*(.32+.44*go)*(1-split)
    shock = line(d-crest,.23+.13*go)*max(0.,1-kick/1.2)
    lay(rgb,i,c["paint"],weight*(road+shock*(.36+.85*go)))
    # Cable over the towers. A snare pulls the ends sharply apart, freeing blue rivets.
    top = 3.02-.41*twist-.41*e.crack
    tether = (u>top)*(u<3.30+.28*go)*weight
    lay(rgb,i,c["wire"],tether*(.38+.31*go+.25*h.shine))
    gap = abs(u-(3.94-1.86*snap))
    lay(rgb,i,c["china"],line(gap,.18)*weight*max(0.,1-snap/1.14)*(.3+.68*go))
    j, z = v["j"],v["beam"]
    stagger = np.where(v["right"],.0,.43) if n//16%2 else 0.
    bolts = np.cos(13*z+stagger-2*v["ripple"])>.74
    thrust = np.where(v["high"],snap,kick)
    flying = line(z-.94+thrust*2.1,.22)*np.clip(1.2-thrust,0,1)
    lay(rgb,j,c["wire"],v["high"]*(bolts*(.19+.38*e.air)+flying*.93)*go)
    lay(rgb,j,c["steel"],(~v["high"])*(bolts*(.24+.47*low)+flying)*go)
    # Broken roadway. Two massive lengths of yellow centre line flatten, hinge up,
    # then fold back down. Later the two abutments throw them in different directions.
    if split:
        p = min(1.,age/1.65)
        lift = 2.87*np.sin(p*np.pi/2)
        if age>1.65:
            lift = 1.60+1.27*np.cos((age-1.65)*np.pi/2)
        if s.drops == 2:
            lift = np.where(side*depth>0,lift,2.87-lift)
        elif s.drops >= 3:
            lift = np.where(front,lift,2.87-lift)
        g = u-lift
        chunk = line(g-.53,.55)*split
        lay(rgb,i,c["paint"],chunk*weight*(.72+.4*(np.cos(17*g)>-.1)))
        lay(rgb,i,c["china"],line(g-1.09,.105)*split*weight)
        lay(rgb,j,c["paint"],split*line(abs(z)-.67,.21)*(.6+.23*e.thump))
    rgb *= s.light*pre*(1-.22*h.shine)*(1+.24*split)
    # The porcelain pickup jumps to the new tone. Its reflection comes back after the wave
    # has hit the opposite tower. Keep the tint out of the red steel.
    pick = v["pick"]
    along = (4-u)*side
    centre = (4-v["fret"])*pick
    if n//16%2:
        centre *= -1
    delta = abs(along-centre)
    pulse = np.exp(-v["note"]/.52)
    ring = line(delta-1.95*v["note"],.15+.065*go)*max(0.,1-v["note"]/2.2)
    insulator = line(delta,(.18+.14*h.level)*f.knob["span"])
    core = line(delta,.105+.073*pulse)
    bright = max(pulse,h.level)
    lay(rgb,i,c["wire"],(ring*.92+insulator*(.59+.43*bright))*front*s.hero_light)
    lay(rgb,i,c["china"],core*front*(.54+.64*bright)*s.hero_light)
    rgb *= min(1.,.17+3.6*f.energy)
