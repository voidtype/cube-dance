"""Goin' Down. A spiral fairground slide painted red with a cream lip.
The riff shunts a mustard mat down one landing at a time, clouts the
buffers and lights a staircase back up inside the dark tower. The snare
flips the striped awning over. At the break the stairs empty, then the
whole screw spins underneath the riders and they hover above the ground."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Goin' Down", "artist": "The Mystery Lights", "bpm": 121.47, "seconds": 157}
SWATCHES = {"paint":"#ff1904", "lip":"#fff2cf", "mat":"#ffc500", "lamp":"#ff7400", "iron":"#891000"}
KNOBS = {"pitch":Knob(1.,.74,1.35), "motor":Knob(1.,.25,2.)}
PADS = {"ride":Pad("fire","mat"), "reverse":Pad("toggle","paint")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    r = np.maximum(abs(x),abs(z))
    a,d = x/r,z/r
    # Four equal faces, with the middle of the entrance over the crowd.
    ring = np.where(d>=abs(a),a,np.where(a>=abs(d),2-d,np.where(d<=-abs(a),4-a,6+d)))/8
    post = np.flatnonzero(cube.posts)
    rails = np.flatnonzero(cube.rails)
    corner = np.flatnonzero(cube.corners)
    return dict(hero=Hero("lead",645,1340), score=Score(), post=post, rail=rails, corner=corner,
                angle=ring[post], height=(1-y[post])/2, side=np.sign(x[post]), near=z[post]>0,
                inner=r[post]<.96, top=y[rails]>0, around=ring[rails], front=z[rails]>.8,
                below=y[corner]<0, crowd=z[corner]>0, right=x[corner]>0, cross=cube.diagonals[corner],
                clock=0., step=0, roll=0., motor=0., strike=9., slap=9., hit=9.,
                fall=0., note=.5, turn=1., speed=0., bass=0., bump=9., start=0, crank=0.)


def add(rgb,leds,colour,mask):
    j = np.flatnonzero(mask>.004)
    i,a = leds[j],mask[j].astype(np.float32)
    for channel in range(3):
        rgb[i,channel] += colour[channel]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",645,1340),clock=0.,step=0,roll=0.,motor=0.,
                 strike=9.,slap=9.,hit=9.,fall=0.,speed=0.,bass=0.,bump=9.,start=0,crank=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,motor=0.,strike=0.,slap=0.,speed=1.,step=0,fall=0.)
    n = e.beats-v["start"]
    act = s.scene%4
    t = v["clock"] = v["clock"]+b
    v["hit"] += b
    v["bump"] += b
    v["strike"] = 0. if e.kick else v["strike"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["turn"] *= -1
    spin = s.since<24 or (s.drops>0 and s.storm>.66)
    fly = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,fly)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass = v["bass"]
    way = -1 if f.pad["reverse"].active else 1
    v["speed"] += (float(spin)-v["speed"])*(1-np.exp(-b/1.6))
    v["motor"] += way*b*v["speed"]*(.39+.21*bass+.19*fly)*f.knob["motor"]
    # The ratchet advances on individual notes, including legato pitch
    # changes. When the tune pauses you can see the lamps climb upstairs.
    note = h.note or (h.on and v["hit"]>.27 and abs(h.pitch-v["note"])>.145)
    if note or f.pad["ride"].pressed:
        v["hit"],v["note"] = 0.,h.pitch
        v["step"] += 1
        if v["step"]%8==0:
            v["bump"] = 0.
        v["crank"] += way*(.25 if n//16%2 else .125)
    v["roll"] += (v["crank"]-v["roll"])*(1-np.exp(-b/.14))
    v["fall"] += (v["step"]-v["fall"])*(1-np.exp(-b/.11))
    pos = v["fall"]%8
    winding = v["motor"]+.057*np.sin(.73*t)+.115*bass*v["turn"]
    hero = max(h.level, np.exp(-v["hit"]/.46))
    # Real helical intersections. Tighter upper turns give way to a
    # stretched run-out. The bass pushes the turns apart at the waist.
    i = v["post"]
    y,around,side,near = v["height"],v["angle"],v["side"],v["near"]
    turns = (2.35+.55*(act in (1,3))+.42*(n//16%2))*f.knob["pitch"]
    twist = turns*y + (.18+.37*bass)*4*y*(1-y)
    helix = twist-around+winding
    gap = helix-np.rint(helix)
    depth = np.where(near,1.,.47*go*(side*v["turn"]>0))
    thick = .122+.061*go+.034*fly
    paint = (gap> -thick)&(gap<thick*.55)
    lip = (gap>=thick*.55)&(gap<thick*.55+.087)
    add(rgb,i,c["paint"],paint*depth*(.68+.34*go))
    add(rgb,i,c["lip"],lip*depth*(.42+.28*go))
    if act==3 and not spin:
        add(rgb,i,c["iron"],(abs(gap)>.413)*depth*(.44+.4*go))
    # A sequence of inset steps goes the opposite way to the slide.
    stair = (y*7 + .36*side + t*(.42+go*.46))%1
    climb = min(1.,v["hit"]*.72)
    add(rgb,i,c["lamp"],(stair<.24)*v["inner"]*near*(.16+.75*climb))
    # The mat goes round the blind corner between calls. Its rolled
    # leading edge is cream, the open end has a notched fringe.
    level = .105+.79*pos/7.8
    if spin:
        level = .44+.21*np.sin(3.14*v["motor"])+.18*(v["note"]-.5)
    left = (np.cos(pos*np.pi)*way>0)
    main = (side<0)==left
    floor = np.where(main,level,level-.103 if not spin else 1-level)
    dist = y-floor
    wide = .092+.041*hero+.038*fly
    mat = near & (abs(dist)<wide) & (main | (v["hit"]<.39) | spin)
    rgb[i[near & (abs(dist)<wide+.061) & (main | spin)]] *= .04
    add(rgb,i,c["mat"],mat*np.where(main, .76+.54*hero, .48+.4*hero))
    add(rgb,i,c["lip"],mat*(dist>wide-.043)*(.48+.43*hero))
    add(rgb,i,c["lamp"],near*(abs(dist+wide+.03)<.014)*hero)
    # When the tower turns, an extra set of riders hangs in every gap.
    if spin:
        add(rgb,i,c["mat"],(abs(gap+.345)<.064)*(~near)*(.5+.25*fly))

    # Striped canvas overhead. The snare whips the valance left then
    # right. Below, a landing folds the buffers out from the centre.
    i,u,top = v["rail"],v["around"],v["top"]
    fwd = v["front"]
    cloth = ((u-winding*.24)* (12 if n//8%2 else 8)+v["roll"])%1
    snap = min(1.,v["slap"]*1.36)
    slap = abs((u-.13*v["turn"]*(2*snap-1)+.5)%1-.5)
    reach = abs(u-np.rint(u))
    canopy = reach<(.145+.08*(act==1)+.12*fly)
    roof = top*canopy*np.where(fwd,1.,.58*go)
    add(rgb,i,c["paint"],roof*(cloth<.29)*(.66+.34*go))
    add(rgb,i,c["lip"],roof*(cloth>.86)*(.4+.26*go))
    add(rgb,i,c["mat"],top*(slap<.061)*max(0.,1-v["slap"])*1.16)
    if fly:
        add(rgb,i,c["mat"],top*(cloth>.43)*(cloth<.57)*fly*.87)
    crash = min(v["strike"],v["bump"])
    radius = abs(u-np.rint(u))
    buffer = abs(radius-.24*min(1.,crash*1.42))
    weight = (~top)*np.where(fwd,1.,.62*go*(radius<.28))
    add(rgb,i,c["paint"],weight*(buffer<.051)*max(0.,1-crash)*1.3)
    add(rgb,i,c["lip"],weight*(buffer<.021)*max(0.,1-crash))
    step = abs((radius*11-.53*v["roll"]+.5)%1-.5)
    add(rgb,i,c["lamp"],weight*(radius<.16)*(step<.097+.064*bass)*(.38+.5*bass))
    # Lamps at the four landings become one whirling set of bearings.
    i,low,front = v["corner"],v["below"],v["crowd"]
    choose = v["right"]==bool(v["step"]%2)
    add(rgb,i,c["lamp"],front*choose*(~low)*(.06+.77*hero))
    add(rgb,i,c["paint"],front*low*max(0.,1-1.2*crash))
    add(rgb,i,c["lip"],front*v["cross"]*(~low)*e.crack*.62)
    add(rgb,i,c["mat"],front*fly*.87)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))*min(1.,.15+3*f.energy)
