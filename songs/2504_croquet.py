"""Garden, after tea. The lawn folds up the two front posts, with six
ivory hoops on it. A rust ball rolls towards the next hoop on each
sung note, sticks on the lip and dribbles through. The shadows lengthen
when the drums go. The drop pins it underfoot and fires the other ball
backwards through the course. Next time the two carom off one another,
then rebound along opposite banks while the grass sprays over the roof."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Garden", "artist": "TEED", "bpm": 128.0, "seconds": 275}
SWATCHES = {"bottle": "#00934c", "grass": "#95e32b", "hoop": "#e7ffd6",
            "rust": "#ff3809", "stripe": "#ffefac"}
KNOBS = {"roll": Knob(1.,.45,1.65), "grass": Knob(1.,.35,1.45)}
PADS = {"croquet": Pad("fire","rust"), "hedge": Pad("hold","grass")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # A continuous three-edge fairway measured from the top left.
    upper = cube.rails & (y>0)
    depth = cube.rails & (np.abs(z)<np.abs(x))
    front = np.flatnonzero((z>.77)&~upper&~depth)
    path = np.where(cube.posts,1.5+np.sign(x)*(1+y*.5),1.5+x*.5)
    path = np.where(cube.corners,1.5+np.sign(x)*np.where(y>0,1.48,.5),path)
    edge = np.where(depth,z,x)
    bank = np.flatnonzero((depth & ~upper) | ((z<-.77)&~upper))
    sky = np.flatnonzero(upper)
    lane = np.zeros(cube.n,np.float32)
    for i,part in enumerate(cube.runs):
        lane[part] = cube.rng.uniform(-1,1)
    return dict(score=Score(), hero=Hero("voice",310,880), front=front, u=path[front],
                bank=bank, sky=sky, x=x, y=y, z=z, lane=lane, edge=edge, depth=depth,
                far=np.where(depth,1-z,path), diagonal=cube.diagonals,
                pos=1.26, want=1.26, roll=0., shot=99., foot=1.26, way=1, start=0,
                tap=9., snare=9., kick=9., low=0., wind=0., clock=0., round=0,
                rings=np.full(6,9.), last=2, bend=0.)


def stamp(rgb,i,colour,a):
    m = np.flatnonzero(a>.008)
    if m.size:
        rgb[i[m]] += colour*a[m,None]


def rebound(u):
    return 2.97-abs((u-.03)%5.88-2.94)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,880), pos=1.26, want=1.26, roll=0.,
                 shot=99., tap=9., snare=9., kick=9., rings=np.full(6,9.), start=0, round=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["shot"] += b
    v["rings"] += b
    v["tap"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    if s.drop:
        v.update(start=e.beats, round=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["round"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+s.span*.3))
    if s.drop or f.pad["croquet"].pressed:
        v.update(shot=0., foot=v["pos"], roll=v["pos"], way=-v["way"])
        v["rings"][:] = .08
    age, game = v["shot"],v["round"]
    drive = max(s.drive,min(1.,max(0.,10-age)))
    t, n = v["clock"], e.beats-v["start"]
    reverse, side = n//8%2, n//16%2
    scene = s.scene%3
    k, snare = v["kick"],v["snare"]
    kick = np.exp(-k/.31)
    v["low"] += (min(1.,1.35*e.rumble)-v["low"])*(1-np.exp(-b/.17))
    bass = v["low"]
    v["wind"] += b*(.29+.62*bass+drive*.51)
    moving = age < 12
    if h.note or (h.on and abs(h.pitch-v["bend"])>.19 and v["tap"]>.28):
        v["tap"],v["bend"] = 0.,h.pitch
        if not moving:
            if v["want"]>=2.68 or v["want"]<=.32:
                v["way"] = 1 if v["want"]<=.32 else -1
            leap = .5 if h.pitch>.42 or reverse else .25
            v["want"] = np.clip(v["want"]+leap*v["way"],.18,2.82)
    if moving:
        v["roll"] += b*v["way"]*f.knob["roll"]*(.37+.84*np.exp(-age/3)+.18*kick)
        v["pos"] = rebound(v["roll"])
        v["want"] = v["pos"]
    else:
        friction = .45 if abs(v["pos"]%.5-.25)<.056 and v["tap"]>.18 else 1.
        v["pos"] += (v["want"]-v["pos"])*(1-np.exp(-b*f.knob["roll"]*friction/.34))
    ball = v["pos"]
    near = min(5,int(2*ball))
    if near!=v["last"] or h.note:
        v["rings"][near] = 0.
        v["last"] = near
    if e.snap:
        v["rings"][5-near if side else (near+v["way"])%6] = 0.

    i,u = v["front"],v["u"]
    lane = v["lane"][i]
    station = np.minimum(5,(2*u).astype(int))
    arch = u-station*.5-.25
    since = v["rings"][station]
    spring = np.sin(since*9)*np.exp(-since*2.2)
    hoop = np.abs(arch-.036*spring)
    legs = np.abs(hoop-(.062+.02*spring))<.016+.012*np.exp(-since/.47)
    crown = (hoop<.076)&(lane>.61)
    # The bass combs the tufts first one way, then the other. Long
    # negative shadows stretch away from each wicket in the break.
    shadow = (arch*(1-2*reverse)>.05)&(hoop<.25-.13*drive)
    wind = v["wind"]
    comb = np.sin(39*u+.95*lane+1.7*np.sin(5*u-wind))
    length = (.19+.29*bass+.14*kick)*f.knob["grass"]
    if f.pad["hedge"].held:
        length = .86
    turf = (comb>1-2*length)&~shadow&~legs
    stamp(rgb,i,c["bottle"],turf*(.52+.4*drive))
    # A mallet hits the grass under the ball, throwing two divots.
    divot = np.abs(np.abs(u-ball)-k*1.53)
    stamp(rgb,i,c["grass"],(divot<.18)*max(0.,.95-k*1.1)*drive)
    stamp(rgb,i,c["hoop"],(legs|crown)*(.23+.18*drive+.53*np.exp(-since/.61))*(.58+.42*((station%2==reverse)|(since<1))))
    # Lawn along the side banks. A snare whips a stripe through it.
    j = v["bank"]
    q = v["far"][j]
    blade = np.sin(q*(15+scene*3)+v["lane"][j]*1.9+wind*(1-2*side))
    bank = (blade>.68-.4*bass)&(v["depth"][j]|((v["x"][j]>0)==bool(reverse)))
    stamp(rgb,j,c["bottle"],bank*(.26+.42*drive))
    shear = np.abs(q-2.75*snare)
    stamp(rgb,j,c["grass"],(shear<.235)*drive*.74*max(0.,1.16-snare))
    # The last clap throws cut grass high. The hat catches the tips.
    j = v["sky"]
    d = v["edge"][j]
    arc = np.abs(d-(ball/1.5-1)*(1-2*side))
    tip = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*4)
    crop = (np.sin(d*24+v["lane"][j]*3-wind)>.23)&(v["z"][j]>0)
    scatter = np.abs(arc-1.42*snare)<.37
    stamp(rgb,j,c["grass"],crop*(.31*tip+.64*scatter+float(moving)*.40)*drive)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(.83+.15*moving)
    # A dark rim isolates the cream band. Its offset is the projection
    # of a rotating great circle, with a moment of squash on each note.
    def sphere(at, radius, angle, power, invert):
        gap = u-at
        pick = np.flatnonzero(np.abs(gap)<radius+.052)
        dist = gap[pick]/radius
        lid = np.sqrt(np.maximum(0.,1-dist*dist))
        stripe = np.abs(dist*np.cos(angle)+lid*np.sin(angle))<.29
        coat, band = (c["stripe"],c["rust"]) if invert else (c["rust"],c["stripe"])
        colour = np.where(stripe[:,None],band,coat)
        rgb[i[pick]] = colour*((np.abs(dist)<1)*(.48+.55*lid)*power*s.hero_light)[:,None]
    if moving:
        other = v["foot"] if game<2 else rebound(2*v["foot"]-v["roll"]*(1 if game==2 else .62))
        sphere(other,.157,other*8,.86,True)
    hit = np.exp(-v["tap"]/.34)
    sphere(ball,.145+.057*hit+.036*moving,ball*8, .89+.24*hit,False)
    rgb *= min(1.,.19+f.energy*3.5)
