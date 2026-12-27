"""Soulwax have hooked the opera chandelier to a treadle. The wheel on the left
winches it up, each string chop jars loose a crystal and drives a sewing needle
through the red velvet. Cut the cord and the glass hits the floor. The curtains
stand up by themselves, stitched from below in sick green light. Next time the
two hems go opposite ways, then the whole theatre sews in double time."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Phantom Pt II - Soulwax Remix", "artist": "Justice/Soulwax", "bpm": 126.98, "seconds": 444}
SWATCHES = {"velvet": "#de082b", "silk": "#ff5344", "ghost": "#95ff09", "crystal": "#f3ffda"}
KNOBS = {"swing": Knob(1,0,1.75), "stitch": Knob(1,.5,1.5)}
PADS = {"cut": Pad("fire","ghost"), "needle": Pad("fire","crystal")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts)
    beam = np.flatnonzero(cube.rails & (y>0))
    foot = np.flatnonzero(cube.rails & (y<0))
    corner = np.flatnonzero(cube.corners)
    wheel = np.flatnonzero((x<-.74)&~cube.corners)
    wings = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    angle = np.arctan2(y[wheel],z[wheel]).astype(np.float32)
    return dict(score=Score(),hero=Hero("stab",330,1740),strings=Hero("lead",300,1190),
                post=post,beam=beam,foot=foot,corner=corner,wheel=wheel,angle=angle,
                wings=wings, distance=1-z[wings], flanks=np.sign(x[wings]), above=y[wings]>0,
                x=x,y=y,z=z,flat=np.where(abs(x)<abs(z),x,z),lace=cube.diagonals[corner],
                strip=(abs(x[post])>.90), grain=cube.rng.random(cube.n).astype(np.float32),
                fall=99., count=0, start=0, hand=1, cut=0., poke=9., kick=9., clap=9.,
                note=0., low=0., pedal=0., turn=0., thread=0., high=-.55, clock=0., steps=0.,
                pitch=.5, sewn=0., ghost=0., side=1)


def add(rgb,i,tone,amp):
    j = np.flatnonzero(amp>.01)
    if j.size:
        rgb[i[j]] += amp[j,None].astype(np.float32,copy=False)*tone


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("stab",330,1740),strings=Hero("lead",300,1190), fall=99.,count=0,
                 start=0, poke=9.,kick=9.,clap=9.,note=0.,low=0.,turn=0.,pedal=0.,
                 thread=0., high=-.55, clock=0., steps=0., sewn=0., ghost=0.)
    h,l = w["hero"],w["strings"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    l.hear(f.audio,e,f.dt,s.span)
    w["clock"] += b
    w["fall"] += b
    if s.drop or f.pad["cut"].pressed:
        w.update(fall=0., start=e.beats, count=w["count"]+1, cut=w["high"], ghost=1., steps=0.)
        if s.drop and f.track and getattr(f.track,"phrases",None):
            w["count"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    r,version = w["fall"],w["count"]
    slam = max(0.,min(1.,(10-r)*.5))
    go = max(s.drive,slam)
    n = e.beats-w["start"]
    answer, pair = n//8%2, n//16%2
    act = (s.scene+version)%4
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["clap"] = 0. if e.snap else w["clap"]+b
    w["poke"] += b
    if e.snap:
        w["hand"] *= -1
    if e.kick:
        w["pedal"] += (1-2*answer)*np.pi*(.5 if not pair else .75)
    if e.beat:
        w["steps"] += 1
    # Both hard orchestral attacks and distinct tones in the filtered solo
    # move the needle. Ignore the double report of a single stroke.
    stroke = l.note or (h.note and w["poke"]>.19) or (l.on and abs(l.pitch-w["pitch"])>.18 and w["poke"]>.31)
    if stroke or f.pad["needle"].pressed:
        w.update(poke=0.,note=1.,pitch=l.pitch if l.on else h.pitch)
        w["side"] = -w["side"] if pair or version else (1-2*answer)
        w["thread"] += (.23+.24*w["pitch"])*(1-2*answer)
    w["note"] *= np.exp(-b/.43)
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-b/.15))
    w["sewn"] += (w["thread"]-w["sewn"])*(1-np.exp(-b/.115))
    w["turn"] += (w["pedal"]-w["turn"])*(1-np.exp(-b/.19))
    want = max(slam, s.storm if version and s.drive>.35 else 0.)
    w["ghost"] += (want-w["ghost"])*(1-np.exp(-b/1.6))
    ghost = w["ghost"]
    low, leap = w["low"], max(w["note"],.28*l.level)
    k,a = w["kick"], w["clap"]
    # Treadle. The bass rocks the footplate from its centre. The kick
    # shoots the shuttle across it, advancing the iron flywheel one notch.
    i = w["wheel"]
    spoke = np.cos(3*w["angle"]-w["turn"])
    add(rgb,i,c["velvet"],(spoke>.83)*(.2+.38*go)*(1-.85*ghost))
    i = w["foot"]
    u = w["flat"][i]
    front = (w["z"][i]>.74)
    rock = u*(1-2*answer)
    if act in (1,3):
        rock = 2*abs(u)-.77
    toe = abs(rock-(1.26*low-.65))<.17+.14*low
    bolt = abs(rock+.74-2.2*k)<.29
    add(rgb,i,c["velvet"],toe*(.32+.66*low)*go*(.085+.85*front)*(1-.89*ghost))
    add(rgb,i,c["silk"],bolt*go*max(0.,1.08-k)*(.12+.83*(w["z"][i]>-.1))*(1-.91*ghost))
    if ghost>.3:
        add(rgb,i,c["ghost"],bolt*front*max(0.,1-k)*ghost)
    # Glass spreads along the footlights before the curtain gets to its feet.
    if r<10:
        floor = abs(u)<min(.83,.18+1.6*r)
        shards = np.sin(u*16+3*w["sewn"])>.05
        add(rgb,i,c["crystal"],floor*max(0.,1-abs(r-.52)/.9)*(.42+.48*front))
        add(rgb,i,c["ghost"],shards*slam*(.19+.63*front))
    elif go<.4:
        add(rgb,i,c["crystal"],front*(w["grain"][i]>.70)*(.23+.53*leap))
    # Splinters shoot from the footlights into the wings. Each one
    # comes back high on the next beat, like a thread through cloth.
    if slam:
        j = w["wings"]
        lag = r if version==1 else r+.38*(w["flanks"]<0)
        point = lag-np.floor(lag/2)*2
        d = np.where(w["above"],4-w["distance"],w["distance"])
        chips = d-2*point
        chips -= 4*np.rint(chips*.25)
        bright = (abs(chips)<.47)*slam
        add(rgb,j,c["ghost"],bright*.77)
        add(rgb,j,c["crystal"],bright*(abs(chips)<.12)*.64)
    # Snare gathers the folds to the opposite wing. A line of stitches on
    # the valance feeds through only as the strings sound.
    i = w["beam"]
    u = w["flat"][i]
    near = (w["z"][i]>.72)
    end = abs(u)
    fold = end>.55-.27*low+.17*e.crack
    pleat = np.sin(u*24+4*w["sewn"])>-.26
    add(rgb,i,c["velvet"],fold*pleat*(.29+.57*go)*(.11+.89*near)*(1-.9*ghost))
    snap = abs(u*w["hand"]+.72-2.17*a)<.28
    add(rgb,i,c["silk"],snap*max(0.,1-a)*(.21+.72*go)*(w["z"][i]>.0)*(1-.85*ghost))
    hem = np.cos((u*5.2-w["sewn"])*np.pi)>.45
    if ghost>.01:
        add(rgb,i,c["ghost"],hem*near*ghost*(.53+.35*leap))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,e.air*3)*max(0.,1-abs(phase-.5)*5)
    add(rgb,i,c["crystal"],(~near)*~pleat*hat*.58*(w["z"][i]>-.28))
    if ghost>.01 and a<1:
        add(rgb,i,c["ghost"],snap*near*(1-a)*ghost*.78)
    # The ropes shorten by discrete notches. In the long quiet passage
    # only loose beads and the moving needle hang over the fallen ring.
    i = w["post"]
    x,y,z = w["x"][i], w["y"][i], w["z"][i]
    front = z>0
    depth = (.11+.27*slam)+(.89-.27*slam)*front
    ratchet = (w["steps"]%16)/15
    if act==1:
        ratchet = 1-abs(2*ratchet-1)
    if act==2:
        ratchet = 1-ratchet
    if s.togo<8:
        ratchet = 1-.04*s.togo
    target = -.53+1.06*ratchet
    w["high"] += (target-w["high"])*(1-np.exp(-b/.23))
    swing = (.12+.15*(act==3))*np.sin(w["clock"]*np.pi/4)*f.knob["swing"]
    centre = w["high"]+swing*x+leap*.13 if go>.35 else -.42+.18*np.sin(.36*w["clock"]+x)
    if r<.55:
        centre = w["cut"]-(w["cut"]+1)*(r/.55)**2
    elif r<10:
        # Rebounding shards climb to sew two shoulders and a head. On the
        # second cut one falls while one rises. On the third they double.
        cycle = (r-.55)*(.45 if version>=3 else .25)
        q = cycle-np.floor(cycle)
        centre = -.84+6.15*q*(1-q)+.13*x
        if version==2:
            centre = centre*np.sign(x)
    d = centre-y
    crystal = abs(d)<.135+.046*low
    fringe = (d>.21)&(d<.34+.38*leap)&(np.cos(d*33)>.03)
    lift = (.63+.26*go+.16*slam)*depth
    add(rgb,i,c["silk"],crystal*lift*(1-ghost))
    if ghost>.01:
        add(rgb,i,c["ghost"],crystal*lift*ghost)
    add(rgb,i,c["crystal"],((abs(d)<.078)|fringe)*lift*(.44+.54*leap))
    if version and (pair or version>=3):
        add(rgb,i,c["ghost"],(abs(y+centre)<.093)*go*depth*(.34+.54*ghost))
    line = np.cos((y*6-w["sewn"])*np.pi)>.19
    cloth = (y>.58-.44*low+.19*e.crack)&(line|w["strip"])&~crystal
    add(rgb,i,c["velvet"],cloth*depth*(.23+.55*go)*(1-.86*ghost))
    raised = min(1.,max(0.,(r-.38)/1.75))
    seam = (y< -1+2*raised)&line&~crystal
    if ghost>.01:
        add(rgb,i,c["ghost"],seam*depth*ghost*(.5+.4*low))
    # Velvet knots split open, showing just the green X stitching inside.
    j = w["corner"]
    high = w["y"][j]>0
    near = w["z"][j]>0
    knot = (w["x"][j]*w["hand"]>0)
    add(rgb,j,c["velvet"],near*high*(~w["lace"])*((w["x"][j]>0)==bool(answer) if act%2 else True)*(.30+.51*go)*(1-ghost))
    add(rgb,j,c["silk"],knot*near*e.crack*go*.68*(1-.92*ghost))
    add(rgb,j,c["ghost"],w["lace"]*(high==bool(raised>.7))*near*ghost)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # Needle and eye cut a black slot through the glass on every stab.
    down = min(1.,w["poke"]/.32)
    back = min(1.,max(0.,(w["poke"]-.32)/.64))
    tip = .45-1.14*(down-back)+.35*(w["pitch"]-.5)
    gap = y-tip
    side = (x*w["side"]>0)&front
    length = f.knob["stitch"]*(.41+.32*leap)
    needle = side&(gap>-.09)&(gap<length)&(abs(gap-length*.72)>.045)
    rgb[i[side&(gap>-.15)&(gap<length+.065)]] *= .06
    rgb[i[needle]] = c["crystal"]*(.59+.57*leap)*s.hero_light
    add(rgb,w["beam"],c["crystal"],hem*(w["z"][w["beam"]]>.75)*leap*s.hero_light*.8)
    rgb *= min(1.,.34+3*f.energy)
