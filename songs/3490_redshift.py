"""Der Urknall. Twelve colonies of stars, four on each axis of a single
blue-white corner. Space grows between them, stretching blue to rust.
The lead picks out one nucleus, the bass tears it into a pair, kicks send
out pressure rings and claps drive debris back through them. Space contracts
to a pinprick before the drop. One white edge escapes, then its echoes,
then two universes expand into one another from opposite front corners."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Der Urknall", "artist": "Ante Perry, Babylon Robots", "bpm": 123.0, "seconds": 368}
SWATCHES = {"core": "#d9f4ff", "blue": "#1264ff", "straw": "#ffb957",
            "rust": "#f5390b"}
KNOBS = {"expanse": Knob(1., .56, 1.15), "binary": Knob(1., 0., 1.85)}
PADS = {"nova": Pad("fire","core"), "collapse": Pad("hold","rust")}


def setup(cube):
    at = Place(cube)
    x,y,z = cube.xyz01.T
    rail = cube.rails & (abs(z-.5)<abs(x-.5))
    # Distances follow the edges. Arms zero and one go up and across the
    # face in opposite orders. Arm two fans out along the depth beams.
    maps = []
    for X,Y in ((x,y),(1-x,y),(1-x,1-y),(x,1-y)):
        near = ~rail & (z>.5)
        a = np.where(near, (Y<X).astype(int), 2)
        walk = np.where(near,(X+Y)*.5,(X+Y+1-z)/3).astype(np.float32)
        maps.append((a,walk))
    # Tiny knots share a grain across several LEDs, with pinpricks between.
    noise = cube.rng.random((len(cube.runs),72)).astype(np.float32)
    u = np.where(cube.posts,y,np.where(rail,z,x))
    cloud = .61*noise[at.run,(70*u).astype(int)]+.39*at.grain
    return dict(score=Score(), hero=Hero("lead",355,1080), maps=maps,
                grain=cloud, lane=at.lane.astype(np.float32)-.5,
                front=np.where((z>.68)&~rail,1.,.58).astype(np.float32),
                rails=rail, high=y>.5,
                start=0, era=0, scale=.055, clock=0., age=999., kick=9., clap=9.,
                note=0, light=np.zeros(12,np.float32), pitch=.35, low=0., drift=0.)


def paint(rgb, tone, value):
    for k in range(3):
        rgb[:,k] += tone[k]*value


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(start=0, era=0, scale=.055, clock=0., age=999., kick=9., clap=9.,
                 note=0, low=0., drift=0.,hero=Hero("lead",355,1080))
        v["light"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["clock"] += b
    v["age"] += b
    if s.drop:
        v.update(start=e.beats, era=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["era"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1)
    if s.drop or f.pad["nova"].pressed:
        v.update(age=0., scale=.075, drift=0.)
    n, age, era = e.beats-v["start"], v["age"], v["era"]
    flare = min(1.,max(0.,(11-age)/2))
    go = max(s.drive,flare)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.115))
    bass = v["low"]
    flip, tilt, act = n//8%2, n//16%2, (s.scene+era)%4
    # Accelerated expansion, a bar at a time. During a collapse light
    # appears successively bluer even in the most distant group.
    closing = max(0.,min(1.,(16-s.togo)/14))
    if f.pad["collapse"].held:
        closing = 1.
    if age<3.:
        v["scale"] = min(1., .15+.78*age)
    else:
        size = (.76+.22*go if era else min(.96,.13+.063*int(v["clock"]/4)))
        v["scale"] += ((.048+(size-.048)*(1-closing**1.4))-v["scale"])*(1-np.exp(-b/.68))
    scale = max(.035,v["scale"]*f.knob["expanse"])
    v["drift"] += b*(.24+.39*go+.18*bass)*(-1 if f.reverse else 1)
    arm, dist = v["maps"][max(0,era-1)%4]
    grain, lane = v["grain"],v["lane"]
    # Each pitched attack lights one of the eight foreground nuclei.
    v["light"] *= np.exp(-b/.47)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17):
        v["pitch"] = h.pitch
        k = min(3,max(0,int(4*h.pitch)))
        v["note"] = (4-v["note"]//4*4)+k
        v["light"][v["note"]] = 1.
        if tilt:
            v["light"][7-v["note"]] = .69
    v["light"][v["note"]] = max(v["light"][v["note"]],.83*h.level)

    # Four clumps on each branch. A bass hit resolves them into binaries,
    # with different phases on each axis. The fourth act stretches the
    # outer groups and compresses the inner ones.
    t = v["drift"]
    j = np.arange(12,dtype=np.float32)
    centres = (.115+.25*(j%4)+.051*np.sin(t+j*2.33)+.018*(j//4-1))
    if act==3:
        centres = centres**1.28
    centres *= scale
    axis = dist+.021*lane
    cell = np.clip((axis*(4/scale)).astype(np.int32),0,3)+arm*4
    delta = axis-centres[cell]
    split = (.004+.034*bass)*f.knob["binary"]*(.56+.44*go)
    if act==2:
        split *= .35+1.1*e.thump
    r = abs(abs(delta)-split)
    fire = v["light"][cell]
    width = .018+.006*go+.004*flare+.007*fire
    stars = np.clip((width+.028*(grain-.5)-r)*200,0,1)
    stars *= (grain>.32)*(.53+.35*go+.23*flare)*v["front"]*(.32+.8*grain)
    # The spectrum is a property of distance, independent of intensity.
    cold = np.clip(1.4-dist*3.4+closing,0,1)
    amber = np.clip(1-abs(dist-.52)*5,0,1)*(1-cold)
    red = (1-cold-amber)*np.clip(1.8-dist*1.04,.42,1.)
    paint(rgb,c["blue"],stars*cold)
    paint(rgb,c["straw"],stars*amber)
    paint(rgb,c["rust"],stars*red)
    paint(rgb,c["core"],stars*(r<.007)*(.39+.46*cold))
    # The bass pulls knots out of the plane, the kick and clap cut
    # through the same cloud in opposite directions.
    radius = .04+1.05*v["kick"]
    if flip:
        radius = 1-radius
    pressure = abs(dist-radius)
    kick = np.clip((.046+.018*bass-pressure)*51,0,1)*go
    kick *= (dist<scale+.12)
    paint(rgb,c["blue"],kick*(.33+.65*grain))
    if v["clap"]<1.:
        debris = abs(dist+.97*v["clap"]-.96+.14*lane)
        paint(rgb,c["rust"],(debris<.041)*(grain>.55)*(dist<scale+.12)*go*.93)
    hat = max(0.,1-abs(f.audio.beat-.51)*5)*e.air
    paint(rgb,c["straw"],v["rails"]*v["high"]*(grain>.69)*hat)
    rgb *= s.light*(1-.77*closing)*(1-.16*h.shine)
    # A pale core in the narrowing pocket of blue. Watch the same
    # specks catch again when the shock front reaches them.
    focus = (abs(delta)<.041+.017*h.level)*fire*(arm!=2)
    paint(rgb,c["core"],focus*s.hero_light*(.56+.55*grain))
    if scale<.42:
        paint(rgb,c["core"],(dist<.032+.10*scale)*(grain>.36)*(.43+.43*h.level)*s.hero_light)
    if flare:
        # One expanding front, then successive shells behind it. The
        # later universes meet a second wave at the centre of the face.
        wave = abs(dist-(age*.69)%1.25+.04)
        if era>=3:
            opposite = v["maps"][(era+1)%4][1]
            wave = np.minimum(wave,abs(opposite-(age*.69)%1.25+.04))
        paint(rgb,c["blue"],np.clip((.061-wave)*39,0,1)*flare*.82)
        paint(rgb,c["core"],(wave<.024)*flare*(1. if age<1.6 else .64))
    rgb *= min(1.,.12+3.4*f.energy)
