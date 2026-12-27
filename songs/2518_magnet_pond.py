"""Girl And The Sea as a wind-up fishing pond. Seven hinged fish turn
under a silver magnet. The singer reels it in a notch, the snare slips
the clutch and it misses. On the chorus it catches the whole blue sea.
The fish go round overhead, dripping onto the empty tray. The second
catch leaves another pond below, turning against the first one."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Girl And The Sea", "artist": "The Presets", "bpm": 125.98, "seconds": 285}
SWATCHES = {"lagoon": "#00668e", "surf": "#00d5ce", "pearl": "#dcfff4",
            "coral": "#ff435f", "plum": "#b11984", "silver": "#9bc5ea"}
KNOBS = {"wind": Knob(1., .25, 2.3), "jaw": Knob(1., .35, 1.75)}
PADS = {"catch": Pad("fire","surf"), "two rods": Pad("toggle","coral")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    scale = np.maximum(abs(x),abs(z))
    X,Z = x/scale,z/scale
    turn = np.where(Z>=abs(X),X,np.where(X>=abs(Z),2-Z,np.where(-Z>=abs(X),4-X,6+Z)))
    trays = []
    for sign in (-1,1):
        i = np.flatnonzero((cube.rails|cube.corners)&(y*sign>0))
        trays.append((i,turn[i],np.where(z[i]>.58,1.,np.where(z[i]>-.28,.48,.12)).astype(np.float32),
                      (abs(y[i])>.91),cube.diagonals[i]))
    post = np.flatnonzero(cube.posts)
    # The first strip of either front post carries the line.
    thread = (abs(x[post])>.91)&(z[post]>.91)
    spindle = np.flatnonzero(cube.rails & (y>0)&(z>.72))
    stripe = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        stripe[r] = cube.rng.random()
    return dict(score=Score(), hero=Hero("voice",335,1060), trays=trays,
                post=post, x=x, y=y, z=z, thread=thread, spindle=spindle,
                stripe=stripe[post], rate=np.array([1.25,2.,1.75,1.5,2.25,1.,2.75]),
                time=0., wheel=0., wind=0., note=9., pitch=.5, kick=9., slip=9.,
                age=99., origin=0, tooth=0, pair=False, hook=-.45)


def draw(rgb,i,tone,a):
    j = np.flatnonzero(a>.006)
    rgb[i[j]] += tone*a[j,None]


def pond(rgb,tray,c,teeth,phase,weight,pulse,bass,voice,scale):
    i, u, front, outer, crossed = tray
    # Seven different cams on one shaft. Each jaw opens a black wedge
    # across the body, then snaps the two strips together at the nose.
    pos = ((u-phase)*.875+.5)%7
    fish = pos.astype(int)
    d = pos-fish-.5
    jaw = teeth[fish]*scale
    lip = .29+.11*jaw
    body = (d>-.21)&(d<lip)
    cut = (d>.09)&(d<lip-.064)&(outer==(fish%2==0))&(jaw>.32)
    tail = (abs(d+.32)<.067+.058*pulse)&(outer|crossed)
    show = (body&~cut)|tail
    school = np.stack([c["coral"], c["plum"], c["silver"], c["plum"],
                       c["coral"], c["silver"], c["plum"]])
    power = weight*front
    lit = show*power*(.68+.24*pulse+.18*bass)
    rgb[i] += school[fish]*lit[:,None]
    eye = (abs(d-.044)<.039)&outer
    draw(rgb,i,c["pearl"],eye*power*(.58+.42*voice))
    # A blue lip of water is visible between the fish and under their tails.
    water = (~show)&(~cut)&(~outer)&(d<-.16+.13*bass)
    draw(rgb,i,c["lagoon"],water*power*(.64+.48*bass))
    draw(rgb,i,c["surf"],crossed*(~body)*power*(.3+.54*pulse))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",335,1060), time=0., wheel=0., wind=0., note=9.,
                 kick=9., slip=9., age=99., origin=0, tooth=0, pair=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    for name in ("note","kick","slip","age"):
        v[name] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.35):
        v.update(note=0.,pitch=h.pitch,tooth=(v["tooth"]+1)%5)
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["slip"] = 0.
    if s.drop or f.pad["catch"].pressed:
        number = s.drops
        # Even a cue straight into the second chorus gets the second pond.
        if s.drop and f.track and f.track.phrases and f.track.elapsed is not None:
            parts = f.track.phrases
            number = max(number,sum(p.kind=="chorus" and
                         (j==0 or parts[j-1].kind!="chorus")
                         for j,p in enumerate(parts) if p.time<=f.track.elapsed+.24*s.span))
        v.update(age=0., origin=e.beats, pair=number%2==0)
    n = e.beats-v["origin"]
    t = v["time"] = v["time"]+b
    age = v["age"]
    lifted = min(1.,max(0.,(10-age)/2))
    drive = max(lifted,s.drive)
    kick,slip = v["kick"],v["slip"]
    thump,crack = np.exp(-kick/.36), np.exp(-slip/.32)
    bass = e.rumble
    voice = max(h.level,.98*np.exp(-v["note"]/.36))
    build = min(1.,max(0.,s.togo/8))
    # Lift and tip the pond. During a long chorus it falls, then the
    # other magnet catches it on the rebound, alternating every 16 beats.
    up = min(1., age/1.75)
    up = 1-(1-up)**2
    if age>10:
        up = max(0.,min(1.,(s.storm-.56)*2.5))
        if n//16%2:
            up *= .5+.48*np.cos(np.pi*(n%16+f.audio.beat)/4)
    side = -1 if (n//8+s.drops)%2 else 1
    both = f.pad["two rods"].active or (v["pair"] and up>.42)
    # The kick advances the geared tray, a bass accent keeps it coasting.
    v["wind"] += b*(.06+.15*bass+.31*thump)*(.38+.62*drive)*f.knob["wind"]
    v["wheel"] += (v["wind"]-v["wheel"])*(1-np.exp(-b/.083))
    phase = -v["wheel"] if f.reverse else v["wheel"]
    teeth = .5+.5*np.cos(2*np.pi*t/v["rate"]+np.arange(7)*1.9)
    bottom = max(1-up,.71*up if v["pair"] and n//8%2==0 else 0.)
    if bottom>.03:
        pond(rgb,v["trays"][0],c,teeth,phase,bottom*(.56+.36*drive),thump,bass,voice,f.knob["jaw"])
    if up>.03:
        pond(rgb,v["trays"][1],c,teeth,-phase,up*(.92+.36*lifted),thump,bass,voice,f.knob["jaw"])
    # Water intersects the posts on the way up. The kick tilts it
    # towards us. When it is overhead the foam splits into long drops.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    stripe = v["stripe"]
    front = np.where(z>0,1.,.16)
    sea = -.87+1.69*up + (.12+.19*bass)*np.sin(2*t+1.7*x+.82*z)
    sea += .25*thump*z*(1-2*up)
    d = y-sea
    band = abs(d)<.18+.24*bass+.14*lifted
    draw(rgb,i,c["lagoon"],band*front*(.84+.36*drive))
    draw(rgb,i,c["surf"],(abs(d)<.085+.075*thump)*front*(.67+.32*drive))
    if up>.08:
        fall = (t*(.53+.37*stripe)+stripe*9)%1
        dist = y-(sea-1.86*fall**2)
        draw(rgb,i,c["surf"],(dist>0)*(dist<.42)*front*up*(1-dist/.5)*.78)
        draw(rgb,i,c["pearl"],(abs(dist)<.066)*front*up)
    # Ratchet slaps alternate ends of the top bar. The offbeat makes
    # the tiny exposed brass teeth catch the light.
    j = v["spindle"]
    radius = abs(v["x"][j])
    snap = abs(radius-.8+1.3*slip)<.20
    cog = np.sin(radius*27-v["tooth"]*1.8)> .26
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    draw(rgb,j,c["plum"],cog*(.21+.26*drive)*(1-up))
    draw(rgb,j,c["coral"],snap*max(0.,1-slip)*(.48+.56*drive))
    draw(rgb,j,c["silver"],(~cog)*hat*.47*(1-up))
    rgb *= s.light*(.26+.74*build)*(1-.19*voice)
    # The singer ratchets the magnet up. Leave it touching the water
    # through the last bar, then pull the thread absolutely straight.
    want = -.66+.22*v["tooth"]+.34*v["pitch"]-.31*crack+.14*np.sin(t*1.8)
    want = -.72+(want+.72)*build
    v["hook"] += (want-v["hook"])*(1-np.exp(-b/.18))
    height = (1-up)*v["hook"]+up*(.51+.20*np.sin(2.1*t)+.11*voice)
    at = (z>0)&((x*side>0)|both)
    gap = y-height
    if both:
        gap = np.where(x*side>0,gap,y-.31+.31*np.cos(2.1*t))
    line = v["thread"]&at&(gap>0)
    rgb[i[at&(abs(gap)<.29)]] *= .14
    rgb[i[line]] = c["silver"]*(.57+.31*voice+.12*lifted)*s.hero_light
    core = at&(abs(gap)<.10+.09*voice)
    rgb[i[core]] = c["pearl"]*(.74+.48*voice)*s.hero_light
    draw(rgb,i,c["coral"],at*(abs(gap+.19+.09*voice)<.068)*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
