"""The gatekeeper passes in silhouette against the torches, a gold slit in his visor picking
out the lead. The bass pays out chain, snares haul it back, kicks strike sparks off the teeth.
The first release drops the iron in one piece. The halves fall separately the next time, then
the third release bounces on the stone. Only the coals and the watchman survive the lull."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Gatekeeper", "artist": "DJ Fresh", "bpm": 174.0, "seconds": 323}
SWATCHES = {"coal": "#ab0015", "fire": "#ff3802", "spark": "#ffaf24",
            "iron": "#8336b9", "steel": "#f3afad", "visor": "#fff488"}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    pillar = np.flatnonzero(cube.posts & (z>0))
    rail = np.flatnonzero(cube.rails & (z>.76) & (abs(x)<.76))
    hinges = np.flatnonzero(cube.corners & (z>0))
    court = np.flatnonzero(~cube.corners & (z<.76) & ((y<-.75) | cube.posts))
    cables = np.flatnonzero(cube.rails & (abs(x)>.76) & (y>.75))
    grain = cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(), guard=Hero("lead",330,905), growl=Hero("bass",58,235),
                pillar=pillar, u=.5-.65*y[pillar], side=np.sign(x[pillar]),
                rail=rail, r=x[rail]*1.3, upper=y[rail]>0, front=z[rail]>.9,
                teeth=(np.abs(x[pillar])>.89)&(z[pillar]>.89), split=z[pillar]<.89,
                hinges=hinges, lacing=cube.diagonals[hinges], sky=y[hinges]>0,
                cheek=x[hinges]>0, rim=z[hinges]>.9,
                court=court, height=(y[court]+1)*.52, far=1-z[court], grain=grain[court],
                flame=7*x[court]+4*z[court]+3*grain[court], ash=grain[rail],
                cables=cables, chain=z[cables]*1.3, pulley=x[cables]>0,
                time=0., count=0, start=0, release=0, slam=9., ratchet=9.,
                hand=1, face=-1., aim=-1., pitch=.5, weight=0., step=0.)


def paint(rgb, idx, hue, amount):
    a = np.asarray(amount,np.float32)
    for j in range(3):
        rgb[idx,j] += hue[j]*a


def cut(d, width):
    return np.clip(.5+(width-abs(d))*72,0,1)


def render(f, rgb):
    g, c = f.state, f.colour
    h, bass = g["guard"], g["growl"]
    s = g["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        g.update(time=0., count=0, start=0, release=0, slam=9., ratchet=9., step=0., weight=0., face=-1.)
    if s.drop:
        g.update(start=e.beats, release=s.drops, step=0.)
        if f.track and f.track.elapsed is not None:
            g["release"] = 1+sum(a.kind=="chorus" and b.kind!="chorus" and b.time<f.track.elapsed
                                 for a,b in zip(f.track.phrases,f.track.phrases[1:]))
    g["time"] += db
    t, n, release = g["time"], e.beats-g["start"], g["release"]
    mirror, hinge, scene = n//8%2, n//16%2, (n//32+release)%4
    g["slam"] = 0. if e.kick or s.drop else g["slam"]+db
    if e.snap:
        g["ratchet"], g["hand"] = 0., -g["hand"]
    else:
        g["ratchet"] += db
    g["weight"] += (.55*e.rumble+.45*bass.level-g["weight"])*(1-np.exp(-db*10))
    g["step"] += db*(.16+.76*g["weight"])
    if h.note:
        g["count"] += 1
        g["pitch"] = h.pitch
        g["aim"] = (-1 if (g["count"]+mirror)%2 else 1)*(.36+.75*h.pitch)
    g["face"] += (g["aim"]-g["face"])*(1-np.exp(-db*6))
    face, weight = g["face"], g["weight"]
    crash = np.clip((15-s.since)/5,0,1)
    go = max(s.drive,crash)
    kick, snap, hand = g["slam"], g["ratchet"], g["hand"]
    live = min(1.,f.energy*3.8)
    # The furnace inside the gate. A gust of bass pushes it out over the courtyard.
    height, far, grain = g["height"], g["far"], g["grain"]
    wind = .5+.5*np.sin(2.6*t+g["flame"]+1.7*np.sin(1.1*t+far*5))
    tongue = .12+.53*weight+.24*wind-.19*grain
    bed = (height<tongue) & (grain<.42+.35*wind)
    paint(rgb,g["court"],c["coal"],bed*(.35+.39*go)*(height<.52))
    paint(rgb,g["court"],c["fire"],cut(height-.78*tongue,.104)*wind*(.29+.55*go))
    if kick<1.05:
        paint(rgb,g["court"],c["spark"],cut(far+height-2.7*kick,.34)*go*(grain>.53)*.67)
    # The gate falls under gravity, then the winch lifts it one tooth at a time.
    side, u, post = g["side"], g["u"], g["pillar"]
    rhythm = .22+.48*weight+.14*e.thump-.20*e.crack
    down = rhythm+.13*side*hand*(1 if hinge else -1)
    if s.since < 8:
        age = np.maximum(0.,s.since-(side>0)*(.67 if release==2 else 0.))
        fall = np.minimum(1.,(age/.71)**2)
        bounce = np.maximum(0.,age-.71)
        recoil = np.abs(np.sin(4.9*bounce))*np.exp(-bounce*1.24)*(.62 if release>=3 else .23)
        haul = np.clip(np.floor((age-4)*4)/12,0,1)
        down = .18+.84*fall-recoil-haul*(1.-rhythm)
    # Three strips form a spear point. The dark sentry interrupts it as he passes.
    point = down - .079*g["split"] - .061*(~g["teeth"])
    end = point-u
    spacing = .185 if scene in (0,1) else .244
    links = (end+.033) % spacing
    bars = (end>0) & (g["teeth"] | (links<spacing*.59))
    shadow = cut(side-face,.38)*(.84+.16*h.shine)
    iron = (1.-shadow)*(.51+.34*go+.4*crash)
    paint(rgb,post,c["iron"],bars*iron)
    paint(rgb,post,c["steel"],cut(end-.045,.057)*iron)
    # Each snare jerks the chain through the pulleys in opposite directions.
    pull = u+.14*side*hand-.97+snap*1.7
    paint(rgb,post,c["spark"],cut(pull,.19)*go*.85*(1-.69*shadow))
    paint(rgb,post,c["fire"],cut(u-.98+.34*weight,.12+.11*weight)*(.62+.5*go))
    rope = (g["chain"]-.48*g["step"]*(1-2*mirror))%.42
    paint(rgb,g["cables"],c["iron"],(rope<.18)*go*(.49+.45*e.crack)*(g["pulley"]==(hand>0)))
    # Teeth seen end-on across the top. Flames and splinters escape through the floor.
    idx, x, top = g["rail"], g["r"], g["upper"]
    pitch = .32 if hinge else .39
    slot = abs((x+pitch*.5+.06*hand*e.crack)%pitch-pitch*.5)
    tooth = slot < (.034+.036*g["front"]+.021*weight)
    gap = cut(x-face,.215+.084*h.level)
    paint(rgb,idx,c["iron"],top*tooth*(1-gap)*(.64+.39*go+.3*crash))
    paint(rgb,idx,c["fire"],top*(~tooth)*(1-gap)*(.31+.58*weight)*(~g["front"])*(go>.45))
    if release>=3 and crash>0:
        # On the rebound the teeth at the crown glow red from the centre out.
        heatline = .87*abs(np.sin(s.since*1.43))
        paint(rgb,idx,c["fire"],top*cut(abs(x)-heatline,.28)*(1-gap)*crash)
    heat = np.clip(.46+.55*np.sin(6*x+2.3*t+g["ash"]*3),0,1)
    paint(rgb,idx,c["fire"],(~top)*heat*(.67+.6*weight)*(1-gap))
    if kick<1.2:
        burst = abs(x) if mirror else 1-abs(x)
        paint(rgb,idx,c["spark"],(~top)*cut(burst-kick*1.31,.27)*go*.81)
    if .65<s.since<8:
        strike = s.since-.65-(.67*(x>0) if release==2 else 0.)
        fragments = cut(abs(x)-.14-1.3*(strike%2),.46)
        paint(rgb,idx,c["spark"],(~top)*fragments*(strike>0)*(g["ash"]>.21)*.97)
        paint(rgb,idx,c["steel"],(~top)*tooth*(strike>=0)*(strike<3.5)*.89)
    # Hinge plates show which side is taking the load. The iron catches on the drop.
    high, cross, lip = g["sky"], g["lacing"], g["rim"]
    taking = g["cheek"]==(hand>0)
    paint(rgb,g["hinges"],c["iron"],high*lip*(taking!=cross)*(taking | (go>.45))*(.58+.34*go))
    paint(rgb,g["hinges"],c["fire"],(~high)*lip*(~cross)*(.46+.68*weight)*(taking | (crash>0)))
    if kick<.54:
        paint(rgb,g["hinges"],c["spark"],(~high)*cross*lip*go*(.81-kick*1.45))
    if snap<.52:
        paint(rgb,g["hinges"],c["steel"],high*taking*cross*lip*go*(.78-snap*1.45))
    if crash>0:
        paint(rgb,g["hinges"],c["spark"],(~high)*cross*crash*(.64+.16*e.thump))
        paint(rgb,g["hinges"],c["steel"],high*(~cross)*crash*.69)
    rgb *= live*s.light*(.23+.77*np.clip((s.togo-.6)/8,0,1))*(1-.17*h.shine)
    # A bright eye on either side of a black slit. The post-height shadow steps with the lead.
    eyes = cut(abs(x-face)-.139,.092)*top
    gleam = cut(u-.23-.43*(1-g["pitch"]),.088)*(side*face>0)
    power = live*s.hero_light*(.56+.55*h.level+.19*np.exp(-h.since/s.span*6))
    paint(rgb,idx,c["visor"],eyes*power)
    paint(rgb,post,c["visor"],gleam*power)
    # Preserve the gaps between teeth while limiting peaks when several accents coincide.
    np.minimum(rgb, .93, out=rgb)
    rgb *= .88
