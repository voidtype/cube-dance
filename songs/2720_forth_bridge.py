"""Rust. A painter with a butter-yellow lamp works round a red railway bridge.
The paint shines wet, then opens in ragged patches with each growl of bass.
Kicks drive rivets out from the joints and the snare catches the loose edges.
A gale takes the paint clean off at the drop, revealing blue steel ribs.
The next gust blows the other way and the last splits at the centre span.
The painter is back where he started."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rust", "artist": "Audio, InsideInfo", "bpm": 175.0, "seconds": 254}
SWATCHES = {"oxide": "#ea250c", "scale": "#9b3613", "steel": "#0798bb",
            "lamp": "#ffc914", "primer": "#ff6032", "bare": "#48c4eb"}
KNOBS = {"Brush": Knob(1.,.42,1.65), "Corrosion": Knob(1.,.3,1.55)}
PADS = {"Gust": Pad("fire","bare"), "Overtime": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unwrap the four spans facing the crowd. Give every strip a seam
    # and a different grain so a hole can tear along one tube only.
    across = np.abs(x)<np.abs(y)
    u = np.where(across, np.where(y>0, .5+.5*x, 2.5-.5*x),
                 np.where(x>0, 1.5-.5*y, 3.5+.5*y)).astype(np.float32)
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    front = (z>.73)&(cube.posts|cube.corners|(np.abs(x)<np.abs(z)))
    side = cube.rails&(np.abs(x)>np.abs(z))
    i = np.flatnonzero(front)
    j = np.flatnonzero(side)
    p = u[i]
    l = lane[i]
    noise = .48+.21*np.sin(24*p+l*3)+.17*np.cos(59*p-2*l)+.09*np.sin(132*p+l*6)
    skin = np.where(cube.posts[i],np.abs(x[i]),np.abs(y[i]))
    return dict(score=Score(),hero=Hero("bass",44,205),i=i,j=j,p=p,l=l,
                side=z[j],flock=lane[j],end=np.sign(x[j]),high=y[j]>0,
                loss=noise, cross=cube.diagonals[i], corner=cube.corners[i],
                joint=np.abs(p-np.rint(p)),beam=(skin>.934),x=x[i],y=y[i],
                pos=.07,way=1.,wind=99.,kick=9.,snap=9.,growl=9.,start=0,
                low=0.,pace=0.,time=0.,blow=1.,take=0,brush=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",44,205),pos=.07,way=1.,wind=99.,kick=9.,snap=9.,
                 growl=9.,start=0,low=0.,pace=0.,time=0.,blow=1.,take=0,brush=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v["start"],v["take"] = e.beats,s.drops
        if f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
        v["way"] = -1. if v["take"]==2 else 1.
        v["pos"] = 2.98 if v["way"]>0 else 2.02
    n = e.beats-v["start"]
    swap,step,act = n//8%2,n//16%2,s.scene%4
    v["wind"] = 0. if s.drop or f.pad["Gust"].pressed else v["wind"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["growl"] = 0. if h.note else v["growl"]+b
    wind,k,r = v["wind"],v["kick"],v["snap"]
    gale = min(1.,max(0.,(10-wind)/2))
    drive = max(s.drive,gale)
    if h.note:
        v["brush"] += .084+.12*h.pitch
    jump = v["brush"]*(1-np.exp(-b/.19))
    v["brush"] -= jump
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    # The brush advances a little with every bass articulation. On a
    # quiet stretch it has time to put on an uninterrupted coat.
    rate = (.048+.073*drive+.05*step+.13*f.pad["Overtime"].held)
    v["pos"] = (v["pos"]+v["way"]*(rate*b+jump))%4
    p,l = v["p"],v["l"]
    age = v["way"]*(v["pos"]-p)+.042*(l-.5)
    age -= 4*np.floor(age*.25)
    if act==2 or f.pad["Overtime"].held:
        age -= 2*np.floor(age*.5)
    # Rust breaks through the paint. Black pits first, a ring of
    # burnt umber around them, then only the outside steel tube survives.
    worn = np.clip(age*(.28+.22*drive)*f.knob["Corrosion"],0,1)
    hole = worn*(.35+.62*low+.26*np.exp(-v["growl"]/.35))-v["loss"]
    # Wind peels off the entire top layer with one ragged leading edge.
    x,y = v["x"],v["y"]
    across = (abs(x)*2-1 if v["take"]>=3 else x*v["way"])
    slant = across+.30*y+.18*l
    wave = slant+1.44-wind*1.16
    stripped = (wave<0)&(age>max(0.,wind-2)*.16)&(wind<9.)
    exposed = (hole>.04)|stripped
    tube = v["beam"] ^ bool(step)
    rib = (tube & ~v["corner"]) | v["cross"]
    # The exposed structure is eaten through in places. Flakes cross
    # those holes at different speeds, sideways on both front spans.
    broken = (v["loss"]>.31) | v["cross"]
    steel = (exposed&rib&broken)*(.43+.28*drive+.22*gale)
    chip = (across*1.9+.29*y+.43*l-v["pace"]*(1.4+.65*l))
    debris = (abs(chip-np.rint(chip))<.105)&(~rib)&exposed&(abs(y)>.77)
    paint = (~exposed)&((hole<-.13)|rib)&(age<(2.16+.69*drive)*f.knob["Brush"])
    paint &= ~v["corner"]|v["cross"]|(age<.46)
    rust = paint*(hole>=-.19)
    red = paint*(hole<-.19)*(.59+.32*drive)+debris*(.39*drive+.57*gale)
    wet = (age<.24*f.knob["Brush"])*(~stripped)*(.88-age)
    # The snare frees another strip of paint, curling diagonally off
    # the frame. The rivet shock travels from each joint to midspan.
    gust = (1 if swap else -1)*x+.52*y+.31*l+1.68-r*3.7
    torn = (abs(gust)<.30)*max(0.,1-r*.72)*drive
    ricochet = abs(v["joint"]-(.035+.70*k))
    hammer = (ricochet<.079)*max(0.,1-k)*drive
    glint = np.maximum(hammer*.71,torn*.8)
    if wind<3:
        glint = np.maximum(glint,(abs(wave)<.32)*.98)
    steel = np.maximum(steel,(v["cross"] & (v["joint"]<.1))*(.25+.53*e.thump))
    steel = np.maximum(steel,hammer*.55)
    # The lamp is the only yellow. A new growl kicks its beam ahead.
    ahead = 4-age
    radius = .091+.065*np.exp(-v["growl"]/.44)+.03*h.level
    lamp = np.clip((radius-np.minimum(age,ahead))*39+.4,0,1)
    shadow = np.clip((np.minimum(age,ahead)-radius-.034)*25,0,1)
    level = (.21+.79*min(1.,max(0.,s.togo/8)))*min(1.,.32+3*f.energy)
    i = v["i"]
    for channel in range(3):
        base = red*c["oxide"][channel]+rust*c["scale"][channel]+steel*c["steel"][channel]
        edge = wet*c["primer"][channel]+glint*c["bare"][channel]
        rgb[i,channel] = level*((base*(1-.81*glint)+edge)*s.light*shadow+lamp*c["lamp"][channel]*s.hero_light)
    # The peeled strips blow into depth along the two side spans.
    j = v["j"]
    v["pace"] += b*(.34+.28*drive+.38*gale)
    run = v["side"]+.31*v["flock"]+v["pace"]*(1+.15*v["flock"])
    flakes = abs(run-np.rint(run))
    lee = v["end"]*v["way"]>0
    if swap:
        lee = ~lee
    if v["take"]>=3:
        lee = v["high"]==bool(swap)
    flying = (flakes<.066+.094*gale+.076*e.crack)*(lee| (gale>.2))
    chips = flying*(.20+.55*drive+.22*gale)
    bare = (abs(v["side"]-1+1.98*k)<.29)*drive*max(0.,1-k)
    rgb[j] = (chips[:,None]*c["oxide"]+bare[:,None]*c["steel"])*level*s.light
