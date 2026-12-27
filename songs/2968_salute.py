"""One citizen raises a coral flag. Kamille pulls a white sash up the front
halyard in short jerks. It snags and slips between phrases. The bass puts
a bow in the rope, the kick stamps a blue boot and the snare cracks the fly.
At the chorus wind tears the cloth across the roof. Three more masts
telescope up in salute. On the return two flags fly into each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Anthem - Radio Edit", "artist": "Brookes Brothers, kamille",
        "bpm": 174.04, "seconds": 193}
SWATCHES = {"coral": "#ff342b", "fold": "#b50726", "sash": "#fff4dd",
            "dawn": "#2162ff", "silver": "#78ccff"}
KNOBS = {"wind": Knob(1, .25, 2), "cloth": Knob(1, .55, 1.45)}
PADS = {"tug": Pad("fire", "sash"), "salute": Pad("hold", "coral")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    pole = cube.posts | cube.corners
    # A single straight spar down the outermost rod of the truss.
    spar = (np.abs(x)+np.abs(z)>1.89) & pole
    return dict(score=Score(), voice=Hero("voice", 365, 1210),
                x=x, y=y, z=z, spar=spar, diag=cube.diagonals,
                p=np.flatnonzero(pole), roof=np.flatnonzero(cube.rails & (y>0)),
                base=np.flatnonzero(cube.rails & (y<0)),
                hem=np.where(np.abs(x)<np.abs(z), x, z),
                height=-.62, goal=-.62, tug=8., boot=8., crack=8., wind=0.,
                turn=0, flying=0., toss=0., notes=0, beat=0)


def lay(rgb, i, dye, opacity):
    j = np.flatnonzero(opacity>.01)
    rgb[i[j]] += opacity[j,None]*dye


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(height=-.62, goal=-.62, tug=8., boot=8., crack=8., wind=0.,
                 turn=0, flying=0., toss=0., notes=0, beat=0,
                 voice=Hero("voice",365,1210))
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(beat=e.beats, turn=s.drops, wind=0., flying=1., height=.83, goal=.83)
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["beat"]
    double = v["turn"]>=2 or f.pad["salute"].held
    gust = max(0.,min(1.,(12-s.since)/3))
    go = max(s.drive,gust)
    fly = f.pad["salute"].held or (s.drops and s.calm<5 and s.togo>24)
    v["flying"] += (float(fly)-v["flying"])*(1-np.exp(-b/1.8))
    open_ = v["flying"]
    v["boot"] = 0. if e.kick or s.drop else v["boot"]+b
    v["crack"] = 0. if e.snap or s.drop else v["crack"]+b
    v["tug"] += b
    # A loose cleat. On every seventh pull the rope runs back through the hands.
    if h.note or f.pad["tug"].pressed:
        v["notes"] += 1
        v["tug"] = 0.
        move = .11+.13*h.pitch
        if (v["notes"]%7==0 or v["goal"]>.62) and s.togo>16 and not f.pad["tug"].pressed:
            move = -.42-.42*(v["goal"]>.62)
        v["goal"] = np.clip(v["goal"]+move,-.62,.76)
        v["toss"] += .34
    v["goal"] = max(-.62,v["goal"]-b*.045*(v["tug"]>2))
    pull = max(open_, e.lift**2)
    v["height"] += (v["goal"]*(1-pull)+.85*pull-v["height"])*(1-np.exp(-b/.24))
    jerk = np.exp(-v["tug"]/.42)
    level = v["height"]+.085*jerk
    shift = v["toss"]*(1-np.exp(-b/.15))
    v["toss"] -= shift
    v["wind"] += (b*(.18+.58*go+.49*e.rumble)+shift)*f.knob["wind"]
    w = v["wind"]
    mast = -1 if v["turn"]%2 or not v["turn"] else 1
    if open_>.8 and n//16%2:
        mast *= -1
    i = v["p"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    home = (x*mast>0)&(z>0)
    near = (z>0)
    # Blue spars stay visible through the gaps between the folds.
    rise = min(1.,s.since*1.4) if s.drops else 1.
    rods = np.where(home,.65, (.0+.52*open_)*near*(y<2.25*rise-1))
    lay(rgb,i,c["silver"],v["spar"][i]*rods*(~f.cube.corners[i]))
    salute = (np.abs(y+1-2.2*rise)<.24)*open_*(s.since<1)
    lay(rgb,i,c["sash"],salute*near)
    bow = abs(y+.68-.9*e.rumble-.22*np.sin(w+x))
    lay(rgb,i,c["dawn"], (bow<.11+.21*e.rumble)*near*(.18+.73*go)*(~home))
    lay(rgb,i,c["dawn"], v["diag"][i]*near*(.33+.6*e.thump*go)*(y<0)*(x*mast<0))
    # At full sail one side trails lower. In the second chorus the
    # two hems take turns rising on opposite beats.
    billow = np.sin(w*(1 if n//8%2 else -1)+2*x+z+.7*e.crack)
    centre = np.where(home,level, .15+.49*billow)
    if double:
        centre = .44*billow + .19*np.sign(x)*np.cos(w*.5)
    if s.scene%3==2:
        centre = np.where(home,centre,-centre)
    centre = np.where(home | (open_>.12),centre,.22*np.sin(w*.35+x))
    dy = abs(y-centre-.045*np.sin(12*z+w))
    size = (.24+.08*h.level+.10*open_+.08*e.rumble)*f.knob["cloth"]
    power = np.where(home,1.,open_*near)
    if double:
        power = np.maximum(power,open_*near)
    cloth = (dy<size)*power
    lay(rgb,i,c["coral"],cloth*(.77+.27*e.crack)*(dy>.10))
    lay(rgb,i,c["fold"],(dy>size+.065)*(dy<size+.15)*power*.86)
    # A narrow answer runs up the back spars on the salute.
    lay(rgb,i,c["coral"],(z<0)*(abs(y-.52*billow)<.18)*open_*.62)
    # Boot stamp travels from the mast foot, turning up all four posts.
    k = v["boot"]
    foot = np.clip(1.6-abs(y+1-1.62*k)*4.6,0,1)*max(0.,1-k)
    lay(rgb,i,c["dawn"],foot*near*go)
    j = v["base"]
    u,depth = v["hem"][j],v["z"][j]
    base = (depth>.76)
    boot = abs(abs(u)-min(.87,k*1.7))<.21+.13*e.thump
    lay(rgb,j,c["dawn"],boot*base*(.35+.65*go)*(.45+.62*e.thump))
    lay(rgb,j,c["silver"],(abs(u)<.16+.47*e.rumble)*base*(.44+.35*go)*(~boot))
    # Wind ripples from the hoist to the fly, leaving black troughs.
    j = v["roof"]
    a,z = v["x"][j],v["z"][j]
    reach = 1-mast*a if not double else 1-abs(a)
    wave = reach+1-z
    phase = (4.2+1.1*(s.scene%2))*wave-2.6*w+.65*np.sin(3*a+w)
    fold = np.cos(phase)
    unfurl = (wave<.6+4.3*s.since)
    sail = np.clip((fold+.1)*6,0,1)*unfurl*open_*np.where(z>.72,1.,.7*(z>-.6))
    lay(rgb,j,c["coral"],sail*(.68+.32*fold))
    lay(rgb,j,c["fold"],(fold<-.87)*(z>.72)*unfurl*open_*.65)
    snap = v["crack"]
    rip = abs(wave-3.6*snap)<.38+.15*open_
    lay(rgb,j,c["silver"],rip*(z>0)*max(0.,1.1-snap*.8)*(.26+.7*go))
    lay(rgb,j,c["dawn"],(abs(a)<.39)*(z>.7)*(.15+.28*go)*(1-open_))
    rgb *= s.light*(.22+.78*min(1.,s.togo/8))*(1-.17*h.shine)
    # The stripe holds its height when the voice sustains.
    lay(rgb,i,c["sash"],(dy<.077+.06*jerk)*power*(.71+.4*jerk+.22*h.level)*s.hero_light)
    lay(rgb,j,c["sash"],(fold>.83)*sail*(.43+.65*jerk)*s.hero_light)
    rgb *= min(1.,.12+3*f.energy)
