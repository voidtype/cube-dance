"""One bone mast, a black sail and a ragged blue edge. Each breath draws
the free corner further out of the dark. The kick knocks against the keel,
the sub bows the boom and the snare rips a seam down the canvas. The first
gust gybes the whole rig across the crowd. The next haul is upside down.
By the third the loose clew has torn into two pennants flying apart."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sail - Feed Me Remix", "artist": "AWOLNATION/Feed Me", "bpm": 128.0, "seconds": 211}
SWATCHES = {"ink": "#0623a8", "seam": "#006aff", "arc": "#30bcff", "bone": "#d9f6ff"}
KNOBS = {"billow": Knob(1.,.32,1.5), "fray": Knob(1.,0.,1.7)}
PADS = {"gybe": Pad("fire","bone"), "tear": Pad("hold","arc")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    rig = []
    for way in (1,-1):
        # Unroll the three free edges from masthead to tack. The other
        # end of the boom can then climb the far post without jumping.
        mast = (x*way<0) & (z>.7) & (g.post | g.corner)
        i = np.flatnonzero(mast)
        j = np.flatnonzero((z>.74) & ~mast)
        across = .5+.5*way*x[j]
        sheet = np.where(g.post[j],1.5-.5*y[j],np.where(y[j]>0,across,3-across))
        rig.append(dict(mast=i, y=y[i], outside=z[i]>.94, line=np.abs(x[i])>.94,
                        corner=g.corner[i], tie=cube.diagonals[i], cloth=j, edge=sheet,
                        front=z[j]>.93, top=y[j]>.75, far=g.post[j], lacing=cube.diagonals[j],
                        wrinkle=(g.lane[j]*6.28).astype(np.float32)))
    i = np.flatnonzero((z<.74) & ~g.corner)
    return dict(score=Score(), hero=Hero("voice",315,845), rig=rig,
                sea=i, x=x[i], y=y[i], z=z[i], post=g.post[i],
                high=y[i]>.7, depth=(1-z[i])*.5, upper=y[i]>0,
                outer=(np.abs(x[i])>.94) | (np.abs(y[i])>.94),
                t=0., wind=0., gust=99., part=0, start=0, side=0, kick=9.,
                rip=9., note=9., air=.15, breath=0., pitch=.42, low=0., tug=0., tooth=-1)


def light(rgb, i, colour, a):
    m = np.flatnonzero(a>.008)
    ids, val = i[m],a[m].astype(np.float32)
    for k in range(3):
        rgb[ids,k] += val*colour[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,845), gust=99.,part=0,start=0,side=0,kick=9.,rip=9.,
                 note=9.,air=.15,breath=0.,low=0.,tug=0.,tooth=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(part=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["part"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15))
        v["side"] = v["part"]%2
    if f.pad["gybe"].pressed:
        v["side"] ^= 1
    if s.drop or f.pad["gybe"].pressed:
        v.update(gust=0.,wind=0.,tug=0.)
    else:
        v["gust"] += b
    v["t"] += b
    t,gust = v["t"],v["gust"]
    n = e.beats-v["start"]
    turn, reef = n//8%2,n//16%2
    slam = max(0.,min(1.,(9-gust)/1.5))
    go = max(s.drive,slam)
    open_sail = bool(slam or (s.drops and s.storm>.58 and s.calm<4))
    act = (v["part"]-1+s.scene)%3 if open_sail else -1
    v["kick"] = 0. if e.kick or gust==0 else v["kick"]+b
    v["rip"] = 0. if e.snap or gust==0 else v["rip"]+b
    v["note"] += b
    if h.note or (h.on and v["note"]>.35 and abs(v["pitch"]-h.pitch)>.19):
        v.update(note=0.,pitch=h.pitch,breath=1.)
    v["breath"] *= np.exp(-b/.55)
    v["air"] += (max(h.level,v["breath"])-v["air"])*(1-np.exp(-b/.33))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    k,rip,low = v["kick"],v["rip"],v["low"]
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1.
    tooth = int(beat*4)
    if tooth!=v["tooth"]:
        v["tooth"] = tooth
        if tooth and low>.16:
            v["tug"] += low*(.47 if turn else -.47)
    v["wind"] += b*(.49+go*.94+.6*low)*(-1 if reef else 1)
    wind = v["wind"]+v["tug"]
    tension = max(0.,min(1.,1-s.togo/12))
    side = v["side"] ^ int(open_sail and s.scene%2==1 and reef)
    direction = 1-2*side
    rig = v["rig"][side]
    # The wind is visible only OUTSIDE the black triangular shadow cast
    # by the sail. The bass bows its sloping edge. The gale runs back
    # down the depth beams, leaving broken spray on the far spars.
    i,x,y,z = v["sea"],v["x"]*direction,v["y"],v["z"]
    depth = v["depth"]
    fill = min(1.,(.17+.66*v["air"]+.24*low+.5*slam)*f.knob["billow"])
    shadow = .47*(1-y)*fill+.32*depth-(.5+.5*x)
    cut = shadow<0 if not reef else shadow>-.28
    plume = np.sin(6*depth+3.2*x+2.6*y-wind)
    high = v["high"]
    foam = v["outer"] & cut & (plume>.51) & ~v["post"]
    light(rgb,i,c["ink"],foam*(.25+.66*go))
    # Hat rattles the short stays above the boom, on the offbeat.
    teeth = np.cos(34*depth+2*turn)>.11
    hat = min(1.,4*e.air)*max(0.,1-abs(beat-.5)*5.2)
    light(rgb,i,c["arc"],high*teeth*hat*(x*direction*(-1 if turn else 1)>0))
    spray = np.abs(depth-.1-1.16*k)
    light(rgb,i,c["seam"],(y<-.72)*(spray<.17)*(.45+.54*go))
    if open_sail:
        light(rgb,i,c["arc"],v["post"]*(np.abs(y-.6*np.sin(wind+x))<.19)*(.5+.32*slam))
        light(rgb,i,c["seam"],high*(np.abs(depth-.08-.73*rip)<.13)*(.62+.37*slam))
    # Black field between two borders. The boom folds into the mast in
    # the build, sweeps out across the floor and flies up the other post.
    j = rig["cloth"]
    d = rig["edge"]
    if act==1:
        d = 3-d
    if act==2:
        d = np.maximum(d,3-d)
    slack = 2.77-.89*fill-.18*np.sin(wind*.64)
    tight = 1.72+.56*np.cos(wind*.83)+.21*low
    centre = tight if open_sail else slack
    if gust<1.6:
        centre = 2.98-1.95*(1-(1-gust/1.6)**3)
    centre += (2.9-centre)*tension
    flutter = f.knob["fray"]*(.02+.065*go+.11*e.crack)
    edge = d-centre+flutter*np.sin(11*d+rig["wrinkle"]+wind*2)
    face = rig["front"]
    hem = np.abs(edge)
    trim = np.where(face,1.,.46+.35*go)
    width = .14+.19*fill+.13*slam
    light(rgb,j,c["seam"],(hem<width)*trim*(.56+.44*go))
    light(rgb,j,c["ink"],(edge>width)*(edge<width+.24+.37*low)*face*(.61+.66*low))
    # Kick pulls the foot tight, then releases it. An advancing black
    # notch cuts the snare's forked blue tear into two travelling pieces.
    foot = 3-d
    surge = np.abs(foot-.07-1.52*k)
    light(rgb,j,c["seam"],(surge<.24)*(.61+.53*go))
    light(rgb,j,c["arc"],(surge<.078)*face*(.56+.39*go))
    tear = d-(.12+2.33*rip)
    if turn:
        tear = 3-d-(.12+2.33*rip)
    split = .12+.12*low+.23*f.pad["tear"].held
    if f.pad["tear"].held:
        tear = d-1.5-.85*np.sin(wind)
    light(rgb,j,c["arc"],(np.abs(np.abs(tear)-split)<.083)*trim*(.65+.35*go))
    # A rolling reef in the top edge advances on the bass subdivisions.
    groove = np.sin(13*d+v["tug"]*3+wind*.6)
    light(rgb,j,c["ink"],rig["top"]*face*(groove>.27)*(.12+.71*low)*go)
    if open_sail:
        stitch = np.cos(29*d+v["tug"]*5)>.04
        light(rgb,j,c["seam"],stitch*(d<centre-.32)*face*(.45+.42*low+.24*slam))
        light(rgb,j,c["arc"],rig["lacing"]*(.38+.58*slam))
    # The sail is a cutout. Put a sharp black wedge between its two
    # illuminated borders so that the free corner can be read in silhouette.
    shade = (edge<-.16) & (edge>-.52-.21*fill)
    rgb[j[shade]] *= .045
    # One bone spar, its windward rod broken into lengths by moving
    # bindings. The other rods bend out of step on every sung intake.
    i,u = rig["mast"],rig["y"]
    line,outer,knot = rig["line"],rig["outside"],rig["corner"]
    binding = np.cos(13*u+wind*.84)>.73
    light(rgb,i,c["bone"],line*outer*~binding*(.52+.31*go+.14*slam))
    light(rgb,i,c["ink"],~knot*~line*outer*(np.abs(u+.49-.66*low)<.33+.29*low)*(.78+.5*go))
    light(rgb,i,c["seam"],rig["tie"]*((u>0) ^ bool(turn))*(.53+.46*go))
    light(rgb,i,c["arc"],~knot*(np.abs(u+1-2.8*k)<.27)*(.6+.39*go))
    rgb *= s.light*(1-.81*tension)*(1-.18*h.shine)
    # Vocal. The halyard jerks up by the interval, a rip of pale canvas
    # stays at the free corner until the singer runs out of air.
    breath = max(v["breath"],h.level)
    at = np.clip(-.62+1.21*v["pitch"]+.46*v["breath"],-.7,.71)
    light(rgb,i,c["bone"],(np.abs(u-at)<.1+.21*breath)*breath*s.hero_light)
    light(rgb,j,c["bone"],(hem<.066+.044*breath)*trim*(.56+.6*breath)*s.hero_light)
    light(rgb,j,c["arc"],(np.abs(hem-.26-.21*breath)<.067)*face*breath*s.hero_light)
    rgb *= min(1.,.42+3.2*f.energy)
