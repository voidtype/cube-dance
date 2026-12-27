"""A kitchen still lit in four windows. Each column of tungsten light takes
a quarter of the record to drain. Grey dust collects under the dead lamps.
The singer pulls a soft double shadow across the lintel. A footfall under
the boards, plaster shaken from the ceiling. When the warning comes the
last lamp holds quite still and throws a long bright pool across the floor."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "4 Minute Warning", "artist": "Radiohead", "bpm": 123.81, "seconds": 244}
SWATCHES = {"lamp": "#ffba73", "ash": "#8199b6", "china": "#fff7e2", "wood": "#b66c3a"}
KNOBS = {"Shadow": Knob(1,.35,1.8), "Draught": Knob(1,.15,2.25)}
PADS = {"Plaster": Pad("fire","ash"), "Hold lamp": Pad("hold","lamp")}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz.T
    # One pane on the front of each truss, two inward-facing rows in the distance.
    p = np.flatnonzero(cube.posts & ((z>1.14)|((z<0)&(np.abs(x)<1.14))))
    rank = np.where(x>0, np.where(z>0,3,0),np.where(z>0,1,2))
    low = np.flatnonzero(cube.rails & (y<0) & (z>-.34))
    high = np.flatnonzero(cube.rails & (y>0) & ((z>.96)|((z>-.88)&(y>1.14))))
    u = np.where(abs(x)<abs(z),x,z)
    trim = np.flatnonzero(cube.corners & (y<0) & ((z>0)|cube.diagonals))
    # The shadow falls across the inner and outer rows at different angles.
    return dict(hero=Hero("voice",260,940),score=Score(fade=False),post=p,level=(y[p]+1.)*.5,
                rank=rank, near=z>0, front=z>.9, low=low, high=high, trim=trim, u=u,
                blot=a.grain, seam=cube.diagonals, lane=a.lane[p].astype(np.float32),
                lip=np.where(y[high]>1.14,.12,-.12).astype(np.float32),
                foot=1.1-x[low]+1.1-np.minimum(z[low],1.1), floor=y<0,
                clock=0., progress=0., sway=0., pull=0., step=9., dust=9., fall=0.,
                breath=0., arm=-1., still=0., hand=.22)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",260,940),step=9.,dust=9.,pull=0.,progress=0.,
                 fall=0.,clock=0.,breath=0.,still=0.,sway=0.,arm=-1.,hand=.22)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    t = v["clock"]
    # Follow the fraction played even when cued into the last verse.
    song = f.track
    if song and song.duration and song.elapsed is not None:
        v["progress"] = np.clip(song.elapsed/song.duration,0,1)
    else:
        v["progress"] = min(.99,v["progress"]+b/504)
    minute = 4*v["progress"]
    ending = bool(song and song.phrase and song.phrase.kind=="outro")
    stay = f.pad["Hold lamp"].held or (s.drops and not ending and s.since<36)
    if s.drop or (stay and not v["still"]):
        v["hand"] = max(.18, min(.56, 4-minute))
    v["still"] += (float(bool(stay))-v["still"])*(1-np.exp(-b/(.34 if stay else 3.)))
    still = v["still"]
    drive = max(s.drive,.46*e.drive)
    alive = min(1.,.22+3*f.energy)
    # A syllable tugs the shade one way, then it swings back past centre.
    if h.note:
        v["arm"] *= -1
        v["pull"] += v["arm"]*(.68+.62*h.pitch)
    v["pull"] -= b*(v["sway"]*.96+v["pull"]*.88)
    v["sway"] = np.clip(v["sway"]+v["pull"]*b,-.72,.72)
    v["breath"] += (h.level-v["breath"])*(1-np.exp(-b/.38))
    voice = v["breath"]
    v["step"] = 0. if e.kick else v["step"]+b
    v["dust"] = 0. if e.snap or f.pad["Plaster"].pressed else v["dust"]+b
    v["fall"] += b*(.12+.24*drive+.4*e.crack)*f.knob["Draught"]
    # Lower the mains in the last bar. The filament never goes out.
    tension = .39+.61*min(1.,s.togo/8)
    i = v["post"]
    height = np.clip(v["rank"][i]+1.-minute,0,1)
    height = np.where(v["rank"][i]==3,height+(v["hand"]-height)*still,height)
    below = height-v["level"]
    lit = np.clip(75*below,0,1)
    rim = (below>0)&(below<.058)
    output = (.46+.19*drive+.14*voice+.10*e.rumble)*tension
    output += (1.-output)*still
    pane = np.where(v["near"][i],1.,.46)
    lamp = lit*pane*output
    glint = rim*pane*.30
    # Grey flecks fall through the part which has gone out. The snare
    # dislodges one distinct sheet, broken up by the strips on each truss.
    depth = 1.-v["level"]
    mote = np.sin(29*depth+6*v["fall"]+17*v["lane"])>.73
    cloud = np.abs(depth-.65*v["dust"]-.12*v["lane"])<.19
    plaster = np.maximum(.34*mote,cloud*max(0.,.88-.41*v["dust"]))
    dust = plaster*(below<-.035)*(v["blot"][i]>.42)*tension
    for k in range(3):
        rgb[i,k] = c["lamp"][k]*lamp+c["china"][k]*glint+c["ash"][k]*dust
    # Ash gathers in the corners and spills along the skirting boards.
    i = v["trim"]
    gone = np.clip(minute-v["rank"][i],0,1)
    pile = v["floor"][i] & (v["blot"][i]<.58*gone)
    trace = v["seam"][i] & (gone<.97) & v["floor"][i]
    rgb[i] += c["ash"]*(pile*(.33+.16*voice)*tension)[:,None]
    rgb[i] += c["wood"]*(trace*(.43+.54*e.thump*drive)*tension)[:,None]
    # Light under the door. Bass widens the crack. On a kick the shadow
    # of a foot travels across the boards. It freezes at the warning.
    i = v["low"]
    u = v["u"][i]
    edge = 1.-np.abs(u)
    pool = np.clip((.08+.34*e.rumble+.12*drive-edge)*20,0,1)
    tread = np.abs(v["foot"]-v["step"]*3.4)<.45
    warm = np.clip(1.-minute+v["rank"][i],0,1)
    base = pool*(.28+.22*drive)*tension*(1.-still)
    walking = tread*drive*.61*tension*(1.-still)
    reflection = np.clip((2.86-v["foot"])*1.2,0,1)
    beam = walking+reflection*still*.92
    for k in range(3):
        rgb[i,k] = (c["ash"][k]*(1-warm)+c["wood"][k]*warm)*base + c["lamp"][k]*beam
    # Light and shadow of the swinging shade, doubling as each window
    # empties. A second pool spills onto the ceiling at the warning.
    i = v["high"]
    u = v["u"][i]
    offset = v["sway"]+.12*np.sin(t*.32)
    d = np.abs(u-offset-v["lip"])
    band = (.09+.185*voice)*f.knob["Shadow"]
    slit = np.clip((band-np.abs(d-.34))*30,0,1)
    width = np.where(v["front"][i],1.,np.where(v["near"][i],.52,.20))
    singer = slit*width*(.5+.5*voice)*(.45+.55*tension)
    rgb[i] += c["china"]*singer[:,None]
    # The shade throws dust out to both ends of the front lintel.
    off = np.abs(u)-.15-min(.86,1.45*v["dust"])
    fall = (abs(off)<.26)*max(0.,1.-v["dust"])*(.47+.53*drive)*(1.-slit)
    rgb[i] += c["ash"]*(fall*.67*tension)[:,None]
    rgb[i] += c["lamp"]*((u>.1)*v["front"][i]*still*.68)[:,None]
    rgb *= alive
