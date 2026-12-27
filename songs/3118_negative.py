"""Inverse. A rust-coloured negative inches up on the snare. Two pale shoes
walk backwards under a coat of light, trailed by a luminous shadow overhead.
The bass turns the print over. At the drop the figure becomes a hole in blue
daylight. The next reel runs sideways, then prints both directions at once.
At the tail only the loose end of the film keeps turning in the gate."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Inverse", "artist": "Noisia, The Upbeats", "bpm": 172.0, "seconds": 267}
SWATCHES = {"stock": "#d75710", "lamp": "#ff9743", "coat": "#fff4cd",
            "print": "#00e6ec", "night": "#005991"}
KNOBS = {"stride": Knob(1,.36,1.55), "shutter": Knob(1,.55,1.42)}
PADS = {"reverse": Pad("toggle","stock"), "invert": Pad("hold","print")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    cross = np.abs(x)<np.abs(z)
    face = (z>0) & (cube.posts | (cube.rails & cross))
    # The two reels expose the same frame turned through a right angle.
    gate = []
    for a,b,mask in ((x,y,cube.posts),(-y,x,cube.rails)):
        m = np.flatnonzero(face & mask)
        i = np.flatnonzero(face & ~mask)
        outer = (np.abs(a[m])+z[m])>1.87
        gate.append((m,b[m],a[m]>0,outer,i,a[i],b[i]>0))
    side = np.flatnonzero(cube.rails & ~cross)
    corner = np.flatnonzero(cube.corners & (z>0))
    return dict(hero=Hero("bass",65,235), score=Score(), gate=gate, side=side,
                depth=(1-z[side])*.5, quadrant=(x[side]>0) ^ (y[side]>0),
                corner=corner, diagonal=cube.diagonals[corner], high=y[corner]>0,
                rear=np.flatnonzero(cube.posts & (z<0)), y=y,
                clock=0., frame=0, spool=0., pull=0., strike=9., kick=9.,
                snap=9., low=0., turned=9., timbre=.5, reel=0, start=0, invert=False, shot=0)


def block(x,w):
    return np.clip((w-np.abs(x))*34+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,235),clock=0.,frame=0,spool=0.,pull=0.,
                 strike=9.,kick=9.,snap=9.,low=0.,turned=9.,timbre=.5,reel=0,start=0,invert=False,shot=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    if s.drop:
        v.update(reel=s.drops,start=e.beats,shot=0,invert=True,strike=0.,turned=0.)
        if f.track and f.track.phrase:
            v["reel"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    reel = v["reel"]
    n = e.beats-v["start"]
    act = (n//32+reel)%4
    print_run = s.storm>.58 and reel>0
    exposed = min(1.,max(0.,(11-s.since)/3))
    intro = not reel and s.opened<32
    go = max(s.drive*(.47 if intro else 1.),exposed)
    tail = f.track and f.track.phrase and f.track.phrase.kind=="outro"
    reverse = f.pad["reverse"].active ^ bool(reel in (2,4)) ^ (act==3 and bool(n//16%2))
    v["strike"] += b
    # A sustained growl can change direction without a fresh attack.
    # Let each print settle for at least five quarter-beats before flipping.
    v["turned"] += b
    bend = h.on and abs(h.pitch-v["timbre"])>.19 and v["strike"]>.44
    if (h.note or bend) and not s.drop:
        v["timbre"] = h.pitch
        if print_run and v["turned"]>=1.25:
            v["invert"],v["turned"] = not v["invert"],0.
        v["strike"],v["shot"] = 0.,v["shot"]+1
    if not print_run and not exposed:
        v["invert"] = False
    pos = v["invert"] ^ f.pad["invert"].held
    hit = np.exp(-v["strike"]/.46)
    v["low"] += (max(h.level,e.rumble*.91)-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if tail:
        # Loose leader. Let the tail unthread across the front even when
        # the recording has run into silence.
        m,y,right,outer,i,x,top = v["gate"][0]
        end = (f.track.phrase_progress or 0.)
        tip = 1.12-1.85*end+.12*np.sin(t*.65)
        length = np.where(right, tip, tip-.63)
        holes = (y-t*.21)*6
        loose = (y<length)*np.where(outer,block(holes-np.rint(holes),.27),.25)
        rgb[m] += (loose*.64)[:,None]*c["stock"]
        rgb[i] += ((~top)*block(x-.51*np.sin(t*.41),.26)*.59)[:,None]*c["lamp"]
        rgb[i] += ((~top)*block(x-.51*np.sin(t*.41)-.2,.046)*.55)[:,None]*c["coat"]
        return
    if e.snap:
        v["frame"] += -1 if reverse else 1
    v["spool"] += (v["frame"]-v["spool"])*(1-np.exp(-b/.112))
    spool = v["spool"]
    v["pull"] += b*(.12+.42*low)*(-1 if reverse else 1)
    snap, kick = v["snap"], v["kick"]
    # Four rollers yank the emulsion through the gate. On kick a shutter
    # kicks out of the front plane, with a bright pressure line on its lip.
    i, d, pair = v["side"],v["depth"],v["quadrant"]
    arc = np.where(pair,.17,.62)+.14*np.sin(v["pull"]*3.14)
    wheel = block(d-arc,.056+.05*low)
    edge = d-.09-.94*min(1.,kick*1.25)
    shutter = block(edge,.16*f.knob["shutter"])*max(0.,1-kick)
    if n//8%2:
        shutter *= pair==bool(v["frame"]%2)
    body = c["print"] if pos else c["stock"]
    ink = c["night"] if pos else c["lamp"]
    rgb[i] += (wheel*(.38+.44*go+.18*exposed))[:,None]*ink
    rgb[i] += (shutter*(.37+.67*go))[:,None]*body
    rgb[i] += (block(edge,.035)*shutter*go)[:,None]*c["coat"]
    i = v["corner"]
    keep = v["diagonal"]==pos
    tray = v["high"]==bool(v["frame"]%2)
    rgb[i] += (keep*(tray | (exposed>.45))*(.31+.31*go+.32*exposed))[:,None]*body
    if exposed or (act==3 and print_run):
        i = v["rear"]
        ghost = block(v["y"][i]-.57*np.sin(v["pull"]*2),.25+.14*low)
        rgb[i] += (ghost*max(.32,exposed))[:,None]*ink
    rgb *= s.light*(.18+.82*min(1.,s.togo/8))

    # Four perforations to a frame on the outside rails. The rim and the
    # unexposed space exchange places in the positive. A snare advances the
    # whole band by one picture, stretching the join during the pull.
    sideways = print_run and ((reel in (2,5)) ^ bool(n//32%2))
    m,y,right,outer,i,x,top = v["gate"][int(sideways)]
    split = print_run and (reel in (3,4) or n//16%2)
    move = np.where(right & split, -spool, spool)
    cell = y*1.84-move
    perfs = block(cell*4-np.rint(cell*4),.19)
    wide = .10+.11*low
    border = block(cell-np.rint(cell),wide)
    # One frame has a scratch through its centre. It jumps between strips
    # with each growl and burns through the stock at the end of the reel.
    focus = .54*np.sin(spool*.89+.6)+.13*np.sin(t*.44)
    scratch = block(y-np.where(right,-focus,focus),.15+.12*hit)
    if pos:
        border = (1-border)*(.52+.48*exposed)
        perfs = 1-perfs
    track = np.where(outer,perfs,border)
    strip = (.5+.31*go+.27*exposed)*track
    rgb[m] += (strip*(1-.86*scratch))[:,None]*body
    rgb[m] += (scratch*(.4+.55*hit+.23*low)*(right==bool(v["shot"]%2)))[:,None]*c["coat"]
    seam = block(y-.92+1.96*min(1.,snap*1.55),.19)
    rgb[m] += (seam*max(0.,1-snap)*go)[:,None]*ink

    # The walk. Plant one heel, swing the other. Its shadow on the opposite
    # edge is a single stretched coat whose trailing hem leans with the bass.
    centre = .41*np.sin(spool*np.pi/8+.58)+.09*np.sin(t*.46)
    centre += .13*(1 if v["frame"]%2 else -1)*np.exp(-kick/.37)
    stride = (.16+.14*np.cos(spool*1.57)+.17*np.exp(-kick/.31))*f.knob["stride"]
    heel = np.abs(x-centre)-abs(stride)
    shoes = block(heel,.118+.07*e.thump)
    shade = block(x+centre*.82+.12*np.sin(t),.23+.23*low)
    image = np.where(top,shade,shoes)
    if pos:
        image = 1-image
    rgb[i] += (image*(.53+.34*go+.22*exposed))[:,None]*body
    # The white coat becomes a black cutout with a thin solarised outline.
    collar = block(np.abs(x+centre*.82+.12*np.sin(t))-.23-.23*low,.063)
    detail = np.where(top,collar,block(np.abs(heel)-.12,.043))
    rgb[i] += (shoes*(~top)*np.exp(-kick/.33)*go*.75)[:,None]*ink
    rgb[i] += (detail*(.36+.57*hit+.2*exposed))[:,None]*c["coat"]
    rgb *= s.hero_light*(.32+.68*min(1.,s.togo/8))*min(1.,.21+3.5*f.energy)
