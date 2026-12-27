"""Positive / Negative. A linocut of the last four beats. Acid-green relief
on the bottom rail, dark gouges on top, and two violet rollers loading up.
The drop pulls the print off the block, filling exactly the missing shapes.
Later pulls turn sideways, fold down the middle, exchange inks, then enlarge
the last four cuts until a single kick takes a quarter of the frame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Positive / Negative", "artist": "Break", "bpm": 174.0, "seconds": 423}
SWATCHES = {"lime": "#acff00", "violet": "#7811ff", "paper": "#debbff", "cut": "#efffa8"}
KNOBS = {"Gouge": Knob(1.,.55,1.45), "Roller": Knob(1.,.45,1.65)}
PADS = {"Pull": Pad("fire","paper"), "Invert": Pad("toggle","lime")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = (z>.73) & (cube.posts | (cube.rails & (abs(x)<abs(z))))
    i = np.flatnonzero(front)
    # Strip coordinates of the two pieces of paper, laid edge to edge.
    u = np.clip(np.where(cube.posts,y,x)[i]*.6+.5,0,.9999)
    j = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    return dict(score=Score(), h=Hero("bass",45,228),i=i,post=cube.posts[i],
                upper=y[i]>0,right=x[i]>0,u=u,side=z[j],j=j,sx=x[j],sy=y[j],
                joint=np.flatnonzero(cube.corners & (z>0)),x=x,y=y,wire=cube.diagonals,
                cells=np.zeros(8,np.float32),phase=0.,slot=-1,stamp=9.,cut=9.,
                start=0,take=0,depth=0.,turn=0.,pull=99.,wait=0.,strike=9.,flip=1.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("bass",45,228),phase=0.,slot=-1,stamp=9.,cut=9.,start=0,take=0,
                 depth=0.,turn=0.,pull=99.,wait=0.,strike=9.,flip=1.)
        v["cells"].fill(0)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,take=s.drops)
        if f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    v["pull"] = 0. if s.drop or f.pad["Pull"].pressed else v["pull"]+b
    n,take,t = e.beats-v["start"],v["take"],v["pull"]
    lift = min(1.,max(0.,(10-t)/2))
    go = max(lift,s.drive)
    backwards,fold = n//8%2,n//16%2
    act = s.scene%4
    printed = s.storm>.62 or lift>0
    # Only the block is inked through the opening phrases.
    proof = not take and s.opened<48 and lift==0.
    backing = (.16 if proof else 1.)
    swap = ((take==4 and printed) ^ (act==2) ^ f.pad["Invert"].active)
    sideways = ((take==2 and printed) ^ (act==1 or act==3))
    zoom = (take>=5 and printed) or act==3
    ink, negative = (c["violet"],c["lime"]) if swap else (c["lime"],c["violet"])

    # Store the actual attacks and the depth of the intervening bass.
    # Neither the number of kicks nor the snare placement is prescribed.
    v["phase"] += b
    if e.beat:
        v["phase"] = 0.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["phase"]%1.
    slot = e.beats*2+int(phase>=.5)
    cells = v["cells"]
    if slot!=v["slot"]:
        cells[1:] = cells[:-1]
        cells[0] = 0.
        v["slot"] = slot
    v["stamp"] = 0. if e.kick or s.drop else v["stamp"]+b
    v["cut"] = 0. if e.snap else v["cut"]+b
    v["strike"] = 0. if h.note else v["strike"]+b
    if e.kick or s.drop:
        cells[0] = 1.
    elif e.snap:
        cells[0] = -.95 if cells[0]<.8 else -.67
        v["flip"] *= -1
    elif h.note and abs(cells[0])<.5:
        cells[0] = .57+.19*h.pitch
    elif cells[0]>=0:
        cells[0] = max(cells[0],.34*h.level)
    v["depth"] += (max(h.level,e.rumble)-v["depth"])*(1-np.exp(-b/.12))
    low = v["depth"]
    k,r = v["stamp"],v["cut"]
    v["turn"] += b*(.17+.33*go+.29*low)
    # The size of a void on the top sheet is the size of the relief
    # below it. Knife the corners off each block to leave black gutters.
    u = v["u"]
    axis = ~v["post"] if sideways else v["post"]
    upper = v["right"] if sideways else v["upper"]
    top = v["upper"] if sideways else v["right"]
    a = 1-u if backwards else u
    folded = (take==3 and printed)^bool(fold)
    if folded:
        a = abs(2*a-1)
    scale = 4 if zoom or folded else 8
    q = np.minimum(a*scale,scale-.001)
    cell = q.astype(np.int32)
    local = q-cell-.5
    value = cells[cell]
    relief = np.clip(.42+.32*value*f.knob["Gouge"],.11,.82)
    # One half of the relief occupies the left of a cell. The reversed
    # impression fits its right half when both are brought together.
    edge = local+.5-relief
    frame = abs(local)<.445
    block = ~axis & ~upper & frame & (edge<-.038)
    void = ~axis & upper & frame & (edge>.038)
    new = (cell==0)
    letter = block*(.51+.34*go+.28*lift)
    printout = void*(.24+.48*go+.25*printed+.27*lift)
    if s.calm>5 and not lift:
        printout *= .43
    # A kick presses a broad green platen into the block. A clap scoops
    # a single bright channel back out. On the pull the wet edge unpeels.
    press = abs(u-.5)<.46*(1-min(1.,k*1.62))
    letter = np.maximum(letter,press*(~axis & ~upper)*go*.98)
    knife = abs(u-(.5+v["flip"]*(min(1.,1.55*r)-.5)))
    carve = (~axis & upper)*(knife<.14)*max(0.,1-r)*go
    peel = abs(a-min(1.3,t*.65))
    film = (~axis)*(peel<.21)*max(0.,1.-t*.46)
    printout = np.maximum(printout,film*upper)
    highlight = new*(block|void)*max(e.thump,e.crack)*.56+carve*.81
    # Brayers. Follow the opening and closing of the sub, independent
    # of the paper feed. Later the second roller crosses the first.
    offset = .29*np.sin(v["turn"]*2.6)+.16*(low-.5)
    at = .5+np.where(top,-offset if (fold or printed) else offset,offset)
    gap = abs(u-at)
    width = (.077+.11*low+.075*lift)*f.knob["Roller"]
    brayer = axis & (gap<width)
    printout = np.maximum(printout,brayer*(.52+.43*low))
    # Each bass attack lays a second crisp rim outside the roller.
    pulse = v["strike"]
    band = axis & (abs(gap-width-.043-.32*pulse)<.037)
    letter = np.maximum(letter,band*max(0.,1-pulse)*(.62+.36*go))
    # The first pull separates into two long wet rolls, down and up.
    lead = np.abs(u-np.where(top,min(1.,t*.5),1-min(1.,t*.5)))
    highlight += axis*(lead<.16)*max(0.,1-t*.4)*.82
    highlight += brayer*(gap<.026)*(.24+.45*low)
    if proof:
        printout *= .35
        highlight *= .23
        letter *= np.where(axis,.15,.85)
    if printed:
        # A second skin lifts from the rollers. Violet on lime on one
        # post, the inverse on the other, split by a hairline of black.
        lining = axis & (gap>width+.027)&(gap<width+.10+.07*lift)
        letter = np.maximum(letter,lining*(.64+.34*lift))
    level = (.21+.79*min(1.,max(0.,s.togo/8)))*min(1.,.38+4*f.energy)
    i = v["i"]
    for channel in range(3):
        rgb[i,channel] = level*((letter*ink[channel]+printout*negative[channel])*s.light+
                                highlight*c["paper"][channel]*s.hero_light)
    # Registration crosses align on the impact. Else only the pair
    # on the wet side marks the snare, the other pair takes the kick.
    i = v["joint"]
    sign = (v["x"][i]>0) if sideways else (v["y"][i]>0)
    marks = v["wire"][i]^bool(backwards)
    plus = (~sign & marks)*max(.24*go,e.thump,.86*lift)
    minus = (sign & ~marks)*max(.21*go,e.crack,.79*lift)
    rgb[i] = (ink*plus[:,None]+negative*minus[:,None]*backing)*s.light*level
    # Along the depth rails sit the four rollers of the press. The
    # hats pick out narrow nicks left in the ink, one pair at a time.
    j,z = v["j"],v["side"]
    pair = (v["sx"]>0) ^ (v["sy"]>0) ^ bool(backwards)
    pos = z*(1.26 if zoom else 1.98)+v["turn"]*np.sign(v["sy"])
    d = abs(pos-np.rint(pos))
    roller = (d<.13+.066*low)*(pair | (lift>.15))*(.25+.43*go+.27*lift)
    nick = (~pair)*(d>.39)*e.air*max(0.,1.-abs(phase-.5)*4)*go
    # The new impression slides back on the remaining pair. Each block
    # retains its own width as it travels from the front to the far rail.
    trailing = (1.-z)*2.3+v["turn"]
    address = np.floor(trailing).astype(np.int32)
    line = trailing-address
    copy = (line>.12)&(line<.55+.28*cells[address%8])
    damp = copy*(~pair)*(.34*go+.32*lift)*(1.-.72*nick)
    rgb[j] = (roller[:,None]*negative+nick[:,None]*c["cut"]+damp[:,None]*ink)*s.light*level*backing
