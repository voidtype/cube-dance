"""PERMUTATE, nine slugs of violet type, three to each side of the arch.
Each keyboard attack picks two out of the stick, then puts them back swapped.
The press closes at the drop and sends a reversed print through to the back.
Bass rolls ink back over the letters. Later it is the gaps that print."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Permutate", "artist": "Haywyre & Zeros", "bpm": 120.0, "seconds": 244}
SWATCHES = {"ink": "#6711ff", "type": "#ab5aff", "pick": "#ff7805", "paper": "#fff5c0"}
KNOBS = {"tracking": Knob(.134,.04,.22), "roller": Knob(1.,.35,1.7)}
PADS = {"print": Pad("fire","paper"), "mirror": Pad("toggle","pick")}
WORD = (0,1,2,3,4,5,6,5,1)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    deep = cube.rails & (np.abs(z)<np.abs(x))
    flat = cube.rails & ~deep
    arch = cube.posts | (flat & (y>0))
    # Read from the left foot up, across the top, then down the right.
    group = np.where(cube.posts,np.where(x<0,0,2),1)
    along = np.where(cube.posts,np.where(x<0,y,-y),x)
    pos = 3*group + np.clip((along*1.3+1)*1.5,0,2.999)
    def forme(front):
        i = np.flatnonzero(arch & ((z>0)==front))
        return i, pos[i].astype(int), (pos[i]%1).astype(np.float32), (np.abs(z[i])>.91)
    corners = np.flatnonzero(cube.corners & (z>0))
    bed = np.flatnonzero((flat | deep) & (y<0) & (z>-.74))
    return dict(score=Score(), hero=Hero("lead",301,790), front=forme(True), back=forme(False),
                corners=corners, cross=cube.diagonals[corners], hand=(x[corners]*y[corners]>0),
                depth=np.flatnonzero(deep), z=z[deep], up=y[deep]>0, right=x[deep]>0,
                bed=bed, u=np.where(deep,z,x)[bed], letters=np.array(WORD),
                pick=np.zeros(9,np.float32), start=0, press=99., kick=9., snap=9., note=9.,
                clock=0., pitch=.5, cursor=0, low=0., turn=0., count=0)


def lay(rgb, i, colour, mask):
    j = np.flatnonzero(mask>.01)
    k, a = i[j], mask[j].astype(np.float32)
    for channel in range(3):
        rgb[k,channel] += colour[channel]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",301,790), start=0, press=99., kick=9., snap=9., note=9.,
                 clock=0., pitch=.5, cursor=0, low=0., turn=0., count=0)
        v["pick"].fill(0)
        v["letters"][:] = WORD
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["press"] += b
    if s.drop or f.pad["print"].pressed:
        v.update(press=0., start=e.beats)
        v["letters"][:] = WORD[::-1]
        v["pick"].fill(0)
    a = v["press"]
    n = e.beats-v["start"]
    flip, row, act = n//8%2, n//16%2, s.scene%4
    mirror = bool(row) ^ f.pad["mirror"].active ^ (a<8)
    stamp = min(1.,max(0.,(11-a)/3))
    go = max(s.drive,stamp)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.145))
    bass = v["low"]
    v["turn"] += b*(.19+.58*bass)*f.knob["roller"]*(1-2*flip)
    v["note"] += b
    v["pick"] *= np.exp(-b/.56)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.145 and v["note"]>.21):
        # Pitch chooses the type case. The return stroke advances the
        # compositor to another edge. Duplicate E and T have identical cuts.
        here = min(8,int(h.pitch*9))
        other = (here+(3,5,4,6)[act]*(1-2*flip)+v["count"]%2)%9
        letters = v["letters"]
        while letters[other]==letters[here]:
            other = (other+1)%9
        letters[here], letters[other] = letters[other], letters[here]
        v["pick"][other], v["pick"][here] = .71,1.
        v.update(cursor=here, note=0., pitch=h.pitch, count=v["count"]+1)
    k, clap = v["kick"],v["snap"]
    # The bed rolls in on the bass, with a traveling gap hit by the kick.
    i,u = v["bed"],v["u"]
    d = np.abs(u) if not row else np.abs(u-.19*np.sin(v["turn"]))
    ink = np.cos(8.1*u-5*v["turn"]) > .67-.68*bass
    blow = np.abs(d-.81*min(1.,k*1.42)) < .19+.06*stamp
    lay(rgb,i,c["ink"],ink*(.28+.64*go))
    lay(rgb,i,c["pick"],blow*(.26+.71*go)*max(0.,1-k))
    # The platen rides the four depth rails. A snare releases the two
    # diagonal catches and the open hat skips along the ratchet.
    i,z = v["depth"],v["z"]
    pair = (v["right"] ^ v["up"]) == bool(flip)
    where = .76-1.55*min(1.,clap*1.5)
    stroke = np.abs(z-where)<.26
    lay(rgb,i,c["type"],stroke*(pair | (stamp>.1))*(.23+.78*go)*max(0.,1-clap))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,e.air*4)*max(0.,1-abs(phase-.5)*5)
    lay(rgb,i,c["paper"],(~pair)*(np.cos(19*z)>.42)*hat*.71)
    if stamp:
        mark = np.abs(z-.81+1.62*(a%2)/2)<.31
        lay(rgb,i,c["pick"],mark*stamp)
    i = v["corners"]
    latch = v["hand"] == bool((n//2+row)%2)
    lay(rgb,i,c["ink"],latch*(~v["cross"])*(.32+.61*go))
    lay(rgb,i,c["pick"],(~latch)*v["cross"]*(.06+.85*e.crack+.5*stamp))
    rgb *= s.light
    # Each letter has a shoulder and one notch in a distinct position.
    # Lifting a slug takes its centre out first, leaving two orange serifs.
    for rear in (False,True):
        if rear and go<.28:
            continue
        i, cell, r, high = v["back" if rear else "front"]
        index = 8-cell if mirror ^ rear else cell
        glyph = v["letters"][index]
        local = 1-r if mirror ^ rear else r
        cut = .26+.078*glyph
        pick = v["pick"][index]
        pull = .5*(1-np.cos(2*np.pi*pick))
        border = f.knob["tracking"] + .16*pull
        body = np.abs(local-.5)<.5-border
        notch = np.abs(local-cut)<.09
        if act==2 or (act==3 and row):
            notch = np.abs(local-.5)<.09+.016*glyph
        face = body & ~notch
        if rear:
            band = (np.abs(cell-((n//2)%9))<1.6) | (stamp>.2)
            lay(rgb,i,c["type"],face*band*high*(.27+.35*stamp)*go*s.light)
            continue
        roll = np.cos(cell*(1.4 if act!=1 else 2.5) - 4*v["turn"] + .8*local)
        cover = (roll > .28-.93*bass) | high | (stamp>.1)
        if act==3 and row:
            cover = (roll>.12-.67*bass) | ~high
        # Leave room for the next pair. The blank moves between columns
        # on the main beat and folds across the middle in the reply.
        blank = (cell == (4*n)%9) | ((cell%3==n%3) & (act==1))
        if act==2:
            blank = (cell//3==(n//2)%3)
        if act==3:
            blank = (np.abs(cell-4)==n%5)
        cover &= (~blank | (stamp>.25))
        wet = (.32+.45*go+.23*stamp)*(.74+.26*roll)
        lay(rgb,i,c["ink"],face*cover*wet*(1-.92*pick)*s.light)
        lay(rgb,i,c["type"],notch*high*(~blank)*(.17+.23*go)*s.light)
        light = np.maximum(pick,.76*h.level*(index==v["cursor"]))
        lay(rgb,i,c["pick"],body*light*1.62*s.hero_light)
        lay(rgb,i,c["paper"],(np.abs(local-cut)<.11)*light*s.hero_light)
        if stamp:
            # The negative impression travels outwards from the centre.
            travel = np.abs(cell-4) if s.drops<2 else 4-np.abs(cell-4)
            printhead = np.abs(travel-(a%4)*1.6)<1.1
            lay(rgb,i,c["paper"],((~body & high) | (printhead & notch))*stamp*.84)
            lay(rgb,i,c["pick"],face*printhead*stamp*.92)
    rgb *= min(1.,.22+3.4*f.energy)*(.16+.84*np.clip(s.togo/8,0,1))
