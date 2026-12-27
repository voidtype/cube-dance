"""Three girders make an impossible triangle projected onto the square proscenium.
Each has its nose above its neighbour and its heel below the previous one.
Jeremih picks out the false joint in chalk. The sub bends it out of sight.
The drop tears that joint apart exposing long red tenons going away into
the dark. Next time all three part and the far ends counter-rotate."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Just Can't - Chris Lorenzo Remix", "artist": "Crookers/Jeremih/Chris Lorenzo", "bpm": 128.0, "seconds": 281}
SWATCHES = {"brick": "#ff3010", "plaster": "#ffb665", "soot": "#715475", "chalk": "#fff4da", "cut": "#ff1203"}
KNOBS = {"sag": Knob(1., 0., 1.55), "turn": Knob(1., .2, 2.2)}
PADS = {"break": Pad("fire","cut"), "inside out": Pad("toggle","plaster")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Project the three corners to a square, preserving the angular order.
    angle = (np.arctan2(x,y) * (1.5 / np.pi)).astype(np.float32)
    rim = np.maximum(abs(x),abs(y))
    frames = []
    for sign in (1,-1):
        i = np.flatnonzero(sign*z > .80)
        frames.append((i, angle[i], x[i], y[i], rim[i]>.926, cube.diagonals[i]))
    i = np.flatnonzero(abs(z)<=.80)
    return dict(hero=Hero("voice",295,680), score=Score(), frames=frames,
                rails=(i,z[i],x[i],y[i],angle[i]), time=0., turn=0., kick=9., clap=9.,
                joint=0, note=9., split=99., push=0., bass=0., first=0, side=1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9., clap=9., note=9., split=99., first=0, push=0., bass=0.,
                 hero=Hero("voice",295,680))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats, turn=.375 if s.drops%2 else .0, joint=0, push=0.)
    if s.drop or f.pad["break"].pressed:
        v["split"] = 0.
    else:
        v["split"] += b
    n = e.beats-v["first"]
    flip = (-1 if (n//8%2) ^ f.pad["inside out"].active else 1)
    act = (s.scene+s.drops)%4
    t = v["split"]
    open_ = min(1.,max(0.,(9-t)*.6))
    go = max(s.drive, open_)
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v["side"] *= -1
        v["clap"] = 0.
    else:
        v["clap"] += b
    if h.note or f.pad["break"].pressed:
        v["note"] = 0.
        v["joint"] = (v["joint"] + (1 if h.pitch<.50 else 2))%3
    else:
        v["note"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    low = min(1.,v["bass"])
    if e.kick:
        v["push"] += flip*(.12+.09*(act==2))
    lurch = v["push"]*(1-np.exp(-b/.14))
    v["push"] -= lurch
    v["turn"] = (v["turn"]+f.knob["turn"]*(lurch+b*flip*(.026+.062*go+.10*open_)))%3
    voice = max(np.exp(-v["note"]/.39), h.level*.80)
    gap = open_*(.68+.23*np.cos(t*np.pi))
    sag = f.knob["sag"]*(.07+.28*low)*np.sin(v["time"]*.61)
    gain = s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    colours = np.array([c["brick"],c["plaster"],c["soot"]*1.24],np.float32)
    # The far face is only the return of each beam until the joint comes apart.
    for back,(i,a,x,y,out,lace) in enumerate(v["frames"]):
        turn = v["turn"]
        if back:
            turn = (-turn if s.drops%2==0 or act==3 else turn) + .36 + .22*low
        u = a-turn+sag*x*(1-.4*y) + (.13*e.crack*np.sign(x) if n//16%2 else 0.)
        if act==2:
            u = u+.17*np.sin(4.19*a+v["time"]*.72)
        which = np.floor(u).astype(int)%3
        q = u-np.floor(u)
        joint = (which+(q>.5))%3
        dist = np.minimum(q,1-q)
        bad = joint==v["joint"]
        split = gap*(1. if s.drops%2==0 else (.26+.74*bad))
        # One rod projects beyond the cut. The inner heel ducks underneath.
        cut = .097+.067*(~out)+.29*split+.098*(1-go)
        solid = (dist>cut)&(out | (dist<.21+.12*low) | lace)
        if back:
            solid &= (dist<.12+.055*go+.28*open_) & (go>.35)
        edge = abs(dist-cut)<(.035+.026*open_)
        ink = (.36+.32*go+.28*open_+.13*e.thump)*(.62 if back else 1.)
        if back:
            edge &= (go>.35)&out&(open_>.1)
            solid &= (open_>.1) | (which==v["joint"])
        tone = colours[which]
        body = solid*(.58+.42*out)*ink*(1-.29*voice)
        light = tone*body[:,None]+edge[:,None]*c["cut"]*(.39+.54*go+.22*open_)
        if not back:
            if s.calm>3 or (s.opened<20 and not s.drops):
                light[which==(v["joint"]+1)%3] = 0.
            # Kick drives a shoulder along the three members, from heel to toe.
            k = v["kick"]
            run = q if flip>0 else 1-q
            shoulder = (abs(run-(.12+1.24*k))<.119)&(dist>cut)
            light += shoulder[:,None]*c["brick"]*(.43+.50*go)
        rgb[i] = light*gain
        if not back:
            # Every syllable exposes both sides of a butt joint in plaster.
            mouth = bad & (dist>cut-.047) & (dist<cut+.092+.13*voice)
            rgb[i[mouth]] = c["chalk"]*((.42+.68*voice)*s.hero_light)
    # Tenons extend into depth. A clap knocks a block clean out on opposite diagonals.
    i,z,x,y,a = v["rails"]
    off = abs((a-v["turn"]+.5)%1-.5)
    depth = .80-z
    reach = .04+.53*low+.27*e.thump+open_*1.05-.85*off
    tenon = (depth<reach)&(depth>.065)
    clap = ((x*y>0)==(v['side']>0)) & (abs(z-v["side"]*np.sign(x*y)*(.8-v["clap"]*2.6))<.26)
    hats = (abs(z+.36)<.107)&(y>0)
    level = (.32+.5*go+.15*open_)*gain
    rgb[i] += (tenon*level)[:,None]*c["cut"]
    rgb[i] += (clap*level)[:,None]*c["plaster"]
    rgb[i] += (hats*min(1.,2*e.air)*gain)[:,None]*c["chalk"]
    rgb *= min(1.,.16+3.3*f.energy)
