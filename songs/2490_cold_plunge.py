"""Sweat. A ladleful on the red stones for every syllable, curling up one
doorpost and along the lintel. The clap shakes condensation off the ceiling.
The door flies open on the drop and a bucket of blue water tips over the crowd.
Later pours split left and right, then rebound off the floor in sheets. The
stones keep boiling it away until only the little pine benches are left."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Sweat - Snoop Dogg vs David Guetta Remix", "artist": "Snoop Dogg, David Guetta", "bpm": 130.0, "seconds": 194}
SWATCHES = {"coal": "#ff2605", "pine": "#ff8b22", "hiss": "#fff1cb", "ice": "#007bff", "foam": "#61faff"}
KNOBS = {"boil": Knob(1., .35, 1.65), "flow": Knob(1., .6, 1.6)}
PADS = {"ladle": Pad("fire", "hiss"), "drench": Pad("fire", "ice")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unfold the door into a U, from the stove to the opposite foot.
    # Leave the inside of the truss dark, including the back of each jamb.
    trim = (z>.76) | ((z>-.55) & cube.rails)
    edge = (~a.corner | cube.diagonals | (z>.98))
    front = np.flatnonzero((z>.76) & (a.post | cube.top) & edge)
    u = np.where(a.post, np.where(x<0, 1+y, 5-y), 3+x)
    dist = np.where(cube.rails, np.minimum(abs(x),abs(z)), 1.)
    wood = np.flatnonzero(a.post & (z<0))
    return dict(score=Score(), voice=Hero("voice",285,740), post=np.flatnonzero(a.post),
                floor=np.flatnonzero(~a.post & cube.bottom & trim & edge), roof=np.flatnonzero(~a.post & cube.top & trim & edge),
                front=front, u=u[front], wood=wood, x=x,y=y,z=z, dist=dist, diag=cube.diagonals,
                grain=a.grain, lane=a.lane.astype(np.float32), time=0., splash=99., beat=0,
                kick=9., snap=9., hiss=[], side=1, drop=0, note=9., pitch=.4)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",285,740), hiss=[], splash=99., kick=9., snap=9., note=9., beat=0, drop=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["beat"] += e.beat
    if s.drop or f.pad["drench"].pressed:
        v.update(splash=0., beat=0, drop=v["drop"]+1)
        if s.drop and f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    t,n = v["time"],v["beat"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,clap = v["kick"],v["snap"]
    age = v["splash"]
    v["splash"] += b*f.knob["flow"]
    wet = min(1., max(0., (10-age)/2))
    go = max(s.drive, wet)
    split = v["drop"]%3
    swap = n//8%2
    heat = f.knob["boil"]
    alive = min(1.,.15+3*f.energy)
    x,y,z = v["x"],v["y"],v["z"]

    def add(i, amount, colour):
        j = np.flatnonzero(amount>.01)
        q = i[j]
        w = amount[j].astype(np.float32)
        for channel in range(3):
            rgb[q,channel] += w*colour[channel]

    # Each kick knocks a pair of hot stones apart, bass opens their seams.
    i = v["floor"]
    d = v["dist"][i]
    low = min(1., e.rumble)
    active = (x[i]>0)==bool(swap)
    bank = np.where(z[i]>.69, 1., .25+.43*go)
    stones = (d > .72-.27*low) & ((v["grain"][i]>.28) | v["diag"][i])
    pulse = .25+.45*low+.35*e.thump
    fire = stones*bank*pulse*heat*np.where(active, 1., .04+.14*go)
    seam = abs(d-(.16+.85*min(1., k*1.7)))<.145
    add(i, (fire*(1-.92*wet)), c["coal"])
    add(i, (seam*bank*go*max(0.,1.-k)*1.25), c["pine"])

    # Three slatted benches. Steam runs over them from the top down.
    i = v["wood"]
    strip = abs(y[i]-.055*np.sin(t*.46+x[i]) - .51*np.rint(y[i]/.51))
    add(i, ((strip<.059+.029*low)*(.22+.26*low)*(1-.93*wet)), c["pine"])

    # The door top collects beads. Claps shake a cold wave off both ends.
    i = v["roof"]
    d = v["dist"][i]
    ring = abs(d-min(1.,1.85*clap))<.18
    beads = (np.cos(17*d+2*t)>.56) & (z[i]>.7)
    high = (.25+.75*go)*np.where(z[i]>.67, 1., .57)
    add(i, (ring*max(0.,1-clap)*high), c["foam"])
    add(i, (beads*(.27+.55*e.air+.18*h.shine)*(1-wet)), c["ice"])
    i = v["post"]
    front = z[i]>0
    down = 1-y[i]
    drip = 2.5*clap**2 - down - .24*v["lane"][i]
    add(i, (np.clip(1.-abs(drip)*4.6,0,1)*go*front), c["foam"])
    # Boiling up from the grate in a pair of ragged tongues.
    lift = .17+.44*low+.31*e.thump+.13*np.sin(7*v["lane"][i]+3*t)
    leg = np.where((x[i]>0)==bool(swap), 1., .05+.06*go)
    add(i, ((1+y[i]<lift)*leg*front*(.28+.62*go)*heat*(1-.93*wet)), c["coal"])

    # Water arcs over the lintel, drops at different speeds on each strip,
    # then skips across the floor. Later buckets break into two or bounce.
    if wet:
        cycle = age%2
        for key in ("roof","post","floor"):
            i = v[key]
            delay = (.46*(x[i]>0) if split==2 else .12*abs(x[i]))+.17*v["lane"][i]
            fall = cycle-delay
            if key=="roof":
                dist = v["dist"][i]
                sheet = np.clip(1.55-2.55*abs(fall-.30*dist),0,1)
            elif key=="post":
                pos = np.clip((fall-.12)*1.06,0,1.4)**2*2
                if split==0:
                    pos = 2-abs(2-pos)
                dist = pos-(1-y[i])
                sheet = np.clip(1.23-abs(dist-.22)*1.69,0,1)
            else:
                dist = v["dist"][i]
                sheet = np.clip(1.3-4*abs(fall-1.02-.35*(1-dist)),0,1)
            crest = (sheet>.72) & (v["grain"][i]>.46)
            light = wet*np.where(z[i]>.55,1.,.50)
            add(i, sheet*light, c["ice"])
            add(i, crest*light*.72, c["foam"])

    # On later bars the spray stays suspended, combed by the hats.
    if go>.25 and wet<1:
        i = v["roof"]
        teeth = np.sin((12+5*(n//16%2))*v["dist"][i]+t*(1-2*swap))>.34
        add(i, (teeth*go*(.32+.62*e.air)*(1-wet)*np.where(z[i]>.6,1.,.53)), c["ice"])
    rgb *= alive*s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)

    # A separate puff for each syllable, with a white lip and a torn tail.
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.35) or f.pad["ladle"].pressed:
        v["side"] *= -1
        v["note"],v["pitch"] = 0.,h.pitch
        v["hiss"] = v["hiss"][-1:]+[[0.,v["side"],h.pitch]]
    i = v["front"]
    fog = np.zeros(len(i),np.float32)
    for puff in v["hiss"]:
        a,sign,pitch = puff
        puff[0] += b
        d = v["u"] if sign>0 else 6-v["u"]
        pos = .43+(1.72+.9*pitch+.35*go)*a
        gap = pos-d+.19*np.sin(7*v["lane"][i]+4*a)
        mist = np.clip((gap+.13)*6,0,1)*np.clip(1.1-gap/(.23+.26*heat),0,1)
        fog = np.maximum(fog,mist*min(1.,max(0.,(1.65-a)*1.7)))
    v["hiss"] = [p for p in v["hiss"] if p[0]<1.65]
    add(i, (fog*alive*(1-.48*wet)*s.hero_light*(.7+.42*h.level)), c["hiss"])
