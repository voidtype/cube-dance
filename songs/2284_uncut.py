"""Dlareme. Cut an emerald backwards. The facets of a slowly turning
octagon catch the lead one at a time. Bass tilts the table, kick presses
the bevels together, a clap sends a reflection across the fault.
Over each phrase the edges cloud over. Two cut halves draw apart and fly
back together on the drop, healing into one rolling river pebble with
a sharp green inclusion. Each return heals a different fault."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dlareme", "artist": "Don Glori", "bpm": 118.01, "seconds": 367}
SWATCHES = {"bottle": "#007b32", "emerald": "#00e963", "moss": "#78ae56",
            "river": "#507543", "fire": "#dbffb9"}
KNOBS = {"tilt": Knob(1,.25,2.), "polish": Knob(1,.45,1.45)}
PADS = {"heal": Pad("fire","emerald"), "split": Pad("hold","moss")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = cube.rails & (abs(z)<abs(x))
    i = np.flatnonzero(~side & (z>0))
    j = np.flatnonzero(side)
    k = np.flatnonzero(~side & (z<0) & ~cube.corners)
    xx, yy = x[i], y[i]
    # The same four axes serve as the cleavage planes and as paths
    # for the reflected light.
    normals = [(xx,yy),(yy,-xx),((xx+yy)*.707,(yy-xx)*.707),((xx-yy)*.707,(xx+yy)*.707)]
    vein = .55+.26*np.sin(xx*17+yy*9+z[i]*13)+.19*np.cos(xx*11-yy*14)
    return dict(score=Score(),hero=Hero("lead",390,1080), normals=normals,
                front=(i,xx,yy,1-z[i],vein,cube.diagonals[i],np.arctan2(yy,xx)),
                sides=(j,(1-z[j])*.5,np.sign(x[j]*y[j]),np.sign(y[j])),
                far=(k,x[k],y[k],cube.posts[k]), low=0.,clock=0.,angle=0.,spark=0.,
                note=9., kick=9., snap=9., step=0, pin=.5, bank=1, fault=0,
                close=99., split=0., flow=0., anchor=0, grit=0.)


def add(rgb,i,tone,power):
    j = np.flatnonzero(power>.009)
    if j.size:
        rgb[i[j]] += power[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(low=0.,clock=0.,angle=0.,spark=0.,note=9.,kick=9.,snap=9.,step=0,
                 fault=0,close=99.,split=0.,flow=0.,anchor=0,grit=0.,hero=Hero("lead",390,1080))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["close"] += b
    if s.drop or f.pad["heal"].pressed:
        v.update(anchor=e.beats, close=0., split=.62, grit=1.)
    age = v["close"]
    n = e.beats-v["anchor"]
    scene, roll, flip = n//32%4, n//16%2, n//8%2
    if age>16:
        # Cueing into the last verse still gives the diagonal fracture.
        turns = s.drops
        if f.track and f.track.phrases and f.track.elapsed is not None:
            phrases = f.track.phrases
            turns = sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                        for j,p in enumerate(phrases) if p.time<=f.track.elapsed)
        v["fault"] = turns%4
    impact = min(1.,max(0.,(11-age)/3))
    go = max(impact,s.drive)
    t = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["bank"] *= -1
    k, snap = v["kick"],v["snap"]
    kick = np.exp(-k/.36)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.23))
    low = v["low"]
    v["angle"] += b*(.035+.082*low*go+.05*impact)*f.knob["tilt"]*(-1 if roll else 1)
    v["flow"] += b*(.045+.12*go+.08*low)
    a = v["angle"]
    v["note"] += b
    if h.note or (h.on and abs(v["pin"]-h.pitch)>.165 and v["note"]>.27):
        # Each attack refracts through a new face. Held notes slide only
        # within that face instead of flickering across several.
        v["step"] = (v["step"]+(1-2*flip)*(1+int(h.pitch*3)))%8
        v.update(note=0.,pin=h.pitch,spark=a)
    voice = max(np.exp(-v["note"]/.57),h.level)
    fire = v["step"]*TAU/8+.32*(h.pitch-.5)+.42*(a-v["spark"])
    open_ = min(1.,max(0.,(12-s.togo)/11))
    target = .61 if f.pad["split"].held else .53*open_
    v["split"] += (target-v["split"])*(1-np.exp(-b/(.36 if age<2 else 1.1)))
    wear = min(.76,.16*(n//8%5)+.23*open_)
    v["grit"] += (max(impact,wear)-v["grit"])*(1-np.exp(-b/2.2))
    grit = v["grit"]
    power = (.32+.68*min(1.,3*f.energy))*s.light*(1-.79*open_)
    i,x,y,depth,vein,diag,angle = v["front"]
    u,w = v["normals"][v["fault"]]
    # Move the halves along their fracture normal, then turn the stone
    # in the plane of the front face. Offset rows are the steps in depth.
    free = abs(u)-v["split"]
    p = np.sign(u)*free
    ca,sa = np.cos(a),np.sin(a)
    ax = abs(p*ca+w*sa) / (1.11+.11*low)
    ay = abs(w*ca-p*sa) / (.89+.08*np.sin(.32*t))
    square = np.maximum(np.maximum(ax,ay),.634*(ax+ay))
    pebble = np.sqrt(ax*ax+ay*ay)*.95+.037*(vein-.5)
    shape = square+(pebble-square)*grit
    distance = shape+.32*depth-.085*low-.093*kick*go
    # Brightest at two broken bevels. A kick closes their gap then
    # a second, narrower reflection slips away on the snare.
    bevel = .932+.06*np.sin(t*.35)+.025*(scene-1)
    gap = .213-.093*kick*go
    d = np.minimum(abs(distance-bevel),abs(distance-bevel-gap))
    show = (free>=0)&(~diag | (grit>.55))
    face = np.clip((.049+.019*go+.032*grit-d)*42,0,1)*show
    facet = .5+.5*np.cos(4*(angle-a)+.8*roll)
    shimmer = .4+.35*facet+.25*low
    stone = c["bottle"]*(1-grit)+c["river"]*grit
    add(rgb,i,stone,face*power*(shimmer+.35*impact)*(.75+.46*vein))
    polish = np.clip((.03+.012*low-d)*68,0,1)*show
    add(rgb,i,c["emerald"],polish*power*(1-.72*grit)*(.47+.44*facet)*f.knob["polish"])
    if snap<1.25:
        streak = abs(w*v["bank"]+1.04-2.27*snap)
        add(rgb,i,c["moss"],np.clip((.25-streak)*14,0,1)*show*go*power*.78)
    # When the crack closes, the energy of the join rolls out through
    # the pebble in a pair of diminishing green rings.
    if impact or v["split"]>.025:
        seam = abs(free)<.083+.08*impact
        add(rgb,i,c["emerald"],seam*power*(.68+.41*impact)*show)
        wave = abs(free-(age%4)*.39)
        add(rgb,i,c["emerald"],np.clip((.214-wave)*12,0,1)*impact*power)
        add(rgb,i,c["fire"],(wave<.046)*impact*power*.58)

    # Side facets. Two oblique green reflections travel inwards
    # at different rates, broken on the hats like light on water.
    j,z,side,top = v["sides"]
    along = z if not flip else 1-z
    q = along*2.2-.32*side*np.sin(a)+top*v["flow"]
    d = abs(q-np.rint(q))
    bevel = (d<.08+.06*low) & ((side==v["bank"]) | ((top>0)&bool(impact)))
    add(rgb,j,c["bottle"],bevel*power*(.32+.77*go))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,4*e.air)
    add(rgb,j,c["moss"],(d<.056)*power*hat*.86)
    bolt = abs(z-1.22*k)
    add(rgb,j,c["emerald"],np.clip((.151-bolt)*14,0,1)*go*power*(.42+.37*low))
    if impact:
        add(rgb,j,c["river"],(abs(z-.51)<.082)*impact*power)
    j,xx,yy,posts = v["far"]
    shadow = abs(xx*np.cos(a*.7)+yy*np.sin(a*.7))
    add(rgb,j,c["bottle"],(abs(shadow-.69)<.21)*(posts==bool(roll))*go*power)
    if impact:
        add(rgb,j,c["moss"],(shadow<.33)*impact*power*.86)

    # One clean glint slides across the glass. As the green vanishes
    # from the outside this last inclusion remains.
    arc = abs(angle-fire)
    arc = abs(arc-TAU*np.rint(arc/TAU))
    width = .20+.097*voice+.055*impact
    ray = np.clip((width-arc)*13,0,1)
    q = i[arc<width+.10]
    rgb[q] *= .09
    glint = (.48+.59*voice)*s.hero_light*(1-.54*open_)
    add(rgb,i,c["emerald"],ray*glint)
    add(rgb,i,c["fire"],(arc<.067+.047*voice)*glint*f.knob["polish"])
