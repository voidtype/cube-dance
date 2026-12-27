"""From Memory. A silver pencil draws the street, missing a different piece on
each pass. Each high note picks up the point and starts a new line. The kick
stamps a doorstep, the break rubs out the eaves and bass pulls the houses closer.
In the gap only the pencil and its old construction lines survive. One whole
window comes back in butter yellow at the drop. Its shutters bang open and the
neighbouring houses lean in. Next time the light spills out of both windows."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "From Memory - Matrix Remix", "artist": "Mistabishi", "bpm": 174.0, "seconds": 450}
SWATCHES = {"pencil": "#9ba9be", "slate": "#49567e", "point": "#effcff",
            "butter": "#ffbd39", "lamp": "#fff3ab"}
KNOBS = {"Hatching": Knob(1., .35, 1.6), "Shutters": Knob(1., .45, 1.4)}
PADS = {"Redraw": Pad("fire", "point"), "Lamplight": Pad("hold", "butter")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unroll the facade from the left doorstep, clockwise, in edge lengths.
    left = x < 0
    vertical = cube.posts | (cube.corners & (abs(x) > abs(y)))
    side = np.where(vertical, np.where(left, 0, 2), np.where(y > 0, 1, 3))
    along = np.choose(side, (y, x, -y, -x)) * .5 + .5
    loop = (side + along).astype(np.float32)
    faces = []
    for sign in (1, -1):
        i = np.flatnonzero(z * sign > .74)
        edge_angle = side[i].astype(np.float32)
        faces.append((i, loop[i], side[i].astype(np.int8), along[i], cube.diagonals[i],
                      z[i]*sign > .89, cube.corners[i], np.sin(edge_angle), np.cos(edge_angle)))
    j = np.flatnonzero(abs(z) <= .74)
    return dict(h=Hero("lead", 345, 990), score=Score(), faces=faces,
                streets=(j, z[j], np.sign(x[j]), np.sign(y[j])),
                scratch=cube.rng.uniform(-.025,.025,cube.n).astype(np.float32),
                time=0., tip=0., target=0., pitch=.4, ink=9., kick=9., rub=9.,
                wet=0., strokes=0, start=0, hand=1, lamp=0., copy=9., act=0)


def draw(rgb, i, col, power):
    lit = np.flatnonzero(power>.015)
    if lit.size:
        rgb[i[lit]] += col*power[lit,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",345,990), kick=9., rub=9., ink=9., lamp=0.,
                 start=0, strokes=0, target=0., tip=0., wet=0., copy=9., act=0)
    h = v["h"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, act=s.drops, lamp=1.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind == "chorus" and (not k or f.track.phrases[k-1].kind != "chorus")
                           for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    wide = min(1., max(0., (12-s.since)/3))
    go = max(s.drive, wide)
    second = v["act"] >= 2
    v["time"] += dt
    t = v["time"]
    v["wet"] += (e.rumble-v["wet"])*(1-np.exp(-dt/.14))
    low = v["wet"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["rub"] = 0. if e.snap else v["rub"]+dt
    if e.snap:
        v["hand"] *= -1
    v["copy"] = 0. if f.pad["Redraw"].pressed else v["copy"]+dt
    v["ink"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["ink"]>.32):
        v["strokes"] += 1
        edge = (0, 1, 2, 1, 3, 0, 2, 3)[v["strokes"]%8]
        v.update(ink=0., pitch=h.pitch, target=edge+.18+.64*h.pitch)
    if v["ink"] > 1.:
        v["target"] += dt*(.18+.38*go)*(-1 if n//16%2 else 1)
    v["tip"] += ((v["target"]-v["tip"]+2)%4-2)*(1-np.exp(-dt/.095))
    tip = v["tip"] if v["copy"]>4 else v["copy"]
    shine = max(h.level, np.exp(-v["ink"]/.53), float(v["copy"]<4))
    on = max(wide, s.storm if v["act"] else 0., float(f.pad["Lamplight"].held))
    v["lamp"] += (on-v["lamp"])*(1-np.exp(-dt/.65))
    lamp = v["lamp"]
    phase = (s.scene+second*2)%4
    k, rub = v["kick"], v["rub"]
    push = max(0., 1-k/1.15)
    light = s.light*(.24+.76*min(1., max(0.,s.togo/8)))
    for back, (i,u,edge,a,cross,outer,corner,sn,cs) in enumerate(v["faces"]):
        if back and not (second and lamp>.5):
            continue
        # The missing wall changes each time the sketch is rubbed down.
        d = (tip-u+2)%4-2
        missing = (n//8+back+phase)%4
        gap = np.abs((u-missing-.5+2)%4-2)
        wobble = .055*np.sin(t*1.6+u*5)+v["scratch"][i]
        skip = .15*(np.sin(t)*cs+np.cos(t)*sn)
        line = (gap>.65+wobble) & (outer != bool(back)) & ~cross & (corner | (a<.35+skip) | (a>.55+.13*np.sin(t+edge)))
        hatch = ((u*8+.25*np.sin(t)+wobble)%1 < .15*f.knob["Hatching"])
        charcoal = (line*.8 + hatch*(~outer)*.6*(edge==missing))*(.46+.35*go)
        # Pairs of sashes. On the return one slides up while the other falls.
        reach = (.085+.17*low+.09*push)*f.knob["Shutters"]
        cut = abs(a-.5)
        if phase == 1:
            cut = abs(a-.5-.24*np.sin(t*1.7+edge*1.57))
        elif phase == 2:
            cut = abs(a-.5-.31*np.cos(t*1.3)*np.where(edge==0,1.,-1.))
        elif phase == 3:
            cut = abs(cut-.26)
            reach *= .54
        aperture = (cut<reach) & ~corner
        reveal = max(0.,1-s.since/2)
        glass = (aperture | (outer & ~cross & (gap>.66) & (cut>.32)) | (reveal>.35))
        gold = lamp*(.42 if back and second else .12 if back else 1.)
        frame = glass*(.55+.25*low+.22*wide) + cross*(.42+.42*e.air)
        if back:
            draw(rgb,i,c["butter"],frame*gold*(edge%2==n//4%2)*light)
            continue
        # Snare pulls a broad eraser through a lintel, leaving a torn edge.
        swipe = np.where(edge==1, a, np.where(edge==2,1+a,a-1))
        if v["hand"]<0:
            swipe = np.where(edge==1,1-a,np.where(edge==0,2-a,-a))
        dist = swipe-1.9*rub
        erase = (dist<.06) & (dist>-.55) & (rub<1.1)
        contrast = (1-.86*erase*go)*(1-.3*shine)
        # Assemble the four pigments in one pass over the front.
        step = abs((u-3.5+2)%4-2)
        stamp = (abs(step-.12-.98*min(k,1))<.235)*(push*go*light)
        nib = np.clip((.085+.065*shine-abs(d))*22,0,1)
        trail = (d>0)*(d<.43)*(1-d/.44)
        point = (nib*(.73+.65*shine)+trail*.46)*s.hero_light
        grey = charcoal*(1-.84*lamp)*contrast*light
        warm = frame*gold*contrast*light
        white = (abs(dist)<.13)*go*max(0.,1-rub)*light
        if lamp>.5:
            hot = stamp+point
        else:
            grey += stamp
            white += point
            hot = 0.
        for channel in range(3):
            rgb[i,channel] = (grey*c["pencil"][channel]+warm*c["butter"][channel]
                              +white*c["point"][channel]+hot*c["lamp"][channel])
    # Perspective lines. Each bass accent bends the row in towards the window.
    i,z,x,y = v["streets"]
    lean = (.23+.16*np.sin(t*.8))*x*y*(-1 if n//8%2 else 1)
    ridge = z+lean-.95*low+.42
    bars = ((ridge*2.6)%1<.22*f.knob["Hatching"])
    draw(rgb,i,c["slate"], bars*(.20+.38*go)*(y*x>0)*light)
    draw(rgb,i,c["butter"] if lamp>.45 else c["pencil"],
         (abs(ridge)<.08+.12*low)*go*(.4+.42*low)*light)
    if wide:
        spill = abs(z-.75+1.5*((s.since*.54+.21*x+.12*y)%1))
        draw(rgb,i,c["lamp"], (spill<.14)*.66*wide)
    rgb *= min(1.,.22+3*f.energy)
