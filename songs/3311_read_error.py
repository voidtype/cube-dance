"""A black square goes click, click, clunk into a floppy drive. The kick
advances the shutter. A tiny green lamp goes steady and blue sectors start
turning behind the slot. Each synth attack steps an ivory head to a new
track. A snare drags the head back. At the read, two beats of real drum
hits spill out as square coloured bits. The second read runs both ways,
with a second copy of the buffer coming in backwards from the other end.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "New Order - Singles (2016 Remaster) - 01-05 Blue Monday (2016 Remaster)", "artist": "", "bpm": 130.27, "seconds": 450}
SWATCHES = {"oxide": "#1653cd", "slate": "#617594", "head": "#fcf4cf",
            "one": "#ff5404", "zero": "#00d5ae", "lamp": "#7dff16"}
KNOBS = {"rpm": Knob(1., .25, 2.), "seek": Knob(1., .25, 1.35)}
PADS = {"eject": Pad("fire", "lamp"), "read": Pad("fire", "one")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    slot = ((abs(y)>.79)&(z>.79)&(abs(x)<.83))
    disk = (abs(z)>.8)&~slot
    i = np.flatnonzero(disk)
    j = np.flatnonzero(slot)
    d = np.flatnonzero(~slot & ~disk)
    # One sector is a quarter of a revolution. The upper and lower slots
    # are cut out of the disk and have their own memory.
    angle = (np.arctan2(y[i],x[i])*(2/np.pi)).astype(np.float32)
    cells = (x[j]+.83)*(8/1.66)
    lamp = np.flatnonzero((x>.82)&(y<-.80)&(z>.87)&cube.diagonals)
    return dict(score=Score(), hero=Hero("lead",410,1130), disk=i, angle=angle, post=cube.posts[i],
                y=y[i], right=x[i]>0, front=z[i]>0, slot=j, upper=y[j]>0, x=x[j],
                cell=np.clip(cells.astype(int),0,7), solid=abs(cells%1-.5)<.37,
                lamp=lamp, rails=d, path=(.82-z[d])/1.64, above=y[d]>0, side=x[d]>0,
                bits=np.zeros(16,dtype=int), last=-1, kicks=0, kick=9., clap=9., hat=9.,
                turn=0., pull=0., seat=0., start=0, read=99., copy=False, clock=0.,
                arm=0., note=9., target=0., pitch=.5, lead=False, eject=99., low=0.)


def add(rgb, i, c, a):
    k = np.flatnonzero(a>.01)
    rgb[i[k]] += a[k,None]*c


def render(f, rgb):
    v,c,a = f.state,f.colour,f.audio
    if f.discontinuity:
        v.update(hero=Hero("lead",410,1130), last=-1, kicks=0, kick=9., clap=9., hat=9.,
                 turn=0., pull=0., seat=0., start=0, read=99., copy=False, clock=0.,
                 arm=0., note=9., target=0., pitch=.5, lead=False, eject=99., low=0.)
        v["bits"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    events = {ev.kind for ev in a.events or ()}
    # Keep the close double kicks which the steadier beat counter misses.
    kick = (e.kick or "kick" in events) and v["kick"]>.155
    snare = (e.snap or "snare" in events) and v["clap"]>.25
    v["kick"] = 0. if kick else v["kick"]+db
    v["clap"] = 0. if snare else v["clap"]+db
    v["hat"] = 0. if "hat" in events else v["hat"]+db
    v["clock"] += db
    v["eject"] += db
    if f.pad["eject"].pressed:
        v.update(kicks=0, eject=0., read=99.)
        v["bits"].fill(0)
    if s.drop or f.pad["read"].pressed:
        v.update(read=0., start=e.beats, seat=1., kicks=max(4,v["kicks"]), eject=99.)
        v["copy"] = s.drops>=2
        if s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
            seq = f.track.phrases
            v["copy"] = sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                            for k,p in enumerate(seq) if p.time<=f.track.elapsed)>1
    else:
        v["read"] += db
    if kick and v["eject"]>1:
        v["kicks"] += 1
        v["pull"] += .19
    if s.calm>8 and s.togo>12 and v["read"]>16:
        v["kicks"] = min(1,v["kicks"])
    v["seat"] += (min(1.,v["kicks"]/4)-v["seat"])*(1-np.exp(-db/.14))
    seat = v["seat"]
    t = v["clock"]
    n = e.beats-v["start"]
    flip, swap, act = n//8%2, n//16%2, s.scene%4
    phase = a.beat if getattr(a,"beat_confidence",0.)>.4 else t%1
    take = v["read"]
    read = max(0.,min(1.,(12-take)*.5))
    go = max(s.drive,read)
    live = max(read, float(s.storm>.67 and take<96))*seat
    low = max(a.bass,e.rumble)
    v["low"] += (low-v["low"])*(1-np.exp(-db/.11))
    bass = v["low"]
    thump = max(0.,1-2*v["kick"])
    slap = max(0.,1-1.38*v["clap"])
    hat = max(max(0.,1-v["hat"]*5),e.air*max(0.,1-6*abs(phase-.5)))
    level = s.light*min(1.,.12+.11*max(0.,s.togo))
    # Clock the buffer on sixteenths. A kick wins a tie with a snare.
    tick = e.beats*4+int(4*phase) if getattr(a,"beat_confidence",0.)>.4 else int(4*t)
    bits = v["bits"]
    if tick!=v["last"]:
        bits[1:] = bits[:-1].copy()
        bits[0] = 1 if bass>.38 else 0
        v["last"] = tick
    bits[0] = max(bits[0], 4 if kick else 3 if snare else 2 if "hat" in events else 0)
    v["note"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.24):
        v.update(note=0., pitch=h.pitch, lead=not v["lead"], target=(round(h.pitch*6)-3)*.192)
    # Heads seek in whole track widths, then rattle either side of the groove.
    target = v["target"]*f.knob["seek"]*(1-slap)+.62*slap*(1-2*flip)
    v["arm"] += (target-v["arm"])*(1-np.exp(-db/.057))
    arm = v["arm"]+(.037 if tick%2 else -.037)*seat*(1-live)
    bite = max(h.level,np.exp(-v["note"]/.43))
    step = v["pull"]*(1-np.exp(-db/.085))
    v["pull"] -= step
    if not f.freeze:
        v["turn"] += (-1 if f.reverse else 1)*f.knob["rpm"]*(step+db*(.08+.32*go+.2*bass))*(1-2*swap)

    # The black sleeve exposes steel-blue arcs through the circular window.
    i = v["disk"]
    front, post, right = v["front"],v["post"],v["right"]
    spin = v["turn"]
    sectors = (v["angle"]*(1+act%2)+np.where(front,-spin,spin+.5))%1
    width = .12+.21*bass+.18*read
    # Only the quadrant under the head reflects off the rear of the
    # drive. On the read the entire platter becomes visible behind it.
    quadrant = (right==v["lead"]) & ((v["y"]>0)==bool(flip))
    shadow = front+(.39+.17*read)*(~front)*go*seat*(quadrant | (read>.1))
    metal = shadow*level*(.28+.44*go+.26*seat)
    track = np.where(right ^ v["copy"],arm,-arm)
    gap = abs(v["y"]-track)
    mask = (sectors<width) & ~(front & post & (gap<.22))
    add(rgb,i,c["oxide"],mask*metal)
    add(rgb,i,c["slate"],(abs(sectors-.65)<.056)*metal*(.38+.61*seat))
    # The raised write-protect tab snaps across the rails, hats hit the teeth.
    j,d = v["rails"],v["path"]
    active = v["above"] ^ bool(flip)
    edge = abs(d-(.08+.78*seat-.25*thump))
    add(rgb,j,c["slate"],(edge<.088)*(.38+.54*thump)*level)
    add(rgb,j,c["oxide"],(abs(d-(1-slap))<.22)*slap*level*(.45+.55*go))
    add(rgb,j,c["head"],((d*7)%1<.22)*hat*active*level)
    if read:
        reverse = v["side"] & v["copy"]
        trail = np.where(reverse,1-d,d)
        add(rgb,j,c["zero"],((trail*4-take)%1<.37)*(trail<.14+take)*read*level)

    # Shutter, hub cutout and data. The lower slot plays the previous two
    # beats on the second read. On alternate bars reverse the tape of hits.
    j,x,up = v["slot"],v["x"],v["upper"]
    radius = abs(x)
    jaw = .18+.52*(1-seat)+.23*thump
    bar = (radius>jaw)*(radius<jaw+.23+.15*bass)
    add(rgb,j,c["slate"],bar*(1-live)*(.54+.37*thump)*level)
    add(rgb,j,c["one"],(abs(radius-jaw)<.11)*thump*(1-.60*live)*level)
    index = np.where(up ^ bool(flip),v["cell"],7-v["cell"])
    if act==2:
        index = np.minimum(index,7-index)*2
    code = bits[index+8*((~up)&v["copy"])]
    power = v["solid"]*(.82+.18*up)*live*s.hero_light
    for number,tone in enumerate(("slate","oxide","slate","zero","one")):
        add(rgb,j,c[tone],(code==number)*power*(.53 if number<2 else 1.))
    add(rgb,j,c["zero"],(radius<.74*bass)*(~up)*v["solid"]*(1-live)*go*.72*level)
    # The green drive light and white read head stay up until the last beat.
    rgb[v["lamp"]] = c["lamp"]*(.16+.82*seat)*s.hero_light
    pick = (right==v["lead"])
    head = front & post & (gap<.105+.065*bite)
    add(rgb,i,c["head"],head*(.37+.63*pick)*(.48+.67*bite)*s.hero_light)
    add(rgb,i,c["one"],front*post*(abs(gap-.19)<.043)*pick*bite*s.hero_light)
    rgb *= min(1.,.20+3*f.energy)
