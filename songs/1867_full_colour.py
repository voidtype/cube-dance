"""An old home computer boots in green. Each stab writes one more character
in video memory. Cyan and magenta appear, then sixteen colours in chunky
terraces. At the drop the pixels subdivide into a moving peach and indigo
landscape. The next graphics card splits the screen into opposing scrolls."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Full Colour", "artist": "Spor", "bpm": 172.0, "seconds": 267}
SWATCHES = {"tube": "#96ff24", "cyan": "#00ddff", "pink": "#fc097e",
            "paper": "#fff6e3", "night": "#3110e3", "sky": "#ff5252", "peach": "#ffbc70"}
KNOBS = {"pixels": Knob(1, .5, 2), "scroll": Knob(1, .25, 2.25)}
PADS = {"reboot": Pad("fire", "tube"), "invert": Pad("toggle", "pink")}


def setup(cube):
    # Four scan lines around the front, four behind, four into the screen.
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = abs(z)<np.minimum(abs(x),abs(y))
    horizontal = abs(y)>abs(x)
    row = np.where(horizontal,np.where(y>0,0,2),np.where(x>0,1,3))
    pos = np.where(depth,-z,np.where(horizontal,x*np.sign(y),-y*np.sign(x)))
    idx = np.flatnonzero((z>0) | depth)
    front = ~depth[idx] & (z[idx]>0)
    return dict(hero=Hero("stab", 405, 1560), score=Score(), idx=idx, front=front,
                depth=depth[idx], row=row[idx].astype(np.int32), pos=.5+.5*pos[idx],
                line=(np.where(depth, (x>0)*2+(y>0),row)[idx]).astype(np.float32),
                shift=0., target=0., boot=0., start=0, time=0., age=9., memory=np.zeros(32,np.float32),
                address=0, kick=9., snap=9., count=0, low=0., flip=1, reboot=99., dual=False)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",405,1560),shift=0.,target=0.,boot=0.,start=0,time=0.,
                 age=9.,address=0,kick=9.,snap=9.,count=0,low=0.,reboot=99.,dual=False)
        v["memory"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["boot"] += dt
    v["reboot"] += dt
    if f.pad["reboot"].pressed:
        v.update(boot=0., reboot=0., address=0)
        v["memory"].fill(0)
    if s.drop:
        v.update(start=e.beats,boot=0.,shift=0.,target=0.,reboot=99.,dual=s.drops%2==0)
        if f.track and f.track.phrase:
            v["dual"] = any(p.kind=="chorus" and p.time < (f.track.elapsed or 0)-24*s.span
                            for p in f.track.phrases)
    n = e.beats-v["start"]
    verse = n//8%2
    scene = n//32%4
    reverse = -1 if n//16%2 else 1
    load = min(1.,max(0.,(10-s.since)/2))
    drive = max(load,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.11))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["flip"] *= -1
    if e.kick:
        v["target"] += reverse*(1+int(2*low))
    v["shift"] += (v["target"]-v["shift"])*(1-np.exp(-dt/.115))
    v["age"] += dt
    v["memory"] *= np.exp(-dt/(2.4 if drive>.5 else 4.))
    if h.note or s.drop:
        v["age"] = 0.
        v["count"] += 1
        # Each note gets a new address. The high bits choose the edge.
        v["address"] = (v["address"]+reverse*(5+2*int(h.pitch*3)))%32
        v["memory"][v["address"]] = 1.
    t, k, r = v["time"], v["kick"], v["snap"]
    u,row,front,depth = v["pos"],v["row"],v["front"],v["depth"]
    line = v["line"]
    p = (u+line)*.25
    addr = np.clip((p*32).astype(np.int32),0,31)
    live = v["memory"][addr]*front
    dusk = s.drops and s.storm>.52 and v["reboot"]>16 and (s.calm<5 or load)
    stage = 0 if v["boot"]<24 else 1 if v["boot"]<72 else 2
    if v["reboot"]<16:
        stage = int(v["reboot"]//5.4)
    elif s.togo<48:
        stage = 2
    if dusk:
        stage = 3
    # As the video card warms up each pixel splits in two, five times.
    cells = (4,6,10,4*2**min(5,int(s.since*1.6)))[stage]
    cells = max(2,round(cells*f.knob["pixels"]))
    pos = np.clip(u*cells,0,cells-.001)
    cell = np.floor(pos)
    x = (cell+.5)/cells
    scan = v["shift"]*.125 + t*f.knob["scroll"]*(.03+.095*drive)
    if stage==3 and v["dual"]:
        x = abs(2*x-1)
    if scene==1:
        x = x*(1-2*(row%2))
    elif scene==2:
        x = x+.21*np.sin(3*line+t*.91)
    elif scene==3:
        x = x+low*.33*np.sin(x*6+line*2)
    # Missing video RAM leaves black holes in each line. Bass grows the
    # loaded part of the screen, kick shoves it along by whole cells.
    phase = x + (.31+.16*verse)*line - scan
    field = abs(phase-np.rint(phase))
    width = .145+.085*drive+.092*low+.09*load
    data = (field<width) & (front | (depth & ((line%2)==verse) & (drive>.38)))
    if stage==3 and v["dual"]:
        # Split the frame down the middle, then pull the two copies apart.
        data &= (abs(u-.5)>.075+.075*low) | depth
        data |= depth & (field<.19+.09*load)
    if stage<3:
        data &= ((pos-cell)<(.86 if stage==2 else .96))
    if stage==0:
        data &= front & ((row==2)|(row==3)|(v["boot"]>9))
    # The drum break writes from the bottom up, the snare tears the
    # top row sideways and the hats leave a dotted retrace in depth.
    boot = (row==2) & front & (abs(u-.5)<.46*max(0.,1-k))
    rip = (row==0) & front & (abs(u-.5-v["flip"]*(r*1.4-.5))<.23)
    dots = depth & (abs(4*u-np.rint(4*u))<.12) & (line>=2)
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.52)*5)
    level = (.53+.28*drive+.23*load)*(1-.28*h.level)
    light = np.maximum(data*level, np.maximum(boot*(.3+.7*drive),rip*(.3+.67*drive)))
    # A single scan line is torn free for the snare, leaving black behind.
    tear = (row==0) & front & (abs(u-.5-v["flip"]*(r*1.4-.5))<.32)
    light[tear & ~rip] *= .055
    light = np.maximum(light,dots*hat*.72)
    light = np.maximum(light,live*.54)
    light *= s.light*(.26+.74*min(1.,max(0.,s.togo/9)))
    # Render the lit cells through successive video modes.
    keep = np.flatnonzero(light>.006)
    i = v["idx"][keep]
    colour = (.5+.5*np.sin(5.2*x[keep]+line[keep]*1.46+t*.64+1.8*low))
    if f.pad["invert"].active:
        colour = 1-colour
    if stage==0:
        ink = c["tube"]
    elif stage==1:
        ink = np.where((colour>.5)[:,None],c["pink"],c["cyan"])
    elif stage==2:
        blend = (np.floor(colour*7.99)/7).astype(np.float32)[:,None]
        ink = c["night"]+(c["pink"]-c["night"])*blend
        other = c["cyan"]+(c["paper"]-c["cyan"])*blend
        ink = np.where(((row[keep]+verse)%2==0)[:,None],ink,other)
    else:
        blend = colour.astype(np.float32)[:,None]
        ink = c["night"]+(c["sky"]-c["night"])*np.minimum(1,blend*1.8)
        ink += (c["peach"]-c["sky"])*np.maximum(0,blend*2.25-1.25)
    rgb[i] = ink*light[keep,None]
    # Blinking write head. A held note keeps the block down, even in a gap.
    offset = abs(32*p-(v["address"]+.5))
    offset = np.minimum(offset,32-offset)
    cursor = (offset<.58) & front
    rgb[v["idx"][(offset<1.07) & front]] = 0
    strength = max(.42+.15*np.cos(3*t),h.level,np.exp(-v["age"]/.5))
    rgb[v["idx"][cursor]] = (c["paper"] if stage else c["tube"])*1.35*strength*s.hero_light
    rgb *= min(1.,.16+3*f.energy)
