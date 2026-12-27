"""Don't You? A memory game. Each syllable punches one of four coloured keys
on the front and sends a copy into the corresponding key at the back.
The machine learns a longer question each round. In the break the last key
waits, rocking on its spring. At the drop all four pop out and play the
answer in double time. The next time they send it back in reverse order."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Don't You?", "artist": "KAYA FYAH, Martial Taktics, MC Det", "bpm": 130.5, "seconds": 265}
SWATCHES = {"jade": "#00f192", "amber": "#ff8906", "plum": "#bf27ff", "ivory": "#fff7d1"}
KNOBS = {"Key size": Knob(1, .6, 1.45), "Reply speed": Knob(1, .5, 1.6)}
PADS = {"Replay": Pad("fire", "amber"), "Backwards": Pad("toggle", "plum")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    dx, dy, dz = 1-abs(x), 1-abs(y), 1-abs(z)
    key = 2*(y<0).astype(int)+(x>0)
    side = (dy>dx) & (dy>dz)
    rail = (dx>=dy) & (dx>dz)
    return dict(score=Score(), voice=Hero("voice", 270, 1350), key=key,
                face=key+4*(z<0), cells=np.bincount(key+4*(z<0)), front=z>0, radius=np.sqrt(dx*dx+dy*dy+dz*dz),
                post=side, roof=rail & (y>0), floor=rail & (y<0), cord=~(side|rail),
                x=x, y=y, z=z, cross=cube.diagonals, heat=np.zeros(8,np.float32),
                line=np.zeros(4,np.float32), memory=[0,3], length=2, waiting=[],
                phase=0., recall=0., start=0, last=0, call=0., kick=9., clap=9.,
                low=0., answer=0., back=False, step=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(memory=[0,3], waiting=[], length=2, call=0., kick=9., clap=9.,
                 start=0, answer=0., recall=0., low=0., voice=Hero("voice",270,1350))
        v["heat"].fill(0)
        v["line"].fill(0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["phase"] += b
    v["call"] += b
    if s.drop:
        v.update(start=e.beats, answer=0., recall=0., step=0)
        v["heat"][:] = 1
        v["waiting"] = []
    count = e.beats-v["start"]
    # With no phrase grid a call after a rest can lead the drums back in.
    reply = h.note and v["call"]>2.6 and s.calm>3
    v["recall"] = 3.5 if reply else max(0.,v["recall"]-b)
    burst = min(1., max(v["recall"], (10-s.since)/2))
    drive = max(burst,s.drive)
    quick = s.storm>.61 or burst or f.pad["Replay"].pressed
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    heat, line = v["heat"], v["line"]
    heat *= np.exp(-b/.58)
    line *= np.exp(-b/.83)
    # Add one of the singer's choices to each new round. Between rounds
    # a live keypress has its own direct wire, separate from the answer.
    if h.note:
        j = min(3, int(4*h.pitch))
        if j == v["last"]:
            j ^= 2 if count//8%2 else 1
        v["last"] = j
        heat[j], line[j], v["call"] = 1., 1., 0.
        if len(v["memory"]) < v["length"]:
            v["memory"].append(j)
    if e.beat and count%8==0 and count and not s.drop:
        v["length"] = 2 + (count//8)%5
        if v["length"]==2:
            v["memory"] = [v["last"],v["last"]^3]
    if s.drop or reply or f.pad["Replay"].pressed or (e.beat and count%8==4 and drive>.36):
        row = v["memory"][:]
        v["back"] = (s.drops>0 and s.drops%2==0) ^ f.pad["Backwards"].active
        v["waiting"] = (row[::-1] if v["back"] else row)*(2 if quick else 1)
        v["answer"], v["step"] = 0., .48 if quick else .89
    v["answer"] -= b*f.knob["Reply speed"]
    if v["waiting"] and v["answer"]<=0:
        j = v["waiting"].pop(0)
        heat[j+4], heat[j^3], line[j] = 1., .92, 1.
        v["answer"] += v["step"]
    key, front, r = v["key"], v["front"], v["radius"]
    power = heat[v["face"]]
    here = (key==v["last"]) & front
    press = np.maximum(power, here*(.27+.52*h.level+.09*np.sin(v["phase"]*1.6)))
    size = f.knob["Key size"]
    reach = (.27+.065*drive+.37*press+.063*burst)*size
    # Each key has a solid centre, a black moat, and a detached rim.
    rim = (abs(r-reach)<.047+.026*drive)
    cap = (r<reach-.135) & (front | (press>.12) | (burst>.2))
    light = cap*(.19+.19*drive+.44*press+.16*burst)
    light += rim*(.38+.34*press+.19*drive)*np.where(front,1.,.48*drive*(press>.09))
    # Unplayed buttons show only their outline, the active one keeps its X.
    light *= np.where(front,1.,.68)
    light[v["cross"] & (press<.15) & (burst<.2)] = 0
    light *= np.where(v["cross"],.54+.46*press,1.)
    x, y, z = v["x"], v["y"], v["z"]
    # Paired bass rockers pivot about the post centres. Kicks squeeze
    # the bottom keys together and the snare knocks the top pair apart.
    tilt = np.sign(x) if count//16%2 else 1.
    d = abs(y-tilt*.36*np.sin(v["phase"]*(.8+drive)))
    rocker = v["post"] & (d<.09+.31*low) & (d>.048)
    light = np.maximum(light, rocker*(.24+.61*low)*drive*np.where(front,1.,.52*(count//16%2)))
    k, a = v["kick"], v["clap"]
    hit = v["floor"] & (abs(abs(x)-max(0,.74-1.65*k))<.25) & (k<.75)
    lift = v["roof"] & (abs(abs(x)-1.6*a)<.29)
    light = np.maximum(light, (hit|lift)*(.35+.57*drive)*np.where(front,1.,.64*(count//8%2)))
    cable = v["cord"] & (abs(z-(2.9*line[key]-1.6))<.26)
    light = np.maximum(light, cable*.83)
    if burst:
        # Four answers fly out of the sockets in unison, then in pairs.
        p = (s.since*(2 if s.drops%2==0 else 1)+.5*(key%2)*(s.since>2))%1
        light = np.maximum(light, v["cord"]*(abs(z-(1-2*p))<.39)*burst*.86)
    colours = np.stack([c[name] for name in ("jade","amber","plum","ivory")])
    rgb[:] = colours[key]*light.astype(np.float32)[:,None]
    rgb *= s.light*min(1.,.28+.09*s.togo)
    button = (r<.235) & (press>.22)
    rgb[button] += c["ivory"]*(.56*press[button]*s.hero_light)[:,None]
    rgb *= min(1.,.13+3.4*f.energy)
    # Keep the four return sockets and the amber and plum keys below the
    # flash threshold even when the voice and reply land together.
    # Reserve full brilliance for the jade and ivory diagonals.
    luminance = np.clip(rgb,0,1)**2.2 @ np.array([.2126,.7152,.0722],np.float32)
    avg = np.bincount(v["face"],luminance)/v["cells"]
    trim = np.minimum(1.,(.086/np.maximum(avg,.001))**(1/2.2))
    trim[[0,3]]=1.
    np.minimum(rgb,1.,out=rgb)
    rgb *= trim[v["face"],None].astype(np.float32)
