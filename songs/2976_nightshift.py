"""Eleventh floor at two in the morning. One green exit lamp and a floor buffer
doing overlapping loops across the front of the office. Its wet trail catches the
lamp upside down. Each syllable parts the blind above it and sings into the polish.
At the drop she climbs aboard and rides. A whole city of plum and tangerine
windows turns up under her, thrown up the glass by the kick, cut by the snare.
The next ride ricochets round the sides. On the last the ceiling becomes a floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Nightshift", "artist": "Charlotte Plank", "bpm": 174.0, "seconds": 173}
SWATCHES = {"exit": "#0aff85", "chrome": "#cefffa", "plum": "#a220ff",
            "sodium": "#ff5708", "glass": "#3813b7"}
KNOBS = {"polish": Knob(1., .4, 1.8), "swing": Knob(1., .4, 1.35)}
PADS = {"joyride": Pad("fire", "sodium"), "mirror ceiling": Pad("toggle", "plum")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll the window sill from the centre of the front, one side each way.
    a = np.maximum(abs(x), abs(z))+.00001
    rim = np.where(z >= abs(x), x/a, np.where(-z >= abs(x), 4-x/a, np.sign(x)*(2-z/a)))
    rim = np.where(rim>4,rim-8,rim)
    shelves = []
    for high in (False, True):
        i = np.flatnonzero((~cube.posts) & ((y>0)==high) & (abs(rim)<2.42))
        shelves.append((i, x[i], z[i], rim[i], cube.diagonals[i], np.zeros(len(i), np.float32)))
    j = np.flatnonzero(cube.posts & ((z>0) | (abs(x)>.91)))
    # Individual buildings have staggered windows and different dark floors.
    out = ((abs(x[j])>.91).astype(int)+2*(abs(z[j])>.91)).astype(np.int32)
    tower = out+4*(x[j]>0)+8*(z[j]<0)
    u = .5+.5*y[j]/max(abs(y[j]))
    phase = cube.rng.uniform(0., 6.28, 16).astype(np.float32)
    window = cube.rng.uniform(0,1,(16,12)).astype(np.float32)
    return dict(hero=Hero("voice",410,1190), score=Score(), shelves=shelves,
                posts=(j, u, tower, phase[tower], np.where(z[j]>0,1.,.35).astype(np.float32), window),
                lamp=np.flatnonzero(cube.corners & (z<0) & (y>0) & (x<0) & ~cube.diagonals),
                time=0., swing=0., wheel=0., kick=9., slap=9., word=9., pitch=.5, side=1,
                base=0, ride=99., act=0, pace=0., city=0.)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        for shelf in v["shelves"]:
            shelf[-1].fill(0)
        v.update(hero=Hero("voice",410,1190), kick=9., slap=9., word=9., ride=99.,
                 city=0., base=0, act=0, time=0., swing=0., wheel=0., pace=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["ride"] += b
    v["word"] += b
    if h.note or (h.on and v["word"]>.35 and abs(v["pitch"]-h.pitch)>.15):
        v.update(word=0., pitch=h.pitch, side=-v["side"])
    if s.drop or f.pad["joyride"].pressed:
        v.update(ride=0., base=e.beats, swing=0., city=1.)
        v["act"] = (v["act"]+1 if not s.drop else s.drops)
        if s.drop and f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                           for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["base"]
    ride = min(1., max(0., (11-v["ride"])/2))
    busy = max(ride, s.drive * (1. if s.drops else min(1.,.06+s.opened/54)))
    rush = max(ride, busy*(.54+.46*s.storm))
    v["city"] += (busy-v["city"])*(1-np.exp(-b/.92))
    city = v["city"]*min(1., .18+s.opened/24+ride)
    v["pace"] += (rush-v["pace"])*(1-np.exp(-b/.45))
    v["swing"] += b*(.37+1.17*v["pace"]+.34*e.rumble)
    v["wheel"] += b*(2.4+5.2*rush+2*e.thump)
    turn = v["swing"]
    side = 1 if n//8%2 else -1
    slap = v["slap"]
    kick = v["kick"]
    syllable = max(np.exp(-v["word"]/.48), h.level)
    # Swing across the sill. The second ride rounds the corner before
    # backing into the next pass. The motor itself makes small eccentric loops.
    arc = (v["act"]+s.scene)%3
    amplitude = .78+.28*rush+(.61 if arc==2 else .15)*rush
    cross = amplitude*f.knob["swing"]*np.sin(turn) + .13*np.cos(turn*2.8)
    x0 = np.clip(cross,-.91,.91)
    z0 = .86-.15*np.sin(turn*2.8)-max(0.,abs(cross)-.91)
    mirror = (v["act"] >= 3 and busy>.4) ^ f.pad["mirror ceiling"].active
    rgb[v["lamp"]] = c["exit"]*.48
    for high, (i,x,z,u,wire,wet) in enumerate(v["shelves"]):
        band = np.zeros((len(i),3),np.float32)
        depth = np.clip(.55+.48*z,.12,1)
        wet *= np.exp(-b/(f.knob["polish"]*(2.1+1.8*busy)))
        if not high or mirror:
            dx, dz = x-(-x0 if high else x0), z-z0
            radius = np.sqrt(dx*dx+dz*dz)
            r = .289+.09*e.rumble+.08*ride
            wheel = np.clip(22*(r-radius),0,1)
            np.maximum(wet,wheel,out=wet)
            spoke = np.zeros_like(radius)
            contact = radius < r-.085
            spoke[contact] = np.cos(3*np.arctan2(dz[contact],dx[contact])-v["wheel"])
            edge = ((radius>r-.085) & (radius<r)) | (spoke>.51)
            band += (wet*(wet>.43)*(.29+.31*busy)*(np.cos(u*14+turn)>.1))[:,None]*c["glass"]
            # A green reflection stays on the freshly buffed patch.
            reflection = (abs(u+.85+.18*np.cos(turn))<.22)*wet*(1-wheel)
            band += reflection[:,None]*c["exit"]*.82

        if high:
            # Blind pulled back at each snare, brass slats on the offbeat.
            gap = abs(u-side*(1.-min(2.5,3*slap)))
            cloth = (gap < .33)*depth*max(0.,1-slap)*(.3+.7*busy)
            slats = (np.cos(26*u)>.4)*min(1.,3*e.air)*max(0.,1-5*abs(f.audio.beat-.52))
            band += (cloth+.68*slats*depth*busy)[:,None]*c["sodium"]
        else:
            # Street lights skid outwards and leave short amber bars on the floor.
            d = abs(u)-2.25*kick
            skid = (abs(d)<.32)*np.clip(1.4-kick,0,1)*busy
            band += (skid*(.45+.55*wet))[:,None]*c["sodium"]
            lane = (np.cos(19*u+side*turn)>.46) & (city>.3)
            band += (lane*city*depth*(.42+.48*e.rumble)*(1-.74*wheel))[:,None]*c["plum"]
        # The moving slit and its broken reflection in the wax.
        at = v["side"]*(.14+.7*v["pitch"])
        d = abs(u-at-.15*np.sin(v["time"]*1.2))
        width = .14+.18*h.level+.08*ride
        cut = (d<width)*(.33+.75*syllable)
        if not high:
            cut *= wet*(np.cos(33*u)>.15)
        band += cut[:,None]*c["plum"]
        band += ((d<width*.44)*cut*syllable)[:,None]*c["chrome"]
        if not high or mirror:
            # A black groove round the spinning pad separates it from the wet floor.
            band *= np.clip((radius-r-.045)*16, 0, 1)[:,None]
            band[edge] += wheel[edge,None]*c["chrome"]
            band[contact] += wheel[contact,None]*c["exit"]*.47
        if ride:
            band += (wire*ride*depth)[:,None]*c["sodium" if high else "exit"]

        rgb[i] = band

    # The city reflected below the windowsill. Each strip is a different tower.
    i, u, tower, phase, depth, windows = v["posts"]
    if mirror or n//16%2 and city>.5:
        u = 1-u
    lift = .17*np.sin(phase+.72*turn)+.32*e.rumble
    height = .23+lift+.31*ride+.19*syllable
    floor = u*10+.5+.35*np.sin(phase+turn*.4)
    pane = windows[tower, floor.astype(int)]
    cut = (floor%1 < .57) & (pane>.16)
    skyline = cut*(u<height)*depth*(.04+.96*city)*(city>.16)

    # The two reflections meet halfway up the glass on a hard backbeat.
    streak = abs(u-1.45*kick)<.115
    falling = abs(1-u-1.28*slap)<.098
    amber = skyline*(pane>.55) + falling*busy*depth
    violet = skyline*(pane<=.55) + streak*busy*depth
    rgb[i] = amber[:,None]*c["sodium"] + violet[:,None]*c["plum"]
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*min(1.,.28+3*f.energy)
