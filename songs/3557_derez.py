"""The frame is a four-bank memory. Each synth attack punches out a tile under a
burning orange cursor. A kick rewrites the damaged banks from opposite ends.
The last bar reduces it to a boot sector. At the drop the holes turn solid,
the old contents fly down the depth rails and come back with inverted colours."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": 'Derezzed - From "TRON: Legacy"/Score', "artist": "Daft Punk", "bpm": 120.0, "seconds": 104}
SWATCHES = {"data": "#00bfff", "cut": "#ff5000", "core": "#dcfbff", "deep": "#0649ec"}
KNOBS = {"bytes": Knob(1., .45, 1.45), "eject": Knob(1., .35, 2.)}
PADS = {"invert": Pad("toggle", "cut"), "dump": Pad("fire", "data")}


def setup(cube):
    x, y, z = cube.xyz01.T
    across = cube.rails & (np.abs(x-.5) < np.abs(z-.5))
    face = np.flatnonzero((cube.posts | across) & (z>.5))
    back = np.flatnonzero((cube.posts | across) & (z<.5))
    depth = np.flatnonzero(cube.rails & ~across)
    # Clockwise addresses starting on the left upright.
    bank = np.where(cube.posts, 2*(x>.5), np.where(y>.5, 1, 3))
    u = np.choose(bank, [y, x, 1-y, 1-x])
    def grid(i):
        v = np.clip((u[i]-.10)*15, 0, 11.999).astype(np.float32)
        return i, bank[i], v, v.astype(int), abs(v-np.floor(v)-.5)
    return dict(hero=Hero("lead", 350, 1270), score=Score(), face=grid(face), back=grid(back),
                depth=depth, d=1-z[depth], row=(x[depth]>.5)+2*(y[depth]>.5),
                sockets=np.flatnonzero(cube.corners & (z>.5)), cross=cube.diagonals,
                left=(x>.5) ^ (y>.5), ram=np.zeros((4,12),np.float32),
                head=0, pitch=.5, address=5, age=99., kick=99., snap=99.,
                burst=99., clock=0., start=0, reverse=False, bass=0.)


def paint(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.008)
    rgb[i[j]] += amount[j,None]*colour


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(age=99., kick=99., snap=99., burst=99., start=0, clock=0., hero=Hero("lead",350,1270))
        a["ram"].fill(0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        a["start"] = e.beats
    n = e.beats-a["start"]
    swap, fold = n//8%2, n//16%2
    mode = (s.scene + s.drops)%3
    a["age"] += b
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    a["burst"] = 0. if s.drop or f.pad["dump"].pressed else a["burst"]+b
    if e.snap:
        a["reverse"] = not a["reverse"]
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.14))
    bass, k, clap, boom = a["bass"], a["kick"], a["snap"], a["burst"]
    flying = max(0., min(1., (11-boom)/3))
    go = max(s.drive, flying)
    a["clock"] += b*f.knob["eject"]*(.25+.75*go)
    t = a["clock"]
    # Each bank remembers where the riff has cut it; a held bent note
    # jumps to a new address even if the oscillator never goes quiet.
    ram = a["ram"]
    ram *= np.exp(-b/2.2)
    if e.kick:
        ram *= .31
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.155 and a["age"]>.185) or s.drop:
        step = -1 if swap else 1
        a["head"] = (a["head"]+step)%4
        a.update(age=0., pitch=h.pitch, address=round(1+9*h.pitch))
        j, m = a["head"], a["address"]
        ram[j, m-1:m+2] = 1.
        if fold or flying:
            ram[j^2, 10-m:13-m] = .94
    invert = bool(s.drops and (boom>=4) and (s.scene%2==0 or fold)) ^ f.pad["invert"].active
    body, cut = (c["cut"],c["data"]) if invert else (c["data"],c["cut"])
    trim = .24+.76*min(1.,max(0.,s.togo/8))
    gain = min(1., .18+3*f.energy)
    width = f.knob["bytes"]
    # Two opposed write fronts. Bass changes how many cells fit in a word.
    i, bank, u, cell, edge = a["face"]
    direction = (bank%2 == swap) if mode!=2 else (bank<2)
    x = np.where(direction,u,12-u)
    if fold:
        x = 2*abs(x-6)
    load = .48+.37*go+.15*flying
    length = (2.2+3.5*go+2.7*bass+2*flying)*width
    offset = (1.6*np.sin(t*1.57)+1.6) if mode==0 else 2*(bank%2)
    if mode==2:
        offset = np.floor(x/4)*4
        length *= .32
    word = ((x-offset)%12 < length) & (edge<.335+.05*go)
    if s.togo<4:
        word &= cell<2+2*s.togo
    damage = ram[bank,cell]
    write = np.clip(1.4-abs(x-15*k)*.51,0,1)*(k<.94)
    # A fracture starts at the centre, then throws every third cell
    # out of its socket. The gaps run in opposite directions in each pair.
    if flying:
        shard = (cell + np.where(direction,1,-1)*int(boom*4) + bank)%3
        broken = (shard==0) & (abs(u-6)<1.5+boom*6)
        word &= ~broken
        write *= ~broken
    lit = np.maximum(word*(1-damage)*load,write)
    paint(rgb,i,body,lit*(.62+.28*go+.18*e.thump))
    paint(rgb,i,c["core"], write*.52*go)
    # Snare flips the corner lacing and sends a packet along each bus.
    j = a["sockets"]
    pick = a["left"][j] == a["reverse"]
    paint(rgb,j,cut,(pick ^ a["cross"][j])*(.21+.50*bass+.28*flying)*(.62+.38*go))
    paint(rgb,j,c["core"], (~pick)*max(0.,1-2*clap)*.85)
    j, d = a["depth"], a["d"]
    travel = np.where((a["row"]%2==swap)&bool(fold),1-d,d)
    packet = np.clip((.21-abs(travel-1.45*clap))*14,0,1)
    paint(rgb,j,cut,packet*(.32+.65*go))
    speed = t*1.6 if boom>2 else boom*1.35*f.knob["eject"]
    chunks = (travel*(2+fold)-speed+a["row"]*.25)%1
    paint(rgb,j,body,(chunks<.18+.14*bass)*(.43*go+.57*flying))
    paint(rgb,j,c["core"],(chunks<.10)*flying*.76)
    # Scattered remains are caught on the far side, one burst at a time.
    j, side, v, slot, rim = a["back"]
    bits = ((slot+2*side-int(t*4))%5 < 1+int(flying)) & (rim<.31)
    paint(rgb,j,c["deep"] if not invert else cut,bits*(.37*go+.32*flying))
    rgb *= gain*s.light*trim*(1-.18*h.shine)
    # One white bit with a hot, three-cell footprint, doubled at the drop.
    age = a["age"]
    here = bank==a["head"]
    twin = (bank==(a["head"]^2)) & bool(flying or fold)
    gap = np.where(here,abs(cell-a["address"]),abs(cell-11+a["address"]))
    cursor = (here|twin)&(gap<2)&(edge<.46)
    strength = max(.32+.42*h.level,np.exp(-age/.53))*s.hero_light*gain
    rgb[i[cursor]] *= .12
    paint(rgb,i,cut,cursor*strength*1.3)
    paint(rgb,i,c["core"],cursor*(gap==0)*strength)
    if flying:
        paint(rgb,i,cut,(damage>.46)*(~cursor)*(~broken)*(edge<.39)*flying*.93)
