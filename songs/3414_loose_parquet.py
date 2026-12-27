"""Something keeps knocking back from under the dance floor. The copper floorboards
buckle on the kick and a double-nailed ivory tile jumps to the pitch of the hook.
At the drop the floor folds up the posts, tiles turning turquoise underneath.
It falls from the roof the second time and the two floors come together on the third."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Somethin' Here - Original Mix", "artist": "Terrence Parker", "bpm": 130.05, "seconds": 311}
SWATCHES = {"oak": "#dc4807", "brass": "#ff990b", "under": "#00ded2", "nail": "#fff5c4"}
KNOBS = {"spring": Knob(1., .35, 1.6), "plank": Knob(1., .6, 1.32)}
PADS = {"pry": Pad("fire", "nail"), "invert": Pad("toggle", "under")}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # Unroll a U from floor centre to either side and back to roof centre.
    # Share the bend between the two adjoining beams of each corner piece.
    a = np.abs(x)
    u = np.where(a > np.abs(y), 2+y, np.where(y < 0, a, 4-a))
    led = np.flatnonzero(np.abs(z) > .78)
    depth = np.flatnonzero(np.abs(z) <= .78)
    return dict(score=Score(), hero=Hero("lead", 292, 815), led=led, u=u[led].astype(np.float32),
                side=np.sign(x[led]).astype(np.float32), front=z[led]>0, seam=cube.diagonals[led],
                depth=depth, length=z[depth], high=y[depth]>0, right=x[depth]>0,
                clock=0., step=0, kick=8., snap=8., note=8., pitch=.36,
                hand=1, bass=0., strike=1, start=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=8., snap=8., note=8., clock=0., step=0, start=0,
                 bass=0., hero=Hero("lead", 292, 815))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, step=0)
    n = e.beats-v["start"]
    answer, double = n//8%2, n//16%2
    act = (s.scene + s.drops-1)%3 if s.drops else 0
    upside = (act == 1) ^ f.pad["invert"].active
    split = act == 2
    openwide = max(0.,min(1.,(12-s.since)/3))
    drive = max(openwide, s.drive)
    v["clock"] += dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    low = v["bass"]
    if e.kick or s.drop:
        v.update(kick=0., step=v["step"]+1)
    else:
        v["kick"] += dt
    if e.snap:
        v.update(snap=0., strike=-v["strike"])
    else:
        v["snap"] += dt
    v["note"] += dt
    if h.note or (h.on and v["note"]>.29 and abs(h.pitch-v["pitch"])>.19) or f.pad["pry"].pressed:
        v.update(note=0., hand=-v["hand"], pitch=h.pitch)
    kick, slap, age = v["kick"], v["snap"], v["note"]
    u, hand, front = v["u"], v["side"], v["front"]
    d = 4-u if upside else u
    if split:
        d = np.minimum(d, 4-d)*1.72
    # Each plank rocks on a hinge. A kick lifts the nearest end first,
    # then it lands, passing its momentum on to the next plank.
    tile = d*3.25
    rank = np.floor(tile)
    centre = np.abs(tile-rank-.5)
    width = f.knob["plank"]
    late = (hand<0)*np.float32(.19*answer) + (~front)*np.float32(.25)
    hop = np.clip((kick-late)*1.52-rank*.052, 0, 1)
    lift = 4*hop*(1-hop)*drive*f.knob["spring"]
    # Bass exposes the next row. The build pulls it down to the floor.
    reach = .78 + .27*np.sin(v["clock"]*.78) + drive*(.37+low*.82)
    reach += .26*double*hand + .48*s.storm
    reach *= .54+.46*min(1.,max(0.,s.togo/12))
    if openwide:
        reach = np.maximum(reach, 1.33+2.5*min(1., s.since/1.65))
    active = (d < reach) & (front | (rank%4 == (v["step"]//2)%4))
    rim = np.clip((width*(.235+.045*low)-centre)*22,0,1)
    face = np.maximum(.12, np.abs(1-1.6*lift))
    flip = ((rank+v["step"]//(2 if double else 4)+answer*(hand>0))%3==0)
    if s.drops and s.storm>.44:
        flip = ~flip
    if openwide:
        flip = (s.since*2.1 > d-.7) ^ ((rank%3==1) & (s.since>2))
    light = (.39+.25*drive+.18*low+.1*openwide)*np.where(front,1.,.42).astype(np.float32)
    plank = active*rim*light*face
    oak = plank*(~flip)
    aqua = plank*flip
    brass = active*rim*lift*.42 + active*(centre<.075)*.38
    # Clap pulls the floor apart in a zipper from the top down.
    whack = np.abs(d - (3.9-3.8*min(1.,slap*1.24)) - .42*hand*v["strike"])
    clap = np.clip((.55-whack)*12,0,1)*max(0.,1.16-slap)*(.35+.65*drive)
    aqua += clap*np.where(front,.48,.06+.10*openwide).astype(np.float32)
    # A single loose tile, with two pale studs. It jumps a whole board
    # out of its socket and the snare answers on the opposite side.
    leap = 1-(max(0., 1-min(age,1.)*2))**2
    jump = leap*max(0.,1-age*.87)*f.knob["spring"]
    key = (.45+round(v["pitch"]*6)) / 3.25 + jump*(.72+drive)
    if double:
        key = (3.4 if split else 3.82)-key
    gap = np.abs(d-key)
    knock = max(h.level, np.exp(-age/.54))
    hero = np.clip((.245*width-gap)*28,0,1)*front*(hand==v["hand"])
    twin = np.clip((.21-gap)*25,0,1)*front*(hand!=v["hand"])*max(e.crack,.48*openwide)
    nails = (np.abs(gap-.13)<.043)
    stud = (hero+twin)*(.58+.36*knock)
    # Corner braces show the joinery. In the break only the sockets glow.
    joint = v["seam"]*front*(.23+.31*low)*(d<reach+.45)
    panel = (oak[:,None]*c["oak"] + (aqua+joint)[:,None]*c["under"]
             + brass[:,None]*c["brass"])
    dim = s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    panel *= (dim*(1-.98*((gap<.43)*front*(hand==v["hand"]))))[:,None]
    panel += (stud*s.hero_light)[:,None]*np.where(nails[:,None], c["brass"]*1.35, c["nail"])
    rgb[v["led"]] = panel

    # Four rows of joists running into the room, sprung by the kick.
    z = v["length"]
    below = (v["high"]==upside) | split
    joist = np.abs(z-.77+min(1.,kick*1.5)*1.54)
    bow = (joist<.26)*max(0.,1.1-kick)
    ticks = (np.abs(z*3-np.rint(z*3))<.16)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    glow = below*(.21+.36*low)*ticks + bow*(below | (openwide>.2))
    if openwide:
        glow += openwide*(np.abs(z)<.55)*(v["right"] ^ v["high"] ^ bool(answer))
    rgb[v["depth"]] = dim*((glow*drive*.67)[:,None]*c["under"] +
                             ((~below)*ticks*(.6*hat+.34*e.crack))[:,None]*c["nail"])
    rgb *= min(1.,.25+3*f.energy)
