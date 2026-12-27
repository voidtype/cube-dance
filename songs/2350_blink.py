"""Two cars waiting to turn. Amber indicator blocks tick just out of phase on
the front posts. Each synth attack switches a separate filament in the lens.
When the drums leave only the two clocks are left. On the drop they agree,
casting two car-sized shadows in the glare. They pull away together, reverse
out on the second drop, then split left and right into the night."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Blink - Original Maxi Version", "artist": "John Dahlback", "bpm": 128.0, "seconds": 378}
SWATCHES = {"signal": "#ff8100", "brake": "#ff2105", "beam": "#fff4bc", "glass": "#ba3302"}
KNOBS = {"drift": Knob(1., 0., 1.8), "lens": Knob(1., .6, 1.4)}
PADS = {"hazards": Pad("hold", "signal"), "overtake": Pad("fire", "beam")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Split the lights at the seams. The crossed corner strips are the mirrors.
    cross = cube.corners
    across = cube.rails & (abs(z) > abs(x))
    return dict(hero=Hero("lead", 295, 1200), score=Score(),
                post=np.flatnonzero(cube.posts), mirror=np.flatnonzero(cross),
                road=np.flatnonzero(cube.rails & ~across),
                rail=np.flatnonzero(across), x=x, y=y, z=z,
                depth=np.where(z > 0, 1., .15).astype(np.float32),
                diag=cube.diagonals, clock=0., slip=0.,
                start=0, kick=9., snap=9., side=1, mile=0.,
                note=9., pitch=.5, turn=1, passby=9., low=0., drop_index=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 295, 1200), clock=0., start=0, slip=0., kick=9.,
                 snap=9., note=9., passby=9., low=0., drop_index=0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, slip=0., clock=0., drop_index=s.drops)
        if f.track and f.track.phrase:
            # Count chorus entrances even if the DJ cued into a later verse.
            v["drop_index"] = sum(p.kind == "chorus" and (j == 0 or f.track.phrases[j-1].kind != "chorus")
                                  for j,p in enumerate(f.track.phrases)
                                  if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    n = e.beats-v["start"]
    phase = f.audio.beat if getattr(f.audio, "beat_confidence", 0.) > .4 else v["clock"]%1
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .15 and v["note"] > .26):
        v.update(note=0., pitch=h.pitch, turn=-v["turn"])
    v["passby"] = 0. if f.pad["overtake"].pressed else v["passby"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    blast = min(1., max(0., (10-s.since)*.5))
    drive = max(s.drive, blast)
    drop = v["drop_index"]
    scene = (s.scene+drop) % 3
    swap, fold = n//8%2, n//16%2
    way = -1 if drop == 2 or (scene == 2 and fold) else 1
    # Free-running indicator relays. Let the phase error grow to a half
    # cycle and back, then take both clocks straight from the deck.
    v["slip"] += b*f.knob["drift"]/32
    drift = .25*(1-np.cos(2*np.pi*v["slip"]))*(1-e.lift)
    sync = f.pad["hazards"].held or blast > 0
    tick = (n%2+phase)*.5 if drive > .5 or sync else v["clock"]*.5
    if sync:
        drift = 0.
    left, right = (tick%1), ((tick+drift)%1)
    def lamp(t):
        return max(0., min(1., (.49-t)*10))
    L, R = lamp(left), lamp(right)
    v["mile"] += way*b*(.35+.54*low+.58*blast)
    accent = max(h.level, np.exp(-v["note"]/.32))
    k, a = v["kick"], v["snap"]
    pull = .24+.76*min(1., max(0., s.togo/8))
    if drive > .09 or v["passby"] < 3:
        # Suspension dips together. Black wheel arches in a red bumper
        # bounce apart under the kick. The clap wipes across the windscreen.
        i = v["rail"]
        x, y, front = v["x"][i], v["y"][i], v["depth"][i]
        r = abs(x)
        bump = .19*np.exp(-k/.34)
        wheel = abs(r-(.41+bump if not fold else .59-bump))
        bumper = (y < 0) & (wheel > .135) & (r < .33+.58*low+bump)
        windscreen = (bumper*front*drive*(.50+.47*low))[:, None]*c["brake"]
        tyre = (y < 0) & (wheel < .085) & (k < .65)
        windscreen += (tyre*front*drive*(1-k/.68))[:, None]*c["beam"]
        sweep = x*v["side"] if not swap else 2*r-1
        wiper = (y > 0) & (abs(sweep+.73-2.75*a)<.31)
        windscreen += (wiper*front*drive)[:, None]*c["beam"]
        shade = np.abs(r-.44) < .22
        roof = (y > 0) & ~shade & ((x*v["side"] > 0) | bool(fold) | (blast > 0))
        rgb[i] = windscreen + (roof*front*drive*(.32+.35*e.crack+.28*blast))[:, None]*c["signal"]

        # Lines on the road accelerate with the low end. Headlamps come
        # towards you above them on a pass, or when the traffic moves off.
        i = v["road"]
        z, x, y = v["z"][i], v["x"][i], v["y"][i]
        lane = (z*(1.5 if not fold else 2.)-v["mile"]+.5*(x>0)*swap)%1
        dash = (lane < .16+.24*low) & (y < 0)
        road = (dash*drive*(.46+.45*low))[:, None]*c["signal"]
        streak = (y>0) & (abs(z-way*(1.9*(k-.36))) < .25+.13*blast)
        road += (streak*drive*(.6+.36*blast))[:, None]*c["brake"]
        passing = abs(z+1.-1.04*v["passby"]) < .37
        if v["passby"]<3:
            road += (passing*(x*v["side"]>0))[:, None]*c["beam"]
        rgb[i] = road
        # Mirror glass flips with the snare. Offbeat hats pick out its cross.
        i = v["mirror"]
        high = v["y"][i]>0
        side = v["x"][i]>0
        wink = np.where(side, R, L)
        selected = (side == (v["side"]>0)) ^ (high & bool(fold))
        glint = max(0., 1-abs(phase-.5)*5)*min(1., e.air*3.5)
        mirror = np.where(high, selected*(.32+.68*e.crack), (.28+.7*low)*wink)
        glass = (mirror*v["depth"][i]*drive)[:, None]*c["brake"]
        rgb[i] = glass + (v["diag"][i]*drive*(.8*glint+blast*.7))[:, None]*c["beam"]
    rgb *= pull*s.light*(1-.23*accent)
    # Two square lenses with three separate amber chambers. The synth
    # jumps the filament up or down a chamber and swaps sides on repeats.
    i = v["post"]
    y, x, front = v["y"][i], v["x"][i], v["z"][i]>0
    wink = np.where(x>0, R, L)
    if scene == 2 and not sync:
        wink = np.where(front, wink, 1-wink)
    offset = (.15+.15*fold)*np.sin(.31*v["clock"])*(1-blast)
    centre = offset*(np.sign(x) if swap else 1) - .16*e.thump*drive
    u = (y-centre)/f.knob["lens"]
    if (blast or (s.storm > .68 and fold)) and drop >= 2:
        u = abs(u)-.39 if drop == 2 else u-.34*np.sign(x)*np.sin(np.pi*s.since/2)
    size = .32+.11*low+.14*blast
    lens = (abs(u)<size) & (abs(abs(u)-size/3)>.023)
    live = np.where(front, 1., (.20+.28*blast)*drive)
    bulb = (.17+.80*wink+.19*blast)*live*lens
    lamps = (bulb*s.hero_light)[:, None]*c["signal"]
    hit = np.exp(-v["note"]/.50)
    level = max(hit, h.level*.86)
    loc = (round(2*v["pitch"])-1)*size*.68
    core = (abs(u-loc)<size*.32) & front & ((x*v["turn"]>0) | sync)
    lamps += (core*level*s.hero_light*1.35)[:, None]*c["beam"]
    # On the downbeat the shared blink turns the lamps inside out.
    # A jet black centre cut out of two broad banks of yellow.
    if blast:
        travel = .31*np.sin(np.pi*s.since/2)
        d = abs(y-travel*(np.sign(x) if drop >= 3 else way))
        bank = (d>.35) & (d<.82)
        lamps *= 1-(blast*(d<.26)*(.95-.6*hit))[:, None]
        lamps += (bank*blast*live*(.64+.34*wink))[:, None]*c["signal"]
    rgb[i] = lamps
    rgb *= (.16+.84*min(1., 3*f.energy))*(1+.22*blast)
