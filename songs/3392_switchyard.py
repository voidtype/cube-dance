"""Raven live in a gravity yard. Rust wagons come off the high back rail,
roll down the front posts and couple on the sill. The riff throws a blue
set of points, diverting the next train over the lintel. In quiet stretches
a single shunter coasts past the signal lamps. At the drop both strings
crumple buffer to buffer in the middle, then spring apart with each kick.
The return sends the wreck up the posts to jam under the roof instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Live Edit", "artist": "Proxy", "bpm": 128.0, "seconds": 352}
SWATCHES = {"oxide": "#ff4009", "zinc": "#ff9953", "signal": "#0073ff", "arc": "#d1efff"}
KNOBS = {"slope": Knob(1, .45, 1.7), "wagons": Knob(1, .55, 1.4)}
PADS = {"points": Pad("fire", "signal"), "pileup": Pad("hold", "oxide")}


def setup(cube):
    x, y, z = cube.xyz01.T
    # One coordinate from the hump to each of the two buffer stops.
    # Split the corner pieces on the mitre so a wagon bends around a turn.
    axis = np.abs(cube.xyz).argmin(1)
    high = y > .5
    face = z > .5
    roof = (axis == 0) & high
    floor = (axis == 0) & ~high
    depth = axis == 2
    post = axis == 1
    across = np.minimum(x, 1-x)
    down = np.where(depth, z, np.where(post, 2-y, 2+across))
    tracks = []
    for right in (False, True):
        side = (x > .5) == right
        entry = (depth & high) | (post & face) | (floor & face)
        bypass = (depth & high) | (roof & face)
        def line(mask, coord):
            i = np.flatnonzero(mask & side)
            return i, coord[i].astype(np.float32)
        tracks.append((line(entry, down), line(bypass, np.where(depth,z,1+across)),
                       line((depth & ~high) | (post & ~face), np.where(depth,z,-y))))
    return dict(score=Score(), riff=Hero("lead", 315, 530), tracks=tracks,
                roof=np.flatnonzero(roof), x=x,
                points=0, hit=9., kick=9., slap=9., travel=0., start=0,
                speed=0., number=0, origin=0, switch=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hit=9., kick=9., slap=9., points=0, travel=0., start=0,
                 speed=0., number=0, origin=0, switch=0, riff=Hero("lead",315,530))
    h = v["riff"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, travel=0., number=s.drops)
        if f.track and f.track.phrase:
            v["number"] = sum(p.kind == "chorus" and (j == 0 or f.track.phrases[j-1].kind != "chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1) or s.drops
    n = e.beats-v["start"]
    reverse = v["number"] > 0 and v["number"] % 2 == 0
    scene = (s.scene + v["number"]) % 4
    lead = (n//8 + scene) % 2
    jam = max(float(f.pad["pileup"].held), min(1., max(0., (12-s.since)/3)))
    go = max(s.drive,jam)
    if h.note or f.pad["points"].pressed or s.drop:
        v["points"] ^= 1
        v["hit"] = 0.
    v["hit"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["switch"] ^= 1
    if e.beat:
        v["origin"] = v["points"]
    k, slap = v["kick"], v["slap"]
    v["speed"] += ((.095+go*(.27+.33*e.rumble+.48*e.thump))-v["speed"])*(1-np.exp(-b/.13))
    v["travel"] += b*v["speed"]*f.knob["slope"]*(-1 if f.reverse else 1)
    run = v["travel"]
    pinch = min(1.,max(.14, s.togo/8))
    width = f.knob["wagons"]
    hat = max(0.,1-abs(f.audio.beat-.52)*5)*min(1.,e.air*3.5)
    for side,(main,spur,low) in enumerate(v["tracks"]):
        # A stab moves the blue tongue immediately. At the next beat the
        # consist takes that fork, leaving empty track behind the points.
        chosen = side == v["points"]
        diverted = side == v["origin"] and not jam and n//8%2
        force = 1. if side == lead else .38+.48*go
        i,d = main
        u = 3.-d if reverse and jam else d
        spacing = (.57, .65, .52, .74)[scene]
        rolling = u - run + (side != lead)*spacing*(.5 if n//16%2 else .18)
        # Successive couplers close towards a stationary stop, then recoil.
        if jam:
            stop = 2.50 if not reverse else 2.
            recoil = .13*np.sin(5*k)*np.exp(-2*k)
            packed = .295 + recoil + .075*(1-e.rumble)
            rolling = (stop-u)/packed*spacing - .5*spacing
        phase = np.abs(rolling/spacing - np.rint(rolling/spacing))
        size = (.112+.056*go+.043*e.rumble+.107*jam)*width
        car = (phase < size) & ((d < 1.03) | (not diverted))
        body = (.55+.26*go+.19*jam)*force
        rgb[i[car]] += body*c["oxide"]
        buffers = car & (phase > size-.055)
        rgb[i[buffers]] += (.29+.2*jam)*c["zinc"]
        if jam:
            crush = np.abs(stop-u)
            shock = np.abs(crush-.2-1.6*min(k,1.3))
            rgb[i] += ((shock<.14)*jam*.54*(k<1.4))[:,None]*c["arc"]
            rgb[i] += ((crush<.58)*car*jam*.37)[:,None]*c["zinc"]
        # The kick sends a pair of brake shoes from the sill up to the points.
        shoe = np.clip((.185-np.abs(d-2.42+1.85*k))*18,0,1)
        rgb[i] += (shoe*(.21+.52*go))[:,None]*c["signal"]
        j,t = spur
        if reverse and jam:
            impact = np.abs(t-1.5)
            teeth = (impact % .21 < .137) & (t > .98)
            rgb[j[teeth]] += c["arc"]*.89*jam
            rgb[j[(t>.96) & ~teeth]] += c["signal"]*.55*jam
        elif diverted:
            box = np.abs((t-run)/spacing-np.rint((t-run)/spacing))
            rgb[j] += ((t>1)*(box<size)*.9)[:,None]*c["zinc"]
        # Signals remain lit in the breakdown. A narrow white blade
        # jumps between the horizontal and vertical exit on each note.
        pulse = max(np.exp(-v["hit"]/.48), .65*h.level)
        a,w = spur if chosen else main
        blade = (w > .83) & (w < 1.18+(.45 if chosen else .27)*pulse)
        rgb[a[blade]] += (.46+.5*pulse)*c["signal"]
        rgb[a[blade & (w>1.07)]] += pulse*(.78 if chosen else .10)*c["arc"]
        # Low siding. Bass pulls out heavy sleepers, hats pick out their ties.
        j,t = low
        q = t*(2.5 if n//16%2 else 1.7)+run*(1 if side == lead else -.65)
        gap = np.abs(q-np.rint(q))
        weight = go*(.36+.51*e.rumble)*(.82 if side==lead else .6)
        rgb[j[gap<.056+.086*e.rumble]] += weight*c["oxide"]
        rgb[j[gap<.036]] += hat*go*c["arc"]
    # The snare strikes the long steel gate on the roof.
    i = v["roof"]
    x = v["x"][i] if v["switch"] else 1-v["x"][i]
    cut = np.abs(x-1.65*slap)
    rgb[i[cut<.19]] += (.22+.5*go)*c["signal"]
    rgb[i[cut<.052]] += (.22+.21*go)*c["arc"]
    rgb *= min(1.,.17+3*f.energy)*pinch*max(s.light,.72*s.hero_light)
