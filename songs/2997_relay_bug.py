"""I Am Error. A tan moth flutters over ivory relays, one contact per chip
note. Its legs short two contacts and the roof starts carrying backwards.
The first crash lets the wings flip a whole bank. The next duplicates the
bug in the floor and the third inverts the result. In the outro a length
of yellow tape pins the moth to the logbook."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Am Error (feat. Spamtron)", "artist": "Dj Cutman, Spamtron", "bpm": 178.0, "seconds": 283}
SWATCHES = {"ivory": "#fff3db", "fault": "#ff1607", "oxide": "#a10b00",
            "dust": "#fa7008", "tape": "#ffe100", "wing": "#ffe69c"}
KNOBS = {"wings": Knob(1., .55, 1.45), "clock": Knob(1., .45, 1.85)}
PADS = {"jam": Pad("hold", "fault"), "copy": Pad("toggle", "tape")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    long = cube.rails & (abs(z) < abs(x))
    banks = []
    for axis, group in enumerate((cube.posts, cube.rails & ~long, long)):
        i = np.flatnonzero(group)
        u = (y, x, z)[axis][i]
        # Six contactors between the end boxes. A narrow dark slot
        # separates the fixed and moving part of each contact.
        s = np.clip((u+.81)*(6/1.62), 0, 5.999)
        cell = s.astype(int)
        banks.append((i, cell, s-cell, z[i]>0, x[i]>0, y[i]>0))
    corner = np.flatnonzero(cube.corners)
    path = np.flatnonzero(~long & (z>0))
    # The moth has a continuous flight line round the upper U. Reflect
    # it in the floor for the second crash.
    roof = np.where(abs(x)>abs(y), np.sign(x)*(2-y), np.where(y>0, x, 8.))
    floor = np.where(abs(x)>abs(y), np.sign(x)*(2+y), np.where(y<0, x, 8.))
    return dict(hero=Hero("lead", 350, 835), score=Score(), banks=banks,
                joint=(corner, cube.diagonals[corner], (x[corner]*y[corner])>0, z[corner]>0),
                flight=(path, roof[path], floor[path]), tape=(path, x[path], y[path]),
                bits=np.array([1, 0, 1, 0, 0, 1], bool), phase=0., step=0, t=0.,
                kick=9., snap=9., note=9., crash=99., act=0, start=0, pitch=.5, count=0,
                perch=-1.19, target=-1.19, stuck=0., side=False, spool=0., flap=0.)


def put(rgb, i, col, mask):
    j = np.flatnonzero(mask > .008)
    ids, a = i[j], mask[j]
    for k in range(3):
        rgb[ids, k] += col[k]*a


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 350, 835), phase=0., t=0., kick=9., snap=9., note=9.,
                 crash=99., act=0, start=0, pitch=.5, count=0, perch=-1.19,
                 target=-1.19, stuck=0., spool=0., flap=0., step=0, side=False)
        v["bits"][:] = [1, 0, 1, 0, 0, 1]
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"] = not v["side"]
    if s.drop:
        act = s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            act = max(act, sum(p.kind == "chorus" and (j == 0 or seq[j-1].kind != "chorus")
                               for j, p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.15*s.span))
        v.update(act=act, crash=0., start=e.beats, stuck=1., target=0., phase=0.)
    age = v["crash"]
    v["crash"] += b
    act, n = v["act"], e.beats-v["start"]
    flip, reverse, scene = n//8%2, n//16%2, (n//32+act)%4
    alarm = min(1., max(0., (10-age)/2))
    go = max(s.drive, alarm)
    ending = f.track and f.track.phrase and f.track.phrase.kind == "outro"
    if ending:
        last = max(0., (f.track.phrase.end-(f.track.elapsed or 0))/s.span)
        v["spool"] = max(v["spool"], min(1., (24-last)/20))
    else:
        v["spool"] = 0.
    tape = v["spool"]
    # Follow both the attack and a pitch step with no intervening rest.
    # Shift the answer by one place and feed the carry into the other end.
    pitch = min(5, max(0, int(h.pitch*6)))
    note = h.note or (h.on and v["note"] > .22 and abs(h.pitch-v["pitch"]) > .12)
    bits = v["bits"]
    if note:
        v.update(note=0., pitch=h.pitch, count=v["count"]+1, step=pitch)
        carry = bits[0] ^ bits[4] ^ bool(pitch%2)
        if act and not reverse:
            bits[:-1], bits[-1] = bits[1:], carry
        else:
            bits[1:], bits[0] = bits[:-1], carry
        bits[pitch] = not bits[pitch]
        if not (1 < sum(bits) < 5):
            bits[:] = np.roll([True, False, True, True, False, False], pitch)
        # A short hop to the sounding switch, occasionally down a post.
        where = (pitch-2.5)*.26
        if scene in (2, 3) and v["count"]%3 == 0:
            where = (1.47+.16*flip)*(1 if v["side"] else -1)
        v["target"] = where
        v["flap"] = 1.
    if not act and (s.togo < 6 or v["count"] > 9):
        v["stuck"] = 1.
    fault = max(v["stuck"], float(f.pad["jam"].held))
    v["flap"] *= np.exp(-b/.31)
    v["phase"] += b*f.knob["clock"]*(.39+.43*go)
    wing = max(v["flap"], .5+.5*np.sin(2*np.pi*v["phase"]))
    v["perch"] += (v["target"]*(1-tape)-v["perch"])*(1-np.exp(-b/.19))
    at = (v["perch"]+.061*np.sin(3.8*v["t"]))*(1-tape)
    k, sn = v["kick"], v["snap"]
    low = min(1., e.rumble)
    hot = max(h.level, 1-v["note"]/.43)
    # Wall switches latch on a wing stroke. Their red error moves in
    # the reverse direction to the sum in the other half of the frame.
    for axis, (i, cell, frac, front, right, top) in enumerate(v["banks"]):
        if axis == 0:
            # Bass moves the two contacts towards each other. Kick carries
            # from bottom to top, snare drops the opposite column.
            pos = np.where(right ^ bool(flip), 5-cell, cell)
            q = (pos + v["count"] + scene)%6
            live = bits[q]
            stop = np.abs(cell-6.8*k)<1.12
            clear = (np.abs(5-cell-8.4*sn)<1.15) & (right == v["side"])
            wrong = (pos <= v["step"]) ^ right
            if alarm:
                live = np.where(right == (wing>.5), cell%3 != 1, cell%3 == 1)
            weight = np.where(front, 1., .41*go)
            width = .135+.16*low
        elif axis == 1:
            pos = 5-cell if reverse else cell
            q = (pos + (v["count"] if act else -v["count"]))%6
            live = bits[q] ^ top
            stop = ~top & (abs(cell-2.5)<.65+2.6*e.thump)
            clear = top & (abs(pos-6.7*sn)<1.32)
            wrong = (q < 3) ^ top
            weight = np.where(front, 1., .46*go)
            width = .15+.062*low
        else:
            pos = 5-cell
            q = (pos+flip+v["count"])%6
            live = bits[q] & (top ^ right ^ bool(reverse))
            stop = (abs(pos-6.8*k)<1.) & ~top
            clear = (abs(pos-7*sn)<1.1) & top
            wrong = (q%2 == 0)
            weight = go*(.42+.33*alarm)
            width = .21
        if act == 3:
            wrong = ~wrong
        if f.pad["jam"].held:
            wrong = np.ones_like(live)
        bad = wrong & bool(fault)
        # The inactive contacts leave only one small tooth at the hinge.
        centre = np.where(live, .54, .23)
        latch = abs(frac-centre) < width+.06*alarm
        tooth = (frac > .08) & (frac < .21)
        on = (live & latch) | (~live & tooth)
        power = weight*(.52+.22*go+.26*alarm)
        put(rgb, i, c["ivory"], (on & ~bad)*power*.67)
        put(rgb, i, c["fault"], (on & bad)*power)
        put(rgb, i, c["oxide"], (stop & (frac < .86))*weight*go*max(0., 1-k)*1.25)
        put(rgb, i, c["ivory"], (clear & (frac > .23))*weight*go*max(0., 1-sn)*.8)
        if axis == 0:
            # The sounding register, bright even in a quiet passage.
            key = (pos == v["step"]) & front & (frac > .13)
            put(rgb, i, c["wing"], key*(.31+.69*hot))
    j, cross, pair, front = v["joint"]
    short = pair == bool((v["count"]//2+flip)%2)
    put(rgb, j, c["fault"], front*cross*short*fault*(.49+.45*go))
    put(rgb, j, c["ivory"], front*(~cross)*~short*(.18+.36*e.thump+.31*alarm))
    hold = .16+.84*min(1., max(0., s.togo/8))
    rgb *= s.light*hold*(1-.86*tape)
    # Wings have a black eye spot and a pale trailing edge. Blank out
    # the contacts underneath so the little warm shape doesn't disappear.
    i, upper, lower = v["flight"]
    twin = (act == 2 and go > .45) or f.pad["copy"].active
    reach = (.28+.27*wing+.16*alarm)*f.knob["wings"]
    for u, centre in ((upper, at), (lower, -at)) if twin else ((upper, at),):
        d = abs(u-centre)
        rgb[i[d < reach+.17]] *= .012
        light = s.hero_light*(.5+.5*hold)
        put(rgb, i, c["dust"], ((d>.112) & (d<reach) & (abs(d-.67*reach)>.044))*light*.94)
        put(rgb, i, c["tape"], (abs(d-.93*reach)<.04)*light*(.63+.37*hot))
        put(rgb, i, c["wing"], (d<.056+.028*hot)*light)
    if tape:
        j, x, y = v["tape"]
        ribbon = (y>.79) & (abs(x)<.52) & (x < 1.14*tape-.55)
        rgb[j[ribbon]] = c["tape"]*.85
        rgb[j[ribbon & (abs(x)<.12)]] = c["dust"]*.55
    rgb *= min(1., .25+3*f.energy)
