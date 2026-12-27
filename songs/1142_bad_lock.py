"""Three sand-coloured transporter pads under a rain of gold.
The riff focuses a beam, one syllable at a time. Boots arrive, then heads, but the
middle sometimes fails to come through and a ruby scan sends the lot back up.
The first drop cross-connects the three travellers. The second reverses gravity,
landing the dancers on the ceiling before they step out along the beams."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mr. Spock", "artist": "Justin Martin, Ardalan", "bpm": 123.99, "seconds": 341}
SWATCHES = {"sand": "#ff852e", "gold": "#ffbf29", "return": "#ff0740",
            "spark": "#fff7bd", "lock": "#4effec", "copper": "#dd3504"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T
    # Cylinders about the uprights intersect the corners and both adjacent beams.
    ix = np.flatnonzero(~cube.posts)
    post = np.flatnonzero(cube.posts)
    station = ((z < 0)*2 + (x > 0)).astype(int)
    dist = np.hypot(abs(x[ix])-1.19, abs(z[ix])-1.19)
    return dict(score=Score(), lead=Hero("lead", 302, 765), low=Hero("bass", 55, 210),
                ix=ix, station=station[ix], floor=y[ix]<0, d=dist, cross=cube.diagonals[ix],
                branches=abs(x[ix]) < abs(z[ix]), rim=(abs(y[ix])>1.28) | ~g.corner[ix], rail=~g.corner[ix],
                post=post, which=station[post], u=.5*(y[post]+1), foot=abs(x[post])>1.15,
                seed=g.grain[post], lane=g.lane[post].astype(np.float32), t=0., note=0,
                focus=0, ring=9., scan=9., beam=8., step=0, swap=0, sub=0., hats=0.,
                velocity=0., reverse=False, note_pitch=.5, hat_side=0)


def shine(rgb, idx, a, tint):
    show = np.flatnonzero(a > .006)
    if show.size:
        amount = a[show].astype(np.float32)
        loc = idx[show]
        for j in range(3):
            rgb[loc,j] += amount*tint[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h, low = st["lead"], st["low"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    low.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        st.update(t=0., velocity=0., focus=0, note=0, step=0, swap=0, sub=0.,
                  ring=9., scan=9., beam=8., hats=0., reverse=False, hat_side=0)
    st["t"] += dt
    for key in ("ring","scan","beam"):
        st[key] += dt
    if s.drop:
        st.update(ring=0., scan=0., swap=0, step=0, beam=0.)
        st["reverse"] = s.drops >= 2 or bool(f.track and f.track.phrase and any(
            p.kind == "down" and p.time < f.track.phrase.time for p in getattr(f.track, "phrases", ())))
    if e.kick:
        st["ring"] = 0.
        st["step"] += 1
    if e.snap:
        st["scan"] = 0.
        st["swap"] += 1
    if h.note:
        st["beam"] = 0.
        st["note"] += 1
        st["focus"] = int(h.pitch >= .49) ^ (st["note"]//4 % 2)
        st["note_pitch"] = h.pitch
    st["sub"] += (max(low.level, e.rumble) - st["sub"]) * (1-np.exp(-dt/.13))
    sub = st["sub"]
    now = int(s.since+.06) if s.drops else e.beats
    phase = getattr(f.audio,"beat",0.) or 0.
    if e.air > .1 and .43 < phase < .70 and st["hat_side"] != e.beats:
        st["hats"], st["hat_side"] = min(1., 2.3*e.air), e.beats
    st["hats"] *= np.exp(-dt/.21)
    hit = np.clip((12-s.since)/4, 0, 1)
    go = max(hit, s.drive)
    live = min(1., f.energy*3.3)
    st["velocity"] += dt * (.34 + .42*go + .26*e.air)
    invert = st["reverse"] and (s.since < 16 or (now//16)%2 == 0)
    back = 2 + ((now//16 + s.scene) % 2)
    act = (now//8) % 4
    foot, clap = min(1., st["ring"]/.88), min(1., st["scan"]/.89)
    signal = max(h.level, np.exp(-st["beam"]/.58))
    # Each concentric pad has a dark moat and a copper outer rim. The kick
    # expands the rim across both floor rails, with a stagger on the far pad.
    idx, d, station = st["ix"], st["d"], st["station"]
    down = st["floor"] ^ invert
    focus = station == st["focus"]
    ready = (station < 2) | ((station == back) & (go > .36))
    lens = st["rim"] | (st["cross"] & ((station < 2) | (hit > .5)))
    pad = down & ready & lens
    level = np.where(station < 2, 1., .64).astype(np.float32)
    radius = .34 + .69*foot - .13*(station == back)
    core = (d < .208) & (~st["cross"] | (go > .6))
    ring = abs(d-radius)
    shine(rgb, idx, pad * core * level * (.34 + .33*go + .19*sub), c["sand"])
    shine(rgb, idx, pad * (abs(d-.43-.12*sub)<.074) * ((station < 2) | (hit > .5)) * (.3+.41*sub) * level, c["copper"])
    shine(rgb, idx, pad * (ring < .145+.15*hit) * level * (1-foot**2) * go, c["lock" if invert else "gold"])
    shine(rgb, idx, pad * (ring < .055) * level * (1-foot)*go, c["spark"])
    # The catchers contract on a snare. The sharp offbeat ticks pick out
    # a different X on the roof and cap the opposite beam.
    roof = ~down & ready & lens
    catch = abs(d - (1.05-.95*clap)) < (.125+.09*hit)
    shine(rgb, idx, roof * catch * (1-clap**2) * go * level * .75, c["return"])
    gate = st["cross"] & ((station % 2) == (st["hat_side"] % 2))
    shine(rgb, idx, roof * gate * st["hats"] * (.52+.45*go), c["spark"])
    # Light signals run from the selected emitter to its neighbour.
    travel = np.clip(st["beam"]/.7, 0, 1)
    line = np.where(focus, d, 2.38-d)
    ray = roof & st["rail"] & st["branches"] & (station < 2)
    shine(rgb, idx, ray * (abs(line-2.38*travel)<.26) * (1-travel**3), c["lock"])
    if s.drops and go > .33:
        stride = (d-.18) - 1.12*foot
        steps = pad & (st["branches"] ^ bool(st["step"]%2))
        shine(rgb, idx, steps * (abs(stride)<.24) * (1-foot) * go, c["return"])
        shine(rgb, idx, roof * (d < .27+.23*hit) * level * (.23+.42*hit) * go, c["return" if invert else "gold"])
    # The three silhouettes. Legs separate, torso heaves on the low notes,
    # the head bobs, and a failed lock leaves a dark hole right through the ribs.
    post, who = st["post"], st["which"]
    near = who < 2
    in_beam = near | ((who == back) & (go > .35))
    aimed = who == st["focus"]
    which = np.where(near, who, 2)
    u = 1-st["u"] if invert else st["u"]
    u = u + .035*np.sin(np.pi*st["t"] + 2.1*which)
    stride = (st["foot"] ^ ((who + st["step"]) % 2 == 0))
    lift = stride*.145*np.sin(np.pi*foot)*go
    legs = (u > .025+lift) & (u < .32+.09*sub)
    trunk = abs(u - .545 - .06*low.pitch) < .06 + .096*sub
    head = abs(u - .83 - .058*h.pitch) < .064+.026*signal
    part = (st["swap"] + which + act) % 3
    if s.drops and go > .36:
        body = (legs & (part==0)) | (trunk & (part==1)) | (head & (part==2))
        other = ((legs | trunk | head) & ~body) * (.06+.10*hit)
    else:
        body = head | legs | (trunk & (aimed | ((act==2) & (go>.45))))
        other = 0.
    depth = np.where(near, 1., .55*go)
    depth *= near | st["foot"] | (hit > .5)
    streak = (u*3.4 + st["velocity"]*(1.75+.65*st["lane"]) + st["lane"]) % 1.
    scatter = np.square(np.sin(19*st["seed"] + 6*st["velocity"] + 3*streak))
    dust = (scatter > .78-.20*go) * np.clip((.44-streak)*4,0,1)
    shine(rgb, post, dust*depth*in_beam*(.52+.39*sub+.3*hit), c["gold"])
    mass = (body*(.5+.60*go)+other) * (.28+.72*scatter) * depth * in_beam
    shine(rgb, post, mass, c["sand"])
    if s.drops:
        shine(rgb, post, mass*(part == 1)*go*.76, c["return"])
        shine(rgb, post, mass*(part == 2)*go*.85, c["spark"])
    shine(rgb, post, trunk * in_beam * depth * go * sub * (streak < .43), c["return"])
    scan = abs(u - (1.13-1.3*clap if act != 3 else 1.3*clap-.13))
    shine(rgb, post, in_beam * (scan<.145) * (1-clap**2) * depth * go, c["return"])
    build = .26+.74*min(1., s.togo/8)
    rgb *= s.light * build * (1-.14*h.shine) * (.79+.16*go+.21*hit)
    # Focus on a single traveller. Each attack sends a tight mint scan down
    # to the pitch of the lock, over a white core that hangs with the tone.
    target = .21 + .62*st["note_pitch"]
    band = abs(u - target - (1-target)*(1-min(1.,st["beam"]/.32)))
    shine(rgb, post, aimed * (band < .13) * signal * s.hero_light, c["lock"])
    shine(rgb, post, aimed * (band < .055) * signal * s.hero_light, c["spark"])
    shine(rgb, idx, roof * focus * (d < .22+.11*signal) * signal * s.hero_light * .84, c["lock"])
    rgb *= live
