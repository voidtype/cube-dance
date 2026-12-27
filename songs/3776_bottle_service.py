"""VIP bottle service. The kick hoists an ice tray, the bass shakes two blue
magnums and a clipped sparkler catches on every pitched chop. In the break
just the front pair tip towards a toast. A clap blows the foil off. At the
drop the jets fork along the roof and meet head on. Next time the right hand
bottles turn upside down and fire into the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "VIPs", "artist": "Skrillex, MUST DIE!", "bpm": 125.0, "seconds": 226}
SWATCHES = {"glass": "#0840ff", "ice": "#159dff", "foil": "#ff9905", "star": "#fff4af"}
KNOBS = {"pressure": Knob(1., .38, 1.45), "bounce": Knob(1., .2, 1.4)}
PADS = {"uncork": Pad("fire", "star"), "invert": Pad("toggle", "glass")}


def setup(cube):
    a = Place(cube)
    x, y, z = cube.xyz.T
    # The four necks have two possible orientations. Lay out their jets
    # on both branches of the T at the mouth, measured from the cork.
    bottles = []
    for sign in (1, -1):
        p = np.flatnonzero(cube.posts)
        r = np.flatnonzero(~cube.posts & (sign*y > 0))
        side = np.abs(z[r]) < np.abs(x[r])
        dist = np.where(side, 1.30-abs(z[r]), 1.30-abs(x[r]))
        bottles.append((p, sign*y[p], r, dist, side))
    return dict(score=Score(), lead=Hero("lead", 325, 1170), bass=Hero("bass", 48, 245),
                a=a, bottles=bottles, right=x>0, front=z>0, diag=cube.diagonals,
                outside=np.abs(x)>1.2, rail=cube.rails, time=0., kick=9., pop=9.,
                slap=9., tilt=1, flare=np.zeros(2), pick=0, pitch=.5, open=.3, start=0, drops=0)


def add(rgb, i, tone, v):
    j = np.flatnonzero(v > .008)
    rgb[i[j]] += tone * v[j,None]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(kick=9., pop=9., slap=9., start=0, drops=0, time=0.,
                  lead=Hero("lead",325,1170), bass=Hero("bass",48,245))
        st["flare"][:] = 0
    h, a = st["lead"], st["a"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    bass = st["bass"].hear(f.audio,e,f.dt,s.span)
    st["time"] += b
    t = st["time"]
    if s.drop:
        st.update(start=e.beats, drops=s.drops)
        if f.track and f.track.phrase:
            st["drops"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["start"]
    act, swap, double = s.scene%3, n//8%2, n//16%2
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    st["pop"] = 0. if s.drop or f.pad["uncork"].pressed else st["pop"]+b
    if e.snap:
        st["tilt"] *= -1
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.19 and max(st["flare"])<.7):
        st["pick"] ^= 1
        st["pitch"] = h.pitch
        st["flare"][st["pick"]] = 1.
    st["flare"] *= np.exp(-b/.53)
    st["open"] += (bass.pitch-st["open"])*(1-np.exp(-b/.16))
    k, clap, age = st["kick"], st["slap"], st["pop"]
    throw = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,throw)
    flip = bool((st["drops"] >= 2 and (throw or double)) or act == 2 and drive>.6) ^ f.pad["invert"].active
    jump = max(0.,1-k/.86)
    bounce = 4*jump*(1-jump)*f.knob["bounce"]
    low = min(1.,.5*bass.level+.7*e.rumble)
    active = min(1.,.18+3*f.energy)
    build = .18+.82*min(1.,max(0.,s.togo/8))
    # Blue glass, a foil band around the belly, a narrow neck and
    # a distinct gold collar. The two sides take turns lifting off the tray.
    for inverted,(p,y,r,d,side) in enumerate(st["bottles"]):
        if inverted and not flip:
            continue
        right, front = st["right"][p], st["front"][p]
        valid = (right == bool(inverted)) if flip else np.ones(len(p),bool)
        sidebeat = np.where(right == bool(swap ^ (n%2)),1.,.28 if not double else .85)
        move = .51*bounce*drive*sidebeat
        lean = (2*right.astype(np.float32)-1)*.14*np.sin(t*.78)
        base = -.96+move+.10*(1-drive)+lean*(1-drive)
        length = .82 + .37*low + .26*st["open"] + .13*throw
        u = (y-base)/length
        power = valid*np.where(front,1.,drive*.32*st["outside"][p]*(right==bool(swap)))
        body = (u>0)&(u<.68)
        neck = (u>.68)&(u<.94)&st["outside"][p]
        label = (abs(u-.39)<.075) | (abs(u-.88)<.035)
        add(rgb,p,c["glass"], (body|neck)*(~label)*power*(.58+.4*low)*build*s.light)
        add(rgb,p,c["foil"], label*power*(.57+.27*e.thump)*build*s.light)
        add(rgb,p,c["ice"], (abs(u-.05)<.052)*power*(.5+.5*jump)*s.light*build)
        hit = st["flare"][right.astype(int)]
        fire = np.maximum(hit,throw)
        stem = y-base-length*.96
        grit = a.grain[p]
        spark = (stem>0)&(stem<.14+(.2+.48*st["pitch"])*fire+.12*e.air)
        add(rgb,p,c["foil"], spark*power*(.42+.57*fire)*(grit<.52+fire*.38)*s.hero_light)
        add(rgb,p,c["star"], (abs(stem)<.07+.12*fire)*power*(.32+.86*fire)*s.hero_light)

        # Spray splits across the horizontal rails. The snare peels a
        # solid curving ring of foil off the jets. Hats catch in the spray.
        right, front = st["right"][r], st["front"][r]
        which = right == bool(inverted) if flip else np.ones(len(r),bool)
        amp = which*np.where(front,1.,0.)
        hit = st["flare"][right.astype(int)]
        call = right == (st["tilt"]>0)
        fan = np.maximum(throw, hit)
        if act==1:
            fan = np.maximum(fan, call*low*drive)
        reach = (.16+.31*low*drive+.83*fan+.21*bounce)*f.knob["pressure"]
        grit = a.grain[r]
        streak = np.sin(15*d-10*t+6*a.lane[r])
        spray = (d<reach)&(grit<.18+.36*fan+.16*streak+.13*e.air)
        add(rgb,r,c["foil"],spray*amp*(.08+.21*drive+.71*fan)*s.light*build)
        shard = (abs(d-.14-1.55*clap)<.21)&(call|bool(double))
        add(rgb,r,c["ice"],shard*amp*max(0.,1-clap)*drive*s.light*build)
        fuse = (abs(d-.21-1.32*(age%1))<.13)&(~side | (age>2))
        add(rgb,r,c["star"],amp*((fuse*throw+.76*spray*(grit<.19)*fan))*s.hero_light)
        # Tray of blue ice directly opposite the mouth.
        j = st["bottles"][1-inverted][2]
        floor = st["bottles"][1-inverted][3]
        active_side = (st["right"][j] == bool(inverted)) if flip else np.ones(len(j),bool)
        glow = active_side*np.where(st["front"][j],1.,0.)
        span = .28+.35*low+.23*throw
        sidebeat_floor = (st["right"][j] == bool(swap ^ (n%2))) & (jump<.65) & (throw<.3)
        ice = (floor<span)&(st["diag"][j] | st["rail"][j])
        add(rgb,j,c["glass"], ice*glow*(.30+.50*drive)*(1-.87*sidebeat_floor)*build*s.light)
        rim = abs(floor-1.23*jump**2)<.21+.12*low
        add(rgb,j,c["ice"],rim*glow*(.10+.90*jump)*drive*build*s.light)
    rgb *= active
