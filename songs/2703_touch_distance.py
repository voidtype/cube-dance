"""Too Close. A violet leader feels down in syllables while four peach streamers
stand on tiptoe. The gap shrinks through the build. At contact three return strokes
climb the same jagged path and leave a rose scar. The second storm strikes both sides
from a single fork, then hands the charge back and forth across the front."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Too Close VIP", "artist": "Wilkinson, Detour City", "bpm": 174.0, "seconds": 267}
SWATCHES = {"leader": "#8020ff", "spark": "#ff864a", "scar": "#dc2353",
            "arc": "#fffbff", "tip": "#deb1ff"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    poles = np.flatnonzero(cube.posts | g.corner)
    rails = np.flatnonzero(cube.rails)
    # A path cuts across the parallel strips in short, irregular steps.
    lane = g.lane.astype(np.float32)
    tooth = np.sin(37*y+7*x-2*z) + .65*np.cos(67*y+2*x)
    wire = abs(.5+.32*tooth-lane)
    bend = (wire < .285) | cube.diagonals
    # Unfold each half of the roof and floor outwards from its front corner.
    d = np.minimum(x, 1-x) + (1-z)
    return dict(hero=Hero("voice", 405, 1020), score=Score(),
                poles=poles, up=y[poles], right=x[poles]>.5, front=z[poles]>.5,
                bend=bend[poles], wire=wire[poles], corner=g.corner[poles],
                lace=cube.diagonals[poles], rails=rails, top=y[rails]>.5,
                dist=d[rails], east=x[rails]>.5, lane=lane[rails], tooth=tooth[poles],
                kick=9., snap=9., steps=0, side=0, origin=0, age=0., strike=0)


def paint(rgb, idx, tint, power):
    use = np.flatnonzero(power > .012)
    rgb[idx[use]] += power[use, None].astype(np.float32) * tint


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=9., snap=9., steps=0, side=0, origin=0, age=0., strike=0)
    if s.drop:
        st.update(origin=e.beats, strike=st["side"], steps=0)
    st["age"] += dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    beat = e.beats-st["origin"]
    answer = (beat//8) % 2
    fork = (beat//16+s.scene) % 2
    storm = s.since < 12 or s.storm > .64
    if h.note:
        st["steps"] = (st["steps"]+1) % 6
        if not st["steps"] and s.togo > 8:
            st["side"] ^= 1
    # In the breakdown it hangs from just one post. Each new line comes closer.
    live = min(1., 4*f.energy)
    hit = min(1., max(0., (13-s.since)/4))
    drive = max(s.drive, .96*hit)
    gain = .38+.62*np.clip(s.togo/8, 0, 1)
    world = live*s.light*gain
    posts, up, front = st["poles"], st["up"], st["front"]
    chosen = st["right"] == (st["side"] ^ answer)
    pitch = float(h.pitch)
    prong = st["bend"] | (st["wire"] < .16+.15*drive)
    # Only a filament in the unstruck corners. Leave the big square outline for contact.
    prong &= ~st["corner"] | st["lace"] | (front & chosen & (drive > .75))
    # Tiny ledges on the leader are stable between syllables.
    tense = max(e.lift, .52*min(1., beat/96))
    length = .13+.052*st["steps"]+.16*tense+.09*drive
    stop = 1 - length*(.5+.5*chosen)
    tip = stop + .027*st["tooth"]
    active = front | (chosen & (drive > .72) & ~st["corner"])
    bolt = (up > tip) & active & prong
    paint(rgb, posts, c["leader"], bolt*(.52+.34*chosen+.22*h.shine)*world)
    # The singing end holds a brilliant knot. A fork shoots back up on each attack.
    knot = np.clip((.065-abs(up-tip))*30, 0, 1)*front*(chosen | (bool(fork) & prong))
    recoil = np.clip((.135-abs(up-tip-1.55*h.since/s.span))*17, 0, 1)*front*chosen
    voice = live*s.hero_light*(.6+.4*gain)
    paint(rgb, posts, c["tip"], (knot*(.55+.64*h.level)+recoil)*voice)

    # Peach streamers jump up from the feet and nearly touch, never crossing the gap.
    jump = float(np.exp(-st["kick"]*2.35))
    goal = .097+.103*tense+.19*drive*jump+.077*chosen+.063*pitch
    edge = np.minimum(goal*(.72+.28*front), tip-.13+.103*e.lift)
    spark = np.clip((edge-up)*34, 0, 1)*(prong | (front & chosen & (jump > .35)))
    spark *= front | (st["lace"] & (jump > .18)) | (~st["corner"] & chosen)
    paint(rgb, posts, c["spark"], spark*(.42+.42*front+.52*jump)*world)
    # Bass runs teeth along the floor. Snare splits the roof along two opposed branches.
    rail, d, top, lane = st["rails"], st["dist"], st["top"], st["lane"]
    bank = st["east"] == (fork ^ answer)
    charge = np.sin((18+5*(s.scene%3))*d-2.7*st["age"]+lane*2)
    floor = ~top & (d < .2+.56*e.rumble+.29*jump) & (charge > .58-.49*e.rumble)
    paint(rgb, rail, c["scar"], floor*(.34+.65*e.rumble+.37*jump)*world*(.48+.52*drive))
    cloud = top & (d < .36+.27*drive) & (bank | (lane < .18)) & (lane < .66)
    paint(rgb, rail, c["leader"], cloud*(.35+.38*h.shine+.15*drive)*world)
    if st["snap"] < 1.05:
        reach = d if answer else abs(d-.46)
        split = np.clip((.19-abs(reach-1.48*st["snap"]))*18, 0, 1)*top
        paint(rgb, rail, c["tip"], split*world*(.22+.81*drive)*(1-.54*st["snap"]))

    # One continuous channel, then its mirror. Stagger the three hot crests by
    # more than a beat. The cooled path persists beneath the drum answers.
    if s.drops and (storm or drive > .52):
        side = st["strike"] ^ ((beat//4) % 2 if s.since >= 9 else 0)
        pair = s.drops >= 2 and (s.since < 9 or fork)
        path = (st["right"] == side) | pair
        scar = path & front & (prong | (st["corner"] & (hit > .5)) | (st["wire"] < .43*hit))
        cooling = .4+.44*hit+.21*e.rumble
        paint(rgb, posts, c["scar"], scar*cooling*world)
        channel = (st["east"] == side) | pair
        track = channel & (d < .45+.24*hit) & ((lane < .44) | (hit > 0))
        paint(rgb, rail, c["scar"], track*world*(.22+.46*hit))
        if s.since < 4.3:
            rise = (s.since % 1.45)*2.35
            wave = np.clip(1.32-abs(up+.18-rise)/.39, 0, 1)
            paint(rgb, posts, c["arc"], wave*scar*world)
            branch = np.clip(1.2-abs(d+1.15-rise)/.5, 0, 1)
            paint(rgb, rail, c["arc"], branch*top*track*world)
        elif st["kick"] < 1.:
            echo = up if (answer ^ (s.scene % 2)) else 1-up
            wave = np.clip((.27-abs(echo-1.42*st["kick"]))*12, 0, 1)
            paint(rgb, posts, c["arc"], wave*scar*world*drive*.84)
