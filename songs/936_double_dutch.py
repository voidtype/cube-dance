"""Two turners wind pink and lime ropes against each other. White trainers
pick out the syllables across the front kerb, jumping clear on each pass.
The ropes double time on the drop, cross hands on the second one, then
unbraid for the verses. In the breaks the kids practise their footwork."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Dirty Vibe (with Diplo, G-Dragon, and CL)", "artist": "Skrillex, Diplo", "bpm": 159.98, "seconds": 206}
SWATCHES = {"gum": "#ff1685", "cord": "#72ce00", "shoes": "#f4fbff", "chalk": "#1466ee"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unfold each half of the frame from the centre of the roof (0)
    # through the turner's hand (1) to the centre of the kerb (2).
    depth = cube.rails & (np.abs(x) > np.abs(z))
    rim = np.flatnonzero(~depth)
    side = np.flatnonzero(depth)
    path = 1 - np.arctan2(y[rim], np.abs(x[rim]))*(2 / np.pi)
    lane = np.where(z[rim] > 0, 1., .36).astype(np.float32)
    soles = np.flatnonzero((y[rim] < -.74) & (z[rim] > 0))
    return dict(score=Score(), voice=Hero("voice", 338, 1040),
                rim=rim, path=path.astype(np.float32), lane=lane,
                hand=np.where(x[rim] > 0, 1., -1.).astype(np.float32),
                outer=np.abs(z[rim]) > .9, corner=g.corner[rim], soles=soles,
                floor=x[rim][soles].astype(np.float32), side=side,
                along=((1-z[side])*.5).astype(np.float32), up=y[side] > 0,
                reverse=x[side] < 0, dash=(np.cos(z[side]*21) > 0),
                turn=0., start=0, clap=5., kick=5., hop=5., foot=0, mark=.12,
                handle=1, bass=0., steps=np.zeros(6, np.float32), speed=.25)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    dt, e = f.dt / s.span, s.ear
    if f.discontinuity:
        st.update(turn=0., start=0, clap=5., kick=5., hop=5., foot=0, mark=.12,
                  handle=1, bass=0., speed=.25)
        st["steps"][:] = 0
    if s.drop:
        st.update(turn=0., start=e.beats, speed=.5, foot=0)
        st["steps"][:] = 0
    beat = e.beats - st["start"]
    eight = (beat // 8) % 4
    act = (s.scene + s.drops) % 4
    burst = min(1., max(0., (10-s.since)/2))
    fast = s.since < 32
    music = min(1., 3.5*f.energy)
    pull = min(1., max(0., s.togo/8))
    drive = max(s.drive, burst)
    force = music * s.light * (.26 + .74*pull)
    voice = music * s.hero_light * (.45 + .55*pull)
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    st["hop"] += dt
    st["steps"] *= np.exp(-dt/.76)
    if e.snap:
        st["handle"] *= -1
    if h.note:
        st["foot"] ^= 1
        st["hop"] = 0.
        slot = min(5, max(0, int(h.pitch * 6)))
        if eight & 1:
            slot = 5 - slot
        st["steps"][slot] = 1.
        st["mark"] = (slot - 2.5) * .205
    st["bass"] += (e.rumble - st["bass"]) * (1 - np.exp(-8*dt))
    k, a, bass = st["kick"], st["clap"], st["bass"]

    # Turn a full revolution in four beats, two at the drop. Each half
    # turn a rope skims the floor. Lock the turners to heard beats.
    rate = .5 if fast else .25 if drive > .35 else .125
    st["speed"] += (rate - st["speed"])*(1-np.exp(-4*dt))
    st["turn"] += st["speed"]*dt
    if e.beat:
        target = round(st["turn"]/rate)*rate
        st["turn"] += (target-st["turn"])*.48
    phase = float(2*np.pi*st["turn"])
    wave, twist = float(np.cos(phase)), float(np.sin(phase))
    path, hand, lane = st["path"], st["hand"], st["lane"]
    # At the top and bottom the two halves join, in between they separate
    # and bank on the uprights. A snare swaps the leading hand.
    bank = (.085 + .15*(eight in (1, 3))) * st["handle"]
    if (s.drops >= 2 and fast) or act == 3:
        bank = .42 * st["handle"]
    if act == 0 and not fast:
        bank *= .55
    cut = hand * (bank * twist)
    reach = .82 + .18*drive
    pink = np.abs(path - (1. + reach*wave + cut))
    green = np.abs(path - (1. - reach*wave + cut))
    thickness = .122 + .055*drive + .043*burst
    # Broad ropes with a black groove and a second, fine strand.
    ropes = []
    for i, d in enumerate((pink, green)):
        cord = np.clip((thickness - d)*22 + .34, 0, 1)
        trim = (d > thickness+.048) & (d < thickness+.108) & st["outer"]
        cord[trim] = .69
        if eight == 2 or act == 2:
            cord[(hand == (1 if i else -1)) & (d > thickness*.53)] *= .24
        cord *= lane * (.52 + .31*drive + .10*burst)
        cord[(lane < .5) & ~st["outer"] & (burst < .5)] = 0
        ropes.append(cord)
    # Keep the strands separate when they pass through one another.
    crossing = (ropes[0] > 0) & (ropes[1] > 0)
    over = st["outer"] if twist > 0 else ~st["outer"]
    ropes[0][crossing & over] = 0
    ropes[1][crossing & ~over] = 0
    # The bass draws the hands together, the clap flicks a loop off each wrist.
    wrist = np.abs(path - 1 - hand*(.36*bass - .17))
    grip = (wrist < .052 + .122*bass) & (lane == 1)
    loop = (np.abs(wrist - 1.48*a) < .125) & (hand == st["handle"])
    blue = grip.astype(np.float32)*(.34 + .66*bass)*drive
    blue += loop * lane * max(0., 1 - 1.24*a)
    # The kick strikes both bottom corners and runs up to the turning hands.
    shock = (np.abs(path - (1.58 - 1.2*k)) < .155) & (path > .86)
    blue += shock * lane * max(0., 1 - 1.22*k) * drive
    if burst:
        blue += st["corner"] * (lane == 1) * (.37*burst)
    # Hold a blue hinge as the rope swings past it. The three colours
    # occupy different strands, so the crossing never flares to white.
    blue = np.minimum(blue, .89) * (1 - .87*np.maximum(*ropes))
    for j in range(3):
        rgb[st["rim"],j] = force*(ropes[0]*c["gum"][j] + ropes[1]*c["cord"][j] + blue*c["chalk"][j])

    # Sideways out of each landing, with the hat ticking above the runners.
    along = st["along"]
    sweep = np.abs(along - k*1.34) < .15 + .1*burst
    beat_hit = (sweep & ~st["up"]).astype(np.float32)*max(0., 1-k)*drive
    off = e.air*max(0., 1-abs(f.audio.beat-.5)*5)
    lace = (st["up"] & st["dash"]).astype(np.float32)*off
    answer = (st["up"] & (st["reverse"] == (st["handle"] > 0)) &
              (np.abs(along - 1.55*a) < .19)).astype(np.float32) * max(0., 1-a)*drive
    for j in range(3):
        rgb[st["side"],j] = force*(beat_hit*c["chalk"][j] + lace*c["cord"][j] + answer*c["gum"][j])

    # One sneaker plants where the syllable falls, the other scissors over
    # it on the next turn. Leave blue footprints and cut the rope below them.
    x = st["floor"]
    pivot = st["mark"]
    spread = .16 + .14*abs(wave) + .08*min(1., st["hop"]*3)
    left = np.abs(x - pivot + spread)
    right = np.abs(x - pivot - spread)
    heels = np.minimum(left, right)
    laces = (left if st["foot"] else right) < .095
    width = .072 + .045*h.level + .025*burst
    steps = st["steps"][np.clip(((x+.615)/.205).astype(int), 0, 5)]
    print_level = steps*(np.abs(x) < .61)*.47*(heels > width)
    shoes = (heels < width)*(.60 + .21*h.level + .10*abs(wave)) + laces*.09
    ix = st["rim"][st["soles"]]
    for j in range(3):
        rgb[ix,j] = rgb[ix,j]*(heels > width+.046) + voice*(shoes*c["shoes"][j] + print_level*c["chalk"][j])
