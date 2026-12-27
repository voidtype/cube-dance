"""The Bump. Two great putty-coloured seals rear up from the foot of the truss,
inflate to the bass and bump chests at centre on the kick. The slap rolls up
their backs while little pink pups scramble aside on each stab. The first big
collision throws the adults onto the roof and the frame rebounds on four feet."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Bump - Tonite Only Mix", "artist": "Hook N Sling/Kid Kenobi",
        "bpm": 130.61, "seconds": 278}
SWATCHES = {"hide": "#aa6040", "chin": "#ffbf68", "pup": "#ff257a",
            "slap": "#ffdfef", "bruise": "#ab184c"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    # Unfold each half of the front square into a beach four units long,
    # from the meeting point on the sand to the middle of the roof.
    front = np.flatnonzero(z > .745)
    side = np.flatnonzero((z <= .745) & (z > -.76) & cube.rails)
    d = (np.abs(x) + y + 1)[front]
    d = np.where((y[front] > .745) & ~cube.corners[front], 4 - np.abs(x[front]), d)
    return dict(score=Score(), hero=Hero("stab", 315, 820), d=d, front=front,
                hand=np.sign(x[front]), edge=cube.diagonals[front], joint=cube.corners[front],
                row=(z[front] - .86)*2, side=side, back=.77-z[side],
                left=x[side] < 0, high=y[side] > 0, kick=8., slap=8.,
                spin=0., puff=0., pups=np.zeros(4), notes=0, foot=0,
                push=0., snap=0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=8., slap=8., spin=0., puff=0., pups=np.zeros(4),
                  notes=0, foot=0, push=0., snap=0)
    if e.kick or s.drop:
        st["kick"] = 0.
        st["foot"] ^= 1
    else:
        st["kick"] += db
    if e.snap:
        st["slap"] = 0.
        st["snap"] ^= 1
    else:
        st["slap"] += db
    k, snap = st["kick"], st["slap"]
    st["spin"] += db * np.pi * .5
    st["puff"] += (e.rumble - st["puff"]) * (1 - np.exp(-db/.14))
    st["pups"] *= np.exp(-db/.91)
    if h.note:
        st["notes"] += 1
        st["pups"][(0, 2, 1, 3)[st["notes"] % 4]] = 1.
    boom = np.clip((11 - s.since)/3, 0, 1)
    go = max(boom, s.drive)
    alive = .28 + .72 * min(1., 3*f.energy)
    light = alive * s.light * (.28 + .72 * np.clip(s.togo/8, 0, 1))
    count = e.beats
    contrary, swap = count // 8 % 2, count // 16 % 2
    act = s.scene % 4
    # A short lunge and a much slower recoil with a little elastic overshoot.
    push = np.exp(-3.6*k) * np.cos(6.1*k)
    st["push"] += (push - st["push"]) * (1 - np.exp(-db/.05))
    sway = np.sin(st["spin"] * (.5 if act == 0 else 1.))
    lean = st["hand"] * (.1 + .17*contrary) * sway
    d = st["d"]
    if (act == 2 and s.drops or s.drops > 1 and swap) and not boom:
        d = 4 - d
    if act == 3 and not boom:
        d = np.where(st["hand"] > 0, 4 - d, d)
    # At the drop both roll backwards, hit the top and fall back down.
    tumble = 0.
    if s.since < 8:
        t = s.since
        tumble = 2.28 * np.sin(np.pi * (t % 4) / 4)**2
        if s.drops > 1:
            tumble *= .65 + .35*np.cos(t*np.pi)
    # Nose, chest, tucked-in dark neck and the wrinkled flank.
    belly = .42 + .27*st["puff"] + .11*boom
    at = 1.24 + lean + tumble - (.71 + .11*go)*st["push"]
    q = d - at + .29*st["row"]
    skin = np.clip((belly - np.abs(q))*15, 0, 1)
    muzzle = np.clip((.175 - np.abs(q + belly + .22))*17, 0, 1)
    fold = np.clip((.115 - np.abs(q - .42*belly))*16, 0, 1)
    body = skin * (.56 + .34*go + .25*boom) * (1 - .71*fold) * ~st["edge"]
    nose = muzzle * (.48 + .4*e.thump)
    # Impact travels around both elbows. A snare sets a second ripple going
    # from the top down, hand to hand, leaving the other side in shadow.
    shock = np.clip((.38 - np.abs(d - 3.85*k))*7, 0, 1)
    clap = np.clip((.42 - np.abs(4 - d - 3.55*snap))*8, 0, 1)
    clap *= ((st["hand"] > 0) == st["snap"]) | (act == 1) | (boom > .1)
    slap = (shock * (.22 + .48*go) + clap * (.29 + .54*go))
    # The corners bend like springs, with a compressed X inside each foot.
    pad = np.abs(np.abs(d-2)-1)
    spring = np.clip((.29 + .32*np.cos(2*np.pi*k)*np.exp(-1.5*k) - pad)*8, 0, 1)
    spring *= boom * (.45 + .46*st["edge"])
    # Four pups in pairs above the fray. Each note makes one jump clear,
    # its partner waddling in on the offbeat.
    skip = np.sin(st["spin"]*2) * e.air
    pups = np.zeros_like(d)
    for j, hop in enumerate(st["pups"]):
        half = (st["hand"] > 0) == ((j//2) ^ swap)
        centre = 3.70 - .61*(j%2) - .69 * hop + .16 * skip * (-1)**j
        width = .108 + .13*hop + .037*go
        spot = np.clip((width - np.abs(d - centre + .17*st["row"]))*18, 0, 1)
        np.maximum(pups, spot * half * (.39 + .82*hop + .24*boom), out=pups)
    pups *= (~st["joint"] | st["edge"] | (pups > .75))
    # A puff of sand along the sides where each animal used to be.
    depth = st["back"]
    mark = (st["left"] == st["foot"]) | (boom > 0) | (act == 1)
    high = st["high"]
    recoil = np.clip((.48 - np.abs(depth - 1.78*k))*9, 0, 1) * mark * ~high
    scatter = np.clip((.37 - np.abs(depth - 1.94*snap))*8, 0, 1) * high
    tail = np.clip((.27 + .65*st["puff"] - depth)*9, 0, 1) * ~high
    bounce = np.clip((.58 - np.abs(depth - .81 + .6 * np.cos(s.since*np.pi)))*6, 0, 1)
    scatter += bounce * boom
    for ch in range(3):
        rgb[st["side"], ch] += light * go * (recoil * .62*c["chin"][ch] +
            scatter * .63*c["pup"][ch] + tail * .46*c["hide"][ch])
        rgb[st["front"], ch] += light * (body * c["hide"][ch] + nose * c["chin"][ch]
            + slap * c["slap"][ch] + spring * c["bruise"][ch]) + pups * c["pup"][ch] * alive * s.hero_light
