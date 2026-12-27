"""A cold violet wire hangs over the crowd. The voice pulls a dark opening
between two bright knots in it. House kicks bow the ends down, hats edge
the ceiling and the low line draws a matching curve up from the floor.
In the gap the wire hangs alone. The toms tighten eight white membranes
from top to bottom, then the wire breaks open into curling violet fire."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "In The Air Tonight", "artist": "Kevin McKay", "bpm": 124.0, "seconds": 282}
SWATCHES = {"wire": "#6732ff", "arc": "#ac6aff", "coal": "#2506a6", "burn": "#fc1588",
            "skin": "#fffaff", "glass": "#7799ff"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    ceiling = np.flatnonzero((z > .79) & (y > .78) & ~a.post)
    poles = np.flatnonzero(a.post & (z > 0))
    low = np.flatnonzero(((y < -.78) & ~a.post & (z > -.72)) | (a.post & (z < 0)))
    rafters = np.flatnonzero((y > .78) & (z <= .79) & ~a.post)
    corners = []
    for k in (3, 7, 2, 6, 5, 1, 4, 0):
        i = np.flatnonzero(a.near == k)
        corners.append((i, a.arm[i]))
    return dict(score=Score(), voice=Hero("voice", 290, 650), low=Hero("bass", 65, 170),
                wire=(ceiling, x[ceiling]), poles=(poles, 1-a.up[poles], np.sign(x[poles])),
                floor=(low, a.arm[low], z[low], a.post[low], a.up[low]),
                hat=(rafters, a.arm[rafters], np.sign(x[rafters])), corners=corners,
                toms=np.full(8, 10.), tick=0., k=9., clap=9., side=1, note=0., hit=9.,
                count=0, prev=np.zeros(3), wait=9., fire=False, heat=0., sub=0.)


def add(rgb, i, colour, w):
    on = np.flatnonzero(w > .008)
    if on.size:
        p, v = i[on], w[on].astype(np.float32)
        for k in range(3):
            rgb[p, k] += colour[k]*v


def membrane(f, st, s, dt):
    # In the kickless pickup the first drums speak in the low mids.
    # Listen lower for the next pair, including reattacks on a ringing skin.
    st["toms"] += dt
    st["wait"] += dt
    if s.togo > 5 and s.calm < 3:
        st["count"] = 0
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        st["sub"] = s.drive
        attack = s.ear.snap or s.ear.kick
    else:
        a = np.mean(wave, axis=1)
        spec = np.abs(np.fft.rfft(a*np.hanning(len(a)), 1024))/len(a)
        st["sub"] = max(st["sub"]*np.exp(-dt/.86), min(1., np.linalg.norm(spec[7:18])*2.7))
        if s.togo > 5 and s.calm < 3:
            return
        lo, hi, edge = bands = np.array([np.linalg.norm(spec[l:r]) for l,r in ((19,40),(40,61),(61,91))])
        old = st["prev"]
        attack = (hi > .09 and hi-old[1] > .029 or lo > .074 and lo-old[0] > .034 or
                  hi > .072 and edge-old[2] > .032)
        st["prev"] = bands
    if (attack and st["wait"] > .17 and st["count"] < 8 and
            (s.togo < 4.2 or f.track is None and s.calm > 8) and st["sub"] < .37):
        j = st["count"]
        st["toms"][j] = 0.
        st["count"] += 1
        st["wait"] = 0.
        if j >= 3:
            st["fire"] = True


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice", 290, 650), low=Hero("bass", 65, 170),
                  k=9., clap=9., hit=9., count=0, wait=9., fire=False, heat=0., sub=0.)
        st["prev"].fill(0)
        st["toms"].fill(10.)
    h, bass = st["voice"], st["low"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    bass.hear(f.audio, e, f.dt, s.span)
    membrane(f, st, s, dt)
    st["tick"] += dt
    st["k"] = 0. if e.kick else st["k"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.snap:
        st["side"] *= -1
    if h.note:
        st["hit"] = 0.
        st["note"] = (.12+.41*h.pitch) * (-1 if st["note"] > 0 else 1)
    st["hit"] += dt
    t, block = st["tick"], e.beats//8
    blast = min(1., max(0., (12-s.since)/4))
    drive = max(s.drive * min(1., st["sub"]*3.2), blast)
    live = min(1., .33 + f.energy*3.)
    hold = .28 + .72*min(1., max(0., s.togo/8))
    if s.drop:
        st["heat"] = 1. if st["fire"] or s.drops > 1 else 0.
    hot = st["heat"]*drive
    edge = c["wire"]*(1-hot) + c["burn"]*hot
    # Kick takes a bite from the two ends. The folds hit the floor a half beat apart.
    i, u, side = st["poles"]
    hand = 1 if (e.beats + block//2)%2 else -1
    age = st["k"] - (side != hand)*(.12 if block%2 else .27)
    if s.scene%3 == 1:
        u = np.where(side > 0, 1-u, u)
    length = .30 + .11*drive + .18*blast
    dist = age*1.48 - u
    fold = np.clip(1-dist/length, 0, 1)*(dist >= 0)
    add(rgb, i, c["arc"], fold*drive*.94)
    add(rgb, i, c["glass"], (np.abs(dist)<.042)*drive*.77)
    # The clap recoils against the bow on one side, double in the chorus.
    split = np.abs(u-.5) - st["clap"]*.79
    snap = np.clip(1-np.abs(split)/.165, 0, 1)
    add(rgb, i, c["skin"], snap * np.where(side==st["side"], .83, .37*s.storm)*drive)
    if hot:
        curl = np.sin(13*u - t*4 + 2*side) + .48*np.sin(22*u-t*7)
        tongue = (u < .24 + .38*blast + .16*curl) & (curl > -.32)
        add(rgb, i, edge, tongue*(.68*hot + .54*blast))
    elif blast:
        double = np.abs(np.abs(u-.5)-.25-.12*np.sin(t*3+side))
        add(rgb, i, c["wire"], (double < .125) * blast*.86)
    # The sub draws two horns under the hanging wire. Centre-out on the reply.
    i, d, z, post, up = st["floor"]
    root = np.where(post, up*1.9, 1-d if block%4 == 2 else d)
    pressure = .22+.46*bass.level+.23*e.rumble+.23*blast
    horn = (root < pressure) & (root > .11) & ((root < pressure*.61) | (root > pressure*.77))
    add(rgb, i, c["coal"], horn*drive*(.78+.27*bass.level))
    add(rgb, i, edge, (np.abs(root-pressure)<.075)*drive*(.42+.48*bass.level))
    i, a, handrail = st["hat"]
    off = np.exp(-abs(f.audio.beat-.52)*10)*min(1., e.air*2.7)
    teeth = np.abs(a-(.23+.51*off)) < .11
    add(rgb, i, c["glass"], teeth * (.2+.8*off) * drive * (handrail==hand if block%2 else 1.))
    if blast:
        add(rgb, i, edge, (a < .68) * blast*.74)
    rgb *= hold*s.light*live*(1-.22*h.shine)
    # One continuous strand when the room empties. The voice parts it like curtains.
    i, x = st["wire"]
    gap = np.abs(x-st["note"]-.07*np.sin(t*.5))
    half = .05 + .22*h.level + .14*np.exp(-st["hit"]*5)
    length = .77+.22*drive
    body = (np.abs(x)<length) & (gap>half)
    add(rgb, i, edge, body*(.58+.20*drive+.24*blast)*s.hero_light*live)
    knot = np.abs(gap-half)
    add(rgb, i, c["skin"], (knot<.078)*(.53+.47*h.level)*s.hero_light*live)
    for j, (i, d) in enumerate(st["corners"]):
        age = st["toms"][j]
        if age < .94:
            head = (d < .26+.58*age) & (d > max(0., .85*age-.22))
            add(rgb, i, c["skin"], head*min(1., (1-age)*1.3))
            if j%4 >= 2:
                p, r = st["corners"][j-2]
                add(rgb, p, c["glass"], (np.abs(r-.25-age*.74) < .14) * (1-age))
        elif j in (0, 1, 4, 5):
            sweat = np.abs(d-.19-.07*np.sin(t*.94+j*3))<.046
            add(rgb, i, c["arc"], sweat*(.31+.34*e.air)*live*s.light)
            if blast:
                add(rgb, i, edge, (d<.46)*blast*.88)
