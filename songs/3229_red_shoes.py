"""Two patent shoes with nobody inside them. The kick plants a heel, the late bass
note rolls it onto the toe, the offbeat puts a glint on the buckle. Each syllable
sends the pair up another step. They kick the lid of a little graphite box in
the break and escape on every edge. On their return half the dancers go backwards."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Dancing (Again!)", "artist": "Eats Everything/Tiga/Audion/Ron Costa",
        "bpm": 125.0, "seconds": 399}
SWATCHES = {"patent": "#ff0810", "heel": "#ff4322", "buckle": "#ffd8af",
            "sole": "#7614ce", "box": "#716477"}
# Landing spots and the foot that leads. Two singles, a crossing, a wait,
# then the little double step which sets up the next bar.
STEPS = (-.33, -.11, .23, .23, .38, .10, -.32, -.09)
LEAD = (1, -1, 1, 1, -1, 1, -1, -1)


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    a = np.abs(cube.xyz).argmin(1)
    i = np.flatnonzero(~g.corner)
    post, floor, roof = g.post[i], cube.rails[i] & (y[i]<0), cube.rails[i] & (y[i]>0)
    front = (z[i]>.78) & (a[i]!=2)
    side = np.where(a[i]==0, np.sign(y[i]), np.sign(x[i])).astype('f')
    u = np.choose(a[i], (x[i],y[i],z[i])).astype('f')
    j = np.flatnonzero(g.corner & (z>0))
    k = np.flatnonzero((y>.78) & cube.rails)
    return dict(score=Score(), voice=Hero("voice", 300, 750), roll=Hero("bass",85,218),
                shoes=(i, u, post, floor, roof, front, side, a[i]==2),
                lids=(j, y[j]>0, x[j]>0, cube.diagonals[j]),
                studs=(k, np.abs(x[k]+z[k]*.13), z[k]),
                box=np.flatnonzero((g.gaps[:,1]<.21) & ~cube.diagonals),
                count=0, foot=1, tap=9., clap=9., tick=9., last=0., rung=0,
                pos=-.33, target=-.33, tilt=.2, weight=0., hop=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    h, low = st["voice"], st["roll"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    low.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity or s.drop:
        st.update(count=0, foot=1, tap=0. if s.drop else 9., clap=9., tick=9.,
                  last=0., rung=0, pos=-.33, target=-.33, tilt=.2, weight=0., hop=0.)
    # The opening percussion has virtually no sub. Ignore the automatic
    # gain on that intro so that the room really starts with just two feet.
    wave = f.audio.wave
    body = 1.
    if wave is not None and len(wave)>=64:
        total = np.cumsum(wave.mean(axis=1))
        size = len(wave)//8
        body = min(1., 23.*float(np.std(total[size:]-total[:-size]))/size)
    st["weight"] += (body-st["weight"])*(1.-np.exp(-dt/.95))
    if e.beat:
        st["count"] += 1
    n = max(0, st["count"]-1)
    phrase, figure = n//8%4, (n//32 + s.drops)%4
    if e.kick or e.beat:
        step = (n if phrase%2==0 else 7-n)%8
        st["target"] = STEPS[step]*(-1 if figure%2 else 1)
        st["foot"] = LEAD[step]*(-1 if phrase>1 else 1)
    if e.kick:
        st["tap"] = 0.
    if e.snap and (f.audio.beat < .32 or f.audio.beat > .86 or e.drive<.45):
        st["clap"] = 0.
    # A high transient between kicks clicks the buckles shut.
    if .36 < f.audio.beat < .84 and e.air > max(.08,st["last"]*1.05) and st["tick"]>.42:
        st["tick"] = 0.
    st["last"] = e.air
    st["pos"] += (st["target"]-st["pos"])*(1-np.exp(-dt/.114))
    if h.note:
        st["rung"] = (st["rung"]+1)%8
        st["tilt"] = .68*(h.pitch-.5)
        st["hop"] = 1.
    st["hop"] *= np.exp(-dt/.37)
    tap, snap, tick = (st[l] for l in ("tap","clap","tick"))
    for key in ("tap","clap","tick"):
        st[key] += dt
    weight = max(0.,1.-tap*1.7)**2
    clap = max(0.,1.-snap*1.55)
    hat = max(0.,1.-tick*2.8)
    drive = max(s.drive, e.drive) * min(1., 2.*st["weight"])
    release = s.since < 9
    party = s.storm>.66 or release
    life = min(1., f.energy*4)
    build = min(1.,.18+.097*max(0.,s.togo)) if s.since>12 else 1.
    dance = max(drive, float(release))
    foot = st["foot"]
    i,u,post,floor,roof,front,side,deep = st["shoes"]
    # The first couple stays in front. New rows join on successive eights.
    # In the dark the two dancers return to the bottom rail.
    if party:
        cast = np.ones_like(front)
    elif dance>.36:
        cast = front | (floor & deep) | (post & (side==foot)) | (roof & deep & (phrase==3))
    else:
        cast = front & (floor | (post & (side==foot) & (n>=8)))
    power = np.where(front, 1., .53+.21*party).astype('f') * cast
    center = st["pos"] * (side if phrase%2 else 1.)
    if s.drops >= 2 or figure==3:
        center = np.where(post, -.28*side - .55*center, center)
    # Bass rolls a violet sole along the depth beams, in the gap before
    # the next downbeat. The two rows point in opposite directions.
    roll = low.level
    sole = np.abs(u-side*(.62-1.15*roll))
    rubber = (deep | (~front & post)) & (sole < .075+.12*roll)
    rgb[i] += c["sole"]*(rubber*dance*(.25+.64*roll))[:,None]
    # A heel and a separated, longer toe on each side of the pair.
    hop = st["hop"]
    solo = front & (post if st["rung"]%4 in (1,2) else roof if st["rung"]%4==3 else floor)
    center = np.where(solo, center*.36+st["tilt"]+.15*hop, center)
    lift = (.09+.085*(phrase>=2))*(1-weight)
    spacing = .255+.082*roll+.052*release
    offset = u-center
    forward = np.where(offset>=0, 1., -1.).astype('f')
    leading = forward==foot
    shoe = np.abs(offset)-spacing + np.where(leading, lift, -.035*roll)
    if figure==2:
        shoe = -shoe
    wide = .082+.018*party+.009*weight
    toe = np.abs(shoe-.064)<wide
    heel = np.abs(shoe+.157)<(.039+.021*weight+.008*party)
    stamp = floor | (post & (side==foot))
    red = toe*power*(.58+.24*leading+.26*weight*stamp+.17*release)
    orange = heel*power*(.48+.50*weight+.24*roll)
    # Laces at the front open with the vocal. Keep every attack readable
    # even when the singer pitches the same note twice.
    glint = (np.abs(shoe-.075)<(.026+.058*hop)) & solo
    for channel in range(3):
        rgb[i,channel] += c["patent"][channel]*red+c["heel"][channel]*orange
    j,top,right,diag = st["lids"]
    base = (~top & (diag | (right==(foot>0))))*(.22+.76*weight)
    lid = top*(.95*clap)*(diag | (right==(foot<0)))
    rgb[j] += (base[:,None]*c["patent"] + lid[:,None]*c["heel"])*dance
    k,x,z = st["studs"]
    stud = (np.abs(x-(.24+.39*(phrase%2)+.21*hat))<.105) & (z>0)
    rgb[k] += c["buckle"]*(stud*(hat*.84+.33*e.air))[:,None]
    if s.calm>3 or s.togo<8 or dance<.35:
        rgb[st["box"]] += c["box"]*(.34+.39*hop+.21*clap)
    rgb *= s.light*life*build*(1.-.21*h.shine)*(1.22 if release else 1.)
    rgb[i] += c["buckle"]*(glint*life*build*s.hero_light*(.45+.74*hop+.38*h.level))[:,None]
