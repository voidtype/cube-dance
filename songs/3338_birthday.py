"""Four weeks folded round a calendar, seven spaces to a side. A violet pen ticks
off the dates and each syllable puts a bright nib on the page. It hesitates just
short of the day circled in pink. On the downbeat that circle springs out to
surround the crowd, flinging scraps towards the back. The next time it tears
into two elastic loops which the bass pulls apart and the clap snaps together."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Birthday (Disclosure VIP Remix)", "artist": "Disclosure", "bpm": 131.0, "seconds": 284}
SWATCHES = {"paper": "#8096be", "pen": "#7722ff", "date": "#ff0474", "nib": "#ffd9f4"}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz / 1.30).T
    front = np.flatnonzero(z > .82)
    # Square perimeter, clockwise from top left. Keep all strips of a day together.
    pos = np.where(abs(x) < abs(y), np.where(y > 0, 1+x, 5-x),
                   np.where(x > 0, 3-y, 7+y)) * 3.5
    day = pos[front] % 28
    depth = np.flatnonzero((abs(x) > .78) & (abs(y) > .78))
    back = np.flatnonzero((z < -.82) & ~a.corner)
    return dict(score=Score(), hero=Hero("voice", 305, 890), front=front, day=day,
                tile=abs(day%1-.5), slant=(z[front]-.95)*2.2, depth=depth,
                away=(1-z[depth])*.5, side=np.sign(x[depth]*y[depth]),
                back=back, scraps=pos[back], time=0., voice=0., pen=0., toss=9.,
                smack=9., stroke=9., tilt=0., bass=0., count=0, page=0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(toss=9., smack=9., stroke=9., count=0, page=0, voice=0., time=0., pen_turn=0., bass=0.)
    st["time"] += db
    t = st["time"]
    st["smack"] = 0. if e.snap else st["smack"]+db
    st["stroke"] = 0. if e.kick else st["stroke"]+db
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-db*7))
    if s.drop:
        st.update(count=0, toss=0., pen_turn=0., page=st["page"]+1)
    if e.beat:
        st["count"] += 1
    live = .33+.67*min(1.,f.energy*3.3)
    party = s.drops and (s.since < 16 or s.storm > .48 and s.calm < 3 and s.togo > 16)
    go = max(s.drive, .8 if s.since < 9 else 0.)
    blast = np.clip((10-s.since)/2,0,1)
    beat = st["count"]
    turn = (beat//8)%4
    twin = s.drops%2 == 0 and s.drops > 0
    clock = st["day"]
    tile = st["tile"]
    front = st["front"]
    # The marked day stays put on the page. As the deck counts down the pen
    # slows to half time, trembling a day short of its target.
    birthday = (23.5 + 7*st["page"])%28
    remain = min(27,max(1,np.ceil(s.togo)-min(3,np.floor(s.togo/2)))) if s.togo < 30 else 27-beat%27
    mark = birthday-remain + .12*np.sin(12*t)*np.clip((7-s.togo)/6,0,1)
    if h.note:
        st["voice"] = 1.
        st["pen"] = (mark + (1+int(5*h.pitch))*(1 if beat//16%2 else -1)
                     if not party else birthday + 7*(st["count"]%4)+5*h.pitch+3*st["tilt"])
        st["tilt"] = 1-st["tilt"]
    st["voice"] *= np.exp(-db/.48)
    vocal = max(st["voice"], .65*h.level)
    slow = .34+.66*min(1.,max(0.,s.togo/8)) if s.since>10 else 1.
    power = live*s.light*slow
    frame = np.zeros((len(front),3),np.float32)

    def around(centre, period=28.):
        return abs((clock-centre+period*.5)%period-period*.5)

    if not party:
        passed = (birthday-clock)%28 > remain
        page = (tile < .255) * (.37+.23*go+.18*e.thump)
        slash = (abs(tile-abs(st["slant"]))<.097) & passed
        frame += ((~passed)*page)[:,None]*c["paper"]
        frame += (passed*(.56*page+.48*slash))[:,None]*c["pen"]
        ring = around(birthday)
        frame[ring<2.15] *= .12
        frame += ((abs(ring-1.15)<.48+.19*st["bass"])*(1.+.3*h.level))[:,None]*c["date"]
        cross = abs(around(mark)-.46*e.thump)
        frame += (cross < .48+.53*go)[:,None]*c["pen"]*1.15
        # The clap folds a whole week down its crease.
        crease = around(3.5+7*(beat//2%4))
        frame += ((crease < 3.3)*e.crack*go*.78)[:,None]*c["date"]
    else:
        # Stretch the little circle right round the page. The black opening in
        # the loop follows the impact, and the bass flexes the ends back in.
        st["toss"] += db
        radius = 1.1+12.9*(1-np.exp(-st["toss"]*2.5))
        split = twin ^ (s.scene%2 == 1)
        period = 14. if split else 28.
        drift = (1 if turn<2 else -1)*(.95+1.4*st["bass"])
        st["pen_turn"] = (st.get("pen_turn",0.)+drift*db)%28
        centre = birthday+st["pen_turn"]+1.4*e.crack
        span = period*(.29+.115*st["bass"]+.065*blast)
        dist = around(centre,period)
        reach = min(radius,span)
        ink = np.clip((reach-dist)*2,0,1)
        dashes = (.46+.54*(tile<.35)) if turn%2 else 1.
        frame += (ink*dashes*(.63+.28*e.thump+.26*blast))[:,None]*c["date"]
        frame += (abs(dist-reach)<.69+.63*e.crack)[:,None]*c["nib"]*.84
        frame += ((dist>reach+1.3)*(tile<.19))[:,None]*c["pen"]*(.4+.45*e.air)
        if st["toss"] < 1.4:
            frame += (abs(around(birthday)-radius)<1.6)[:,None]*c["nib"]*.91

    # The kick knocks crossed-out dates off the front. The clap tears the
    # opposite corners in reverse and the high end catches their cut edges.
    d, sign = st["away"], st["side"]
    kick = st["stroke"]
    tear = st["smack"]
    flight = d - (1.3*kick-.16) + .115*sign
    if turn in (1,3):
        flight += .16*sign
    scraps = (abs(flight)<.12+.065*st["bass"])*(.58+.36*e.thump)
    fold = abs(d-(.95-1.35*tear)-.14*sign) < .14
    paper = (scraps[:,None]*c["pen"]+fold[:,None]*c["paper"]*.69)*go
    if party:
        stretch = .07+.28*st["bass"]+.15*e.thump
        paper += ((abs(d-stretch*(1+.48*sign)) < .095+.055*blast)[:,None]*c["date"]*.85)
    rgb[st["depth"]] += paper*power
    if party or go>.5:
        curl = (st["scraps"]-kick*2)%3.5
        rgb[st["back"]] += ((curl<.4+.55*blast)[:,None]*c["pen"]*(.35+.4*e.air)*power*go)
    rgb[front] += frame*power*(1-.25*vocal)
    # Each syllable leaves a separate pale stroke, with a violet shadow.
    nib = around(st["pen"],14. if party and twin else 28.)
    width = .55+1.05*vocal
    voice = ((nib<width)[:,None]*c["nib"] + (abs(nib-width-.45)<.3)[:,None]*c["pen"])
    rgb[front] += voice*(vocal*1.3*live*s.hero_light)
