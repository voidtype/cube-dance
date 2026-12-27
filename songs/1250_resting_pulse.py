"""Ruhepuls. A sleeper under blue ice, one amber pulse rising, opening and sinking in the
same four beats while the drums tear past outside. The first drop thaws the chamber from the
inside out. Next a second pulse answers across the window, finally both hearts in unison.
In the long break, shards of frost close back over the glass."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ruhepuls", "artist": "Camo & Krooked", "bpm": 175.04, "seconds": 264}
SWATCHES = {"frost": "#388eff", "deep": "#102ecb", "core": "#ff4903",
            "pulse": "#ffb41d", "steel": "#a5b4c4", "steam": "#ffecd0"}


def setup(cube):
    g = Place(cube)
    x,y,z = (a.astype(np.float32) for a in (g.x,g.y,g.z))
    # Keep the outside face of the chamber frozen longer than the inside.
    pods = []
    for side in (-1,1):
        i = np.flatnonzero((x*side > 0) & (z > 0) & (g.post | cube.diagonals | (g.corner & (z > .92))))
        layer = x[i]*side+.58*z[i]
        crust = layer > np.median(layer)
        shards = np.sin(29*y[i]+26*layer)+.43*np.sin(54*y[i]-32*z[i])
        pods.append((i,y[i],crust,shards.astype(np.float32),cube.diagonals[i]))
    rail = np.flatnonzero(cube.rails & (z > .30))
    # Unfold the header and sill into two continuous tracks that bend into the distance.
    along = np.where(abs(x[rail]) < .77,x[rail],np.sign(x[rail])*(1.6-z[rail]))
    rear = np.flatnonzero(g.post & (z < 0))
    return dict(score=Score(), bass=Hero("bass",42,200), pods=pods, rail=rail,
                along=along.astype(np.float32), upper=y[rail] > 0, outer=(z[rail] < .65),
                rear=rear, tail=y[rear], rx=x[rear], lane=g.lane[rail].astype(np.float32),
                age=10., thrust=8., snap=8., heart=0., pitch=.4, charge=0., direction=1,
                time=0., thaw=0., start=0, systole=0., act=0)


def show(rgb, group, tone, value):
    take = np.flatnonzero(value > .005)
    a, v = group[take], value[take].astype(np.float32)
    for channel in range(3):
        rgb[a,channel] += v*tone[channel]


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["bass"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(age=10.,thrust=8.,snap=8.,heart=0.,charge=0.,time=0.,thaw=0.,
                  start=0,systole=0.,act=0,direction=1)
    if s.drop:
        st["start"] = e.beats
        st["act"] = s.drops
        if f.track and f.track.phrase:
            # Retain the call and response if mixed in at a later chorus.
            last = ""
            breaks = 0
            for section in f.track.phrases:
                if section.time > f.track.phrase.time:
                    break
                breaks += int(section.kind == "chorus" and last != "chorus")
                last = section.kind
            st["act"] = max(st["act"],breaks)
    st["time"] += dt
    n = e.beats-st["start"]
    turn, swap = (n//8)%2, (n//16)%2
    form = (n//32 + st["act"])%4
    peak = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,.65*e.drive,peak)
    alive = min(1.,f.energy*3.3)
    st["thrust"] = 0. if e.kick else st["thrust"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if e.snap:
        st["direction"] *= -1
    st["age"] += dt
    if h.note:
        st["pitch"] = h.pitch
        st["charge"] = 1.
    st["charge"] *= np.exp(-dt/.62)
    # Let the bass trigger contractions, never the rapid double kicks between them.
    if s.drop or ((h.note or e.kick or e.beat) and st["age"] > 3.68):
        st["age"] = 0.
        st["heart"] = max(.46,h.level,e.rumble,peak)
    st["systole"] += (max(.7*h.level,e.rumble)-st["systole"])*(1-np.exp(-dt/.21))
    st["thaw"] += (max(peak,.8*s.storm)-st["thaw"])*(1-np.exp(-dt/(.29 if peak else 3.)))
    heat, sub = st["thaw"], st["systole"]
    t = st["time"]

    # The drums pass outside the enclosure. Long grey splinters shear across the roof on
    # snares, with four parallel lanes moving at slightly different speeds.
    group, u, top, outside = (st[k] for k in ("rail","along","upper","outer"))
    lane = st["lane"]
    k, p = st["thrust"],st["snap"]
    sign = st["direction"]
    if p < 1.45:
        shear = sign*u - 1.62 + p*(2.9+.74*lane)
        if form == 2:
            shear = np.abs(u) - 1.85 + p*(1.88+.34*lane)
        stripe = np.clip(1.2-np.abs(shear)/.54,0,1)
        show(rgb,group,c["steel"],stripe*(top | (outside & bool(turn)))*go*.74)
    if k < 1.6:
        wake = np.abs(u) if not swap else 1.9-np.abs(u)
        piston = np.clip(1.36-np.abs(wake-1.49*k)/.41,0,1)
        show(rgb,group,c["core"],piston*~top*go*.96)
    # Sub bass shoves two heavy jaws together. Space between them follows the growl.
    distance = (.22+1.17*(1-sub)) + .26*st["pitch"]
    offset = np.abs(u)-distance
    jaw = np.abs(offset) < .105+.135*go
    show(rgb,group,c["deep"],jaw*(.16+.43*go))
    show(rgb,group,c["pulse"],(np.abs(offset) < .08+.18*st["charge"])*~top*go*.83)
    if go > .32:
        # Starlight past the side windows, straight into the crowd on the offbeat.
        dash = (u*(1 if turn else -1)+lane*.54+t*(.63+.11*form))%1.25
        show(rgb,group,c["steel"],(dash < .15+.18*e.air)*outside*go*(.26+.39*e.air))
    if heat > .28 and form in (0,2):
        # A cold afterimage of the pod, left far behind it.
        echo = st["tail"]+.42*np.sign(st["rx"])*np.cos(t*np.pi/2)
        show(rgb,st["rear"],c["frost"],(np.abs(echo)<.36)*heat*.32)

    # Resting pulse. The second pod is initially unlit. At full pressure it wakes up,
    # first out of phase and then beating with the first.
    for j,(idx,y,crust,shards,lace) in enumerate(st["pods"]):
        main = j == (int(form == 3) ^ swap)
        gain = 1. if main else min(1., .60*go**2+.32*heat) * min(1.,heat*2+go*.66)
        lag = 0. if main or st["act"] >= 4 else (1.6 if st["act"] >= 2 else .65)
        age = (st["age"]-lag)%4 if lag else st["age"]
        phase = min(1.,age/2.85)
        climb = np.sin(np.pi*phase)**1.45
        centre = -.86+1.55*climb
        extent = .095+.10*st["heart"]+.155*sub+.29*heat+.21*peak
        r = np.abs(y-centre)
        window = (r < extent) & (~crust | (heat > .47) | (r < extent*.47))
        glass = (shards < -.34+.54*go) & (crust | (y < -.6) | lace)
        ice = glass & ~window & (r > heat*(.65+.24*climb))
        show(rgb,idx,c["frost"],ice*gain*(.31+.29*go))
        show(rgb,idx,c["deep"],((lace & main) | ((shards > .85) & crust))*gain*(1.-heat)*.48)
        fire = (.39+.56*climb+.27*peak)*gain
        show(rgb,idx,c["core"],window*fire)
        show(rgb,idx,c["pulse"],(r < extent*.55)*fire*(.69+.31*st["charge"]))
        if heat > .3:
            rim = np.abs(r-extent)
            show(rgb,idx,c["steam"],(rim < .092)*heat*gain*.71)
        if peak:
            show(rgb,idx,c["core"],lace*peak*.60)
    if peak:
        # Heat spills around the ends of the post, never across the central opening.
        spill = (np.abs(u) > .38+.29*np.cos(s.since*np.pi/2)) & (np.abs(u) < 1.18)
        show(rgb,group,c["pulse"],spill*peak*.71)
    hold = min(1.,.24+.09*max(0.,s.togo)) if s.since > 12 else 1.
    rgb *= s.light*alive*hold
