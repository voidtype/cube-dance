"""Eleven spaces and a shiny. Each syllable of the mic relay slaps a shirt
into the album, slightly askew. The next MC fills a different formation.
A double skates off down the side. At the drop the missing foil badge
takes over a front corner, tilting to throw a silver reflection over the
team. The next pages pass the badge from hand to hand, then split it in two.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Allstars Mic (feat. DnB Allstars)", "artist": "Local/4K/DnB Allstars", "bpm": 175.0, "seconds": 142}
SWATCHES = {"away": "#00a6f5", "home": "#ea054f", "trim": "#ffae0c",
            "paper": "#8493b5", "foil": "#defaff"}
KNOBS = {"crooked": Knob(1.,0.,2.), "tilt": Knob(1.,.3,2.)}
PADS = {"swap": Pad("fire","home"), "shiny": Pad("hold","foil")}
# Top, right, bottom, left, clockwise from the crowd's upper left
ORDERS = ((1,7,3,10,5,9,0,6,2,8,4,11), (4,10,7,1,11,5,9,3,6,0,8,2),
          (0,3,6,9,2,5,8,11,1,4,7,10), (10,3,9,4,11,5,1,7,0,8,6,2))


def setup(cube):
    x,y,z = cube.xyz01.T
    axis = np.abs(cube.xyz).argmin(1)
    front = np.flatnonzero(cube.edges & (axis!=2) & (z>.5))
    u = np.where(axis==0, np.where(y>.5,x,3-x), np.where(x>.5,2-y,3+y))[front]
    side = np.floor(u).astype(int)
    along = np.clip((u-side-.115)/.77,0,.999)*3
    slot = side*3+along.astype(int)
    slant = (z[front]-.94)*np.where(slot%2,1.,-1.)
    depth = np.flatnonzero(cube.edges & (axis==2))
    corner = np.flatnonzero(cube.corners)
    mark = np.where(y>.5,np.where(x>.5,1,0),np.where(x>.5,2,3))
    # Distances to the four foils along the front page.
    gap = np.abs(np.arange(4)[:,None]-u)
    return dict(score=Score(), voice=Hero("voice",270,1150), front=front,
                slot=slot, pos=(along%1-.5).astype(np.float32), slant=slant.astype(np.float32),
                distance=np.minimum(gap,4-gap).astype(np.float32), depth=depth, corner=corner,
                diag=cube.diagonals, mark=mark, x=x, y=y, z=z,
                ink=np.full(12,99.), team=np.zeros(12,int), count=0, page=-1,
                kick=9., snap=9., double=9., side=0, tilt=0., start=0, badge=0, active=1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",270,1150), page=-1, start=0, kick=9., snap=9.,
                  double=9., tilt=0., badge=0, side=0, active=1)
        st["ink"][:] = 99.
    h = st["voice"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        st.update(start=e.beats,page=-1,tilt=0.,badge=0)
    n = e.beats-st["start"]
    page = n//16
    act = (s.scene + int(s.drops>0))%4
    rush = min(1., max(0., (11-s.since)/3))
    go = max(s.drive,rush)
    ink = st["ink"]
    if page != st["page"]:
        st.update(page=page,count=0)
        ink[:] = 99.
        if rush:
            ink[:] = 2.
            st["team"][:] = np.arange(12)%2
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["double"] += b
    ink += b
    if h.note or f.pad["swap"].pressed or s.drop:
        order = ORDERS[(page+act)%4]
        j = order[st["count"]%11]
        if ink[j]<20 or f.pad["swap"].pressed:
            st["double"],st["side"] = 0., j//3
        st["active"] = j
        ink[j] = 0.
        st["team"][j] = (n//8 + int(h.pitch>.45) + act)%2
        st["count"] += 1
    k, snap = st["kick"], st["snap"]
    shiny = max(float(f.pad["shiny"].held),rush, s.storm if s.drops and go>.4 else 0.)
    if e.snap and s.since>8:
        st["badge"] = (st["badge"]+(1 if n//8%2 else -1))%4
    badge = st["badge"]
    st["tilt"] += b*f.knob["tilt"]*(.6+.57*e.rumble)
    sweep = 1.-np.cos(np.pi*.5*st["tilt"])

    # Printed corner marks remain visible as the page fills. New shirts
    # land oversized and bounce down to the ruling. The small stripe is
    # offset differently for each shirt number.
    i = st["front"]
    slot = st["slot"]
    age = ink[slot]
    press = np.exp(-age/.43)
    local = st["pos"] + st["slant"]*f.knob["crooked"]*(.74+press)
    d = np.abs(local)
    filled = age < (6.+13*go)
    size = .273+.092*press+.046*e.rumble+.033*rush
    edge = (d>.351)&(d<.402)
    rgb[i[edge & ~filled]] += c["paper"]*(.48+.26*go)
    rgb[i[(d<.027)&~filled]] += c["paper"]*.33
    print_ = filled & (d<size)
    team = st["team"][slot]
    for a,name in enumerate(("home","away")):
        rgb[i[print_ & (team==a)]] += c[name]*(.48+.19*go)
    number = np.abs(local-((slot%3)-1)*.19)<.052
    rgb[i[print_ & number]] = c["trim"]*.58
    rgb[i[print_ & (d>size-.043)]] = c["paper"]*.46
    # A hand comes down on the actual syllable and peels off the paper.
    finger = slot==st["active"]
    rgb[i[finger & (d<.46)]] += c["trim"]*max(np.exp(-ink[st["active"]]/.43),h.level*.34)*.62
    rgb[i[finger & (local<-.25)]] += c["foil"]*np.exp(-ink[st["active"]]/.43)*.42

    # Kick dog-ears the bottom corners. The clap unpeels the two at
    # the top. Bass walks the Xs between them, one diagonal pair at a time.
    j = st["corner"]
    mark = st["mark"][j]
    front = st["z"][j]>.5
    diag = st["diag"][j]
    top = mark<2
    hot = (mark%2 == (n//2+page)%2)
    rgb[j[diag & hot & front]] += c["home"]*(.27+.72*e.rumble)
    rgb[j[diag & ~hot & ~front]] += c["away"]*go*(.06+.19*e.rumble)
    rgb[j[~top & front & ~diag]] += c["trim"]*(.13+.41*go)*np.exp(-k/.39)
    rgb[j[top & front & ~diag]] += c["away"]*(.17+.38*go)*np.exp(-snap/.41)
    # Foil badge rotates its highlight around the edge and across all
    # eleven shirts. A second reflection runs against it on the last page.
    if shiny>.02:
        face = (mark==badge) | ((act==3)&(mark==(badge+2)%4))
        on = j[face & front]
        tilt = st["tilt"]*1.57
        spec = np.sin(st["x"][on]*22*np.cos(tilt)+st["y"][on]*22*np.sin(tilt)+tilt)
        rgb[on] = c["foil"]*(shiny*(.49+.18*spec))[:,None]
        gap = np.abs(st["distance"][badge]-sweep)
        if act in (2,3):
            gap = np.minimum(gap,np.abs(st["distance"][badge]+sweep-2))
        rgb[i[gap<.135]] += c["foil"]*.36*shiny
        rgb[i[(gap>=.135)&(gap<.21)]] += c["away"]*.37*shiny

    # The album's spine runs back on four rails. Bass opens the binding
    # from the centre. Loose doubles fly off over it.
    j = st["depth"]
    z = st["z"][j]
    high = st["y"][j]>.5
    folded = n//8%2
    q = np.abs(z-.5) if folded else .88-z
    seam = np.abs(q-(.08+.24*e.rumble)*(.93 if folded else 1.55))
    rgb[j[seam<.057]] += c["home"]*(.22+.59*go)
    peel = np.where(high,snap,k)
    strip = np.abs(z-.89+peel*.97)
    rgb[j[(strip<.091)&high]] += c["away"]*(.21+.29*go)
    rgb[j[(strip<.091)&~high]] += c["trim"]*(.16+.29*go)
    flick = np.abs(z-1+st["double"]*.74)
    rgb[j[(st["mark"][j]==st["side"])&(flick<.128)]] += c["foil"]*.46
    if rush:
        rgb[j[(np.abs(z-.5)<.18)&(st["x"][j]>.5)]] += c["away"]*.52*rush
    rgb *= max(s.light,.75*s.hero_light)*min(1.,.23+3*f.energy)*min(1.,.18+.105*s.togo)
