"""What can you do? A cherry penknife answers the stabs, clicking out a
blade, saw, scissors, hook and file. The kick snaps its spring, the low end
pushes out the red cheeks and the snare rasps the teeth. At the drop all
the tools spring open, the knife rolls over and shuts on one toothpick.
Second time the two ends turn opposite ways and the scissors take over."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "What Can You Do for Me (Utah Saints vs. Drumsound & Bassline Smith Mix)",
        "artist": "Drumsound & Bassline Smith/Utah Saints", "bpm": 175.0, "seconds": 205}
SWATCHES = {"shell": "#fc0020", "spring": "#ff4123", "steel": "#4478bb",
            "edge": "#e7fbff", "pick": "#ffcc7c"}
KNOBS = {"blade": Knob(1., .45, 1.25), "teeth": Knob(7., 3., 12.)}
PADS = {"unfold": Pad("fire", "edge"), "scissors": Pad("hold", "steel")}
RIM = (1, 5, 7, 3)


def setup(cube):
    g = Place(cube)
    # Each tool uses a route with its own hinge. Lanes split across
    # the thickness of the truss for the two halves of the scissors.
    routes = {}
    for start in range(8):
        for bit in (1, 2, 4):
            i, u = cube.route(start, start^bit)
            routes[start, bit] = (i, u.astype(np.float32), g.lane[i]>.48)
    return dict(score=Score(), hero=Hero("stab",330,1540), routes=routes,
                cross=[np.flatnonzero((g.near==j)&cube.diagonals) for j in RIM],
                hits=[], tool=0, click=9., rasp=9., show=99., bass=0., pawl=0, hand=0, t=0.)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("stab",330,1540), hits=[], tool=0, click=9., rasp=9., show=99., bass=0.)
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop or f.pad["unfold"].pressed:
        a.update(show=0., hits=[], tool=0, hand=0)
    a["click"] = 0. if e.kick or s.drop else a["click"]+dt
    a["rasp"] = 0. if e.snap else a["rasp"]+dt
    if e.kick:
        a["pawl"] ^= 1
    if e.snap:
        a["hand"] ^= 1
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.16))
    age, k, sn = a["show"], a["click"], a["rasp"]
    a["show"] += dt
    a["t"] += dt
    second = s.drops>1
    n = e.beats//8
    drive, low = s.drive, min(1.,a["bass"])
    act = (s.scene+second)%3
    wind = max(0., min(1., s.togo/8))
    # One full revolution around the front rim, then a very short clack.
    roll = min(4.,max(0.,(age-1)*.88))
    pos = int(roll)*(-1 if second else 1)
    fan = min(1.,max(0.,(7.65-age)*2))
    closed = 7.65<=age<8.55
    power = 0. if closed else max(drive, fan)
    tooth = round(f.knob["teeth"])

    def paint(i, mask, tone, amp):
        j = np.flatnonzero(mask)
        if j.size:
            rgb[i[j]] += c[tone]*amp

    def tool(pivot, bit, kind, length, amp, shine=0.):
        if amp<.035 or length<.04:
            return
        i, u, jaw = a["routes"][pivot,bit]
        end = min(.99, length*f.knob["blade"])
        v = end-u
        body = (u>.082)&(v>0)
        if kind==1:  # saw
            body &= ((v*tooth)%1<.51) | (v<.09)
        elif kind==2:  # two blades slide past one another
            v = v-np.where(jaw, .14, -.14)*np.sin(5*a["t"])
            body = (v>0)&(v<.36)&(u>.08)
        elif kind==3:  # bottle opener
            body &= (v<.115) | (v>.26) | jaw
        elif kind==4:  # file
            body &= ((u*9)%1<.47) | (v<.12)
        else:
            body &= ((v>.19) | jaw) & (abs(u-.28)>.049)
        paint(i, body, "steel", amp)
        paint(i, body & (v<.15), "edge", amp*(.67+shine))
        if shine:
            paint(i,body & ~jaw,"edge", shine*.38)

    # Moulded grip and the white cross in the hinge. The handle physically
    # changes edges each quarter turn, the tools rotate with it.
    left, right, top, far = (RIM[(pos+j)%4] for j in (0,1,2,3))
    i, u, _ = a["routes"][left,left^right]
    grip = min(.89,.54+.20*low+.14*e.thump+.09*fan)
    paint(i,u<grip,"shell",.81+.18*low)
    paint(i,abs(u-grip+.09)<.023,"pick",.78)
    paint(i,abs(u-.16)<.024,"spring",.92)
    rgb[a["cross"][pos%4]] = c["edge"]*.94
    if closed or s.calm>5:
        paint(i,(u>=grip)&(u<grip+.23),"pick",.88)
    # Flared cheeks fold round the two lower corners on the bass.
    for j, pivot in enumerate((left,right)):
        i, u, jaw = a["routes"][pivot,1]
        reach = (.16+.66*low)*(.55+.45*(j==n%2))
        paint(i, (u<reach)&(u>.08), "shell", power*(.46+.46*low))
        paint(i, (np.abs(u-reach)<.037)&jaw, "spring", power)
    if power>.22:
        # Kick drives a spring up from the grip. A second blade follows
        # on the diagonal during the loud sections.
        step = a["pawl"]^(n%2)
        hinge = (left,right)[step]
        bit = left^far
        latch = min(1.,k*4.6)
        reach = (.24+.72*np.sin(1.57*latch))*min(1.,max(0.,(1.42-k)*1.35))
        tool(hinge,bit,0,reach,power,.36*e.thump)
        if act==1 or s.storm>.57:
            tool(hinge^1^bit,bit,3,.67*reach,power*.69)
        if sn<1.6:
            start = (top,far)[a["hand"]]
            tool(start,top^far,1,1.-.48*min(1.,sn),power*min(1.,1.6-sn),e.crack*.54)
            tool(start,1,4,min(.95,.24+sn)*min(1.,1.6-sn),power*.88)
        # Serrated backspring in the housing, progressively more exposed.
        i, u, jaw = a["routes"][left^1,left^right]
        paint(i, (u<.23+.58*low)&((tooth*u)%1<.58), "shell", power*.8)
        if s.storm>.45 or n%2:
            tool((top,far)[1-step],1,act+1,.38+.43*low,power*.67)
    if fan:
        for j, pivot in enumerate((left,right,top,far)):
            rev = (j-pos if second else j+pos)%4
            tool(pivot,1,(rev+1)%5,(.89-.22*(rev%2))*fan,.83*fan)
            if j:
                dest = (left,right,top,far)[(j+1)%4]
                tool(pivot,pivot^dest,2 if second else j-1,.92*fan,fan,.41)
        if second:
            tool(RIM[-pos%4]^1, RIM[-pos%4]^RIM[(1-pos)%4],1,.95,fan)
    rgb *= s.light*(.23+.77*wind)*(1-.23*h.shine)
    # Stabs choose different silhouettes on the crowd side. Pull back
    # the previous tool as the new one springs out and overshoots its stop.
    if h.note:
        j = a["tool"]
        a["hits"] = a["hits"][-1:]+[[0.,j%5,(j+act)%3,h.pitch]]
        a["tool"] += 1
    if not closed:
        for hit in a["hits"]:
            b, kind, loc, pitch = hit
            if hit is a["hits"][-1] and h.on:
                hit[0] = min(b+dt,.32)
            else:
                hit[0] += dt
            if b>1.35:
                continue
            pivot, bit = ((1,2),(3,4),(7,2))[loc]
            if kind==1:
                pivot, bit = 3, 4
            length = (.79+.16*pitch)*min(1.1,.32+4*b,1+.11*np.sin(b*15), (1.35-b)*1.6)
            tool(pivot,bit,kind,length,s.hero_light*1.15, .82*s.hero_light)
            if (second and kind in (0,2,4)) or f.pad["scissors"].held:
                tool(pivot^4,bit,2,length,.85*s.hero_light)
        if f.pad["scissors"].held:
            tool(5,2,2,.92,1.,.83)
    a["hits"] = [hit for hit in a["hits"] if hit[0]<1.35]
    rgb *= .14+.86*min(1.,3.8*f.energy)
