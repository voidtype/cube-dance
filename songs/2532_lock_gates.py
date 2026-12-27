"""Riverside. Two black mitre gates bite into a bottle-green canal. A ribbon of water
creeps up behind their brass lips. Each flute attack shoots a white jet up a paddle.
The first breach peels the gates apart from the sill, sweeping the water over the
crowd and back along the roof. At the second breach the two torrents meet head on."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Riverside (Reloaded)", "artist": "Tujamo/Sidney Samson", "bpm": 126.0, "seconds": 175}
SWATCHES = {"pool": "#006968", "river": "#00ec78", "jet": "#d1fff5", "brass": "#ffaf26"}
KNOBS = {"sluice": Knob(1., .45, 1.55), "pressure": Knob(1., .5, 1.7)}
PADS = {"breach": Pad("fire", "river"), "twin jets": Pad("hold", "jet")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Unfold both banks from the threshold up to the lintel, then back along the roof.
    front = (z > .72) & (cube.posts | cube.corners | (np.abs(x) < .78))
    i = np.flatnonzero(front)
    u = np.where(cube.posts, 2+y, np.where(y>0, 4-np.abs(x), np.abs(x)))
    u[cube.corners] = (2+y-.5*np.sign(y)*(np.abs(x)-.91))[cube.corners]
    bank = np.flatnonzero(cube.rails & (np.abs(x)>.78))
    back = np.flatnonzero(~front & ~np.isin(np.arange(cube.n),bank))
    return dict(hero=Hero("lead", 295, 812), score=Score(), face=i, u=u[i], side=np.sign(x[i]),
                fleck=cube.rng.random(i.size).astype(np.float32), bank=bank, depth=z[bank],
                high=y[bank]>0, wall=np.sign(x[bank]), back=back, by=y[back], bx=x[back],
                tick=0., fill=.22, kick=9., clap=9., jets=[], last=9., pitch=.4, hand=1,
                rush=99., count=0, bass=0., origin=0)


def line(d, w):
    return np.clip((w-np.abs(d))*32+.5,0,1)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(jets=[], kick=9., clap=9., last=9., fill=.22, rush=99., origin=0,
                  bass=0., count=0, hero=Hero("lead",295,812))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    st["tick"] += dt
    st["last"] += dt
    st["rush"] += dt
    if s.drop or f.pad["breach"].pressed:
        st.update(rush=0., fill=.08, origin=e.beats)
    if s.drop:
        st["count"] += 1
        if f.track and f.track.phrase:
            st["count"] = max(st["count"],sum(p.kind=="chorus" and
                (j==0 or f.track.phrases[j-1].kind!="chorus") for j,p in enumerate(f.track.phrases)
                if p.time <= (f.track.elapsed or 0)+.2*s.span))
    n = e.beats-st["origin"]
    second = st["count"] >= 2
    t, age = st["tick"], st["rush"]
    flood = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,flood)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    k, a = st["kick"],st["clap"]
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.12))
    bass = st["bass"]
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.19 and st["last"]>.30):
        st.update(hand=-st["hand"],last=0.,pitch=h.pitch)
        st["jets"] = st["jets"][-3:]+[[0.,st["hand"],h.pitch]]
        st["fill"] = min(1.,st["fill"]+.038)
    st["fill"] += (max(e.lift,.17+.55*go)-st["fill"])*(1-np.exp(-dt/14))
    level = st["fill"]
    # A V viewed from the banks. Bass pushes the heel out. Kick breaks a gap
    # at the meeting point, clap slaps the high water back down the other side.
    i,u,side = st["face"],st["u"],st["side"]
    lean = .24*np.sin(t*.54)*side*(1-e.lift)
    heel = .34+level*1.48+lean+.47*bass
    if n//16%2:
        heel += .31*side*(1-2*(n//8%2))
    lip = heel + .45*min(1,k*2)*np.exp(-k)
    if flood:
        q = min(1.,age/1.65) if age<2 else .5+.5*np.cos((age-2)*np.pi/2)
        lip = lip*(1-flood)+flood*(.48+2.94*q)
    water = lip-u
    width = (.32+.18*go+.16*bass+.62*flood)*f.knob["sluice"]
    body = (water>0)*(water<width)
    green = body.astype(np.float32)*(.49+.25*go+.36*flood)
    gold = line(water+.075,.048)*(.64+.29*e.thump)
    white = line(water-.072,.046)*(.34+.25*e.air)
    # The second release opens a second paddle in the roof.
    if second and (flood or n//8%2):
        green += line(4-u-lip,.12+.19*flood)*(.52+.45*flood)
    if k<.93:
        stroke = line(u-.13-2.56*k,.14+.08*go)*(1-k**2)
        green += stroke*go
    if a<1:
        slap = line(4-u-2.7*a,.203)*(1-a)
        gold += slap*(.25+.75*go)*(1-.81*flood)

    # Four long channels. Upper water runs against the lower current.
    j,z,high = st["bank"],st["depth"],st["high"]
    direction = np.where(high,-1.,1.).astype(np.float32)
    if n//8%2:
        direction *= st["wall"]
    drift = z*direction+.24*st["wall"]+(.46 if s.scene%2 else .29)*t
    foam = line(np.sin(4.3*drift),.13+.12*bass)
    current = foam*(.32+.53*bass)*(.38+.62*go)
    if flood:
        wave = line(z*direction+1-2*(age%2)/2,.51)
        current += wave*flood
    strikes = np.where(high,a,k)
    sweep = line(z*direction+1-2.6*strikes,.175)*np.maximum(0,1-strikes)
    rgb[j] = current[:,None]*c["river"]+sweep[:,None]*c["jet"]*go*.65
    # Upstream, a raised waterline and a dark reflection. The hats pick out ripples.
    j,y,x = st["back"],st["by"],st["bx"]
    top = .32+.12*np.sin(3*x+t)+.11*bass
    rim = line(y-top,.105+.11*go)
    reflection = line(y+top,.095)*(np.sin(16*y+3*t)>0)
    pool = (rim+reflection*.72)*(.57+.59*go)
    pool += (np.abs(y)>.79)*line(np.sin(6*x-t),.172)*(.49+.56*e.air)
    rgb[j] = pool[:,None]*c["pool"]
    dim = s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine)

    rgb *= dim
    white *= dim
    for jet in st["jets"]:
        jet[0] += dt*f.knob["pressure"]
        b,hand,pitch = jet
        head = .24+min(1.,b)*(2.3+1.46*pitch)
        gap = head-u
        twin = flood or f.pad["twin jets"].held or (n//8%2 and go>.65)
        which = (side==hand) | bool(twin)
        spray = line(gap,.12)+.7*((gap>.17)&(gap<.57)&(st["fleck"]>.61))
        white += spray*which*min(1.,max(0.,(1.3-b)*2.7))*s.hero_light
    for channel in range(3):
        rgb[i,channel] = (green*c["river"][channel]+gold*c["brass"][channel])*dim+white*c["jet"][channel]
    st["jets"] = [v for v in st["jets"] if v[0]<1.3]
    rgb *= min(1.,.16+3*f.energy)
