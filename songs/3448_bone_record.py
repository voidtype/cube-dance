"""Love Songs pressed on an X-ray. A bent blue record spins behind a cage of ivory ribs.
The singer skips a rose stylus from groove to groove. The kick flexes the ribs apart,
the clap scratches the film and the bass bows the disc. In the break only the negative
and its needle remain. When the low end doubles, the needle finds a beating heart.
Its pulse cuts new grooves in the sides. On the return a second heart answers it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mat Zo - Illusion of Depth - 02 Love Songs", "artist": "", "bpm": 125.0, "seconds": 302}
SWATCHES = {"film": "#2366bc", "bone": "#a3d9ec", "blood": "#fb074c",
            "needle": "#ff9db8"}
KNOBS = {"warp": Knob(1., 0., 2.), "rpm": Knob(1., .2, 2.2)}
PADS = {"skip": Pad("fire", "needle"), "duet": Pad("toggle", "blood")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    face = np.flatnonzero(z > .81)
    # Polar coordinates in the plane of the record. Leave the far rim as a faint echo.
    theta = np.arctan2(y, x)
    post = np.flatnonzero(cube.posts)
    rails = np.flatnonzero(cube.rails & (np.abs(x) > np.abs(z)))
    rim = np.flatnonzero(np.abs(z) > .81)
    return dict(score=Score(), hero=Hero("voice", 255, 1150), face=face, rim=rim,
                post=post, rails=rails, x=x, y=y, z=z, theta=theta[face],
                radius=np.hypot(x[rim], y[rim]), u=np.cos(theta[rim]), v=np.sin(theta[rim]),
                depth=np.where(z[rim] > 0, 1., .09).astype(np.float32),
                hearts=[np.linalg.norm(cube.xyz-cube.corner_xyz[k], axis=1) for k in (3, 7)],
                angle=0., slip=0., target=0., note=9., clap=9., kick=9., time=0.,
                pulse=99., count=0, start=0, weight=0., recent=0., loud=0., side=1)


def paint(rgb, i, tone, a):
    j = np.flatnonzero(a > .01)
    rgb[i[j]] += tone * a[j, None]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice", 255, 1150), kick=9., clap=9., note=9., pulse=99.,
                  count=0, recent=0., loud=0., weight=0., time=0., start=0, slip=0., target=0.)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    st["time"] += b
    st["pulse"] += b
    # The unlabelled recording has two big changes in weight with drums on both sides.
    # Hear the arrival of sustained sub even if there's no silence to cue the deck.
    w = f.audio.wave
    amp = float(np.mean(np.abs(np.mean(w, axis=1)))) if w is not None and len(w) else f.energy*.18
    st["recent"] += (amp-st["recent"])*(1-np.exp(-b/.65))
    st["loud"] += (amp-st["loud"])*(1-np.exp(-b/12))
    arrival = st["recent"] > max(.095, 1.44*st["loud"]) and st["time"] > 10
    if s.drop or (arrival and st["pulse"] > 32 and (e.kick or e.beat)):
        st.update(pulse=0., start=e.beats, count=st["count"]+1)
    age = st["pulse"]
    n = e.beats-st["start"]
    act = (n//32+st["count"])%3
    twin = (st["count"] > 1 and st["count"]%2 == 0) or f.pad["duet"].active
    fan = min(1., max(0., (14-age)/4))
    st["weight"] += (min(1., max(0., (st["recent"]-.065)*10))-st["weight"])*(1-np.exp(-b/1.4))
    go = max(fan, .66*s.drive+.34*st["weight"])
    heart = max(fan, st["weight"]*go, .65*s.storm if s.drops else 0., float(f.pad["duet"].active))
    st["kick"] = 0. if e.kick or age == 0 else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    k, clap = st["kick"], st["clap"]
    if e.snap:
        st["side"] *= -1
    st["note"] += b
    if h.note or f.pad["skip"].pressed or (h.on and st["note"]>.34 and abs(h.pitch-st.get("pitch",.5))>.19):
        st.update(note=0., pitch=h.pitch)
        st["target"] += (.56+1.72*h.pitch) * (-1 if n//8%2 else 1)
    st["slip"] += (st["target"]-st["slip"])*(1-np.exp(-b/.065))
    st["angle"] += b*f.knob["rpm"]*(.29+.46*go+.38*heart)*(-1 if f.reverse else 1)
    a = st["angle"]
    x, y, z = st["x"], st["y"], st["z"]
    # The eccentric hole makes grooves walk across the edges, twice per revolution.
    i = st["rim"]
    warp = (.082+.085*e.rumble)*f.knob["warp"]
    radial = st["radius"] - warp*(st["u"]*np.cos(a)+st["v"]*np.sin(a))
    radial += .056*np.sin(2*a)*st["v"]*st["u"]
    groove = (radial-1.)*(5.6 if act==1 else 4.3) - .38*e.rumble
    ridge = np.abs(groove-np.rint(groove))
    film = np.clip((.139+.042*go-ridge)*28, 0, 1)
    power = (.44+.28*go+.20*fan)*st["depth"]
    paint(rgb,i,c["film"],film*power)
    paint(rgb,i,c["bone"],(ridge<.044)*power*(.36+.56*e.air))
    # Paired ribs separate on the kick and hinge back on the second heart sound.
    i = st["post"]
    beat = np.exp(-k/.23)+.54*np.exp(-abs(k-.38)/.12)
    hinge = .13*np.sin(a)*np.sign(x[i]) + .16*e.thump
    u = np.abs(y[i] - hinge) if n//16%2 else np.abs(y[i]) + hinge
    ribs = (u-.19*beat)*(2.7 if act!=2 else 2.05)
    ribs = np.clip((.152+.053*go-np.abs(ribs-np.rint(ribs)))*20,0,1)
    paint(rgb,i,c["bone"],ribs*(.32+.28*go+.31*beat)*np.where(z[i]>0,1.,.13*go+.22*fan))
    # The scratch tears from a front shoulder down the side of the negative.
    i = st["rails"]
    d = (1-z[i])*.5
    cut = d + .18*(np.sign(x[i])*st["side"]<0) - 1.6*clap
    paint(rgb,i,c["bone"],(np.abs(cut)<.19)*max(0.,1-clap)*(.36+.64*go))
    rings = d*3.2 - k*1.55 + .18*np.sign(y[i])*np.sin(a)
    ripple = np.abs(rings-np.rint(rings)) < .135+.04*fan
    paint(rgb,i,c["blood"] if heart>.52 else c["film"],ripple*(.09+.48*go+.21*e.rumble)*((y[i]*st["side"]>0) | (fan>.2)))
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    # A dark pocket in the ribs around a two-lobed pulse. The answering heart is late.
    if heart>.08:
        for j in range(2 if twin else 1):
            side = (int(n//16)+st["count"]+j)%2
            gap = st["hearts"][side]
            p = k-.29*j
            pump = max(0.,1-abs(p)*3)+.54*max(0.,1-abs(p-.39)*5)
            radius = .39+.18*e.rumble+.54*pump+.31*fan
            shell = np.flatnonzero(gap < radius+.13)
            r = gap[shell]/radius
            rgb[shell] *= 1-.93*heart
            bright = np.clip((1-r)*12,0,1)*(.6+.37*pump+.33*fan)*heart
            # A dark cleft opens between two bright arms and the pulse runs up them.
            cleft = (r < .28) & f.cube.diagonals[shell]
            bright[cleft] *= .14
            rgb[shell] += c["blood"]*bright[:,None]
            edge = (np.abs(r-.85)<.09)*heart*max(pump,fan)
            rgb[shell] += c["needle"]*edge[:,None]*.72
            rgb[shell] += c["needle"]*((r<.32)*pump*.67*heart)[:,None]
    # A single rose diamond, a dark groove either side, and a tapering arm.
    i = st["face"]
    angle = a+st["slip"] if age>.5 else (np.pi*.25 + np.pi*.5*(st["count"]%2))
    offset = st["theta"]-angle
    offset -= 2*np.pi*np.rint(offset/(2*np.pi))
    voice = max(h.level, np.exp(-st["note"]/.44))
    width = .105+.14*voice
    arm = np.clip(1+(offset+width)/(.31+.31*h.shine),0,1)*(offset < -width)
    point = np.abs(offset)<width
    rgb[i] *= (1-.94*(np.abs(offset)<width+.085))[:,None]
    paint(rgb,i,c["blood"],arm*.82 + point*.73)
    paint(rgb,i,c["needle"],point*(.52+.75*voice))
    rgb *= s.hero_light*min(1.,.17+3*f.energy)
