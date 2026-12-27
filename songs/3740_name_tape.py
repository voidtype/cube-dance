"""Say my name into a label maker. The lead dents PORTER into cobalt tape under
a tangerine die. A loose end hangs down one post in the break. The first drop
whips it around the front, the next tears it into two counter-running strips.
On the last the punch goes through both layers and the offcuts fly backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Say My Name (Radio Edit)", "artist": "Porter Robinson", "bpm": 128.0, "seconds": 216}
SWATCHES = {"tape": "#1344ff", "rim": "#00baff", "die": "#ff5100", "dent": "#f5fcff"}
KNOBS = {"feed": Knob(1, .35, 2), "label": Knob(1, .6, 1.38)}
PADS = {"punch": Pad("fire", "dent"), "split": Pad("toggle", "die")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unroll a square starting at upper left. Leave the side rails to the rollers.
    face = np.abs(z) > np.minimum(np.abs(x), np.abs(y))
    face |= cube.corners
    r = np.maximum(abs(x), abs(y))
    a, b = x / r, y / r
    u = np.where(abs(b)>abs(a), np.where(b>0, 1+a, 5-a), np.where(a>0, 3-b, 7+b))*.5
    i = np.flatnonzero(face & (z>0))
    j = np.flatnonzero(~face)
    back = np.flatnonzero(face & (z<0))
    # The five punches on a type slug, read from the high bit to the low.
    letters = np.array([ord(l)-64 for l in 'PORTER'])
    bits = ((letters[:, None] >> np.arange(4,-1,-1)) & 1).ravel()
    return dict(hero=Hero("lead", 315, 810), score=Score(), i=i, u=u[i],
                lip=(r[i]>.935), j=j, z=z[j], top=y[j]>0, right=x[j]>0,
                back=back, v=u[back], bits=bits, n=0, age=9., feed=0., slack=0.,
                kick=9., cut=9., sign=1, pitch=.5, roll=0., tick=0., base=0)


def add(rgb, i, col, power):
    k = np.flatnonzero(power>.01)
    rgb[i[k]] += power[k,None]*col


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",315,810), n=0, age=9., feed=0., slack=0.,
                  kick=9., cut=9., sign=1, roll=0., tick=0., base=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st.update(feed=0., slack=0., base=e.beats, n=-1, roll=0.)
    count = e.beats-st["base"]
    turn = (-1 if count//16%2 else 1)*(-1 if f.reverse else 1)
    # A cue straight into the last chorus still finds the torn strip.
    verse = s.drops
    if f.track and f.track.phrases and f.track.elapsed is not None:
        seq = f.track.phrases
        verse = max(verse, sum(q.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                               for j,q in enumerate(seq) if q.time<=f.track.elapsed+.16*s.span))
    act = (s.scene+verse)%3
    release = np.clip((10-s.since)/2,0,1)
    go = max(s.drive, release)
    run = max(release, s.storm) if s.drops else 0.
    twin = bool((verse>=2 and run>.52) ^ f.pad["split"].active)
    st["tick"] += dt
    st["age"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.155 and st["age"]>.20) or s.drop or f.pad["punch"].pressed:
        st.update(n=(st["n"]+1)%6, age=0., pitch=h.pitch)
        st["slack"] += .36*turn
    if e.kick or s.drop:
        st["kick"] = 0.
        st["slack"] += (.18 if count//8%2 else .36)*go*turn
    if e.snap:
        st.update(cut=0., sign=-st["sign"])
    k, cut = st["kick"], st["cut"]
    st["kick"] += dt
    st["cut"] += dt
    bass = min(1., .67*e.rumble+.53*f.audio.bass)
    step = st["slack"]*(1-np.exp(-dt/.105))
    st["slack"] -= step
    st["roll"] += (step+turn*dt*bass*(.18+.37*run))*f.knob["feed"]
    # The free end tears away fast, then feeds in discrete letter pitches.
    whip = (1.85 if verse<3 else -2.4)*np.exp(-s.since/1.35)
    st["feed"] += (step+turn*dt*(.035+go*(.09+.18*bass)+whip))*f.knob["feed"]
    i, u = st["i"], st["u"]
    build = np.clip(1-s.togo/12,0,1)
    length = (1.02+.42*go+.46*run+.34*release+.27*bass)*f.knob["label"]
    length *= (1-.60*build)*(.54 if twin else 1.)
    # Slack ribbon in the quiet passages settles across the upper corners.
    head = (st["feed"]+.50+.12*np.sin(st["tick"]*.61))%4
    hit = max(np.exp(-st["age"]/.32), .65*h.level)
    die = np.zeros_like(u)
    teeth = np.zeros_like(u)
    for copy in range(1+int(twin)):
        tip = (2.5-head if act==2 else 4-head) if copy else head
        d = ((tip-u)*(-1 if copy else 1))%4
        strip = (d<length)
        # Die-cut slots between letters, five raised or recessed bars inside.
        p = d/.36
        slot = (p%1)*6
        ix = (st["n"]-p.astype(int))%6*5+np.minimum(4,slot.astype(int))
        raised = (st["bits"][ix]>0) & (slot<5) & (slot%1<.65)
        body = strip & (slot<4.95)
        outer = st["lip"] ^ bool(copy)
        add(rgb,i,c["die" if copy else "tape"], body*(.49+.46*go+.22*release)*(1-.62*raised))
        add(rgb,i,c["rim" if not copy else "die"], body*outer*(.18+.21*bass))
        teeth = np.maximum(teeth, raised*strip*(.19+.16*run+.09*e.air))
        # A dark gap and a two-piece orange punch straddle the new letter.
        jaw = abs((d-.155+2)%4-2)
        die = np.maximum(die, (abs(jaw-(.24-.095*hit))<.087)*(.83+.58*hit))
        teeth = np.maximum(teeth, raised*(d<.31)*(.53+.88*hit))
    # Traction drums on four depth rails. Kick pulls both feet forward,
    # snare sends the top knife across the join from alternating sides.
    j,z,top = st["j"], st["z"], st["top"]
    t = z*np.where(st["right"],1.,-1.) if count//8%2 else z
    rib = abs((t*(1.6+.45*(act==1))-st["roll"]+.5)%1-.5)
    roller = (rib<.090+.105*bass)*(z>-.18-.27*run)
    add(rgb,j,c["tape"],roller*(.22+.6*go+.22*bass))
    add(rgb,j,c["rim"],(~top)*(abs(z-.83+min(k,1)*2)<.37)*(k<.9)*go)
    add(rgb,j,c["die"],top*(abs(z-.83+min(cut,1)*2)<.33)*(cut<.86)*go)
    blade = abs((u-.5)*st["sign"]+.51-1.21*min(1.,cut*1.7))
    add(rgb,i,c["die"],(blade<.15)*go*max(0.,1-cut))
    # Offcuts fall away onto the far frame. In the last chorus the holes
    # come away as well, leaving a reversed impression.
    v = st["v"]
    off = (v+st["roll"]*(1 if verse<3 else -1))%2
    scraps = (off<.15+.13*run)*((off*8)%1<.76)
    add(rgb,st["back"],c["rim"],scraps*(.29*go+.21*release))
    add(rgb,st["back"],c["die"],(off>1.76)*(off<1.97)*release*(.17+.43*e.thump))
    if verse>=3:
        add(rgb,st["back"],c["dent"],(off<.29)*~scraps*hit*run*.55)
    rgb *= s.light*(1-.8*build)*(1-.23*hit)
    rgb[i] *= (1-.88*np.minimum(1.,die))[:,None]
    add(rgb,i,c["die"],die*s.hero_light)
    add(rgb,i,c["dent"],teeth*(1-.76*np.minimum(1.,die))*s.hero_light*(1-.53*build))
    rgb *= min(1.,.15+3.4*f.energy)
