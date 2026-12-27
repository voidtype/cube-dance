"""Long Gone. Three papier-mâché faces lie still among grey blankets. A guard's
torch swings from bunk to bunk on the vocal, testing the bars with each kick.
The first drop jerks the blankets up and sends a head tumbling down each jamb.
Beyond the holes, black rafts cut the moonlit water. During the break the guard
goes back over the empty pillows. On the second escape even gravity turns over.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Long Gone", "artist": "Calyx & TeeBee, TeeBee", "bpm": 172.0, "seconds": 236}
SWATCHES = {"paper": "#ff392e", "cot": "#9195ac", "lamp": "#fffae4",
            "sea": "#00bcad", "foam": "#85fff1", "iron": "#28517b"}
KNOBS = {"bounce": Knob(1., .35, 1.35), "beam": Knob(1., .5, 1.8)}
PADS = {"escape": Pad("fire", "paper"), "search": Pad("hold", "lamp")}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    face = (z > 0) & (cube.posts | cube.corners | (abs(x) < abs(z)))
    front = np.flatnonzero(face)
    sea = np.flatnonzero(~face)
    # Unfold each half of the front from floor centre, up a jamb, to ceiling centre.
    path = np.where(cube.posts, 2+y, np.where(y < 0, abs(x), 4-abs(x)))
    path[cube.corners] = np.where(y[cube.corners] > 0, 3., 1.)
    # Three windows in the back wall. Keep a strip of masonry between them.
    u = np.where(abs(x) < abs(z), x, z)
    wall = np.where(cube.posts, y, u)[sea]
    rag = cube.rng.random(len(sea)).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice", 275, 680), front=front, sea=sea,
                r=path[front], side=np.sign(x[front]), u=wall, z=z[sea], y=y[sea],
                window=abs(1.65*wall-np.rint(1.65*wall)) + .09*rag,
                rag=rag, clock=0., tide=0., kick=9., slap=9., roll=99.,
                gaze=0., target=0., syllable=9., side_lit=1, start=0, turn=1, escape=0)


def paint(rgb, idx, colour, a):
    j = np.flatnonzero(a > .01)
    rgb[idx[j]] += colour * a[j, None]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice", 275, 680), roll=99., slap=9., kick=9.,
                  syllable=9., gaze=0., target=0., start=0, escape=0, clock=0., tide=0.)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    st["clock"] += db
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+db
    st["slap"] = 0. if e.snap or s.drop else st["slap"]+db
    if e.snap:
        st["turn"] *= -1
    if s.drop:
        st["escape"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            st["escape"] = max(s.drops, sum(
                p.kind=="chorus" and (n==0 or phrases[n-1].kind!="chorus")
                for n,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.3*s.span))
    if s.drop or f.pad["escape"].pressed:
        st.update(roll=0., start=e.beats, tide=0.)
    else:
        st["roll"] += db
    b = st["roll"]
    loose = b < 8 or (s.drops and s.storm > .63 and s.calm < 5)
    second = st["escape"] > 0 and st["escape"] % 2 == 0
    count = e.beats-st["start"]
    swap, alternate = count//8 % 2, count//16 % 2
    act = s.scene % 3
    surge = min(1., max(0., (10-b)*.5))
    power = max(s.drive, surge)
    bass = min(1., e.rumble*1.45)
    st["tide"] += db*(.12+.31*bass+.23*power)
    side, r, i = st["side"], st["r"], st["front"]
    if loose and second:
        r = 4-r
    # The bass presses the sea through jagged holes. A raft cuts a moving notch.
    j, u, z, y = st["sea"], st["u"], st["z"], st["y"]
    wave = np.sin(7*u + 2.6*y + 3.1*z - 4*st["tide"])
    width = (.104+.10*bass+.044*wave) if loose else (.069+.09*bass+.025*wave)
    holes = (st["window"] < width) & (np.abs(u)<.83)
    if not loose:
        holes &= (y<-.68) | ((z>.05) & (y>0) & (power>.4))
    raft = abs(u-.73*np.sin(st["tide"]*.62)) < .14
    wet = holes & ~(raft & (y<0))
    light = (.43+.26*power+.09*surge) if loose else .25+.25*power
    paint(rgb,j,c["sea"], wet*light*(.78+.22*wave))
    paint(rgb,j,c["foam"], wet*(wave>.72)*(st["rag"]>.24)*light*(.15+.31*e.air))
    # Kick sends a pair of steel boots down the bars, then along the floor.
    k = st["kick"]
    boots = abs(r-(2.85-2.7*min(1.,k))) < .27+.16*bass
    paint(rgb,i,c["iron"]+.32*c["foam"], boots*power*max(0.,1.-k*.87))
    # Each snare throws one blanket up. Both go on the escape.
    a = min(st["slap"], b)
    flap = 1.-(1.-min(1., a/.84))**2
    fold = abs(r-(.72+2.86*flap))
    catch = (side==st["turn"]) | (b<1) | (alternate and loose)
    paint(rgb,i,c["cot"], (fold<.42)*catch*max(0.,1.-a*.65)*(.29+.35*power))
    paint(rgb,i,c["lamp"], (fold<.09)*catch*max(0.,1.-a)*power)
    if not loose:
        # A row of bunks below, bars of alternating lengths above. On the
        # second patrol there are only the grey hollows where the faces were.
        cell = (r*side*1.5+.5)%1-.5
        beds = (r<.98) & (abs(cell)<.4)
        face = beds & (abs(cell+.21)<.135)
        paint(rgb,i,c["cot"], beds*(~face)*(.34+.24*power))
        paint(rgb,i,c["paper"], face*(.88 if not s.drops else .14))
        rail = (r>1.12) & (r<3.96) & (abs((r*1.6+.5)%1-.5)<.095+.115*bass)
        paint(rgb,i,c["iron"], rail*(.48+.61*power))
    else:
        # Bounce with a short, diminishing second hop. The stripe of hair
        # travels around the face as it rolls. Later the two heads trade sides.
        cycle = 4 if act != 1 else 2
        phase = ((b + side*(.46 if swap else .0))/cycle)%1
        height = np.where(phase<.7, 4*(phase/.7)*(1-phase/.7),
                          .34*4*((phase-.7)/.3)*(1-(phase-.7)/.3))
        if alternate:
            height = np.where(side<0, 1-height, height)
        centre = .42+2.72*height*f.knob["bounce"]+.24*e.thump
        d = r-centre
        breadth = .32+.11*bass+.12*surge
        paper = (abs(d)<breadth) & (abs(d-.28*np.cos(phase*17))>.047)
        rgb[i[abs(d)<breadth+.08]] = 0.
        paint(rgb,i,c["paper"], paper*(1.+.25*surge))
        paint(rgb,i,c["lamp"], (abs(d+.15)<.048)*1.1)
        # The empty blankets are pinned overhead, ripping along their hems.
        hem = (abs(d)>breadth+.08) & (r>3.06) & (np.sin(13*r+st["tide"]*4) > -.34)
        paint(rgb,i,c["cot"], hem*(.32+.26*surge+.18*e.crack))
        wash = (r<.48+.88*bass) & (abs(d)>breadth+.07)
        paint(rgb,i,c["sea"], wash*(.41+.31*bass))
    shade = .23+.77*min(1.,max(0.,s.togo/8))
    rgb *= s.light*shade*(1-.22*h.shine)
    # The searchlight jumps to a different bunk for each syllable, sweeps
    # both jambs after the alarm and narrows to a pin before the chorus.
    st["syllable"] += db
    if h.note or f.pad["search"].pressed:
        st["side_lit"] *= -1
        st["syllable"] = 0.
        st["target"] = st["side_lit"]*(.7+2.82*h.pitch)
    if st["syllable"]>1.7 or f.pad["search"].held:
        st["target"] = 3.6*np.sin(st["clock"]*(.42 if power>.55 else .19))
    st["gaze"] += (st["target"]-st["gaze"])*(1-np.exp(-db/.18))
    shine = max(h.level,np.exp(-st["syllable"]/.47),float(f.pad["search"].held))
    gap = abs(r*side-st["gaze"])
    if loose and (alternate or second):
        gap = abs(r-abs(st["gaze"]))
    w = (.39+.26*shine)*f.knob["beam"]*(.48+.52*shade)
    cone = .33*(gap<w)+.79*(gap<w*.46)
    if loose:
        cone *= (abs(d)>breadth+.08)
    paint(rgb,i,c["lamp"], cone*(.57+.58*shine)*s.hero_light)
    # Limit the light where the torch crosses flying linen. Keep a higher
    # ceiling for the red paint than for the broad white reflections.
    np.minimum(rgb, np.array([.82, .46, .54],np.float32), out=rgb)
    rgb *= min(1.,.2+3*f.energy)
