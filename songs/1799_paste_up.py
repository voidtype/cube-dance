"""Want My Love in torn magazine type. Each syllable pastes a crooked piece of
newsprint over a different word on the front. The bass squeezes the spaces,
kicks stamp the bottom fold and snares snip green strips off the top.
At the drop the two halves fly loose, then stick back together as a single
lipstick heart, cleft at the crown and pointed below. Next time the inside
and outside sheets exchange places and the heart tears open from below."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Want My Love - Club Mix", "artist": "Metrik, Elisabeth Troy", "bpm": 174.0, "seconds": 292}
SWATCHES = {"rouge": "#ff0055", "paper": "#ffedca", "bottle": "#00cd84", "ink": "#a90042"}
KNOBS = {"skew": Knob(1, 0, 2.5), "type": Knob(1, .6, 1.45)}
PADS = {"tear": Pad("fire", "bottle"), "valentine": Pad("hold", "rouge")}


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    # Two half outlines, crown to point, in edge lengths. Keep the crossed
    # lacing in the paper so that a cut can pass obliquely through a corner.
    side = np.abs(x) > np.abs(y)
    d = np.where(side, 1-.5*y, np.where(y>0, .5*np.abs(x), 2-.5*np.abs(x)))
    spine = cube.rails & (np.abs(z) < np.abs(x))
    skew = np.where(side, np.abs(x), np.abs(y))-.9
    i = np.flatnonzero(~spine & ((z>0) | (np.abs(y)>.79) & (np.abs(x)<.65)))
    j = np.flatnonzero(spine)
    return dict(score=Score(), hero=Hero("voice", 315, 960), d=d[i].astype(np.float32),
                sign=np.sign(x[i]), front=z[i]>0, skew=skew[i], tip=y[i],
                sheets=i, sides=j, depth=.5-.5*z[j], top=y[j]>0,
                letters=np.array([0, 1, 0, 2, 1, 2, 0, 0, 2, 1, 2, 0]),
                widths=np.array([.35,.28,.4,.32,.22,.38,.26,.39,.27,.34,.38,.25],np.float32),
                time=0., word=0, mark=.45, age=20., rip=99., kick=9., cut=9., turn=1,
                bass=0., begin=0, issue=0, drift=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",315,960), word=0, age=20., rip=99., kick=9., cut=9.,
                  begin=0, issue=0, bass=0., drift=0., time=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["time"] += b
    if s.drop:
        st.update(begin=e.beats, issue=s.drops, drift=0.)
        if f.track and f.track.phrase:
            st["issue"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2))
    st["rip"] = 0. if s.drop or f.pad["tear"].pressed else st["rip"]+b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["cut"] = 0. if e.snap else st["cut"]+b
    if e.snap:
        st["turn"] *= -1
    st["age"] += b
    if h.note:
        st.update(age=0., mark=.25+1.5*h.pitch, word=st["word"]+1)
    n = e.beats-st["begin"]
    flip = -1 if n//8%2 else 1
    issue = st["issue"]
    reverse = issue>0 and issue%2==0
    act = (s.scene+issue)%3
    t, k, cut = st["rip"], st["kick"], st["cut"]
    gust = max(0., min(1., (4-t)/2))
    bloom = max(0., min(1., (10-t)/2))
    heart = f.pad["valentine"].held or (t>=3 and (bloom or
            (s.storm>.64 and issue and n%16 < (8 if act else 12))))
    go = max(s.drive, bloom)
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.16))
    bass = st["bass"]
    st["drift"] += b*(.04+.10*go+.13*bass)*flip
    i = st["sheets"]
    front = st["front"]
    d, sign = st["d"], st["sign"]
    skew = st["skew"]*f.knob["skew"]
    # The two sheets slide out of register. Scissors close the gaps in pairs.
    pull = (1 if reverse else -1)*gust*(.44+.9*t)
    slide = .09*np.sin(2*st["time"]+sign*1.6)+pull
    slide += st["drift"]*(sign if n//16%2 else 1) if act==2 else .12*flip*e.crack
    u = (d+slide+skew*sign*.44)*3 + (sign<0)*6 + .42*(~front)
    slot = np.floor(u).astype(int)
    pos = u-slot-.5
    key = (slot+st["word"]//3+act*3)%12
    kind = st["letters"][key]
    width = st["widths"][key]*f.knob["type"]*(.62+.19*bass+.13*gust)
    paper = (abs(pos)<width) & ((pos<.035) | (pos>.11) | (kind!=2))
    if not issue and (s.opened<22 or s.calm>5):
        paper &= ((key%3 != 1) | (d<.65))
    if gust:
        kind = np.where(sign==flip, 0, 1) if reverse else np.where(d<1.35,0,1)
    page = np.zeros((len(i),3),np.float32)
    face = np.where(front, 1., (.43 if go>.48 else .08)*((key%3==0) | (gust>.2)))
    weight = (.43+.34*go+.26*bloom)*face
    if heart:
        # Two rounded shoulders leave a dark notch. Narrow the pointed
        # return to the outer strips, and cut the bottom corners away.
        pulse = .16*e.thump + .09*bass
        lobe = (d>.21-pulse*.53) & (d<.87+pulse)
        point = (d>1.64-pulse*.35) & (abs(st["tip"]+1-.56*(2-d))<.07)
        taper = (d>=.87+pulse) & (d<1.35) & (skew>(d-1.12)*.32)
        contour = lobe | point | taper
        if reverse:
            contour &= abs(d-(2-1.85*(t%4)/4))>.105
        page += (contour*face*(.78+.24*e.thump+.18*bloom))[:,None]*c["rouge"]
        page += (contour*(skew>.067)*face*(.32+.35*bass))[:,None]*c["paper"]
        paper &= ~contour & ~front
    page += (paper*weight)[:,None]*np.where((kind==1)[:,None], c["bottle"],
                  np.where((kind==2)[:,None], c["paper"]*.61, c["rouge"]))
    # Kick folds the point in two. The snare cuts a wide slit from the
    # crown towards alternate shoulders, sending the offcuts backwards.
    stamp = abs(2-d-min(.87,k*1.16))<.16+.10*bass
    snip = abs(d-.06-min(.9,cut*1.36)+skew)<.19
    page += (stamp*front*go*max(0.,1-k)*1.25)[:,None]*c["rouge"]
    page += (snip*(sign==st["turn"])*front*max(0.,1-cut)*go)[:,None]*c["bottle"]
    j = st["sides"]
    top = st["top"]
    depth = st["depth"]
    age = np.where(top, cut, k)
    scrap = abs(depth-1.08*age)<.11+.07*bass
    strip = abs((depth*3.5+st["drift"]*2)%1-.5)<.08+.06*e.air
    edge = (scrap*go*np.clip(1.35-age,0,1))[:,None]*np.where(top[:,None],c["bottle"],c["rouge"])
    edge += (strip*(.25+.56*go)*(top | (n//8%2==1) | (bloom>0)))[:,None]*c["ink"]
    if bloom:
        edge += (strip*bloom*.76)[:,None]*c["rouge" if reverse else "bottle"]
    rgb[j] = edge
    rgb[i] = page
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine)
    # A newly pasted letter has a black diagonal cut through the paper.
    hot = max(.72*h.level, np.exp(-st["age"]/.53))
    home = st["mark"]+.07*np.sin(st["time"]*.95)
    gap = d-home+skew*.85*flip
    patch = (abs(gap)<(.13+.12*hot)*f.knob["type"]) & front
    patch &= (sign==(-1 if st["word"]%2 else 1)) | bool(heart or gust)
    w = i[patch]
    rgb[w] *= 1-.94*hot
    rgb[w] += ((abs(gap[patch]+.055)>.026)*hot*s.hero_light*1.22)[:,None]*c["paper"]
    rgb *= min(1.,.18+3.5*f.energy)
