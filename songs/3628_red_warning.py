"""Told you it would rain. A mustard dot taps its foot on a red tide mark and
each syllable leaves the water one notch higher. The clap rips open a gap in
the blue. Rain strafes three sides, reverses into spray the second time and
breaks in two on the last downpour. The dot hops to the dry side of the gap.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Told You", "artist": "Jake Jeffery", "bpm": 124.0, "seconds": 181}
SWATCHES = {"warning": "#ff1019", "dot": "#ffb500", "tip": "#fff494",
            "fine": "#51baff", "rain": "#889aca", "silver": "#d1ecff"}
KNOBS = {"wind": Knob(1., -.8, 1.7), "hop": Knob(1., .25, 1.8)}
PADS = {"puddle": Pad("fire", "warning"), "downpour": Pad("hold", "rain")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # The dry path bends round both top corners, zero at the centre of the roof.
    face = z > .80
    path = np.where(abs(x) > y, np.sign(x)*(2-y), x)
    run = np.zeros(cube.n, np.float32)
    for r in cube.runs:
        run[r] = cube.rng.uniform(-.09, .09)
    return dict(score=Score(), voice=Hero("voice", 310, 820), x=x, y=y, z=z,
                path=path, face=face, run=run, front=face & (y > -.76),
                lace=~cube.corners | cube.diagonals, post=cube.posts, roof=(y>.8), floor=(y<-.8),
                along=np.where(abs(x)<abs(z), x, np.sign(x)*(2-z)),
                time=0., fall=0., step=0, from_x=.45, to=.45, tap=9., side=1,
                kick=9., clap=9., flood=0., wet=0., verse=0, first=0, bass=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",310,820), tap=9., kick=9., clap=9., wet=0.,
                  flood=0., step=0, first=0, verse=0, bass=0.)
    v = st["voice"]
    s = st["score"].follow(f, v)
    e, dt = s.ear, f.dt/s.span
    st["time"] += dt
    if s.drop:
        number = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            number = max(number, sum(p.kind == "chorus" and (not i or phrases[i-1].kind != "chorus")
                                     for i,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)))
        st.update(first=e.beats, verse=number, wet=1., step=0, fall=0.)
    n = e.beats-st["first"]
    act, swap = st["verse"], (-1 if n//8%2 else 1)
    burst = min(1., max(0.,(11-s.since)/3))
    force = max(s.drive, burst)
    target = max(float(f.pad["downpour"].held), burst, min(1.,s.storm*1.25)*float(act>0)*force)
    st["wet"] += (target-st["wet"])*(1-np.exp(-dt/1.6))
    rain = st["wet"]
    st["kick"] = 0. if e.kick or s.drop or f.pad["puddle"].pressed else st["kick"]+dt
    st["clap"] = 0. if e.snap or s.drop else st["clap"]+dt
    if e.snap:
        st["side"] *= -1
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.14))
    bass, k, a = st["bass"], st["kick"], st["clap"]
    st["tap"] += dt
    if v.note or s.drop:
        st["step"] += 1
        side = 1 if st["step"]%2 else -1
        station = side*(.55+1.92*v.pitch) if rain>.4 else (2.37-1.5*v.pitch-.52*(st["step"]%3))
        if rain<.4 and n//16%2:
            station *= -1
        st.update(from_x=st["to"], to=-1.52 if s.drop else station, tap=0.)
    t = st["time"]
    level = .07+.39*min(1.,st["step"]/14)+.22*bass+.25*e.lift
    st["flood"] += (level-st["flood"])*(1-np.exp(-dt/.38))
    x, y, z = st["x"], st["y"], st["z"]
    u, front = st["along"], st["face"]
    depth = np.where(front, 1., np.where(z>-.78,.57,.23)).astype(np.float32)
    def add(name, light):
        light = light.astype(np.float32, copy=False)
        for ch, value in enumerate(c[name]):
            rgb[:,ch] += value*light

    # The bass pushes a red waterline from the footlights up both posts.
    # A kick parts it around the centre then launches two arcs into the air.
    tide = -1+st["flood"]+.09*np.sin(4*x+2*t+z)
    dry = np.abs(u-.42*np.sin(t*.8))
    kick = min(1.,max(0.,(1.05-k)*3))
    wave = abs(abs(u)-2.6*k)
    shore = st["floor"] & (dry < .30+.66*bass+.16*force) & (wave>.20)
    add("warning", shore*st["lace"]*(.49+.35*bass)*depth)
    add("warning", (y<tide)*(y>-.82)*front*(.54+.35*force)*depth)
    add("warning", st["floor"]*(wave<.35)*kick*depth*1.35)
    rise = y+1-1.42*max(0.,4*k*(1-k))
    add("warning", st["post"]*(abs(rise)<.17)*(front | (force>.5))*kick*depth*(.55+.57*force))
    add("silver", st["post"]*(abs(rise)<.055)*kick*depth*force)

    # A bank of grey advances over the blue from behind. The clap breaks
    # the cloud into two banks, exposing a silver edge on the split.
    wind = f.knob["wind"]*swap
    split = abs(u-.55*st["side"]) - min(2.8,a*3.25)
    sky = st["roof"] & (abs(split)>.28) & (abs(u+.32*np.sin(t*.72))<.82+.5*force) & st["lace"]
    sky &= (abs(u+.40*np.cos(.72*t))>.21+.16*v.level)
    grey = z < -.64+1.62*e.lift+.56*np.sin(.46*t)
    add("fine", sky*(~grey)*(.42+.18*v.level)*(1-.78*rain)*depth)
    add("rain", sky*grey*.57*(1-.5*rain))
    add("silver", st["roof"]*st["lace"]*(abs(split)<.19)*max(0.,1-a)*(.55+.6*force))
    add("fine", (y>.24+.34*np.sin(1.8*x+.42*t))*(y<.80)*front*(1-rain)*.48)
    # Rain falls in tilted ranks, with a bright leading tip on each rod.
    st["fall"] += dt*(.61+.47*force+.33*bass)
    if rain>.04:
        mirror = (act>=3) ^ bool(n//16%2)
        slope = abs(u) if mirror else u
        down = -y if act==2 and (n//4%2 == 0) else y
        q = (down+.57*wind*slope+st["run"]+st["fall"])*(1.15+.32*(s.scene%2))
        phase = q-np.floor(q)
        rods = (phase<.18+.11*bass+.12*burst) & (z>-.81) & (y>tide-.12)
        add("rain", rods*st["lace"]*rain*(.58+.39*burst)*depth)
        add("silver", rods*(phase<.075)*rain*depth)
        add("fine", st["roof"]*(phase<.16)*rain*(.4+e.air))
    rgb *= s.light*(.27+.73*min(1.,max(0.,s.togo/8)))*(1-.15*v.shine)
    # A black moat keeps the little yellow heckler dry even in the storm.
    hop = min(1.,st["tap"]/.38)
    centre = st["from_x"]+(st["to"]-st["from_x"])*(1-(1-hop)**3)
    centre -= np.sign(centre)*f.knob["hop"]*(.36*4*hop*(1-hop)+.25*e.thump+.15*np.sin(t*1.5))
    d = abs(st["path"]-centre)
    dot = st["front"] & (d<.17+.12*v.level)
    rgb[st["front"] & (d<.37+.12*v.level)] *= .045
    add("dot", dot*(.88+.3*v.level)*s.hero_light)
    add("tip", dot*(d<.077)*np.exp(-st["tap"]/.4)*s.hero_light)
    rgb *= min(1.,.11+3.4*f.energy)
