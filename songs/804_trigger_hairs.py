"""Vigilantes. A white fly ricochets between sensitive hairs on the lips of a trap.
Its first touch leaves a luminous welt. At the drop both pink jaws scissor shut
from the hinge below the DJ, spines knitting over the fly. The next trap bites
from above as well, pinning the trembling speck halfway up a post."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Vigilantes", "artist": "Noisia", "bpm": 172.0, "seconds": 167}
SWATCHES = {"flesh": "#ff0074", "sap": "#229c41", "cilia": "#bcff57",
            "fly": "#f0fff6", "gut": "#8b0047", "wing": "#62ffc0"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    across = np.abs(cube.xyz).argmin(1)==0
    front = (z>.79) & (g.post | across | g.corner)
    i = np.flatnonzero(front)
    # Each lobe goes from the middle of the bottom hinge to the crown.
    arc = np.where(g.post | g.corner, 2+y, np.where(y<0, np.abs(x), 4-np.abs(x)))
    sign = np.sign(x[i])
    t = arc[i]
    # Misregistered rows of spines. The left ones fit between the right ones.
    teeth = t*2.16 + .25*sign + (z[i]-1.)*.93
    below = np.flatnonzero((y<-.8) & ~front)
    ribs = np.flatnonzero((z<-.8) & g.post)
    springs = np.flatnonzero((y>.82) & cube.rails & ~front & ~across)
    return dict(score=Score(), insect=Hero("lead",350,748), growl=Hero("bass",70,235),
                jaws=(i,t,sign,teeth,g.corner[i],cube.diagonals[i]),
                bulb=(below,g.arm[below],z[below],np.sign(x[below])),
                ribs=(ribs,y[ribs],np.sign(x[ribs])),
                springs=(springs,1.-z[springs]), flight=1.6, goal=2.4, side=1.,
                beat=0, twitch=0., kick=9., snap=9., last=0., echo=0., rumble=0., time=0.)


def stain(rgb, ids, colour, amount):
    for channel in range(3):
        rgb[ids,channel] += colour[channel]*amount


def render(f,rgb):
    st,c = f.state,f.colour
    h, bass = st["insect"],st["growl"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(flight=1.6, goal=2.4,side=1.,beat=0,twitch=0.,kick=9.,snap=9.,
                  last=0.,echo=0.,rumble=0.,time=0.)
    if s.drop:
        st.update(beat=0,kick=0.,snap=0.,twitch=1.,time=0.)
    if e.beat:
        st["beat"] += 1
    if e.kick:
        st["kick"] = 0.
    if e.snap:
        st["snap"] = 0.
    if h.note:
        st["last"], st["echo"] = st["flight"]*st["side"],1.
        st["side"] *= -1
        st["goal"] = .68+2.98*h.pitch
        st["twitch"] = 1.
    st["time"] += dt
    st["rumble"] += (e.rumble-st["rumble"])*(1.-np.exp(-dt/.28))
    st["twitch"] *= np.exp(-dt/.64)
    st["echo"] *= np.exp(-dt/1.18)
    kick,snap,time = st["kick"],st["snap"],st["time"]
    st["kick"] += dt
    st["snap"] += dt
    act, answer = st["beat"]//32%3, st["beat"]//8%4
    closed = s.since<9
    active = max(s.drive,.75*e.drive,float(closed))
    bite = max(float(closed),s.storm)
    both = s.drops>=2 and act!=2
    life = min(1.,3.7*f.energy)
    hold = min(1.,.20+.10*max(0.,s.togo)) if s.since>16 else 1.
    press = max(0.,1.-kick*1.9)
    grind = .67*bass.level+.33*st["rumble"]
    twitch = st["twitch"]

    # Kick compresses the two green basal bulbs and drives sap backwards.
    j,d,z,side = st["bulb"]
    root = np.abs(z-(.88-min(2.35,3.55*kick)))
    pulse = np.clip((.64-root)*5.,0,1)*max(0.,1.-kick)
    bud = (d<.15+.27*press+.16*grind) & ((side==(1 if answer%2 else -1)) | (z>0))
    stain(rgb,j,c["sap"], (.68*bud+.94*pulse+.62*bite*(d<.43)* (z>-.6))*active)
    j,y,side = st["ribs"]
    throat = np.abs(y - side*(1.38*grind-.76))
    stain(rgb,j,c["flesh"], (throat<.13+.27*grind)*active*(.26+.37*grind))
    # The crack is a recoil along both upper tendons and down the lip.
    j,dist = st["springs"]
    whip = np.clip((.74-np.abs(dist-2.7*snap))*5.,0,1)
    stain(rgb,j,c["cilia"],whip*active*.56 + ((dist<1.34*bite) & (np.cos(11*dist+time*4)>0))*.49*bite)

    i,t,side,comb,corner,lace = st["jaws"]
    # Each kick pushes the hinge higher. The jagged bass extends alternate
    # rows of spines. The first bite is held for the length of the phrase.
    tip = .92+.54*active+.52*press+.48*grind+1.20*bite
    if closed:
        tip = 3.94-.66*min(1.,s.since/3.)+.37*grind
    bias = (.16+.27*(act==1))*np.sin(time*1.57)*(1 if answer%2 else -1)
    if both:
        tip = min(tip, 2.35+.94*press+.47*grind) if s.since>.55 else tip
    arc = np.minimum(t,4.-t)*2.15 if both else t
    reach = tip+side*bias-arc
    phase = (comb + (.5 if answer>=2 else 0.) + side*(.18*grind+.23*e.crack))%1.
    tines = phase<(.18+.13*grind+.047*bite)
    nerve = (reach>0) & (arc>.13) & (~corner | lace | (press>.57))
    gap = (phase > .73+.14*press) & ~corner
    pink = nerve*(~tines & ~gap)*(.37+.28*active+.27*bite+.16*press)
    rim = np.clip((.24-np.abs(reach))*11.,0,1)
    shock = np.clip((.64-np.abs(t-(3.95-4.35*snap)))*5,0,1)
    stain(rgb,i,c["gut"],nerve*(phase>.58)*(phase<.73)*.67)
    stain(rgb,i,c["flesh"],pink+rim*.82)
    stain(rgb,i,c["cilia"],tines*((reach>-.25)*(.24+.36*grind)+shock*.46*active))
    stain(rgb,i,c["sap"], (t<(.27+.67*press))*active*(.46+.39*press))
    stain(rgb,i,c["cilia"], shock*active*(~gap)*.38)
    rgb *= s.light*life*hold*(1.-.23*h.shine)

    # A trapped fly can only move a few centimetres each way. The last
    # touched hair stays green on the other side while it struggles.
    target = st["goal"]+.47*np.sin(time*1.1)
    if bite>.67:
        target = (2. if both else 3.55-.61*grind)+.24*np.sin(time*7.6)
    st["flight"] += (target-st["flight"])*(1.-np.exp(-dt/(.12 if h.on else .64)))
    spot = st["flight"]+.09*np.sin(time*14.)*twitch
    delta = np.minimum(np.abs(t-spot)+4.*(side!=st["side"]),np.minimum(t+spot,8.-t-spot))
    wings = np.abs(delta-.20-.06*np.sin(16*time)) < .052
    rgb[i[delta<.30]] *= .08
    live = life*hold*s.hero_light
    stain(rgb,i,c["wing"],live*((np.abs(t*side-st["last"])<.26)*st["echo"]*.72+wings*(.31+.66*twitch)))
    stain(rgb,i,c["fly"],live*(delta<.112+.062*h.level)*(.79+.26*twitch))
