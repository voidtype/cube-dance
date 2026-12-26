"""Iron Heart. The two ends of a black and plum walking beam rock about a
cherry-red bearing. Each high note splits its hot core and drives a pair of
rivets through the arch. Kicks throw the rods, snares lift silver water, bass
opens the firebox. In the break only the idle engine turns. The second drop
reverses the pumps and the last brings both fire doors down together."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Iron Heart", "artist": "Netsky", "bpm": 175.0, "seconds": 356}
SWATCHES = {"iron": "#691158", "hot": "#ff071b", "slag": "#ff3804",
            "steel": "#9eaded", "core": "#fff0dd"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    def section(mask, *coords):
        i = np.flatnonzero(mask)
        return (i, *(a[i].astype(np.float32) for a in coords))
    outer = (np.abs(x)>.95)
    return dict(score=Score(), hero=Hero("lead", 610, 1190),
                rods=section(g.post, y, np.sign(x), z>0, outer),
                arch=section(~g.post & (z>.78), np.abs(x), np.sign(x), y>0),
                pipes=section(np.isin(g.edge,[3,7,9,11]) & (z<=.78) & ~g.corner,
                              (.8-z)/1.65, np.sign(x), y>0),
                crank=0., stroke=0., kick=9., snap=9., note=9., pitch=.5,
                side=1, valve=1, heat=0., start=0)


def paint(rgb, idx, colour, power):
    on = np.flatnonzero(power > .008)
    if on.size:
        ids, value = idx[on], power[on].astype(np.float32)
        for j in range(3):
            rgb[ids,j] += value*colour[j]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(crank=0., stroke=0., kick=9., snap=9., note=9., pitch=.5,
                  side=1, valve=1, heat=0., start=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st.update(start=e.beats, side=1 if s.drops%2 else -1, kick=0., snap=0., stroke=0.)
    beat = e.beats-st["start"]
    reverse, twin = beat//8%2, beat//16%2
    gear = (s.scene + max(0,s.drops-1))%4
    blow = min(1.,max(0.,(10-s.since)/2))
    run = max(s.drive, blow)
    steam = min(1., .12+s.opened/52+blow)*run
    engaged = steam>.42
    alive = min(1.,f.energy*3)
    st["crank"] += dt*(.4+.9*steam)
    for key in ("note","kick","snap"):
        st[key] += dt
    if e.kick and not s.drop:
        st["kick"] = 0.
        st["side"] *= -1
    if e.snap:
        st["snap"], st["valve"] = 0., -st["valve"]
    if h.note:
        st["note"], st["pitch"] = 0., h.pitch
    k, snap = st["kick"], st["snap"]
    st["heat"] += (e.rumble-st["heat"])*(1-np.exp(-dt*7))
    bass = st["heat"]
    throw = st["side"]*(.28+.42*np.exp(-k*1.35))*(1-2*reverse)
    target = throw*steam + (.14+.19*(1-steam))*np.sin(st["crank"])
    st["stroke"] += (target-st["stroke"])*(1-np.exp(-dt*8))
    arm = st["stroke"]
    # Only the piston shoes are polished. The trailing connecting rods
    # run on the two outside chords of each post.
    i, y, hand, near, rim = st["rods"]
    pull = hand*arm
    if gear==2:
        pull = np.where(near>0, pull, -pull)
    gap = y-pull
    shoe = np.abs(gap)
    rod = ((gap>.16) if not twin else (gap<-.16))*rim
    paint(rgb,i,c["iron"], rod*(.52+.48*steam)*near*engaged)
    paint(rgb,i,c["hot"], (shoe<.12+.115*steam)*(.48+.4*e.thump)*(near+(1-near)*.27*engaged))
    paint(rgb,i,c["steel"], (shoe<.052+.045*e.thump)*(.6+.4*near))
    # The snare ejects a slug of water and a smaller, delayed collar of spray.
    jet = 1.77*snap-1.04
    flight = y*(1 if s.drops!=2 else -1) - jet + .19*hand*st["valve"]
    cap = np.clip((.245-np.abs(flight))*13,0,1) + .52*(np.abs(flight-.43)<.066)*near
    paint(rgb,i,c["steel"], cap*steam*(1-.6*near)*(1-.25*rim))
    # Each pump is connected by an overhead return and a pipe under the stage.
    j, length, bank, high = st["pipes"]
    send = np.where(high>0, length, 1-length)
    if gear in (1,3):
        send = np.where(bank>0, 1-send,send)
    slug = np.abs(send - (1.32*k-.09))
    valve = (bank==st["side"]) | (twin>0)
    paint(rgb,j,c["slag"], (slug<.22)*steam*valve*engaged)
    paint(rgb,j,c["steel"], (np.abs(send-1.09*snap)<.12)*steam*(1-.44*high)*engaged)
    if blow:
        paint(rgb,j,c["iron"], (length<.54)*blow)

    # The hinged halves of the firebox part on the bass, leaving a black seam.
    a, r, sign, top = st["arch"]
    seam = .035+.39*bass*run
    if s.drops>=3:
        seam = .48-seam
    door = (r>seam) & (r<seam+.14+.24*steam+.12*blow)
    if gear==1:
        door &= (sign==st["side"]) | (blow>0)
    if gear==2:
        door &= (np.abs(r-seam-.19)>.043)
    paint(rgb,a,c["hot"], door*(1-top)*(.55+.4*bass))
    paint(rgb,a,c["slag"], (np.abs(r-seam)<.073)*(1-top)*(.3+.68*steam))
    beam = (r>.25) & (r<.39+.44*sign*arm+.41*steam)
    if gear==3:
        beam &= (r<.54) | (r>.72)
    paint(rgb,a,c["iron"], beam*top*(.65+.35*steam))
    if blow:
        # Open one diagonal pair of safety valves, then the opposite two.
        vents = (r>.78) & (sign*(2*top-1)==(1-2*((beat//2+s.drops)%2)))
        if s.drops==2:
            vents = (r>.78) & (top==beat//2%2)
        elif s.drops>=3:
            vents = (r>.78) & (sign==st["side"])
        paint(rgb,a,c["slag"], vents*blow)
    rgb *= alive*s.light*min(1.,.28+.11*max(0.,s.togo))*(.76+.25*s.storm+.37*blow-.17*h.shine)

    # The red bearing never stops. Notes split away along the beam in pairs,
    # with the pitch setting both their reach and their resting point.
    age = st["note"]
    fresh = max(np.exp(-age*3),h.level)
    gap = .04+.15*fresh
    bearing = 1-top if s.drops==2 else top
    if s.drops>=3 and blow:
        bearing = np.ones_like(top)
    heart = (r<gap+.14+.09*e.thump)*bearing
    light = s.hero_light*alive
    paint(rgb,a,c["hot"], heart*light*(.69+.31*run))
    paint(rgb,a,c["core"], (r<gap)*bearing*light*(.12+.98*fresh+.75*blow))
    reach = (.39+.58*st["pitch"])*(1-np.exp(-age*5))
    rivet = np.abs(r-reach)
    twins = bearing if gear!=3 else .6+.4*bearing
    paint(rgb,a,c["core"], (rivet<.105)*twins*light*max(h.level,np.exp(-age*1.35))*1.28)
