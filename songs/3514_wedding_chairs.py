"""A wedding under a scalloped ivory canopy. A little parcel on the front
rail answers the singer, and a patent black heel with a gold welt hangs
higher and higher over it. The guests press in from both sides.
The glass goes on the downbeat. Silver flies round the floor and two
chairs go up on coral hands, each singer tugging one end of the cloth.
At the next wedding the guests catch the glass on the roof as well,
and the chairs seesaw so far that the cloth pulls taut overhead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "I Gotta Feeling - Edit", "artist": "Black Eyed Peas", "bpm": 128.0, "seconds": 246}
SWATCHES = {"linen": "#fff0c8", "coral": "#ff3856", "gold": "#ff9a10", "sky": "#139bff", "glass": "#ceffff"}
KNOBS = {"rock": Knob(1, .1, 1.6), "fringe": Knob(1, .35, 1.8)}
PADS = {"crunch": Pad("fire", "glass"), "lift": Pad("hold", "gold")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Walk from the parcel in both directions, turning the corners at the same speed.
    around = np.where(z > abs(x), x, np.sign(x)*np.where(-z > abs(x), 4-abs(x), 2-z))
    rails = []
    for high in (False, True):
        i = np.flatnonzero(cube.rails & ((y > 0) == high))
        u = around[i]
        rails.append((i, u, abs(u), z[i] > .76, (a.lane[i]-.5).astype(np.float32)))
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice", 335, 880), score=Score(), rails=rails,
                poles=(i, y[i], np.sign(x[i]), z[i]>0, abs(x[i]) + abs(z[i])>1.87),
                knots=(j, y[j]>0, z[j]>0, x[j]>0, cube.diagonals[j]),
                t=0., toe=0., hit=9., clap=9., shatter=99., turn=1, note=9.,
                low=0., pitch=.4, start=0, wedding=0, swing=0.)


def paint(rgb, i, colour, v):
    k = np.flatnonzero(v > .008)
    rgb[i[k]] += colour * v[k, None]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",335,880), toe=0., hit=9., clap=9., shatter=99.,
                  note=9., low=0., start=0, wedding=0, swing=0.)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        st.update(wedding=s.drops, start=e.beats)
        if f.track and f.track.phrase:
            st["wedding"] = max(1, sum(p.kind == "chorus" and (i == 0 or f.track.phrases[i-1].kind != "chorus")
                                      for i,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed))
    st["shatter"] = 0. if s.drop or f.pad["crunch"].pressed else st["shatter"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["hit"] = 0. if e.kick or s.drop else st["hit"]+b
    st["note"] += b
    if h.note:
        st.update(turn=-st["turn"], note=0., pitch=h.pitch)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.18))
    bass = st["low"]
    n, second = e.beats-st["start"], st["wedding"] > 1
    age = st["shatter"]
    feast = min(1.,max(0.,(10-age)/2))
    go = max(feast, s.drive)
    dance = bool(feast or (st["wedding"] and s.calm < 5 and s.togo > 24))
    st["t"] += b
    st["swing"] += b*(.5 if second or n//16%2 else .25)*np.pi
    t, side = st["t"], st["turn"]
    sing = max(np.exp(-st["note"]/.44), h.level)
    alive = min(1.,.25+3*f.energy)
    lift = max(0., 1-s.togo/32)
    room = s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*alive
    solo = s.hero_light*alive
    jump = np.sin(np.pi*min(1.,st["hit"]))**.65
    snap = max(0.,1-st["clap"]*1.32)
    cloth = f.knob["fringe"]
    # Before the stomp the hem billows across the lintel. Each syllable
    # gathers a fold, then lets it out again on the opposite side.
    i, u, d, front, lane = st["rails"][1]
    if not dance:
        billow = np.cos(np.pi*(2.65*u + .46*np.sin(.6*t)+.36*side*sing)+lane)
        hem = (billow > 1-.94*cloth) * (d < .95 + 1.02*max(go,lift))
        paint(rgb,i,c["linen"],hem*(.36+.31*h.level+.27*front)*room)
        paint(rgb,i,c["gold"],(billow > .83)*(d < 1.9)*(.32+.5*e.air)*room)
    else:
        # Two ends of a knotted napkin, pulled towards one another.
        tied = second or n//8%2
        reach = (.25+.22*sing+.19*jump)*cloth
        hem = (d < .82) & (d > (.03 if tied else .78-reach))
        paint(rgb,i,c["linen"],hem*(.35+.5*(u*side>0)*sing+.14*feast)*room)
        paint(rgb,i,c["sky"],(d>1.15)*(d<1.24+.47*bass)*(.36+.42*go)*room)
    clap = abs(d-(.88+1.98*min(1.,st["clap"]*1.6))) < .35
    paint(rgb,i,c["coral"],clap*snap*(.42+.72*go)*room)

    # Brass seats, blue backs and the hands underneath. The whole seat
    # lifts with the kick, the voice hauls one white end higher.
    i,y,x,front,out = st["poles"]
    if dance:
        rock = np.sin(st["swing"]+.38*np.sin(.78*t))
        tilt = rock*x if second or s.scene%3 == 0 else np.sin(st["swing"] + x*(.5+s.scene%3))
        seat = -.22 + .43*jump + .37*tilt*f.knob["rock"] + .16*(side==x)*sing
        seat += .22*f.pad["lift"].held
        seat = np.clip(seat-.43*max(0.,1-age*1.65),-.53,.53)
        dy = y-seat
        weight = (.47+.27*go+.22*feast)*np.where(front,1.,.06+.34*feast)
        paint(rgb,i,c["gold"],(abs(dy)<.115)*weight*room*1.2)
        paint(rgb,i,c["sky"],((dy>.14)&(dy<.49)&(out | (feast>0)))*weight*room)
        hands = (dy<-.14) & (dy>-.33-.40*bass) & ((dy*5.6+.24*x+t*.42)%1 < .68)
        paint(rgb,i,c["coral"],hands*weight*room)
        tail = front & (dy>.14) & (dy<.31+.32*cloth*(side==x)) & ~out
        paint(rgb,i,c["linen"],tail*(.58+.63*sing)*solo)
    else:
        post = front & ((out & (y > -.78)) | (y>.55))
        # The heel is a black cutout inside a moving gold shoe.
        st["toe"] += ((-.47+.78*min(1.,1.6*lift)+.2*np.sin(t*1.2)+.23*jump)-st["toe"])*(1-np.exp(-b/.28))
        shoe = front & (x>0)
        gap = y-st["toe"]
        paint(rgb,i,c["linen"],post*(~shoe | (abs(gap)>.3))*(.33+.18*front)*room)
        paint(rgb,i,c["gold"],shoe*((abs(gap-.21)<.09) | (abs(gap+.22)<.065) |
                                   (out & (abs(gap)<.22)))*solo)
        # The rising voice lifts the ribbon up the other pole.
        ribbon = front & (x<0) & (abs(y+.5-.94*st["pitch"]-.16*jump)<.13+.13*sing)
        paint(rgb,i,c["sky"],ribbon*(.5+.52*sing)*solo)

    # Guests on the floor lean in on the bass. Silver outruns them at
    # the break, ricocheting off the far corners. Second time it rains back.
    i,u,d,front,lane = st["rails"][0]
    step = (.31 if n//8%2 else -.31)*jump
    guest = ((d*1.72+step-.37*bass)%1 < .30+.19*bass) & (d>(.09 if dance else .26))
    close = (d<.88+1.24*go) & guest
    paint(rgb,i,c["coral"],close*(.36+.56*go+.11*feast)*room)
    paint(rgb,i,c["gold"],(abs(d-(.22+min(1.,st["hit"]*1.5)*1.38))<.23)*
          max(0.,1-st["hit"])*room)
    if not dance:
        parcel = (d < .13+.09*sing) & (d>.027)
        paint(rgb,i,c["glass"],parcel*solo*(.74+.46*sing))
        paint(rgb,i,c["coral"],(d<=.027)*solo)
    for top in range(1+int(second)):
        i,u,d,front,lane = st["rails"][top]
        if age < 8:
            travel = age*(1.84+.48*lane)
            shard = abs((travel-d+4)%8-4)
            cut = (shard < 1.18) & ((shard*3.2+lane)%1 < .55)
            paint(rgb,i,c["glass"], ((shard<.24)+.64*cut)*min(1.,(8-age)/3)*room)

    i,high,front,right,cross = st["knots"]
    accent = ((side>0)==right)
    paint(rgb,i,c["gold"], (~high & front & (cross | ((jump>.72) & accent)))*(.22+.58*bass+.20*feast)*go*room)
    paint(rgb,i,c["sky"], (high & front & (cross | (accent & (snap>.4))))*(.18+.53*snap+.16*go)*room)
    paint(rgb,i,c["linen"], (high & front & accent & ~cross & (sing>.35))*(.33+.75*sing)*solo)
    if feast:
        paint(rgb,i,c["glass"],((front & cross) | (~front & cross & accent))*feast*(.55+.37*jump)*room)
