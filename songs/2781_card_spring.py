"""Cardz. Two thumbs bow a deck with blue backs and vermilion ends.
The bass springs cards from one hand to the other, flashing an ivory edge
at the top of their flight. The snare knocks the ends square. The first
drop frees a whole arch of cards. Next time two half-packs spring against
each other, interleaving at the catch. The return inverts the trick.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cardz", "artist": "InsideInfo", "bpm": 175.0, "seconds": 294}
SWATCHES = {"back": "#243fff", "edge": "#ff2b09", "cut": "#fff0c9", "ink": "#1007be"}
KNOBS = {"Bend": Knob(1., .25, 1.65), "Flight": Knob(1., .55, 1.8)}
PADS = {"Spring": Pad("fire", "cut"), "Invert": Pad("toggle", "back")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T.astype(np.float32)
    i = np.flatnonzero(z>.75)
    # Two routes between the hands, over and under. Both have length
    # two edges. Project the corner lacing onto its nearest edge.
    u, v = x[i], y[i]
    r = np.maximum(abs(u),abs(v))
    along = np.where(abs(v)>abs(u), 1+.5*u/r, np.where(u<0,.5*abs(v)/r,2-.5*abs(v)/r))
    return dict(hero=Hero("bass", 62, 238), score=Score(), front=i, u=u, v=v, along=along,
                z=z, x=x, y=y, outer=(r>.975), rails=np.flatnonzero(cube.rails&(abs(x)>.69)),
                rear=np.flatnonzero(cube.posts&(z<0)), t=0., age=99., kick=9., square=9.,
                toss=9., origin=0, number=0, chin=1, hand=1, cards=[], flex=0., grip=0., bend=0.)


def paint(rgb, i, col, amount):
    j = np.flatnonzero(amount>.006)
    rgb[i[j]] += amount[j,None]*col


def render(f, rgb):
    d, c = f.state, f.colour
    if f.discontinuity:
        d.update(hero=Hero("bass",62,238), cards=[], kick=9., square=9., toss=9., origin=0,
                 t=0., age=99., number=0, flex=0., grip=0., bend=0.)
    h = d["hero"]
    s = d["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    d["t"] += b
    d["age"] += b
    if s.drop or f.pad["Spring"].pressed:
        d.update(age=0., cards=[], origin=e.beats)
        if s.drop and f.track and f.track.phrase:
            d["number"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.05)
        else:
            d["number"] += 1
    n, age = e.beats-d["origin"], d["age"]
    trick = d["number"]
    fan = np.clip((11-age)/3,0,1)
    go = max(fan,s.drive)
    active = go>.45 and (s.storm>.56 or fan>.1)
    scene, turn = n//32%4, n//8%2
    invert = (-1 if (trick>=3) ^ f.pad["Invert"].active else 1)*(-1 if n//16%2 else 1)
    direction = 1 if not turn else -1
    d["kick"] = 0. if e.kick or s.drop else d["kick"]+b
    d["square"] = 0. if e.snap else d["square"]+b
    if e.snap:
        d["chin"] *= -1
    d["toss"] += b
    d["flex"] += (h.level-d["flex"])*(1-np.exp(-b/.09))
    d["bend"] += (e.rumble-d["bend"])*(1-np.exp(-b/.16))
    kick, snap = d["kick"], d["square"]
    flex = d["flex"]*f.knob["Bend"]
    # The thumb recoils each time a card slips out. A new growl has its
    # own card even if the previous one is still in the air.
    if h.note or s.drop or f.pad["Spring"].pressed:
        d["toss"] = 0.
        d["hand"] *= -1
        d["grip"] = d["hand"]*.23
        over = invert if scene==0 else invert*d["hand"]
        d["cards"] = d["cards"][-3:] + [(0., over, direction*d["hand"], .78+.55*h.pitch)]
    d["grip"] *= np.exp(-b/.56)
    i, u, v, a = d["front"], d["u"], d["v"], d["along"]
    # Hold a packet in each hand. A kick cuts one packet away from the
    # other. The two piles change height in opposite directions.
    cut = max(0.,1-kick/.94)
    lift = .43*np.sin(np.pi*cut)*go
    tilt = .31*np.sin(.43*d["t"])+d["grip"]
    if scene==2:
        tilt += .25*direction
    centre = tilt*np.sign(u) + lift*np.where(u*direction>0,1.,-.52)*invert
    reach = (.32+.12*go+.14*d["bend"]+.09*u*direction*np.cos(.82*d["t"]))
    y = v-centre-(.16*flex)*(d["outer"]-.5)*np.sign(u)
    paper = (abs(u)>.69)&(abs(y)<reach)
    stripe = (y*5.3+.31*flex*np.sign(u)+.27*turn)%1.
    edge = abs(abs(y)-reach)<.054
    paint(rgb,i,c["back"],paper*(stripe<.74)*(.62+.31*go))
    paint(rgb,i,c["edge"],paper*(stripe>.80)*(.72+.23*go))
    paint(rgb,i,c["cut"],edge*(abs(u)>.69)*(.48+.45*cut))
    # The packet knocked flat by the snare spreads away from the centre.
    hit = min(1.,snap*1.55)
    line = abs(abs(u)-hit)
    slap = (abs(v)>.69)&(line<.29)&(v*d["chin"]>0)
    paint(rgb,i,c["edge"],slap*max(0.,1-snap)*(.49+.6*go))
    paint(rgb,i,c["cut"],slap*(line<.075)*max(0.,1-snap)*.85)
    # In depth the knife cut runs to the wrist. Narrow ink bars bounce
    # back on the off-beat, never filling the centre of the arch.
    j = d["rails"]
    z, x, high = d["z"][j], d["x"][j], d["y"][j]
    back = (1-z)*.5
    push = .13+.44*d["bend"]+.14*flex
    split = (x*high*direction>0) if scene!=3 else (high*invert<0)
    paint(rgb,j,c["ink"], (back<push)*split*go*.85)
    paint(rgb,j,c["edge"], (abs(back-push)<.092)*split*go)
    paint(rgb,j,c["back"], (abs(back-1.26*kick)<.135)*~split*go)
    paint(rgb,j,c["cut"], (abs(back-.75)<.07)*~split*min(1.,2*e.air)*go)
    j = d["rear"]
    part = d["y"][j]+d["x"][j]*tilt
    paint(rgb,j,c["back"],(abs(part)<.17+.22*cut)*(abs(part)>.075)*go*.54)
    # A stream of face-down cards on the drop. White short ends bunch
    # at the catch. Later a second pack passes between the first.
    if not active:
        # A single exposed card, bowed between the hands. The corner
        # creases further as the bass loads it for the next release.
        corner = (v*d["chin"]>.65)&(u*d["hand"]>0)
        bow = abs(a-(.5 if d["hand"]<0 else 1.5))+.055*d["outer"]
        paint(rgb,i,c["back"],corner*(bow<.22+.10*flex)*.74)
        paint(rgb,i,c["edge"],corner*(abs(bow-.19-.10*flex)<.052)*.88)
    if active:
        for lane in (1,-1):
            reverse = lane<0 and trick%2==0
            side = lane*invert
            phase = (a-1)*direction*(-1 if reverse else 1)
            step = age*f.knob["Flight"]*(.8 if scene in (0,3) else 1.25)
            if scene==2:
                phase = abs(phase)-.5
            q = (phase*(2.15+.36*d["bend"])+(.5 if reverse else 0)-step)%1.
            wide = (.29+.16*fan+.09*h.level)
            run = (v*side>0)&(q<wide)&(abs(v)>.29)
            if lane<0 and trick%2 and not turn:
                run &= d["outer"]
            paint(rgb,i,c["back"] if lane>0 else c["edge"], run*(.69+.31*fan))
            paint(rgb,i,c["cut"],run*(q<.09)*(.55+.38*fan))
    rgb *= s.light*(.19+.81*min(1.,s.togo/8))*(.81+.19*fan)
    # The solo card occludes everything below it. A narrow cream cut,
    # a red seal, then the broad blue reverse on landing.
    live = []
    for pos, lane, way, speed in d["cards"]:
        off = (a-1)*way+1-pos
        block = (v*lane>0)&(abs(off)<.24)&(abs(v)>.15)
        ink = np.flatnonzero(block)
        roll = abs(pos-1)
        if ink.size:
            dst = i[ink]
            top = off[ink]
            shade = np.where((top>.105)[:,None],c["cut"],c["edge"] if roll<.58 else c["back"])
            shade[abs(top+.14)<.041] = c["cut"]
            rgb[dst] = shade*s.hero_light*(.83+.17*h.level)
        pos += b*speed*f.knob["Flight"]*(.85+.59*go)
        if pos<2.23:
            live.append((pos,lane,way,speed))
    d["cards"] = live
    rgb *= min(1.,.14+3*f.energy)
