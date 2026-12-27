"""An orderly silver web unspools a strand at a time. A slug of caffeine runs
down the left post. The spider loses count and every kick fires another crooked
green guy-line around a different corner. The riff hurls a red eye with eight
ticking legs onto each new anchor. Later drops leave two webs at cross purposes."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Energy Drink (Original Mix)", "artist": "Virtual Riot", "bpm": 128.0, "seconds": 303}
SWATCHES = {"venom": "#8bff00", "silk": "#b5c4da", "eye": "#ff001b",
            "acid": "#25dd19", "dew": "#edf7ff"}


def setup(cube):
    x, y, z = cube.xyz.T/1.3
    side = cube.rails & (abs(z)<abs(x))
    face = np.flatnonzero(~side & (z>0))
    beams = np.flatnonzero(side)
    # Four nested rows of silk on each beam. At the knots the lines cross.
    lane = ((np.maximum(abs(x),abs(y))>.94)*2 + (z>.94)).astype(np.int32)
    u = (np.arctan2(y,x)*(2/np.pi)+1.5)%4
    knots = np.flatnonzero(cube.diagonals)
    # Each cast wraps a front beam and turns abruptly into a side beam.
    # Some miss their knot and fray back onto the opposite rail.
    paths = []
    corners = [1,5,7,3]
    for start in range(4):
        for direction in [-1,1]:
            a, b = corners[start], corners[(start+direction)%4]
            route = (a,b,b^1,(b^1)^(2 if (a^b)==4 else 4))
            chain = []
            for i in range(3):
                ids, d = cube.route(route[i],route[i+1])
                take = ~cube.corners[ids] | ((d<.5) & (i>0))
                chain.append((ids[take], d[take]+i))
            paths.append((np.concatenate([a for a,_ in chain]), np.concatenate([b for _,b in chain])))
    return dict(hero=Hero("lead",355,876), score=Score(), low=Hero("bass",55,255),
                plane=(face, u[face], lane[face], cube.diagonals[face]),
                beams=(beams, .5-.5*z[beams], ((x[beams]>0)*2+(y[beams]>0))),
                knots=(knots, x[knots]*y[knots]>0,z[knots]>0),
                left=np.flatnonzero(cube.posts & (x<0) & (z>0)),
                paths=paths, shots=[], time=0., number=0, edge=0, sharp=9., since=9.,
                anchor=.4, spider=.4, claw=0, count=0, beat=0, swing=0., last=0.)


def draw(rgb,ix,tone,a):
    sel = np.flatnonzero(a>.01)
    if sel.size:
        use = ix[sel]
        for k in range(3):
            rgb[use,k] += tone[k]*a[sel]


def render(f, rgb):
    st, c = f.state, f.colour
    h, low = st["hero"], st["low"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    low.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(time=0., shots=[], sharp=9., since=9., spider=.4, anchor=.4, count=0, beat=0, swing=0., last=0., number=0, edge=0, claw=0)
    if s.drop:
        st.update(time=0., shots=[], beat=0, count=0)
    elif e.beat:
        st["beat"] += 1
    st["time"] += dt
    t, n = st["time"], st["beat"]
    eight, act = n//8, n//32%4
    live = min(1.,3.5*f.energy)
    blast = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive, blast)
    mad = s.drops>0 and (go>.38 or s.calm<4)
    double = s.drops>=2
    st["sharp"] = 0. if e.snap else st["sharp"]+dt
    if e.snap:
        st["claw"] ^= 1
    st["since"] += dt
    if h.note:
        st["count"] += 1
        st["since"] = 0.
        st["last"] = st["spider"]
        # Each note chooses the next beam. A higher note lands further along.
        step = (1, 3, 2, 1, 2, 3, 3, 2)[(st["count"]+eight)%8] if mad else 1
        st["edge"] = (st["edge"]+step)%4
        st["anchor"] = st["edge"]+.17+.66*h.pitch
    st["swing"] += dt*(.65+low.level*2.7)
    st["spider"] += ((st["anchor"]-st["spider"]+2)%4-2)*(1-np.exp(-dt/(.052 if mad else .16)))
    st["spider"] %= 4
    flare = max(h.level, max(0.,1-3*st["since"]))
    snap = st["sharp"]
    crack = max(0.,1-snap/.63)
    bass = low.level
    ids,u,lane,lace = st["plane"]
    order = (3,1,2,0)
    # Lay an outer square, then wind one turn inward. The hungry spider
    # abandons whole stretches of line once the caffeine takes effect.
    row = order[eight%4]
    wound = (lane==row) & ~lace
    spun = (u < min(4.,.48+t*.55)) if not mad else (np.cos(u*9.425+act) > -.22)
    draw(rgb,ids,c["silk"],wound*spun*(.41+.32*go))
    if not mad:
        dew = abs((u-.16*t+ .25)%.5-.25)
        draw(rgb,ids,c["dew"],(dew<.041)*(lane==order[(eight+1)%4])*.76)
    if 0 < s.togo < 12:
        left = st["left"]
        fall = abs(f.cube.xyz01[left,1] - (s.togo/4)%1)
        draw(rgb,left,c["venom"],(fall<.17)*.93)

    # Kick casts. The head skips the knot on short throws. Leave a thin
    # strand behind and allow at most three overlapping casts.
    if e.kick or s.drop:
        seq = (1,6,3,4,7,2,5,0)
        k = seq[(st["number"]+2*act)%8] ^ (eight//2%2) ^ (5 if double else 0)
        st["number"] += 1
        if s.drop:
            st["shots"] = [[k^4,.15,2.94],[k^2,.32,1.67]]
        st["shots"].append([k,0.,2.87 if mad and st["number"]%3 else 1.55])
        st["shots"] = st["shots"][-3:]
    for shot in st["shots"]:
        k, age, end = shot
        shot[1] += dt
        path,d = st["paths"][k]
        behind = .37+age*3.6-d
        body = (behind>0) & (d<end)
        strength = go*min(1.,max(0.,(1.62-age)/.87))
        # Splay the throw down individual truss chords on the return.
        if double:
            behind = behind + .22*np.sign(f.cube.normals[path,0]) - .18*np.sign(f.cube.normals[path,1])
            body = (behind>0) & (d<end)
        draw(rgb,path,c["venom"],body*(behind<.69)*strength*.94)
        draw(rgb,path,c["silk"],body*(behind>=.77)*(behind<1.42)*strength*.55)
    st["shots"] = [one for one in st["shots"] if one[1]<1.62]

    # The bass puckers the web into a row of black holes. The heavy
    # overtones turn a pair of them inside out on alternate phrases.
    teeth = 2 if act in (0,3) else 3
    wave = np.cos(u*(2*np.pi*teeth)+.74*st["swing"]+lane*.37)
    if mad:
        pinch = (wave > .93-.52*bass) & ~lace
        draw(rgb,ids,c["acid"],pinch*go*(.36+.54*bass))
    beams,z,which = st["beams"]
    near = abs(z-(.24+.45*bass+.09*np.sin(which*2+t*1.57)))
    draw(rgb,beams,c["acid"],(near<.055+.11*bass)*go*(.49+.34*bass))
    # Claps cinch opposite corners, then pull the crossed legs inward.
    knot, pair, front = st["knots"]
    side = pair==st["claw"]
    draw(rgb,knot,c["silk"],(side | (blast>.2))*go*(.34*blast+.53*crack)*(.65+.35*front))
    dist = abs((u-st["claw"]+1)%2-1)
    draw(rgb,ids,c["dew"],(abs(dist-snap*1.45)<.139)*crack*go*.91)
    # Off-beat hat vibrates the dangling ends on two side rails.
    off = max(0.,1-abs(f.audio.beat-.5)*6)*e.air
    draw(rgb,beams,c["dew"],((which%2==eight%2)&(abs(z-.37)<.115))*off*go)
    if blast or (double and mad and eight%2):
        torn = abs((u+st["swing"]*.15+.5)%1-.5)
        draw(rgb,ids,c["venom"],(torn<.064+.087*blast)*(.49+.35*blast)*go)
    rgb *= s.light*(.31+.69*min(1.,max(0.,s.togo/8)))*live*(1-.22*flare)

    # A black socket isolates the eye. Four feet on either side flex out
    # from it in pairs, and the last anchor keeps a red pinprick.
    gap = abs((u-st["spider"]+2)%4-2)
    eye = .073+.062*flare
    rgb[ids[gap<eye+.045]] = 0
    claw = (gap-eye-.045)/(.072+.027*flare)
    legs = (claw>0)&(claw<4)&((claw+.16*np.sin(6*t+lane*2))%1<.48)
    rgb[ids[(claw>0)&(claw<4)]] *= .27
    draw(rgb,ids,c["silk"],legs*(.59+.46*flare)*live*s.hero_light)
    draw(rgb,ids,c["eye"],(gap<eye)*1.24*live*s.hero_light)
    mark = abs((u-st["last"]+2)%4-2)
    draw(rgb,ids,c["eye"],(mark<.046)*max(0.,1-st["since"])*live*s.hero_light)
