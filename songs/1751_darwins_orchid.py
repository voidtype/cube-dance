"""Darwin's orchid. A cream star at the end of a deep green nectar spur.
Pink moths alight on the voice, try to feed, fall short and flutter away.
At the drop one finally reaches the bead. Honey climbs all the way back up,
and each backbeat shakes pollen from its wings. A second bloom opens for
the answering flight and the two spurs fill in canon."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Meant To Be", "artist": "Hybrid Minds", "bpm": 175.0, "seconds": 307}
SWATCHES = {"wax":"#fff5cc", "spur":"#50b32a", "moth":"#ff1470", "dust":"#ff6299",
            "honey":"#ff9c09", "pollen":"#ffdc56"}
KNOBS = {"wings":Knob(1,.48,1.55), "petals":Knob(1,.45,1.55)}
PADS = {"sip":Pad("fire","honey"), "twin":Pad("hold","moth")}


def setup(cube):
    x,y,z = cube.xyz.T
    flowers = []
    grain = cube.rng.random(cube.n).astype(np.float32)
    # Follow the far post, over the lintel, around the blossom and into
    # the roof. The near post is reserved for the long nectary.
    for a in (7,3):
        sign = 1 if a==7 else -1
        roof = cube.rails & (x*sign>.99) & (y>0) & (abs(z)<abs(x))
        wing = np.flatnonzero(roof | (z>.99)&((cube.posts & (x*sign<0)) |
                  (cube.rails & (y>0) & (abs(x)<abs(z))) | (cube.corners & (y>0))))
        path = np.where(cube.posts[wing],(y[wing]+1.3)/2.6,
                        1+(x[wing]*sign+1.3)/2.6)
        path[roof[wing]] = 2+(1.3-z[wing[roof[wing]]])/2.6
        i,_ = cube.route(a,a^2)
        stem = i[cube.posts[i]]
        petal = np.flatnonzero(np.linalg.norm(cube.xyz-cube.corner_xyz[a],axis=1)<1.12)
        ray = np.abs(cube.xyz[petal]-cube.corner_xyz[a])
        axis = ray.argmax(axis=1)
        r = ray.max(axis=1)
        # Each chord of a truss ends in a differently shaped petal.
        length = np.where(axis==1,.59,np.where(axis==0,.96,.84))
        inside = (abs(x[petal])<1.15).astype(int)+(y[petal]<1.15)+(z[petal]<1.15)
        size = (r/(length*(1-.16*(inside>1)))).astype(np.float32)
        flowers.append(dict(wing=wing,flight=path,outer=(z[wing]>1.15),
                   stem=stem, down=(1.-y[stem])*.5, lip=(z[stem]>1.15)&(abs(x[stem])>1.15),
                   petal=petal, size=size, heart=cube.corner[a], bead=cube.corner[a^2],
                   pollen=grain[petal], fleck=grain[stem]))
    floor = np.flatnonzero(cube.rails & (y<0))
    bed = np.where(abs(x[floor])<abs(z[floor]),x[floor],z[floor])
    return dict(hero=Hero("voice",360,980), score=Score(), flowers=flowers,
                floor=floor, bed=bed, near=z[floor]>.99, time=0.,
                side=0, note=8., kick=9., snap=9., nectar=99., pitch=.5, bass=0.,
                start=0, act=0, glide=1.2, land=0., drift=0.)


def band(x,w):
    return np.clip((w-abs(x))*50+.5,0,1)


def put(rgb,i,color,light):
    pick = np.flatnonzero(light>.012)
    if pick.size:
        j = i[pick]
        rgb[j] = np.maximum(rgb[j],color*light[pick,None])


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,980), time=0., side=0, note=8., kick=9., snap=9.,
                 nectar=99., pitch=.5, bass=0., start=0, act=0, glide=1.2, land=0., drift=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, act=s.drops, nectar=0., glide=1.91, land=1.)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["act"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time<=f.track.elapsed+.2*s.span) or s.drops
    if f.pad["sip"].pressed:
        v["nectar"] = 0.
    n = e.beats-v["start"]
    second = v["act"]>=2
    turn = (s.scene+second)%4
    t = v["time"]
    big = s.since<10 or (s.drops and s.storm>.62 and s.calm<4)
    go = max(s.drive,float(s.since<10))
    if h.note:
        v.update(note=0., pitch=h.pitch)
    if e.kick or s.drop:
        v.update(kick=0., side=1-v["side"])
    if e.snap:
        v["snap"] = 0.
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.23))
    low = v["bass"]
    k,snap = v["kick"],v["snap"]
    voice = max(h.level,np.exp(-v["note"]/.64))
    openwing = np.exp(-snap/.56)
    # A new visitor approaches with each vocal phrase, then backs away.
    goal = 1.76+.16*v["pitch"] if h.on or v["note"]<.6 else 1.06+.65*np.sin(.68*t)
    if big and turn==2:
        goal = 1.1+.74*np.cos(s.since*np.pi/4)
    if v["nectar"]<4:
        goal = 1.94
    v["glide"] += (goal-v["glide"])*(1-np.exp(-b/(.43 if goal>v["glide"] else 1.35)))
    v["land"] += ((v["glide"]>1.66)-v["land"])*(1-np.exp(-b/.28))
    v["drift"] += b*(.24+.65*go+.41*low)
    # Bass folds open pairs of leaves. A kick pulls them apart from a
    # single root and flings a gold droplet up the stem.
    d = v["bed"]
    branch = abs(d) if n//16%2==0 else abs(d-.39*np.cos(t*.8))
    vein = np.sin(8*branch-v["drift"]*2.8)
    leaf = np.clip((vein-.67+.68*low)*4,0,1)
    rim = np.clip((vein-.92)*15,0,1)
    power = np.where(v["near"],.43+.45*low,.11+.52*go)
    put(rgb,v["floor"],c["spur"],leaf*power)
    put(rgb,v["floor"],c["pollen"],rim*power*(.13+.56*low))
    if k<1.:
        put(rgb,v["floor"],c["honey"],band(branch-1.28*k,.14+.12*low)*(.25+.68*go))
    # In the first rest the new bud is visible across from its parent.
    pair = f.pad["twin"].held or (second and big) or (big and turn==3)
    for j,a in enumerate(v["flowers"]):
        bud = j==1 and not pair
        if bud and not s.drops:
            continue
        age = v["nectar"] - j*.88
        if big and age>=8:
            age = (s.since-j*2)%8 if turn!=2 else (s.since-j*2)%4
        if bud:
            age = 99.
        # Three separate rods. A green wall, a black hollow and a coiling
        # pink tube that can only reach the very bottom in the chorus.
        i,u = a["stem"],a["down"]
        orchid = .31 if bud else 1.
        tube = a["lip"]
        reach = (.08+.47*voice)*v["land"]
        if bud:
            reach = 0.
        if 0<=age<8:
            reach = min(1.,.22+age*.94)*np.clip((6-age)/2,0,1)
        spur = tube*(u<(orchid+.02))*(.5+.32*low)
        put(rgb,i,c["spur"],spur)
        put(rgb,i,c["moth"],(~tube)*(u<reach)*(.56+.37*voice)*orchid)
        if not bud:
            rgb[a["bead"]] = c["honey"]*(.48+.47*low)
            if k<1.2:
                put(rgb,i,c["pollen"],band(u-1+1.11*k,.135)*(.25+.67*go))
        if 0<=age<8:
            # The tip hits the nectar and the entire spur fills from below.
            fill = np.clip((age-.8)*.72,0,1)
            level = np.clip((5.8-age)/2,0,1)
            rgb[i[u>1-fill]] *= 1-.94*level
            put(rgb,i,c["honey"],(u>1-fill)*level)
            put(rgb,i,c["wax"],band(u-1+fill,.061)*level)
        # A star of uneven petals with a yellow throat. On the snare
        # pollen lifts from the throat in one travelling ring.
        i,r = a["petal"],a["size"]
        radius = (.62+.27*voice+.14*low+.19*openwing)*f.knob["petals"]*orchid
        wax = np.clip((radius-r)*14,0,1)*(.42+.27*voice+.22*go)
        put(rgb,i,c["wax"],wax)
        rgb[a["heart"]] = c["pollen"]*((.45+.47*voice)*orchid)
        if snap<1.3:
            puff = band(r-.19-1.28*snap,.29)*(.32+.68*(a["pollen"]>.38))
            put(rgb,i,c["wax"],puff*(.28+.72*go)*orchid)
        if bud:
            if snap<1.42:
                dust = band(a["down"]-.85*snap,.22)*(.18+.82*(a["fleck"]>.46))
                put(rgb,a["stem"],c["pollen"],dust*go)
            continue
        # Pink leading edges, two separate wings with eye spots that
        # come together in the rest between words.
        i,u = a["wing"],a["flight"]
        pos = v["glide"] if j==0 else 1.7+.17*np.sin(1.9*t)+.08*voice
        if pair and n//8%2 and v["nectar"]>8:
            pos -= .4*(j==v["side"])
        spread = (.145+.14*openwing+.044*np.sin(t*5+j)+.085*voice)*f.knob["wings"]
        offset = abs(u-pos)
        veil = band(offset-spread*.57,.46*spread)*np.where(a["outer"],1.,.55)
        wing = (offset<spread)*(offset>.03)
        # Hide the cream behind the near wing so the moth keeps its colour.
        rgb[i[wing]] *= .035
        put(rgb,i,c["moth"],veil*(.72+.28*voice))
        put(rgb,i,c["dust"],band(offset-spread*.73,.024)*(.48+.5*voice))
        put(rgb,i,c["wax"],band(offset,.039)*(.48+.46*voice))
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))*min(1.,.25+3*f.energy)
    for name in ("time","kick","snap","note","nectar"):
        v[name] += b
