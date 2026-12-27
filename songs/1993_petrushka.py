"""Three locked theatres. The chalk clown stamps on the floor, the rose dancer
spins between the locks and the green giant bows under a crown of gold.
The fanfare knocks out the locks one key at a time. Petrushka springs right
through the giant in a cloud of sawdust. Second time they trade floors,
fighting on opposite strings while the dancer turns upside down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Petrushka", "artist": "Mat Zo", "bpm": 128.0, "seconds": 352}
SWATCHES = {"chalk": "#e4ddff", "velvet": "#840032", "rose": "#ff1865",
            "coat": "#009644", "brass": "#ff9a03", "key": "#fff4ac"}


def setup(cube):
    p = Place(cube)
    posts = np.flatnonzero(p.post)
    rails = np.flatnonzero(~p.post)
    return dict(score=Score(), hero=Hero("lead", 460, 1220),
                posts=posts, y=p.y[posts], side=np.sign(p.x[posts]), front=p.z[posts] > 0,
                rails=rails, crown=p.y[rails] > 0, near=p.z[rails] > .72, wing=p.x[rails],
                along=np.where(abs(p.z[rails]) > .72, p.x[rails], p.z[rails]),
                dust=p.grain, height=p.y, time=0., stamp=9., twirl=9., bow=0.,
                key=1, keys=[], spin=1, jump=9., foot=-1, offset=0)


def cut(d, half):
    return np.clip(.5 + (half-abs(d))*62, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(time=0., stamp=9., twirl=9., bow=0., keys=[], jump=9., offset=0)
    if s.drop:
        st.update(jump=0., offset=e.beats)
    st["time"] += dt
    st["stamp"] = 0 if e.kick else st["stamp"]+dt
    st["twirl"] = 0 if e.snap else st["twirl"]+dt
    st["jump"] += dt
    if e.snap:
        st["spin"] *= -1
    if e.kick:
        st["foot"] *= -1
    st["bow"] += (e.rumble-st["bow"])*(1-np.exp(-9*dt))
    t, k, a = st["time"], st["stamp"], st["twirl"]
    bass, step = st["bow"], (e.beats-st["offset"])//8
    second = s.drops >= 2
    fight = max(0.,min(1.,(16-s.since)/5))
    intro = not s.drops and e.beats < 32
    go = max(s.drive*(.42 if intro else 1.), fight)
    force = min(1., .42+1.6*f.energy)
    up = np.clip(s.togo/8,0,1)
    act = (s.scene+second) % 4
    # One doll takes the downstage string, the others answer from the other side.
    y, hand, front = st["y"], st["side"], st["front"]
    lead = 1 if step%2 else -1
    players = np.where(front, 1., (.30+.30*go)*(go>.52)*((hand==lead) | (fight>.2))).astype(np.float32)
    lift = np.sin(np.pi*min(k/.88,1))**.7
    spin = min(1.,a/.82)
    jumping = st["jump"] < 8 or go>.55 and act==2 and step%2
    if jumping:
        cycle = st["jump"] if st["jump"]<8 else t
        delay = .46*(hand != lead) + .28*(~front)
        leap = np.sin(np.pi*.5*np.maximum(0.,cycle-delay))**2
    else:
        leap = lift*(.10+.08*(hand==st["foot"]))
    clown = -.64+leap*(1.28 if jumping else 1.)
    lord = .69-.22*bass-.12*(hand==lead)*bass
    if second:
        lord = lord - (1.19*leap if jumping else .22*lift)
    rose = (.10+.12*go)*np.sin(np.pi*(spin-.5))*hand*st["spin"]
    if second and step%4 >= 2:
        rose = -.8*rose + .25*np.sin(t*np.pi/2)
    # The white fool has two separated shoes and a head. The pirouette
    # unfolds in the opposite direction on the far string.
    face = cut(y-clown,.077+.035*go)
    shoes = cut(y-clown+.185,.045+.028*lift)
    fool = (face+.68*shoes)*(.38+.32*(hand==st["foot"])+.24*e.thump)
    turn = max(0.,1-a/.78)
    skirt = cut(y-rose,.069+.09*turn+.036*go)
    toe = cut(y-rose+(.19+.09*turn)*(-1 if second else 1),.029)
    dancer = (skirt+.62*toe)*(.57+.43*turn)*(.56+.44*(hand!=lead))
    coat = cut(y-lord,.08+.081*bass)
    braid = cut(y-lord-.04,.031) + cut(y-lord-.235,.047)
    # Open the three rooms in sequence. Later, the understudies drop
    # behind the curtains for eight beats whenever a soloist steps out.
    if intro:
        dancer *= (e.beats>=8) | (hand==1)
        braid *= e.beats>=16
        coat *= e.beats>=16
    elif not jumping:
        if step%3 == 0:
            dancer *= (hand==lead)
        elif step%3 == 1:
            coat *= (hand!=lead)
            braid *= (hand!=lead)
        else:
            fool *= (hand==lead)
    dolls = np.empty((len(y),3),np.float32)
    for i in range(3):
        dolls[:,i] = (fool*c["chalk"][i] + dancer*c["rose"][i]
                    + coat*c["coat"][i]*(.62+.48*bass) + braid*c["brass"][i]*.79)
    if not jumping:
        locks = cut(abs(y)-.325,.031+.02*(1-up))
        dolls += locks[:,None]*c["velvet"]*(1.0+e.crack)
    dolls *= players[:,None]
    # Shoes skate out across the apron. The giant plays a bass figure on
    # a row of broad green teeth with brass caps, turning every two bars.
    q, top, near = st["along"], st["crown"], st["near"]
    floor = ~top & (near | ((go>.55) & (st["wing"]*lead>.78)) | (fight>.2))
    roof = top & (near | ((go>.55) & (st["wing"]*lead<-.78)) | (fight>.2)) & (not intro or e.beats>=16)
    skid = 1.-1.45*min(1.,k/.9)
    shoe = cut(abs(q)-skid,.095+.075*go)*floor*np.clip(1.25-k,0,1)
    boards = cut(abs(q)-.74,.07+.027*go)*near*floor
    # The clap throws out both halves of the velvet curtain.
    curtain = cut(abs(q)-min(.96,.14+1.48*a),.135)*floor*turn
    teeth = np.cos((3 if act%2 else 4)*np.pi*q+lead*.65+1.6*bass)
    green = (teeth > .72-.28*bass)*roof
    gold = (teeth > .93)*roof
    stage = np.empty((len(q),3),np.float32)
    for i in range(3):
        stage[:,i] = (shoe*c["chalk"][i]*.76 + boards*c["velvet"][i]*.86
                     + curtain*c["rose"][i] + green*c["coat"][i]*(.58+.46*bass)
                     + gold*c["brass"][i]*(.48+.44*e.air))
    if fight:
        # The ceiling cracks wherever the clown hits. Splinters hang in the air.
        phase = (s.since % 2)/2
        dust = st["dust"]
        fall = 1.08 - 2.38*phase**2 + .6*(dust-.5)
        cloud = (dust>.65)*cut(st["height"]-fall,.46)*fight
        rgb += cloud[:,None]*c["brass"]*.91
        split = cut(abs(q)-(.18+.7*phase),.25)*near
        stage += split[:,None]*c["rose"]*fight
    dim = force*s.light*(.21+.79*up)*(1-.27*h.shine)
    rgb *= dim
    dolls *= dim
    stage *= dim
    # Fanfare. The two keys are antagonists, struck from opposite ends.
    if h.note:
        key = 1 if h.pitch > .52 else -1
        if key == st["key"]:
            key = -key
        st["key"] = key
        st["keys"] = [(key,h.pitch,0.)] + st["keys"][:2]
    for key,p,age in st["keys"]:
        where = (p-.5)*1.14 + key*.19*np.sin(age*np.pi)
        block = cut(y-where,.23-.12*age)*(hand==key)*front
        glint = cut(q-key*(.75-.63*age),.19)*near*(top==(key>0))
        light = (1-age)**1.4*1.42*s.hero_light*force
        dolls += block[:,None]*c["key"]*light
        stage += glint[:,None]*c["key"]*light
    rgb[st["posts"]] += dolls
    rgb[st["rails"]] += stage
    st["keys"] = [(v,p,b+dt) for v,p,b in st["keys"] if b+dt<1.]
