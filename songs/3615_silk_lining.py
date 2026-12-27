"""The Girl In Me. Running stitches hold a dark coat closed. A synth note
turns back one cuff, showing orange silk and a little ivory crane in flight.
The bass raises a tide inside the hem. The whole coat turns inside out on
the chorus, sky above jade breakers. The two top corners squint and a smile
opens at the hem. The next turn pours the sea down from the shoulders."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Girl In Me", "artist": "Hot Chip", "bpm": 120.0, "seconds": 243}
SWATCHES = {"cotton": "#465265", "jade": "#00cd80", "silk": "#ff4506",
            "paper": "#ffebbd", "deep": "#006b53"}
KNOBS = {"sleeve": Knob(1., .45, 1.65), "tide": Knob(1., .25, 1.75)}
PADS = {"crane": Pad("fire","paper"), "line": Pad("hold","jade")}


def setup(cube):
    x,y,z = cube.xyz.T
    j = np.flatnonzero(cube.posts)
    cloth = []
    for top in (False,True):
        i = np.flatnonzero(cube.rails & ((y>0)==top))
        cloth.append((i,np.where(abs(x[i])<abs(z[i]),x[i],z[i]),z[i]>.98,
                      abs(y[i])>1.14,z[i],np.sign(x[i])))
    k = np.flatnonzero(cube.corners)
    return dict(hero=Hero("lead",300,690), score=Score(), lapels=cloth,
                posts=j, y=y[j], side=np.sign(x[j]), front=z[j]>0,
                inner=abs(x[j])<1.14, thread=abs(z[j])>1.14,
                trim=k, crown=y[k]>0, eye=abs(y[k])-1.15, near=z[k]>0,
                cheek=np.sign(x[k]), diag=cube.diagonals[k], time=0., tide=0.,
                low=0., roll=0., note=9., pitch=.5, hand=1, kick=9., clap=9.,
                thread_count=0, stitches=np.zeros(12,np.float32), again=False, start=0)


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,690), note=9., kick=9., clap=9., roll=0., start=0,
                 again=False, thread_count=0, time=0., tide=0., low=0.)
        v["stitches"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, again=s.drops>1)
        if f.track and f.track.phrase:
            v["again"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)>1
    n = e.beats-v["start"]
    act, fold = n//32%4, n//8%2
    fan = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,fan)
    turned = f.pad["line"].held or s.drops and (s.since<12 or s.storm>.65 and s.togo>9)
    v["roll"] += (float(turned)-v["roll"])*(1-np.exp(-dt/(.13 if turned else 1.4)))
    roll = v["roll"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+dt
    v["time"] += dt
    v["note"] += dt
    v["stitches"] *= np.exp(-dt/4.5)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.32) or f.pad["crane"].pressed:
        v["hand"] *= -1
        v.update(note=0., pitch=h.pitch, thread_count=v["thread_count"]+1)
        v["stitches"][(v["thread_count"]*5)%12] = 1.
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.19))
    low = v["low"]
    v["tide"] += dt*(.55+1.42*low+.61*go)*(-1 if f.reverse else 1)
    tide, t, beat, slap = v["tide"], v["note"], v["kick"], v["clap"]
    # Each syllable lifts a cuff by its pitch. Two narrow rows pull
    # apart like wings while the neck of the crane stays straight.
    i, y, side, near = v["posts"], v["y"], v["side"], v["front"]
    inner, thread = v["inner"], v["thread"]
    hand = v["hand"]
    main = (side==hand) & near
    amplitude = max(h.level*.84, np.exp(-t/1.1))
    centre = -.56+1.03*v["pitch"]+.31*np.sin(min(t,1.5)*2.08)
    if act==1:
        centre *= -1
    offset = y-centre
    width = (.15+.32*amplitude)*f.knob["sleeve"]
    reveal = main & (abs(offset)<width)
    seam = (thread ^ inner) & (np.cos(24*y+side*fold*2) > .12)
    threadlight = np.where(near,.92,.08)*(.83+.28*go)*(1-.6*roll)
    silk = np.zeros((len(i),3),np.float32)
    silk += c["cotton"]*(seam*threadlight)[:,None]
    # Rising water seen through long openings in the cloth, with
    # the second lining printed upside down.
    sea = -y if v["again"] and roll>.5 else y
    tilt = side*(.16+.23*np.sin(tide*.47))+.15*inner
    level = -.97+(.53*low+.18*np.cos(tide)+.25*roll)*f.knob["tide"]
    wave = sea-level-tilt
    foam = (abs(wave)<.096)|(abs(wave+.27)<.046)
    cut = (wave<0)&(np.cos(wave*13)<.52)
    power = np.where(near,1.,.08+.19*roll)*(.24+.76*go)
    silk += c["deep"]*(cut*power)[:,None]
    silk += c["jade"]*(foam*power*(.52+.43*roll))[:,None]
    # Kick lifts the hem, snare folds one shoulder diagonally down.
    lift = abs(y+1.08-min(1.2,beat*1.83)*(.79+.36*low)+inner*.16)
    silk += c["jade"]*((lift<.21)*max(0.,1-beat)*power)[:,None]
    shoulder = y+.24*side*(1-2*fold)-1.07+1.6*slap
    silk += c["silk"]*((abs(shoulder)<.29)*max(0.,1-slap)*power)[:,None]
    if roll>.02:
        sky = (wave>.22)&(np.cos(wave*7+inner*.75+tide*.62)>-.52)
        silk += c["silk"]*(sky*roll*np.where(near,.92,.13))[:,None]
    silk[reveal] = c["silk"]*(.56+.39*amplitude)
    silk[~near & (side!=hand)] *= .17
    rgb[i] = silk
    # A row of stitches remembers the last twelve turns of the cuff.
    # On the chorus the long lapels part to show the printed sky.
    for top, (j,u,front,outer,z,sgn) in enumerate(v["lapels"]):
        piece = np.clip(((u+1)*6).astype(int),0,11)
        dash = np.cos(37.7*u) < -.12
        hem = np.zeros((len(j),3),np.float32)
        hem += c["cotton"]*(dash*front*(outer==bool(top))*(.64+.31*go)*(1-.69*roll))[:,None]
        if top:
            embroidered = dash*front*v["stitches"][piece]
            hem += c["silk"]*(embroidered*(.68+.28*fold))[:,None]
            fold_at = abs(u*sgn if n//16%2 else u-.31*(2*fold-1))
            crease = abs(fold_at-min(1.,slap*1.5))<.26
            hem += c["silk"]*(crease*max(0.,1-slap)*go*(front|((z>0)&outer)))[:,None]
            sky = abs(u+.16*np.sin(tide)+outer*.11)<(.57+.17*h.level)
            hem += c["silk"]*(sky*roll*np.where(front,1.,.4*(z>0)*outer))[:,None]
        else:
            curve = np.cos(7*u-tide+1.5*outer)
            breaker = (curve>.40)&(front|((z>0)&outer))
            hem += c["jade"]*(breaker*(.22+.68*low)*(.3+.7*go))[:,None]
            smile = (abs(u)<.57+.26*h.level)&(outer==(abs(u)<.36))
            hem += c["paper"]*(smile*roll*front*(.58+.34*amplitude))[:,None]
            spread = abs(abs(u)-min(1.,beat*1.74))<.25
            hem += c["jade"]*(spread*go*max(0.,1-beat)*(front|(outer&(z>0))))[:,None]
        rgb[j] = hem
    # The crane leaves its cuff on a backbeat. The beak leads, and
    # two torn feathers fold together as it crosses the front collar.
    if slap<1. and go>.35:
        j,u,front,outer,_,_ = v["lapels"][1]
        lag = 2.6*slap-.98-hand*u
        wingtip = .15+.38*np.sin(np.pi*slap)**2
        feather = (abs(lag-np.where(outer,.08,wingtip))<.12)&front
        rgb[j[feather]] = c["paper"]*(.8-.24*slap)
    # The laughing eyes are cut out of two orange shoulder panels.
    j, top, front = v["trim"], v["crown"], v["near"]
    slit = abs(v["eye"]-.035*np.sin(tide))<.025+.085*amplitude
    face = front & top
    smile = front & (~top) & v["diag"]
    corners = c["silk"]*(face*roll*(~slit))[:,None]
    corners += c["paper"]*((face&slit&v["diag"])*roll*.9)[:,None]
    corners += c["jade"]*(smile*(.22*go+.56*roll))[:,None]
    peek = face & (v["cheek"]==hand) & v["diag"]
    corners += c["silk"]*(peek*amplitude*(1-roll))[:,None]
    rgb[j] = corners
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8))) if s.since>10 else s.light
    feather = .09+.23*np.sin(np.pi*min(1.,t))**2
    wing = abs(offset-np.where(inner,feather,-.5*feather))<.093
    neck = thread&(abs(offset)<.205)&(~inner)
    crane = main & (wing|neck)
    rgb[i[crane]] = c["paper"]*(.32+.74*amplitude)*s.hero_light
    rgb *= min(1.,.14+3.4*f.energy)
