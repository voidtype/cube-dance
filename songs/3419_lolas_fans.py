"""Lola's dancers in a crosswind. Eight copper and plum feather fans make a flower
on the proscenium. The string stabs flick them to new poses, open at the tips.
The kick sends a pleat back through the wings, the clap throws the dancers'
shadows onto the backcloth. In the break they fold into a single slow rosette.
At the first drop the skirts blow inside out, a cascade from the footlights to
the ceiling. The second splits the line into two mirror ballets kicking inwards.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lola's Theme (Tripolism Extended Remix)", "artist": "The Shapeshifters",
        "bpm": 124.0, "seconds": 436}
SWATCHES = {"plum": "#a410b7", "copper": "#ff560d", "silk": "#ff69ac", "bone": "#ffebc6"}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Each eighth of the flower has an inner and an outer row of feathers.
    angle = np.arctan2(y,x)*np.float32(4/np.pi)
    out = np.maximum(abs(x),abs(y))
    rings = []
    for side in (1,-1):
        i = np.flatnonzero(side*z > .76)
        rings.append((i,angle[i],x[i],y[i],out[i]>.92,cube.diagonals[i]))
    j = np.flatnonzero(abs(z)<=.76)
    return dict(score=Score(), hero=Hero("stab",410,1810), rings=rings,
                wings=(j,.5-.64*z[j],np.sign(x[j]),np.sign(y[j])),
                t=0., step=0, turn=0., pose=0., stab=9., clap=9., kick=9., bass=0.,
                start=0, act=0, leg=1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("stab",410,1810),t=0.,step=0,turn=0.,pose=0.,stab=9.,
                  clap=9.,kick=9.,bass=0.,start=0,act=0,leg=1)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, act=s.drops, turn=0.,pose=0.,step=0)
        if f.track and f.track.phrase:
            st["act"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-st["start"]
    act, swap, duet = n//32%4, n//8%2, n//16%2
    twin = st["act"]>0 and st["act"]%2==0
    storm = s.storm if st["act"] else 0.
    blow = min(1., max(0.,(10-s.since)/2))
    drive = max(s.drive,blow)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.kick:
        st["leg"] *= -1
    st["stab"] += dt
    if h.note or s.drop:
        st["step"] += 1
        st["stab"] = 0.
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.13))
    bass = st["bass"]
    k,clap = st["kick"],st["clap"]
    snap = np.exp(-st["stab"]/.38)
    flick = (0.,.39,-.22,.58,.15,-.37)[st["step"]%6]
    st["pose"] += (flick-st["pose"])*(1-np.exp(-dt/.075))
    st["t"] += dt
    st["turn"] += (1-2*duet)*dt*(.055+drive*(.11,.26,.075,.19)[act]+storm*.13)
    turn = st["turn"] + st["pose"]*(.45+.55*drive)
    breathe = np.sin(st["t"]*.83)
    fold = min(1.,max(0.,s.togo/8))
    # A kick catches the hems. Bass stretches the folded train behind each heel.
    j,d,x,y = st["wings"]
    lag = (1-d if swap else d) + .13*x*y*duet
    length = .105 + .25*bass
    heel = 1.56*k-lag
    silk = np.clip((length-abs(heel-.10))*14,0,1)*(k<1.24)
    bright = (x*y==st["leg"])
    ripple = np.abs(d*2.1+.4*x*y-turn-np.rint(d*2.1+.4*x*y-turn))
    train = (ripple < .068+.062*bass)*(.26+.28*bass)
    rgb[j] += c["plum"]*((train*(bright|bool(duet))+silk*.52)*drive)[:,None]
    rgb[j] += c["copper"]*(silk*bright*drive*.88)[:,None]
    if blow:
        crest = (d*2.3+s.since*(1.1 if twin else -.78)+.14*y)%1
        rgb[j] += c["silk"]*((crest<.29)*blow*.64)[:,None]
    # The snare casts a second, receding fan. Only the high feathers catch a hat.
    i,a,x,y,outer,lace = st["rings"][1]
    shift = a+turn+min(1.,clap)*(.74 if swap else -.74)
    shadow = np.abs(shift-np.rint(shift))
    slap = np.exp(-clap/.55)
    row = (x*y>0)==bool(swap)
    back = (shadow<.10+.12*slap)*(outer|lace)*row
    rgb[i] += c["plum"]*(back*drive*(.14+.52*slap+.28*storm))[:,None]
    rgb[i] += c["copper"]*((shadow<.105)*(~row)*slap*drive*.66)[:,None]
    rgb *= s.light*(.21+.79*fold)
    # Front ring. Alternate legs bend on the bass, then the outer feathers
    # keep travelling for a fraction of a beat as the inner ones stop.
    i,a,x,y,outer,lace = st["rings"][0]
    if (twin and storm>.5) or act==2:
        a = np.abs(a-2) if not swap else np.abs(a)
    sway = (.09+.16*bass)*np.sin(st["t"]*1.56+y*2)*drive
    # The middle four step out of line in the quiet passage.
    petals = 4 if s.calm>5 else (8,6,8,4)[act] if not blow else 8
    phase = a*(petals/8)-turn+sway+(.08+.15*snap)*outer
    if act==1:
        phase = phase + .34*np.sin(1.56*st["t"]+3*x)*drive
    elif act==3:
        phase = phase + .31*np.sign(x*y)*bass*drive
    if blow:
        phase += blow*.46*np.sin(3.14*s.since-(abs(x) if twin else y)*2.7)
    leg = np.rint(phase)
    odd = (leg.astype(int)&1)==swap
    off = abs(phase-leg)
    wide = .119+.022*breathe+.046*drive+.098*snap+.035*storm+.074*blow
    wide = wide + .082*odd*e.thump*drive-.042*(~odd)*drive - .042*lace
    feather = np.clip((wide-off)*35+.5,0,1)
    power = (.52+.18*drive+.19*h.level+.26*blow)*(.34+.66*fold)
    rgb[i] += np.where(odd[:,None],c["copper"],c["plum"])*(power*feather*s.light)[:,None]
    # A pale quill down the middle of every fan snaps out with the strings.
    seam = (off<.044+.064*snap)*(.36+.64*outer)
    accent = (.18+.78*snap+.25*h.level+.27*blow)*s.hero_light
    rgb[i] += c["bone"]*(seam*accent)[:,None]
    trim = (off>.34)&(off<.42)&(y>.7)&outer
    rgb[i] += c["silk"]*(trim*e.air*drive*s.light*.8)[:,None]
    rgb *= min(1.,3.6*f.energy)
