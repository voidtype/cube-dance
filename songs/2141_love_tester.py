"""A brass love tester. Four fingers squeeze on the kick and the voice clicks a row
of glass bulbs higher, blue through custard to coral. It always stops one shy.
The first jackpot lights a cherry that stays on as the meter drains and refills.
In the lull a single player tries again. Second time both players win together,
and the bulbs tumble down from the two cherries instead of climbing to them."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Topic - Maybe It's Love...", "artist": "yungpolar", "bpm": 124.0, "seconds": 313}
SWATCHES = {"cold": "#008dff", "milk": "#ffdc94", "warm": "#ff4934",
            "cherry": "#ff002b", "brass": "#e58216", "glint": "#fff6dc"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    i = np.flatnonzero(cube.posts)
    u = (y[i]+.83)*4.8
    posts = (i, np.clip(u.astype(int),0,7), np.abs(u%1-.5), x[i]>0, z[i]>0)
    j = np.flatnonzero(cube.rails & (y<0))
    k = np.flatnonzero(cube.rails & (y>0))
    d = np.where(np.abs(x)<np.abs(z),x,z)
    return dict(hero=Hero("voice",285,495), score=Score(), posts=posts,
                floor=(j,d[j],z[j]>.84,z[j]<-.84), roof=(k,d[k],z[k]>.84,z[k]<-.84),
                glass=[(np.flatnonzero(r<.82),r[r<.82]) for r in
                       (a.gaps[:,v]*2 for v in (3,7))],
                contacts=np.flatnonzero(cube.corners & (y<0) & (z>0)),
                diag=cube.diagonals, time=0., kick=9., clap=9., note=9., n=0,
                start=0, peak=1, low=0., pointer=1., hand=0, win=0)


def paint(rgb, i, colour, power):
    for channel in range(3):
        rgb[i,channel] += colour[channel]*power


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(kick=9.,clap=9.,note=9.,n=0,start=0,peak=1,low=0.,pointer=1.,win=0,
                  hero=Hero("voice",285,495))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["time"] += db
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+db
    st["clap"] = 0. if e.snap else st["clap"]+db
    st["note"] += db
    if s.drop:
        st.update(start=e.beats,win=s.drops,peak=7)
        if f.track and f.track.phrase:
            st["win"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2)
    if s.calm>6 and s.since>16:
        st["win"] = 0
    n = e.beats-st["start"]
    hand = n//8%2
    pair = st["win"]>=2
    win = st["win"]>0
    fan = np.clip((10-s.since)/2,0,1)
    drive = max(s.drive,fan)
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-db/.13))
    bass = st["low"]
    k,slap = st["kick"],st["clap"]
    grip = np.exp(-k/.36)
    if hand!=st["hand"]:
        st.update(hand=hand,peak=1)
    if h.note or (h.on and abs(h.pitch-st.get("pitch",.5))>.21 and st["note"]>.38):
        st.update(n=st["n"]+1,note=0.,pitch=h.pitch)
        st["peak"] = 2+int(2*h.pitch) if st["peak"]>=7 else min(7,st["peak"]+1+int(h.pitch>.53))
    if e.beat and n%8==7:
        st["peak"] = 0
    if e.beat and n%8 in (2,5):
        st["peak"] = max(st["peak"],n%8+1)
    mark = min(7.,max(st["peak"],1+2*bass*drive)+grip)
    st["pointer"] += (mark-st["pointer"])*(1-np.exp(-db/.19))
    voice = max(h.level,np.exp(-st["note"]/.35))
    bright = .45+.24*drive+.26*fan
    # The handle is fluted brass with four ivory knuckles rolling inwards.
    i,d,front,back = st["floor"]
    center = (.26 if hand else -.26)*(1-grip)
    fingers = (d-center)/(.205-.043*grip)
    bar = (np.abs(d-center)<.48-.1*grip)
    ribs = (np.abs(fingers)<2)&(np.abs(fingers%1-.5)<.30)
    paint(rgb,i,c["brass"],front*bar*bright*(.24+.21*grip))
    paint(rgb,i,c["milk"],front*ribs*(.41+.62*grip))
    # The bass draws the two leads from the grip to the back of the machine.
    lead = (~front & ~back)&(d>.46-.96*bass)&(np.abs(d*3.5%1-.5)<.35)
    paint(rgb,i,c["cold"],lead*drive*(.32+.53*bass))
    paint(rgb,i,c["brass"],back*(np.abs(d)<.48*grip)*drive*.68)
    i = st["contacts"]
    paint(rgb,i,c["brass"],(.18+.76*grip)*drive*(~st["diag"][i]))
    # Clap opens the scalloped canopy like a pair of wings.
    i,d,front,back = st["roof"]
    reach = np.abs(d) if n//16%2 else .84-np.abs(d)
    scallop = np.abs((d*3.55)%1-.5)<.29
    edge = np.abs(reach-min(1.2,slap*1.72))
    paint(rgb,i,c["milk"],(edge<.17)*max(0.,1-slap)*(.4+.6*drive)*(front|((~back)&scallop)))
    paint(rgb,i,c["warm"] if win else c["cold"],scallop*(np.abs(d)<.32+.43*bass)
          *(.23+.36*drive+.35*fan)*front)
    if win:
        paint(rgb,i,c["cherry"],(~front & ~back)*(d>.65-1.45*fan)*scallop*.84)
    # A red glass lens with a bright crescent inside and a narrow halo.
    for j,(i,r) in enumerate(st["glass"]):
        if not win or (not pair and j%2==0):
            continue
        size = (.38+.18*fan+.10*bass+.08*voice)
        q = r/size
        paint(rgb,i,c["cherry"],((q<.87)*(.95-.36*q)+(np.abs(q-1.08)<.078)*.72))
        paint(rgb,i,c["milk"],(q<.36)*st["diag"][i]*(.28+.51*voice))
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.21*voice)
    # Each new syllable replaces the top bulb with a big white reflection.
    i,row,off,right,front = st["posts"]
    own = right==hand
    j = 7-row if pair and n//16%2==0 else row
    high = np.where(own,st["pointer"],(1+5*bass+grip)*drive)
    if win:
        high = np.maximum(high,7*fan if s.since<2 else (n%4)*1.65)
    high = np.where(front,high,drive*(2+4*bass+grip))
    tip = np.abs(j-np.rint(high))<.5
    on = (j<=np.rint(high)) & (off<.274+.055*grip)
    power = on*np.where(front,bright,.47*drive*(~own)*(j%2==n//2%2))*np.where(own|win,1,.74)
    for key,part in (("cold",row<3),("milk",(row>=3)&(row<5)),("warm",row>=5)):
        paint(rgb,i,c[key],power*part*s.light*min(1.,.33+s.togo/11))
    dot = tip & own & front & (off<.46)
    paint(rgb,i,c["glint"],dot*(.52+.76*voice)*s.hero_light)
    rgb *= min(1.,.22+3*f.energy)
