#!/usr/bin/env python3
"""Tables from the files that wave_steer writes. an_steer.py WHAT ARGS
  arms     arms.tsv: gain per arm over the bodies
  signs    signs.tsv: hand-made brains on many plans
  kinesis  kinesis.tsv: stroke hangs on one signal, no steering
  drive    arms.tsv ...: what the stroke hangs on
  newborn  newborn.tsv
  ocean    ocean.tsv
  compass  compass.tsv
  paths    paths.tsv compass.tsv
  fields   paths.tsv compass.tsv
  flip     PREFIX ARM
  archive  (no arguments) stored pilot reports
  even     (no arguments) what stays of the light gain when the light turning weight is turned round
"""
import sys


def arms():
    import sys,csv
    from collections import OrderedDict,defaultdict
    import math
    f=sys.argv[1]; r=list(csv.DictReader(open(f),delimiter='\t'))
    g=[x for x in r if x['ingate']=='1'] if len(sys.argv)<3 else [x for x in r if x['ingate']=='0']
    arms=list(OrderedDict.fromkeys(x['arm'] for x in g))
    n=len({x['id'] for x in g}); print('bodies',n)
    print('arm              v      gain   se(bodies) real   shuf  align yaw  yawabs straight turn  bodies>0')
    for a in arms:
        y=[x for x in g if x['arm']==a]; k=lambda c:[float(x[c]) for x in y]
        m=lambda v:sum(v)/len(v)
        G=k('gain'); s=(sum((q-m(G))**2 for q in G)/max(1,len(G)-1)/len(G))**.5
        print(f"{a:16s} {m(k('v')):5.2f} {m(G):8.3f} {s:6.3f} {m(k('real')):8.2f} {m(k('shuf')):7.2f} {m(k('align')):6.2f} {m(k('yaw')):6.2f} {m(k('yawabs')):6.2f} {m(k('straight')):5.2f} {m(k('turn')):6.3f} {sum(q>0 for q in G)}")


def signs():
    import sys,csv
    r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
    want={'light+':1,'smooth+':1,'chem+':1,'light-':-1,'chem-':-1}
    for g in sorted({x['group'] for x in r}):
        for b in ('own','mirror','backfront','tailroot'):
            q=[x for x in r if x['group']==g and x['body']==b]
            if not q: continue
            ids={x['id']+x['nodes'] for x in q}
            s=f"{g:8s} {b:10s} n={len(ids):4d} "
            for br in ('light+','light-','smooth+','chem+','chem-','straight'):
                y=[x for x in q if x['brain']==br and float(x['v'])>0.1]
                if not y: continue
                G=[float(x['gain']) for x in y]; w=want.get(br,1)
                s+=f"| {br} {sum(G)/len(G):7.1f} right {sum(v*w>0 for v in G)}/{len(G)} "
            # lasting turn of a constant command: yaw(right) must be below yaw(left)
            R={x['id']+x['nodes']:x for x in q if x['brain']=='right'}; L={x['id']+x['nodes']:x for x in q if x['brain']=='left'}
            k=[i for i in R if i in L and float(R[i]['v'])>0.1]
            s+=f"| yaw right<left {sum(float(R[i]['yaw'])<float(L[i]['yaw']) for i in k)}/{len(k)}"
            y=[float(x['align']) for x in q if x['brain'] in('straight','light+') and float(x['v'])>0.1]
            s+=f" | align mean {sum(y)/max(1,len(y)):.2f} neg {sum(a<0 for a in y)}/{len(y)}"
            print(s)


def kinesis():
    import csv,sys,math
    from collections import defaultdict
    r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'));F=float
    b=defaultdict(dict)
    for x in r: b[(x['group'],x['id'],x['nodes'])][x['brain']]=x
    for k,q in b.items():
        if k[0]!='world': print(k[0],' '.join('%s %.2f(v%.1f)'%(n,F(x['gain']),F(x['v'])) for n,x in q.items()))
    W=[q for k,q in b.items() if k[0]=='world' and len(q)==8]
    print('world plans',len(W))
    for lo,hi in((0.05,1),(1,3),(3,99)):
        for n in ['light+','light-','smooth+','smooth-','light+weak','chem+','chem-','const']:
            s=[q[n] for q in W if lo<=F(q['const']['v'])<hi]
            if not s: continue
            g=[F(x['gain']) for x in s]; m=sum(g)/len(g); sd=math.sqrt(sum((a-m)**2 for a in g)/max(1,len(g)-1))
            print('const v %g-%g %-10s n %3d away %3d towards %3d mean %7.3f se %.3f median %7.3f | mean v %.2f'%(lo,hi,n,len(s),sum(a<-1e-4 for a in g),sum(a>1e-4 for a in g),m,sd/len(g)**.5,sorted(g)[len(g)//2],sum(F(x['v']) for x in s)/len(s)))
    al=[(F(q['light+']['align']),F(q['light+']['gain'])) for q in W if F(q['const']['v'])>.05]
    print('align<0:',sum(a<0 for a,_ in al),'their gains',[round(g,2) for a,g in al if a<0][:12]); print('towards with align>0:',[(round(a,2),round(g,2)) for a,g in al if a>0 and g>0][:20])


def drive():
    # an_drive.py OCEAN|ARMS files: what the stroke of the swimmers hangs on (weights of the drive row)
    import csv,sys
    F=float
    for p in sys.argv[1:]:
        r=[x for x in csv.DictReader(open(p),delimiter='\t') if x['arm']=='both']; n=len(r); L=C=B=0
        for x in r:
            # typical size of each input in the test: constant 1, hunger 0.5, light contrast 0.35, smell 0.5
            c=abs(F(x['w00'])+.5*F(x['w01'])); l=.35*(abs(F(x['w02']))+abs(F(x['w03']))); s=.5*abs(F(x['w05']))
            if max(c,l,s)<1e-3: continue
            if l>c and l>s: L+=1
            elif s>c: C+=1
            else: B+=1
        print(p.split('/')[-1],'bodies',n,'stroke mostly from light contrast',L,'from smell',C,'constant or hunger',B)


def newborn():
    import sys,csv,math
    from collections import Counter
    r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
    F=float
    for b in sorted({int(x['births']) for x in r}):
        y=[x for x in r if int(x['births'])==b]; n=len(y)
        def pn(v): p=sum(a>0 for a in v); m=sum(a<0 for a in v); return f"+{p} -{m} (share + {p/max(1,p+m):.3f}, se {0.5/max(1,p+m)**.5:.3f})"
        print('births',b,'lines',n)
        for c in ('tl','ts','tchem','tc','th'): print('   weight',c,pn([F(x[c]) for x in y]), 'mean |w| %.2f'%(sum(abs(F(x[c])) for x in y)/n))
        s=[(F(x['tl'])+F(x['ts'])) for x in y]; print('   light sum',pn(s)); 
        a=[(p,F(x['tchem'])) for p,x in zip(s,y) if p and F(x['tchem'])]; print('   light and chem same sign',sum(p*q>0 for p,q in a),'of',len(a))
        for c in('gain','gain_light','gain_chem'):
            v=[F(x[c]) for x in y if abs(F(x[c]))>5]; print('   test',c,'over 5 mm:',pn(v),'mean %.1f'%(sum(F(x[c]) for x in y)/n))


def ocean():
    import sys,csv,math
    r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
    def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))] if v else float('nan')
    for nm,sel in (('gate cohort',lambda x:x['gate']=='1'),('swims',lambda x:x['swims']=='1'),('nerve, not anchored',lambda x:x['anch']=='0')):
        y=[x for x in r if sel(x)]
        if not y: continue
        ids={x['id'] for x in y}
        F=lambda c:[float(x[c]) for x in y]
        print(f"{nm}: rows {len(y)} bodies {len(ids)}")
        for c in ('lr','smooth','chem'):
            a=[abs(v) for v in F(c)]
            print(f"   |{c}| 10% {q(a,.1):.4f} median {q(a,.5):.4f} 90% {q(a,.9):.4f} 99% {q(a,.99):.4f} max {max(a):.4f} zero {sum(v<1e-9 for v in a)/len(a):.2f} mean signed {sum(F(c))/len(y):.4f}")
        print(f"   mean light {q(F('meanlight'),.5):.3f} depth {q(F('depth'),.1):.2f}/{q(F('depth'),.5):.2f}/{q(F('depth'),.9):.2f} height {q(F('z'),.1):.3f}/{q(F('z'),.5):.3f}/{q(F('z'),.9):.3f} reserves {q(F('reserves'),.5):.2f} |rz| median {q([abs(v) for v in F('rz')],.5):.3f} 90% {q([abs(v) for v in F('rz')],.9):.3f} |fz| {q([abs(v) for v in F('fz')],.5):.3f} uz<0 {sum(v<0 for v in F('uz'))/len(y):.3f}")
        print(f"   turn cmd median |a1| {q([abs(v) for v in F('a1')],.5):.3f} mean {sum(F('a1'))/len(y):.3f} drive |a0| {q([abs(v) for v in F('a0')],.5):.3f} amp {q(F('amp'),.5):.3f} own speed mm/s median {1000*q(F('active'),.5):.2f} 90% {1000*q(F('active'),.9):.2f} current {1000*q([math.hypot(float(x['cu']),float(x['cv'])) for x in y],.5):.1f}")
        # does the light difference go with roll (up-down) ?
        a,b=F('rz'),F('lr'); ma,mb=sum(a)/len(a),sum(b)/len(b)
        sxy=sum((u-ma)*(v-mb) for u,v in zip(a,b)); sx=sum((u-ma)**2 for u in a); sy=sum((v-mb)**2 for v in b)
        print(f"   lr against rz: r {sxy/math.sqrt(max(sx*sy,1e-30)):.3f} slope {sxy/max(sx,1e-30):.3f}")


def compass():
    import sys,csv,math
    r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
    def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))] if v else float('nan')
    for nm,sel in (('swims',lambda x:x['swims']=='1'),('all nerve',lambda x:True)):
        y=[x for x in r if sel(x)]; 
        for c in 'lc':
            g=[math.hypot(float(x[c+'gx']),float(x[c+'gy'])) for x in y]; e=[float(x[c+'rms']) for x in y]
            print(nm,'light' if c=='l' else 'chem',len(y),'size of the horizontal signal: median %.4f 75%% %.4f 90%% %.4f'%(q(g,.5),q(g,.75),q(g,.9)),'misfit median %.4f'%q(e,.5),'share above 0.5 of the test: %.3f'%(sum(v>(0.25 if c=='l' else 0.4) for v in g)/max(1,len(g))))
        a=[(float(x['lgx'])*float(x['cgx'])+float(x['lgy'])*float(x['cgy']))/max(1e-12,math.hypot(float(x['lgx']),float(x['lgy']))*math.hypot(float(x['cgx']),float(x['cgy']))) for x in y if math.hypot(float(x['cgx']),float(x['cgy']))>.01 and math.hypot(float(x['lgx']),float(x['lgy']))>.01]
        if a: print('   cos between light and chem direction: mean %.3f se %.3f n %d'%(sum(a)/len(a),(sum((v-sum(a)/len(a))**2 for v in a)/len(a)/len(a))**.5,len(a)))


def paths():
    # an_paths.py PATHS COMPASS: families by turn row; where the strokes carry them, against the direction of more light, more dead food and of the neighbours.
    import sys,csv,math
    from collections import defaultdict
    r=list(csv.DictReader(open(sys.argv[1]),delimiter='\t')); c={x['id']:x for x in csv.DictReader(open(sys.argv[2]),delimiter='\t')} if len(sys.argv)>2 else {}
    F=float
    fam=defaultdict(list)
    for x in r:
        k=tuple(round(F(x['t%d'%i]),1) for i in (2,3,5,7,0))
        fam[k].append(x)
    def med(v): v=sorted(v); return v[len(v)//2]
    print('swimmers',len(r),'different turn rows (1 decimal)',len(fam))
    print('light smooth chem strain const | n cells nodes amp | in the sea: turn command, turns made in the time, own way mm, path mm, straightness | sum light weights, chem')
    for k,v in sorted(fam.items(),key=lambda q:-len(q[1]))[:int(sys.argv[3]) if len(sys.argv)>3 else 14]:
        own=[1000*math.hypot(F(x['ownx']),F(x['owny'])) for x in v]; p=[1000*F(x['path']) for x in v]; t=F(v[0]['ticks'])/32
        print(k,'|',len(v),len({x['cell'] for x in v}),med([F(x['nodes']) for x in v]),round(med([F(x['amp']) for x in v]),2),'|',round(sum(F(x['turn']) for x in v)/len(v)/t,2),round(sum((F(x['yaw'])-F(x['yawstill'])) for x in v)/len(v)/6.283,2),round(med(own),1),round(med(p),1))
    tot=len(r)
    def sgn(f): 
        n=sum(f(x)<-.05 for x in r); p=sum(f(x)>.05 for x in r); return p,n
    print('bodies with light weight (fast+smooth) +/-',sgn(lambda x:F(x['t2'])+F(x['t3'])),'chem',sgn(lambda x:F(x['t5'])))
    fs=[(sum(F(x['t2'])+F(x['t3']) for x in v)/len(v),sum(F(x['t5']) for x in v)/len(v)) for v in fam.values()]
    print('rows with light +/-',sum(a>.05 for a,b in fs),sum(a<-.05 for a,b in fs),'chem',sum(b>.05 for a,b in fs),sum(b<-.05 for a,b in fs))
    def cell_se(vals):
        d=defaultdict(list)
        for cell,v in vals: d[cell].append(v)
        n=len(vals); m=sum(v for _,v in vals)/n
        return m,(sum(sum(v-m for v in q)**2 for q in d.values()))**.5/n,n,len(d)
    for nm,gx,gy,src in (('light','lgx','lgy',c),('chem','cgx','cgy',c),('crowd','crowdx','crowdy',None)):
        cs=[];mm=[]
        for x in r:
            s=c.get(x['id']) if src is not None else x
            if not s: continue
            a,b=F(s[gx]),F(s[gy]); g=math.hypot(a,b); ox,oy=F(x['ownx']),F(x['owny']); o=math.hypot(ox,oy)
            if g<(0.02 if src is not None else 0.1) or o<1e-3: continue
            cs.append((x['cell'],(a*ox+b*oy)/g/o)); mm.append((x['cell'],1000*(a*ox+b*oy)/g))
        if len(cs)>3: print('%-6s cos of own way with the direction of more: %.3f (se %.3f, cells drawn) | %.2f mm (se %.2f) | n %d cells %d'%((nm,)+cell_se(cs)[:2]+cell_se(mm)[:2]+(len(cs),cell_se(cs)[3])))


def fields():
    # an_fields.py PATHS COMPASS: how the signals lie to each other where swimmers and all nerved bodies live
    import sys,csv,math
    from collections import defaultdict
    r={x['id']:x for x in csv.DictReader(open(sys.argv[1]),delimiter='\t')}; c=list(csv.DictReader(open(sys.argv[2]),delimiter='\t')); F=float
    def cse(v):
        d=defaultdict(list); n=len(v); m=sum(x for _,x in v)/n
        for k,x in v: d[k].append(x-m)
        return m,sum(sum(q)**2 for q in d.values())**.5/n,n,len(d)
    def q(v,p): v=sorted(v); return v[int(p*(len(v)-1))]
    for nm,Y in (('swimmers',[x for x in c if x['id'] in r]),('all with nerve',c)):
        L=[math.hypot(F(x['lgx']),F(x['lgy'])) for x in Y]; C=[math.hypot(F(x['cgx']),F(x['cgy'])) for x in Y]
        print(f"{nm} n {len(Y)}: light signal median {q(L,.5):.3f} 75% {q(L,.75):.3f} 90% {q(L,.9):.3f} | chem median {q(C,.5):.3f} 75% {q(C,.75):.3f} 90% {q(C,.9):.3f}  (test: 0.51 and 0.81)")
        v=[(x['cell'],(F(x['lgx'])*F(x['cgx'])+F(x['lgy'])*F(x['cgy']))/l/k) for x,l,k in zip(Y,L,C) if l>.02 and k>.02]
        if len(v)>5: print('   cos light/chem %.3f se %.3f n %d cells %d'%cse(v))
        for a,g in (('l',L),('c',C)):
            v=[]
            for x,l in zip(Y,g):
                p=r.get(x['id']); 
                if not p or l<.02 or int(p['nnear'])<1: continue
                h=math.hypot(F(p['crowdx']),F(p['crowdy']))
                if h>.05: v.append((x['cell'],(F(x[a+'gx'])*F(p['crowdx'])+F(x[a+'gy'])*F(p['crowdy']))/l/h))
            if len(v)>5: print('   cos',{'l':'light','c':'chem'}[a],'/neighbours %.3f se %.3f n %d cells %d'%cse(v))


def flip():
    # an_flip.py PREFIX ARM: ARM+A and ARM+B of the same world; per body, treated (turned round / towards) minus the other way; standard error by whole cells.
    import csv,sys
    from collections import defaultdict
    F=float
    def rd(p):
        return {x['id']:x for x in csv.DictReader(open(p),delimiter='\t')}
    def rep(pre,arm,sel=None,what=''):
        a,b=rd(f'{pre}_{arm}A.tsv'),rd(f'{pre}_{arm}B.tsv')
        ids=[i for i in a if i in b and a[i]['treated']!=b[i]['treated'] and (sel is None or sel(a[i]))]
        print(pre,arm,what,'bodies',len(ids),'cells',len({a[i]['cell'] for i in ids}))
        for k in ('fixed','ing','income','burnt','births','alive','path','net'):
            def val(x):
                if k=='income': return F(x['fixed'])+F(x['ing'])
                if k=='alive': return F(x['alive'])
                if k=='net': return (F(x['dx'])**2+F(x['dy'])**2)**.5
                return F(x[k])
            d=defaultdict(list); T=[];U=[]
            for i in ids:
                t,u=(a[i],b[i]) if a[i]['treated']=='1' else (b[i],a[i])
                T.append(val(t));U.append(val(u)); d[a[i]['cell']].append(T[-1]-U[-1])
            n=len(ids); m=sum(T)/n-sum(U)/n; se=sum(sum(x-m for x in v)**2 for v in d.values())**.5/n
            print('   %-7s treated %10.4f other %10.4f diff %9.4f se %.4f  (%.1f se, %.1f%%)'%(k,sum(T)/n,sum(U)/n,m,se,m/se if se else 0,100*m/(sum(U)/n) if sum(U) else 0))
    if True:
        rep(sys.argv[1],sys.argv[2])


def archive():
    # Sign of the gain in every world of the archive that swims at all (standard test of its time, top32), one number per world.
    import json,glob
    from math import comb
    R='/home/user/Evolution/'; rows=[]
    for f in sorted(glob.glob(R+'scratch/ckpts*/pilot_2*.json')+glob.glob(R+'verification/report/*/pilot_2*.json')+glob.glob(R+'scratch/wave2b2_fix/*/pilot_2*.json')):
        j=json.load(open(f)); t=j.get('top32') or {}
        c=j.get('b1_cadence4_top32') or {}; h=j.get('reset_heritable_top32') or {}
        if t: rows.append((f.replace(R,'').replace('verification/report/','report/'),t.get('v_ratio',0),1000*t.get('taxis_gain',0),1000*(c.get('taxis_gain') or 0),1000*(h.get('taxis_gain') or 0)))
    for thr in (0.2,1.0):
        y=[r for r in rows if r[1]>thr]
        print('v_ratio over',thr,'worlds',len(y))
        for r in sorted(y,key=lambda r:-r[1]): print('  %-58s v %5.2f gain %7.2f  cadence4 %7.2f  inherited brain %7.2f'%r)
        for i,n in ((2,'standard'),(3,'cadence4'),(4,'inherited')):
            neg=sum(r[i]<0 for r in y); pos=sum(r[i]>0 for r in y); m=neg+pos; k=max(neg,pos)
            print('  ',n,'away',neg,'towards',pos,'two-sided chance %.3f'%min(1,2*sum(comb(m,a) for a in range(k,m+1))/2**m))


def even():
    # The part of the light-only gain that stays when the light turning weight is turned round: (intact + flipped)/2, in every archived world.
    import json,glob
    from math import comb
    R='/home/user/Evolution/'
    out=[]
    for f in sorted(glob.glob(R+'scratch/ckpts*/pilot_2*.json')+glob.glob(R+'verification/report/*/pilot_2*.json')+glob.glob(R+'scratch/wave2b2_fix/*/pilot_2*.json')):
        j=json.load(open(f)); a=j.get('ablation_audit') or {}; v=(j.get('top32') or {}).get('v_ratio',0)
        try:
            g=lambda k,c:1000*a[k][c]['taxis_gain']
            out.append((v,f.replace(R,'').replace('/pilot_',' ')[-46:],(g('intact_eta0','light_only')+g('flip_light_turn_eta0','light_only'))/2,(g('intact_eta0','light_only')-g('flip_light_turn_eta0','light_only'))/2,(g('intact_eta0','chem_only')+g('flip_chem_turn_eta0','chem_only'))/2,(g('intact_eta0','chem_only')-g('flip_chem_turn_eta0','chem_only'))/2))
        except KeyError: pass
    out.sort(reverse=True)
    for r in out:
        if r[0]>0.2: print('v %5.2f %-46s light stays %6.2f turns %6.2f | smell stays %6.2f turns %6.2f'%r)
    def t(v,n):
        a=sum(x<-1e-3 for x in v); b=sum(x>1e-3 for x in v); m=a+b
        print(n,'away',a,'towards',b,'two-sided %.4f'%min(1,2*sum(comb(m,k) for k in range(max(a,b),m+1))/2**m) if m else '')
    for lo,hi in((1,99),(0.2,1),(0.2,99),(0.02,0.2)):
        y=[r for r in out if lo<=r[0]<hi]; print('v',lo,hi,len(y))
        for i,n in((2,'light stays'),(3,'light turns'),(4,'smell stays'),(5,'smell turns')): t([r[i] for r in y],'  '+n)


if __name__ == "__main__":
    what = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    if what not in ('arms', 'signs', 'kinesis', 'drive', 'newborn', 'ocean', 'compass', 'paths', 'fields', 'flip', 'archive', 'even'):
        sys.exit(__doc__)
    globals()[what]()
