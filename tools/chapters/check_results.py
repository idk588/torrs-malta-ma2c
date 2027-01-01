# Independent recalculation of the printed tables in RESULTS.docx from raw trip and summary files.
# Shares no code with thesis_stats.py. Run from the project root: python tools/chapters/check_results.py
import csv, glob, math, os, re, zipfile, xml.etree.ElementTree as ET
from statistics import mean, stdev
from scipy.stats import t as T, wilcoxon
SEEDS=[10000*k for k in range(1,11)]
def trips(path):
    by={}
    for r in csv.DictReader(open(path)):
        by.setdefault(int(r['episode']) if 'episode' in r else 0,[]).append((float(r['duration_sec']),float(r['wait_sec']),float(r['arrival_sec'])))
    return by
def summ(path):
    n=c=0; run=delta=0
    for _,e in ET.iterparse(path):
        if e.tag=='step':
            h,r=int(e.get('halting')),int(e.get('running')); n+=1; c+=(h>0.1*r) if r else 0
    return c*5/60
def m(v): return mean(x[0] for x in v),mean(x[1] for x in v),100*sum(x[2]>=0 for x in v)/len(v)
B='Malta/signal_route/'
D={'TORRS (MA2C)':'eva_data/','TORRS, routing off':'ablation_data/routing_off/','Fixed-time':'baseline_data/fixed_static/','Actuated':'baseline_data/actuated_static/','Fixed-time + rerouting':'baseline_data/fixed_rerouting/','Actuated + rerouting':'baseline_data/actuated_rerouting/','Greedy':'greedy_data/'}
V={}
for n,d in D.items():
    by=trips(B+d+'Malta_signal_route_trip.csv'); ks=sorted(by)
    assert len(ks)==10,(n,ks)
    V[n]=[m(by[k])+(summ(B+d+'summary_%d.xml'%s),) for k,s in zip(ks,SEEDS)]
V['Fixed-time, faster route']=[]
for s in SEEDS:
    p='results/rq3/raw/static_shortest/c1.00/%d/'%s
    rows=list(csv.DictReader(open(p+'trip.csv'))); k=rows[0].keys()
    V['Fixed-time, faster route'].append(m([(float(r['duration_sec']),float(r['wait_sec']),float(r['arrival_sec'] or -1)) for r in rows])+(summ(p+'summary_%d.xml'%s),))
def tables(p):
    x=zipfile.ZipFile(p).read('word/document.xml').decode()
    return [[[''.join(re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>',c)).replace('\u2212','-').strip('\u00a0 ') for c in re.findall(r'<w:tc>.*?</w:tc>',r,flags=re.S)] for r in re.findall(r'<w:tr>.*?</w:tr>',t,flags=re.S)] for t in re.findall(r'<w:tbl>.*?</w:tbl>',x,flags=re.S)]
t1,t2,tk,t3,t4=tables('RESULTS.docx'); bad=0; n=0
def chk(what,printed,val,d=1):
    global bad,n; n+=1
    if abs(float(printed)-val)>0.5*10**-d+1e-6: bad+=1; print('MISMATCH',what,printed,val)
for r in t1[1:]:
    v=V[r[0]]
    for col,i in ((1,0),(2,1),(3,2),(6,3)): chk((r[0],t1[0][col]),r[col],mean(x[i] for x in v))
base=[r[0] for r in t2[1:] if '†' not in r[0]]
def tests(a,b):
    d=[x[0]-y[0] for x,y in zip(V[a],V[b])]; se=stdev(d)/math.sqrt(10); q=T.ppf(.975,9)
    return mean(d),mean(d)-q*se,mean(d)+q*se,sum(x<0 for x in d),2*T.sf(abs(mean(d)/se),9),wilcoxon(d).pvalue
R={b:tests('TORRS (MA2C)',b) for b in base+['TORRS, routing off']}
def h(ps):
    o=sorted(ps,key=ps.get); run=0; out={}
    for i,k in enumerate(o): run=max(run,(len(o)-i)*ps[k]); out[k]=min(1,run)
    return out
HT,HW=h({b:R[b][4] for b in base}),h({b:R[b][5] for b in base})
for r in t2[1:]:
    b=r[0].replace(' †',''); q=R[b]; lo,hi=r[2].split(' to ')
    chk((b,'diff'),r[1],q[0]); chk((b,'lo'),lo,q[1]); chk((b,'hi'),hi,q[2]); assert int(r[3].split()[0])==q[3]
    for c,pp in ((4,HT.get(b,q[4])),(5,HW.get(b,q[5]))):
        if r[c].startswith(('<','&lt;')): n+=1; assert pp<0.001
        else: chk((b,'p',c),r[c],pp,3)
# Table 3: RQ1 controllers at peak-season demand, from the raw trip files
PK={'TORRS (MA2C)':'ma2c','TORRS, routing off':'routing_off','Fixed-time':'fixed_static','Actuated':'actuated_static','Fixed-time + rerouting':'fixed_rerouting','Actuated + rerouting':'actuated_rerouting','Greedy':'greedy','Fixed-time, faster route':'static_shortest'}
def mk(a,s):
    with open('results/peak/raw/f1.10/%s/%d/trip.csv'%(a,s)) as fh: v=[float(r['duration_sec']) for r in csv.DictReader(fh)]
    return (sum(v)/len(v),)
V={k:[mk(a,s) for s in SEEDS] for k,a in PK.items()}
R={b:tests('TORRS (MA2C)',b) for b in base+['TORRS, routing off']}
HT,HW=h({b:R[b][4] for b in base}),h({b:R[b][5] for b in base})
assert len(tk)==9 and len(base)==6
chk(('peak','TORRS'),tk[1][1],mean(x[0] for x in V[tk[1][0]]))
for r in tk[2:]:
    b=r[0].replace(' †',''); q=R[b]; lo,hi=r[3].split(' to ')
    chk((b,'peak mean'),r[1],mean(x[0] for x in V[b])); chk((b,'diff'),r[2],q[0]); chk((b,'lo'),lo,q[1]); chk((b,'hi'),hi,q[2]); assert int(r[4].split()[0])==q[3]
    for c,pp in ((5,HT.get(b,q[4])),(6,HW.get(b,q[5]))):
        if r[c].startswith(('<','&lt;')): n+=1; assert pp<0.001
        else: chk((b,'p',c),r[c],pp,3)
LV=''
for r in t3[1:]:
    LV=r[0].split()[0] if r[0] else LV; a=r[1].lower()
    p=[x for x in glob.glob('Malta/runs/%s_base/eva_data/**/Malta_signal_route_trip.csv'%a,recursive=True) if LV in x.replace('\\','/')]
    assert len(p)==1,(LV,a,p); by=trips(p[0]); ks=sorted(by); assert len(ks)==10
    v=[m(by[k])+(summ(os.path.dirname(p[0])+'/summary_%d.xml'%s),) for k,s in zip(ks,SEEDS)]
    for col,i in ((2,0),(3,1),(4,2),(6,3)): chk((LV,a,t3[0][col]),r[col],mean(x[i] for x in v))
# Table 5: RQ3 change against 0% in the same arm, from every raw trip file
from concurrent.futures import ThreadPoolExecutor
A3=['torrs','sumo_corridor','sumo_all']; S3=[10000*k for k in range(1,31)]
def mt(k):
    with open('results/rq3/raw/%s/c%.2f/%d/trip.csv'%k) as fh:
        next(fh); v=[float(l.split(',')[3]) for l in fh]
    return k,sum(v)/len(v)
with ThreadPoolExecutor(12) as ex: M=dict(ex.map(mt,[(a,p/10,s) for a in A3 for p in range(11) for s in S3]))
assert len(M)==990 and len(t4)==11
for j,a in enumerate(A3):
    dd={p:[M[a,p/10,s]-M[a,0.0,s] for s in S3] for p in range(1,11)}
    pt={p:2*T.sf(abs(mean(v)/(stdev(v)/math.sqrt(30))),29) for p,v in dd.items()}; pw={p:wilcoxon(v).pvalue for p,v in dd.items()}
    HT3,HW3=h(pt),h(pw)
    for p in range(1,11):
        r=t4[p]; assert r[0]=='%d%%'%(10*p),r
        chk((a,p,'change'),r[1+2*j],mean(dd[p]))
        for x,q in zip(r[2+2*j].split(' / '),(HT3[p],HW3[p])):
            if x.startswith(('<','&lt;')): n+=1; assert q<0.001
            else: chk((a,p,'p'),x,q,3)
print(n,'values checked,',bad,'mismatches')
