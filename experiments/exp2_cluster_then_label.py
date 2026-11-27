import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from campusmind.data.synth import generate_requests, SECTORS
from campusmind.encoder import get_encoder, TfidfEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
reqs = generate_requests(2400); txt=[r.text for r in reqs]; y=np.array([r.sector for r in reqs]); classes=list(SECTORS)
Xp = get_encoder("pretrained").encode(txt); Xt = TfidfEncoder().fit(txt).encode(txt)
Xc = np.hstack([Xp, Xt]) / np.sqrt(2)
def split(f, s):
    rng=np.random.default_rng(s); perm=rng.permutation(len(y)); te,tr=perm[:720],perm[720:]
    lab=[rng.choice(tr[y[tr]==c]) for c in classes]; extra=max(0,int(f*len(tr))-len(lab))
    lab=np.r_[lab, rng.choice(np.setdiff1d(tr,lab),extra,replace=False)].astype(int)
    return lab, np.setdiff1d(tr,lab), te
def sup(X,lab,unl,te): return LogisticRegression(C=4,max_iter=2000).fit(X[lab],y[lab]).predict(X[te])
def cluster_label(X,lab,unl,te,k=60):
    # cluster assumption: clusters on all train points, label cluster by its labeled members (or nearest labeled centroid)
    tr=np.r_[lab,unl]; km=KMeans(k,n_init=4,random_state=0).fit(X[tr]); cl=dict(zip(tr,km.labels_))
    lab_cl={}
    for i in lab: lab_cl.setdefault(cl[i],[]).append(y[i])
    # clusters without labels: label by nearest labeled point's label
    from sklearn.neighbors import NearestNeighbors
    nn=NearestNeighbors(n_neighbors=1).fit(X[lab])
    pseudo={}
    for c in range(k):
        if c in lab_cl: vals,cnt=np.unique(lab_cl[c],return_counts=True); pseudo[c]=vals[cnt.argmax()]
        else:
            _,j=nn.kneighbors(km.cluster_centers_[c:c+1]); pseudo[c]=y[lab[j[0,0]]]
    Y=np.array([y[i] if i in set(lab) else pseudo[cl[i]] for i in tr])
    return LogisticRegression(C=4,max_iter=2000).fit(X[tr],Y).predict(X[te])
for name,X in (("pre",Xp),("tfidf",Xt),("concat",Xc)):
    for f in (0.01,0.02,0.05,0.1):
        a=[];b=[]
        for s in range(3):
            lab,unl,te=split(f,s); a.append((sup(X,lab,unl,te)==y[te]).mean()); b.append((cluster_label(X,lab,unl,te)==y[te]).mean())
        print(name,f,"sup",round(np.mean(a),3),"cluster",round(np.mean(b),3))
