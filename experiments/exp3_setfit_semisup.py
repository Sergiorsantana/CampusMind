import sys, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from campusmind.data.synth import generate_requests, SECTORS
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
torch.manual_seed(0); torch.set_num_threads(8)
reqs = generate_requests(2400); txt=np.array([r.text for r in reqs]); y=np.array([r.sector for r in reqs]); classes=list(SECTORS)
def split(f, s):
    rng=np.random.default_rng(s); perm=rng.permutation(len(y)); te,tr=perm[:720],perm[720:]
    lab=[rng.choice(tr[y[tr]==c]) for c in classes]; extra=max(0,int(f*len(tr))-len(lab))
    lab=np.r_[lab, rng.choice(np.setdiff1d(tr,lab),extra,replace=False)].astype(int)
    return lab, np.setdiff1d(tr,lab), te
def supcon_train(model, texts, labels, weights=None, epochs=4, bs=32, lr=2e-5, tau=0.1):
    opt=torch.optim.AdamW(model.parameters(), lr=lr); model.train()
    li={c:i for i,c in enumerate(sorted(set(labels)))}; Y=torch.tensor([li[c] for c in labels])
    W=torch.ones(len(texts)) if weights is None else torch.tensor(weights,dtype=torch.float)
    n=len(texts); rng=np.random.default_rng(0)
    for ep in range(epochs):
        perm=rng.permutation(n)
        for k in range(0,n,bs):
            b=perm[k:k+bs]
            if len(b)<4: continue
            feats=model.tokenize(list(texts[b])); feats={kk:v for kk,v in feats.items()}
            e=F.normalize(model(feats)["sentence_embedding"],dim=1)
            sim=e@e.T/tau; yb=Y[b]; wb=W[b]
            mask=(yb[:,None]==yb[None,:]).float(); eye=torch.eye(len(b)); mask=mask-eye
            logits=sim-1e9*eye
            logp=logits-torch.logsumexp(logits,dim=1,keepdim=True)
            pos=mask.sum(1); valid=pos>0
            if valid.sum()==0: continue
            loss=-((mask*logp).sum(1)[valid]/pos[valid]*wb[valid]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model
def enc(model,t): 
    with torch.no_grad(): return model.encode(list(t),normalize_embeddings=True,batch_size=128)
for f in (0.01,0.02,0.05):
    r_sup=[]; r_fit=[]; r_semi=[]
    for s in range(2):
        lab,unl,te=split(f,s)
        t0=time.time()
        m=SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",device="cpu")
        E=enc(m,txt); r_sup.append((LogisticRegression(C=4,max_iter=2000).fit(E[lab],y[lab]).predict(E[te])==y[te]).mean())
        m=supcon_train(m, txt[lab], y[lab], epochs=8)
        E=enc(m,txt); clf=LogisticRegression(C=4,max_iter=2000).fit(E[lab],y[lab])
        r_fit.append((clf.predict(E[te])==y[te]).mean())
        # semi: pseudo-label unlabeled where logreg & kNN agree and conf high
        P=clf.predict_proba(E[unl]); pl=clf.classes_[P.argmax(1)]; conf=P.max(1)
        knn=KNeighborsClassifier(n_neighbors=min(3,len(lab)),metric="cosine").fit(E[lab],y[lab]).predict(E[unl])
        ok=(pl==knn)&(conf>=np.quantile(conf,0.5))
        T=np.r_[txt[lab],txt[unl][ok]]; L=np.r_[y[lab],pl[ok]]; Wt=np.r_[np.ones(len(lab)),conf[ok]]
        m=supcon_train(m,T,L,Wt,epochs=2)
        E=enc(m,txt); clf=LogisticRegression(C=4,max_iter=2000).fit(np.r_[E[lab],E[unl][ok]],L)
        r_semi.append((clf.predict(E[te])==y[te]).mean())
        print(f, s, "pseudo", ok.sum(), "pseudo_acc", round((pl[ok]==y[unl][ok]).mean(),3), round(time.time()-t0,1),"s", flush=True)
    print(f"f={f} frozen {np.mean(r_sup):.3f} | fine-tune(setfit) {np.mean(r_fit):.3f} | +semi {np.mean(r_semi):.3f}", flush=True)
