import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from campusmind.data.synth import generate_requests, SECTORS
from campusmind.encoder import get_encoder
from campusmind.semisup import label_efficiency
reqs = generate_requests(2400)
X_txt = [r.text for r in reqs]; y = np.array([r.sector for r in reqs]); classes = list(SECTORS)
for kind in sys.argv[1:]:
    t = time.time(); enc = get_encoder(kind); X = enc.encode(X_txt); print(kind, X.shape, round(time.time()-t,1), "s")
    res = label_efficiency(X, y, classes)
    for m, d in res.items(): print(f"  {m:16s}", {k: round(v, 3) for k, v in d.items()})
