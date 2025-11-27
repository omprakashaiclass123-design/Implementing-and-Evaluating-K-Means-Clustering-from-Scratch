import numpy as np

def silhouette_score(X, labels):
    n = len(X)
    unique = np.unique(labels)
    sil = []
    for i in range(n):
        same = X[labels==labels[i]]
        other_clusters=[X[labels==u] for u in unique if u!=labels[i]]
        a=np.mean(np.linalg.norm(same - X[i], axis=1)) if len(same)>1 else 0
        b=min([np.mean(np.linalg.norm(c - X[i], axis=1)) for c in other_clusters]) if other_clusters else 0
        sil.append((b-a)/max(a,b) if max(a,b)>0 else 0)
    return np.mean(sil)
