import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from kmeans_scratch import KMeansScratch
from silhouette import silhouette_score

X,_=make_blobs(n_samples=500,centers=5,n_features=2,random_state=42)

# Elbow
inertias=[]
Ks=range(2,10)
for k in Ks:
    km=KMeansScratch(k)
    km.fit(X)
    labels=km.labels_
    inertia=np.sum((X-km.centroids[labels])**2)
    inertias.append(inertia)

print("Inertias:", inertias)

# Silhouette
sils=[]
for k in Ks:
    km=KMeansScratch(k)
    km.fit(X)
    sils.append(silhouette_score(X, km.labels_))
print("Silhouettes:", sils)

# Final model
best_k = Ks[np.argmax(sils)]
km=KMeansScratch(best_k)
km.fit(X)
print("Best K:", best_k)
