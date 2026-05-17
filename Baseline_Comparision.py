import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_wine, load_digits

from dinknet_clean import evaluate, run


def reduce(X, n=32):
    X_s = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(n, X.shape[1] - 1), random_state=42)
    return X_s, pca.fit_transform(X_s)


def baseline_kmeans(X, y, k):
    X_s, _ = reduce(X)
    pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_s)
    return evaluate(y, pred)


def baseline_spectral(X, y, k):
    _, X_r = reduce(X)
    pred = SpectralClustering(n_clusters=k, affinity="nearest_neighbors",
                              n_neighbors=10, assign_labels="kmeans",
                              random_state=42).fit_predict(X_r)
    return evaluate(y, pred)


def baseline_gmm(X, y, k):
    _, X_r = reduce(X)
    gmm  = GaussianMixture(n_components=k, covariance_type="diag", random_state=42)
    pred = gmm.fit_predict(X_r)
    return evaluate(y, pred)


def print_table(results, title):
    cols = ["ACC", "NMI", "ARI", "F1"]
    print(f"\n{title}")
    print(f"{'Method':<22}" + "".join(f"{c:>9}" for c in cols))
    print("-" * 58)
    for method, res in results.items():
        row = f"{method:<22}" + "".join(f"{res[c]:>8.2f}%" for c in cols)
        print(row)


def compare(dataset_name, raw_data, k,
            pretrain_epochs=200, finetune_epochs=200,
            hidden=64, emb=128):

    X, y = raw_data.data, raw_data.target

    results = {
        "K-Means":   baseline_kmeans(X, y, k),
        "Spectral":  baseline_spectral(X, y, k),
        "GMM":       baseline_gmm(X, y, k),
        "Dink-Net":  run(dataset_name,
                         pretrain_epochs=pretrain_epochs,
                         finetune_epochs=finetune_epochs,
                         hidden=hidden, emb=emb),
    }

    print_table(results, f"=== {dataset_name.upper()} ===")
    return results


if __name__ == "__main__":
    compare("wine",   load_wine(),   k=3,  pretrain_epochs=300, finetune_epochs=200, hidden=64,  emb=128)
    compare("digits", load_digits(), k=10, pretrain_epochs=200, finetune_epochs=150, hidden=128, emb=256)