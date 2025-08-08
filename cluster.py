# -*- coding: utf-8 -*-
"""
Processa TODOS os datasets em Dados/ (dataset1..dataset4) com:
- KMeans (k escolhido via silhouette em uma amostra + gráfico do cotovelo/elbow)
- Agglomerativo (Ward) usando o k escolhido
- DBSCAN (eps definido a partir de percentis da distância kNN)
Salva gráficos (PCA2D, elbow, silhouette, kNN, dendrograma) e arquivos CSV com rótulos e CENTROS.
Também escolhe a DECISÃO FINAL por dataset (algoritmo + nº clusters) com base na métrica de Silhouette.
Saída: Results/<nome_dataset>/
"""

import os, glob, pathlib, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# dendrograma (hierárquico / ward)
from scipy.cluster.hierarchy import linkage, dendrogram

# ------------------ Configuração ------------------
DATA_PATTERNS = ["Dados/dataset[1-4].txt", "Dados/dataset*.txt"]  # padrões para buscar os datasets
OUT_ROOT = "Results"   # pasta raiz de saída (com R maiúsculo)
RANDOM_STATE = 42
MAX_SIL_SAMPLES = 1500  # número máximo de amostras para cálculo de silhouette
K_MIN, K_MAX = 2, 8     # intervalo de k testado no KMeans
MAX_DENDRO_SAMPLES = 1000  # limite de amostras para desenhar dendrograma

os.makedirs(OUT_ROOT, exist_ok=True)

# ------------------ Utilidades ------------------
def _json_safe(v):
    """Converte tipos NumPy em tipos nativos/serializáveis para JSON."""
    try:
        import numpy as np
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.ndarray,)):
            return v.tolist()
    except Exception:
        pass
    return v

# Lê um dataset tentando diferentes separadores
def read_dataset(path):
    for sep in [r"\s+", ",", ";"]:
        try:
            df = pd.read_csv(path, header=None, sep=sep, engine="python")
            df = df.dropna(axis=1, how="all")  # remove colunas totalmente vazias
            df = df.apply(pd.to_numeric, errors="coerce").dropna()  # converte para numérico
            return df.values
        except Exception:
            pass
    raise ValueError(f"Falha ao ler {path}")

# Retorna índices de amostragem (subamostra) para cálculo de silhouette
def ensure_sample_idx(n, max_n=MAX_SIL_SAMPLES, seed=RANDOM_STATE):
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=max_n, replace=False)

# Plota gráfico de dispersão 2D (PCA)
def plot_2d(X2, labels, title, out_file):
    plt.figure()
    plt.scatter(X2[:,0], X2[:,1], s=10, c=labels)
    plt.title(title)
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.tight_layout(); plt.savefig(out_file, dpi=150); plt.close()

# Plota gráfico de linha genérico
def line_plot(xs, ys, title, xlabel, ylabel, out_file):
    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.tight_layout(); plt.savefig(out_file, dpi=150); plt.close()

# ------------------ Escolha de parâmetros ------------------
# Determina o melhor k para KMeans
def choose_k_kmeans(Xs, out_dir):
    inertias, sils, ks = [], [], []
    idx = ensure_sample_idx(len(Xs))
    X_sub = Xs[idx]
    best_k, best_sil = None, -1

    for k in range(K_MIN, min(K_MAX, len(Xs)-1)+1):
        km = MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=1024, random_state=RANDOM_STATE)
        labels_full = km.fit_predict(Xs)
        inertias.append(km.inertia_); ks.append(k)

        labels_sub = labels_full[idx]
        sil = silhouette_score(X_sub, labels_sub) if len(set(labels_sub)) > 1 else np.nan
        sils.append(sil)
        if not np.isnan(sil) and sil > best_sil:
            best_sil, best_k = sil, k

    # Plota gráfico do cotovelo (inércia) e silhouette
    line_plot(ks, inertias, "KMeans - Cotovelo (Inércia)", "k", "Inércia", os.path.join(out_dir, "kmeans_elbow.png"))
    line_plot(ks, sils, "KMeans - Silhouette vs k (amostra)", "k", "Silhouette", os.path.join(out_dir, "kmeans_silhouette.png"))
    return best_k

# Define parâmetros e executa DBSCAN automaticamente
def auto_dbscan(Xs, out_dir):
    idx = ensure_sample_idx(len(Xs))
    X_sub = Xs[idx]
    min_samples = 5
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X_sub)
    dists, _ = nn.kneighbors(X_sub)
    kth = np.sort(dists[:, -1])
    candidates = [float(np.percentile(kth, p)) for p in (85, 90, 95)]

    best = {"eps": None, "labels": None, "silhouette": -1.0, "min_samples": min_samples}
    for eps in sorted(set(candidates)):
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_sub)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters >= 2:
            sil = silhouette_score(X_sub, labels)
            if sil > best["silhouette"]:
                best.update({"eps": eps, "labels": labels, "silhouette": sil})

    # Plota gráfico kNN distance
    line_plot(range(len(kth)), kth, f"Distância kNN (k={min_samples})", "pontos ordenados", "k-distância", os.path.join(out_dir, "dbscan_knn.png"))
    if best["eps"] is not None:
        best["labels_full"] = DBSCAN(eps=best["eps"], min_samples=min_samples).fit_predict(Xs).tolist()
    return best

# ------------------ Pipeline por dataset ------------------
def process_one(path):
    name = pathlib.Path(path).stem
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)

    # --- Lê dados e padroniza (mantendo scaler para reverter centros) ---
    X = read_dataset(path)                # matriz original
    scaler = StandardScaler().fit(X)      # ajusta scaler na escala original
    Xs = scaler.transform(X)              # dados padronizados
    X2 = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xs)  # PCA para visualização

    # --- KMeans (com k escolhido automaticamente) ---
    k_best = choose_k_kmeans(Xs, out_dir)
    km = MiniBatchKMeans(n_clusters=k_best, n_init=20, batch_size=1024, random_state=RANDOM_STATE).fit(Xs)
    plot_2d(X2, km.labels_, f"{name} - KMeans (k={k_best})", os.path.join(out_dir, "kmeans_pca2.png"))
    pd.DataFrame({"cluster": km.labels_}).to_csv(os.path.join(out_dir, "kmeans_labels.csv"), index=False)
    # Silhouette do K-Means
    km_sil = silhouette_score(Xs, km.labels_) if len(set(km.labels_)) > 1 else float("nan")
    # CENTROS do K-Means na escala original
    centers_scaled = km.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    pd.DataFrame(centers_original).to_csv(os.path.join(out_dir, "kmeans_centers.csv"), index=False)

    # --- Agglomerativo (Ward) usando mesmo k ---
    agg = AgglomerativeClustering(n_clusters=k_best, linkage="ward").fit(Xs)
    plot_2d(X2, agg.labels_, f"{name} - Agglomerativo Ward (k={k_best})", os.path.join(out_dir, "agg_pca2.png"))
    pd.DataFrame({"cluster": agg.labels_}).to_csv(os.path.join(out_dir, "agg_labels.csv"), index=False)
    # Silhouette do Agglomerativo
    agg_sil = silhouette_score(Xs, agg.labels_) if len(set(agg.labels_)) > 1 else float("nan")
    # "CENTROS" do Agglomerativo = centróides por cluster na escala original
    agg_df = pd.DataFrame(X)  # X original
    agg_df["cluster"] = agg.labels_
    agg_centers = agg_df.groupby("cluster").mean().sort_index()
    agg_centers.to_csv(os.path.join(out_dir, "agg_centers.csv"), index=True)

    # --- Dendrograma (Ward) para justificar o hierárquico ---
    try:
        n_for_dendro = min(len(Xs), MAX_DENDRO_SAMPLES)
        Z = linkage(Xs[:n_for_dendro], method="ward")
        plt.figure(figsize=(8, 5))
        dendrogram(Z, truncate_mode="lastp", p=12, show_leaf_counts=True)
        plt.title(f"{name} - Dendrograma (Ward, truncado)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "agg_dendrogram.png"), dpi=150)
        plt.close()
    except Exception:
        # se algo falhar (memória/tamanho), só seguimos
        pass

    # --- DBSCAN com eps automático ---
    db = auto_dbscan(Xs, out_dir)
    db_sil = float(db.get("silhouette")) if db.get("silhouette") is not None else float("nan")
    db_n_clusters = None
    if db.get("labels_full") is not None:
        labs_full = np.array(db["labels_full"])
        plot_2d(X2, labs_full, f"{name} - DBSCAN (eps={db['eps']:.3f})", os.path.join(out_dir, "dbscan_pca2.png"))
        pd.DataFrame({"cluster": labs_full}).to_csv(os.path.join(out_dir, "dbscan_labels.csv"), index=False)
        # nº de clusters do DBSCAN (desconsiderando ruído -1)
        db_n_clusters = int(len(set(labs_full)) - (1 if -1 in labs_full else 0))
        # "CENTROS" do DBSCAN = centróides por cluster na escala original (ignora ruído)
        db_df = pd.DataFrame(X)  # X original
        db_df["cluster"] = labs_full
        db_centers = db_df[db_df["cluster"] != -1].groupby("cluster").mean().sort_index()
        if len(db_centers) > 0:
            db_centers.to_csv(os.path.join(out_dir, "dbscan_centers.csv"), index=True)

    # --- Decisão final (algoritmo + nº de clusters) via Silhouette ---
    candidates = []
    candidates.append(("kmeans", int(k_best), km_sil))
    candidates.append(("agglomerative_ward", int(k_best), agg_sil))
    if db_n_clusters is not None and db_n_clusters >= 2:
        candidates.append(("dbscan", db_n_clusters, db_sil))

    # escolhe maior silhouette válida
    def _score(c):
        algo, k_or_n, sil = c
        return -np.inf if np.isnan(sil) else sil

    best_algo, best_k_or_n, best_sil = max(candidates, key=_score)
    final_decision = {
        "algorithm": best_algo,
        "clusters": int(best_k_or_n),
        "silhouette": float(best_sil) if not np.isnan(best_sil) else None
    }

    # --- Salva resumo completo em JSON ---
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        summary = {
            "kmeans": {
                "k": int(k_best),
                "silhouette": _json_safe(km_sil)
            },
            "agglomerative_ward": {
                "k": int(k_best),
                "silhouette": _json_safe(agg_sil)
            },
            "dbscan": {
                "eps": _json_safe(db.get("eps")),
                "min_samples": _json_safe(db.get("min_samples")),
                "n_clusters": _json_safe(db_n_clusters),
                "silhouette": _json_safe(db_sil)
            },
            "final_decision": final_decision
        }
        json.dump(summary, f, indent=2)

# ------------------ Conclusões (gera conclusions.md) ------------------
def write_conclusions(out_root=OUT_ROOT):
    """
    Lê os summary.json de cada subpasta em Results/ e gera um arquivo
    Results/conclusions.md resumindo parâmetros, métricas e a decisão final.
    """
    root = pathlib.Path(out_root)
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if not dirs:
        print("Nenhuma subpasta encontrada em Results/ para gerar o conclusions.md.")
        return

    def _fmt(v):
        if v is None:
            return "—"
        try:
            fv = float(v)
            return f"{fv:.3f}"
        except Exception:
            return str(v)

    lines = ["# Conclusões dos Experimentos\n"]
    for ds in dirs:
        summary_path = ds / "summary.json"
        if not summary_path.exists():
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            s = json.load(f)

        # lê blocos com fallback
        kmeans = s.get("kmeans", {}) or {}
        aggw  = s.get("agglomerative_ward", {}) or {}
        db    = s.get("dbscan", {}) or {}
        final = s.get("final_decision", {}) or {}

        lines.append(f"## {ds.name}\n")
        lines.append(f"- **K-Means**: k = {kmeans.get('k')}, silhouette = {_fmt(kmeans.get('silhouette'))}")
        lines.append(f"- **Agglomerativo (Ward)**: k = {aggw.get('k')}, silhouette = {_fmt(aggw.get('silhouette'))}")
        lines.append(f"- **DBSCAN**: eps = {_fmt(db.get('eps'))}, min_samples = {_fmt(db.get('min_samples'))}, "
                     f"n_clusters = {_fmt(db.get('n_clusters'))}, silhouette = {_fmt(db.get('silhouette'))}")
        lines.append(f"- **Decisão Final**: algoritmo = {final.get('algorithm')}, clusters = {final.get('clusters')}, "
                     f"silhouette = {_fmt(final.get('silhouette'))}\n")

    out_path = root / "conclusions.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Conclusions gerado em: {out_path}")

# ------------------ Função principal ------------------
def main():
    paths = []
    for pat in DATA_PATTERNS:
        paths.extend(glob.glob(pat))
    paths = sorted(set(paths))
    if not paths:
        print("Nenhum dataset encontrado. Coloque arquivos como Dados/dataset1.txt ... dataset4.txt")
        return

    print("Encontrados:", paths)
    for p in paths:
        print("Processando:", p)
        process_one(p)
        print(" -> ok")

    # Gera o conclusions.md ao final
    write_conclusions(OUT_ROOT)

if __name__ == "__main__":
    main()
