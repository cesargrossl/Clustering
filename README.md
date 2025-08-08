# Projeto de Análise e Agrupamento de Dados

Este projeto processa automaticamente múltiplos datasets localizados na pasta `Dados/` (nomes no formato `dataset1.txt` a `dataset4.txt`) aplicando técnicas de **Clusterização** (K-Means, Agglomerativo e DBSCAN) e gerando resultados gráficos, arquivos de rótulos e um arquivo de conclusões.

## 📂 Estrutura do Projeto

```
.
├── Dados/
│   ├── dataset1.txt
│   ├── dataset2.txt
│   ├── dataset3.txt
│   └── dataset4.txt
├── Results/
│   ├── dataset1/
│   │   ├── kmeans_pca2.png
│   │   ├── agg_pca2.png
│   │   ├── dbscan_pca2.png
│   │   ├── kmeans_elbow.png
│   │   ├── kmeans_silhouette.png
│   │   ├── dbscan_knn.png
│   │   ├── kmeans_labels.csv
│   │   ├── agg_labels.csv
│   │   ├── dbscan_labels.csv
│   │   └── summary.json
│   ├── dataset2/
│   ├── dataset3/
│   ├── dataset4/
│   └── conclusions.md
└── main.py
```

## ⚙️ Funcionalidades

- **Leitura Automática** de arquivos `.txt` com separadores variáveis (espaço, vírgula ou ponto e vírgula).
- **Pré-processamento** com `StandardScaler`.
- **Redução de dimensionalidade** para 2 componentes principais com PCA.
- **Clusterização com:**
  - **K-Means** (número ótimo de clusters escolhido via Silhouette e gráfico do cotovelo).
  - **Agglomerative Clustering** (linkage = `ward`, usando mesmo k do K-Means).
  - **DBSCAN** (parâmetro `eps` escolhido automaticamente com base no gráfico k-distância).
- **Geração de gráficos**:
  - PCA 2D com clusters para cada algoritmo.
  - Elbow method para K-Means.
  - Curva de Silhouette para K-Means.
  - Gráfico k-distância para DBSCAN.
- **Exportação**:
  - Arquivos CSV com rótulos dos clusters.
  - Arquivo `summary.json` com parâmetros principais de cada dataset.
  - Arquivo `conclusions.md` consolidando resultados de todos os datasets.

## 📦 Dependências

Instale as dependências com:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## ▶️ Como Executar

1. Coloque os arquivos `dataset1.txt` a `dataset4.txt` dentro da pasta `Dados/`.
2. Execute o script:

```bash
python main.py
```

3. Os resultados serão salvos na pasta `Results/`, separados por dataset.

## 📊 Saída Esperada

Para cada dataset processado, serão gerados:

- **Gráficos PCA** para visualização dos clusters.
- **Gráficos de escolha de parâmetros** (`elbow`, `silhouette`, `kNN`).
- **Arquivos CSV** com rótulos de cluster para cada método.
- **Resumo JSON** (`summary.json`) com parâmetros usados.
- **Arquivo `conclusions.md`** consolidando os resultados de todos os datasets.

## 📄 Exemplo de conclusions.md

```markdown
# Conclusões dos Experimentos

## dataset1
- **K-Means**: k = 3
- **DBSCAN**: eps = 0.750, min_samples = 5, silhouette = 0.612

## dataset2
- **K-Means**: k = 4
- **DBSCAN**: eps = 0.820, min_samples = 5, silhouette = 0.587
```

---
