# Paper

**Explainable artificial intelligence for multimodal sentiment analysis in revitalization project management**

- **Authors:** Serhii Dolhopolov, Yuliia Riabchun, Maksym Delembovskyi, Oleksandr Molodid
- **Journal:** *Radioelectronic and Computer Systems* (REKS), vol. 2025, no. 4
- **Article reference:** `reks.2025.4.07`
- **Link:** https://nti.khai.edu/ojs/index.php/reks/article/view/reks.2025.4.07/2946
- **Affiliations:**
  - Kyiv National University of Construction and Architecture (KNUCA)
  - Kyiv National University of Civil Engineering and Architecture

## Keywords

explainable AI · multimodal sentiment analysis · integrated gradients ·
attention mechanism · vision transformer · BERT · revitalization project
management

## Scope

This codebase accompanies a study on how explainable AI techniques help
interpret a multimodal (text + image) sentiment model applied to Ukrainian
news narratives about post-war revitalization projects (bridges, housing,
infrastructure). The paper's main contributions reflected here are:

1. A fusion architecture combining BERT (text) and ViT (image) via CLS-token
   concatenation.
2. Two complementary XAI methods — **Integrated Gradients** (LayerIG for text
   embeddings, IG on pixels for images) and **self-attention aggregation** —
   reported side-by-side against a manually authored **etalon** (reference)
   explanation.
3. A **fidelity evaluation** that measures the accuracy drop after removing
   the top-ranked 15 % of features for each XAI method. Higher drop is more
   faithful. See `plot_fidelity.py` for the reported bar chart.

## How to cite

Please use the machine-readable [`CITATION.cff`](../CITATION.cff) at the
repository root, or cite the paper directly via the URL above.
