# Counterfactual Prediction in Panel Data via Tailored Pretraining

[Quomodoc draft](https://lalten.org/quomodoc/docs/panelformer) · [Outcome distribution comparison](https://lalten.org/quomodoc/raw/panelformer#sec-outcome-ablation) · [Appendix D](https://lalten.org/quomodoc/raw/panelformer#sec-wombat) · [Scaling experiments](../experiments/wombat/README.md)

Edit [warm-start.qmd](warm-start.qmd). It contains all manuscript text, equations, figure inputs and plotting code. The numerical examples in Appendix C are for readers and do not execute during rendering.

Run `bash paper/render.sh` at the repository root. This produces `paper/warm-start.html`. The renderer used Quarto 2.0.53, Python with a Jupyter kernel, NumPy, Matplotlib, IBM Plex Sans, Node.js and the Debian KaTeX and fonts-katex packages. The script typesets math as HTML only. To use a specific kernel environment, set `QUARTO_PYTHON` to its Python executable and put its bin directory on PATH.

The published copy embeds the original version 0.1.0 source distribution. The renderer uses that file when available in `dist/` and otherwise links to the GitHub tag. [Publication metadata](publication.json) gives the source hash and the hash of the Quomodoc HTML, which stores tab preferences in memory for the sandboxed reader. The standalone renderer does not upload anything.

## Replication

The [replication guide](../experiments/README.md) maps the twelve figures and Table 1 to their programs, inputs and checks. The numerical inputs to the figures are embedded in the manuscript. Rendering does not train models, score panels or download the private datasets. The [full-grid comparison](../experiments/full-grid/README.md) uses the 25 validation studies and the 14 new test studies. The [Huber experiment](../experiments/huber/README.md) includes the two continuations and the earlier shock benchmark in Appendix E.
