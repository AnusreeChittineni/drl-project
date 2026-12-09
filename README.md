# drl-project

- **`mrq_replication/`**: replication of MR.Q (Fujimoto et al., 2025). It has the pipeline, every run's results, and the comparison with the paper. Start with [`mrq_replication/README.md`](mrq_replication/README.md). To run the whole replication: `bash mrq_replication/run_all.sh`.
- **`MRQ-modified/`**: the MR.Q code these runs use. It is the authors' code with one change: `main.py` can checkpoint and resume DMC runs. `MRQ-modified/MRQ-OG/` keeps what the pipeline needs from the original release: the paper's per-seed results (`results/`), `requirements.txt`, and the authors' `LICENSE` and `README`.
- **`MSc.Q/`**: MR.Q adapted to molecule generation and reactions (ChEMBL/ZINC). See [`MSc.Q/README.md`](MSc.Q/README.md).
