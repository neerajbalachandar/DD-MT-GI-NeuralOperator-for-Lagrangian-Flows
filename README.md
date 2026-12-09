## A Geometry-Informed, Multi-Task Neural Operator for Nonlocal Kernel Interactions in Lagrangian Flows

VortexGINO is a multi-task neural operator that reconstructs the Eulerian velocity field (and its gradient)
from Lagrangian vortex particles and evolves the particles stably inside a vortex-particle-method time
stepper. Training data are FLOWVPM simulations of leapfrogging and perturbed vortex rings. The architecture
builds on GINO (Geometry-Informed Neural Operator) by Z. Li et al.

Arxiv publication:

### Quick start

```bash
pip install -r requirements.txt
python scripts/build_vortex_dataset.py                          # FLOWVPM output -> processed_data/vortex_rings_v2
python scripts/train_vortex.py --config configs/vortex_gino_full.yaml
bash scripts/paper/run_revision.sh                              # evaluations, tables and figures of the paper
pytest tests
```

See [docs/REPOSITORY_GUIDE.md](docs/REPOSITORY_GUIDE.md) for the code layout and the full reproduction pipeline.
