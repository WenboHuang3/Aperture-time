# CS445 Light Field Project — Steps 1–4 (Bedroom)

This package contains a Jupyter notebook that runs the main pipeline for:

- Step 1: Load the light field (9×9 sub-aperture images)
- Step 2: Baseline planar refocusing (shift-and-add)
- Step 3: Variable aperture simulation (circle / hexagon / heart)
- Step 4: Depth estimation via Depth-from-Focus (DfF)

## Folder layout

- `src/` : reusable functions
- `notebooks/CS445_Step1_4_Bedroom.ipynb` : main workflow
- `outputs/` : generated results

## How to run

1. Place `bedroom.zip` next to the package root (or under `data/`).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Jupyter from the package root and open the notebook:

```bash
jupyter lab
# open notebooks/CS445_Step1_4_Bedroom.ipynb
```

## Notes

- If refocusing appears reversed, flip `ALPHA_SIGN` in the notebook.
- Use `DOWNSAMPLE=2` or `4` to speed up sweeps while debugging.
