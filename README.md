# TMANTR

MATLAB implementation of TMANTR for image clustering. It learns nonnegative tensor ring cores, neighborhood propagation weights, a task graph, and discrete cluster assignments.

## Requirements

- MATLAB R2024a
- Preprocessed image tensors in MAT format. See [Dataset preparation](data/README.md).
- Python with NumPy, SciPy, and Pillow for the optional dataset preparation scripts. Preparing COIL100 from PNG files uses MATLAB Image Processing Toolbox.

## Run

Open MATLAB at the repository root and add the experiment folder to the MATLAB path.

    addpath('matlab');

Run one seed on Yale.

    metrics = run_tmantr('Yale', 'data', 'results/yale', 1);

Run all six datasets with seeds 1 through 5.

    metrics = run_tmantr('all', 'data', 'results');

Each run saves predicted labels, iteration history, learned variables, and ACC, NMI, and ARI. Use the same output directory to reuse completed runs with matching data and settings. Dataset names and input requirements are listed in [Dataset preparation](data/README.md). Experiment settings are in configs/tmantr.json.
