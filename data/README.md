# Dataset preparation

The training functions read `fea` and `gnd` from each MAT file. `fea` is a finite, nonnegative image tensor in [0, 1], with samples in the last mode. `gnd` is a numeric label vector in the original sample order. Acquire images or the frozen processed files separately from their providers or the authors.

| MAT file | Tensor shape | Classes | Input preparation |
| --- | --- | ---: | --- |
| `Yale.mat` | 32×32×165 | 15 | Yale 32×32 preprocessed feature MAT, column-major reshape and divide by 255 |
| `ORL.mat` | 32×32×400 | 40 | AT&T/ORL PGM images, subject and image IDs in numeric order, grayscale LANCZOS resize |
| `GT.mat` | 48×48×3×750 | 50 | Georgia Tech folders, first 15 JPEGs per subject in filename order, RGB LANCZOS resize |
| `Faces94.mat` | 50×45×3×1440 | 72 | Essex Faces94, first 72 eligible subjects in sorted group/subject order, first 20 images per subject in numeric order, RGB LANCZOS resize |
| `COIL20.mat` | 32×32×1440 | 20 | Processed 1440×1024 feature MAT, already in [0, 1], reshaped in column-major order |
| `COIL100_first20.mat` | 32×32×3×1440 | 20 | Columbia COIL-100 objects 1–20, views 0–355° in 5° steps, MATLAB bicubic antialiased RGB resize |

## Prepare from local files

Run these commands in MATLAB from the repository root. Replace the example paths with local paths. If the MAT files already have the tensor shapes above, place them in `data/` and skip preprocessing.

    addpath('data', 'matlab/preprocessing');
    prepare('Yale', 'path/to/Yale_32x32.mat', 'data/Yale.mat');
    prepare('COIL20', 'path/to/COIL20_features.mat', 'data/COIL20.mat');
    prepare('ORL', 'path/to/att_faces', 'data/ORL.mat');
    prepare('GT', 'path/to/gt_db', 'data/GT.mat');
    prepare('Faces94', 'path/to/faces94', 'data/Faces94.mat');
    prepare_coil100('path/to/coil-100', 'data/COIL100_first20.mat');

For Yale and COIL20, the source MAT file must contain `fea` with one row per sample and 1024 columns, plus the labels in `gnd`. Use separate paths for input and output.

For ORL and GT, point to the parent directory of the subject folders. For Faces94, use the directory containing the group folders. For COIL100, use the directory containing the PNG files. COIL100 preprocessing requires Image Processing Toolbox.
