# CSA Compressor v3 - Character-Scale-Aware document compression for OCR

Compresses a document image to fit a file-size limit **you** choose, while keeping the text
readable by OCR. The character height is estimated from the image (Otsu + connected
components); the page is scaled so its small letters stay between a 10 px floor and a
target T (default 11 px); the JPEG/WebP setting with the best SSIM on the text regions wins.

v3 = v2.1 without the Python API, without a built-in size limit, without the data generator,
plus one testing CLI that uses your own dataset.

## Layout

```
csa_cli.py        compression CLI            (--budget KB is required)
csa_test.py       testing CLI                (--data DIR and --budgets KB ... are required)
cscompress/       core library (estimate, codec, selector, metrics, pipeline, ocr, jobs, keys, _fast)
csatest/          testing steps: grid.py, analyze.py, fastcheck.py, dataset.py
native/           C++ (pybind11): SSIM, Levenshtein, letter-box mask, multithreaded
setup_native.py, build_native.bat/.sh, tests/test_native.py
setup.bat, run_tests.bat
```

## Compression CLI

```
python csa_cli.py invoice.png --budget 150
python csa_cli.py scans --budget 150 --out compressed -q
python csa_cli.py scans --budget 150 --ocr --gt gt --baseline --json report.json
```

| Option | Meaning |
| --- | --- |
| `-b, --budget KB` | file-size limit, **required** |
| `-m, --method` | `csa` (default), `ssim`, `fixed-jpeg`, `fixed-webp` |
| `-t, --target-height` | target small-letter height T (default 11 px; floor 10 px) |
| `--ocr --gt --baseline --lang --ocr-workers --stop-key` | background OCR, ground truth, OCR of the original |
| `--json FILE`, `--dry-run`, `-q`, `--no-native` | report, no files written, quiet, NumPy only |

OCR runs in background threads; Ctrl+F stops it (files kept, OCR results discarded).

## Testing CLI (your dataset)

Dataset layout (not generated, you provide it):

```
DATA/images/<id>.png     page images
DATA/gt/<id>.txt         ground-truth text
DATA/meta.csv            id, split (train|test), fields (JSON list of critical strings)
                         optional: type, x_height_px (enables the estimator accuracy figure)
```

```
python csa_test.py all       --data DATA --budgets 128 256 512 --out results
python csa_test.py grid      --data DATA --budgets 150 300 --workers 4     # OCR of every candidate (slow)
python csa_test.py analyze   --data DATA --out results                     # tables + figures
python csa_test.py fastcheck --data DATA --out results                     # fast CSA search vs full search
python csa_test.py all       --data DATA --budgets 200 --limit 10          # quick trial
```

Outputs in `results/`: `grid.csv`, `originals.csv`, `estimates.csv`, `tables.md`, `summary.json`,
`tuning.csv`, `method_results_test.csv`, `fast_validation.csv/.txt`, and `figures/`
(estimator, CER vs budget, CER by size group, T sensitivity, chosen scale, oracle vs SSIM, example crop).
T is tuned on the train split only; all numbers are reported on the test split. Size groups are
tertiles of the character size in your data (no fixed pixel limits).

## C++ module

`build_native.bat` (Windows, needs MSVC Build Tools) or `sh build_native.sh`; `python tests/test_native.py`
checks it against NumPy (must print ALL OK). Without it everything still works, slower.
`--no-native` (or `CSA_NO_NATIVE=1`) forces NumPy.
