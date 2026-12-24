# SubD: Discovering Subsequence Dependency Rules for Time Series Data

## Setup

### Prerequisites

- Python 3.9 or higher
- pip

### Installation

```bash
cd <project_directory>
python -m venv subd_env

# Windows
subd_env\Scripts\activate

# macOS / Linux
source subd_env/bin/activate

pip install -r requirements.txt
```

### Notes

- Motiflets is bundled under `motiflets-main/` (no separate install).
- Run scripts from this project root so that `data/` and `results/` resolve correctly.


## File Structure

- `rule_discovery.py`: rule mining, including motif discovery, matching, and SubD discovery
- `rule_apply.py`: apply mined rules on a target series
- `utils.py`: shared helpers (alignment error, I/O, regression)
- `motiflets-main/`: Motiflets source
- `expr/imputation.py`: implementation of downstream imputation
- `expr/detection.py`: implementation of downstream anomaly detection
- `expr/classification.py`: implementation of downstream classification
- `data/`: input datasets
- `results/`: directory for storing mining results
- `Appendix.pdf`: appendix of the paper, including the proofs of Propositions 3.2, 3.3, 4.3, 4.4, 5.1, 5.2, 5.4, 5.5, 6.3, and 6.4
- `requirements.txt`: Python dependencies






## Script Running

### Rule mining (`rule_discovery.py`)

<!-- Mine SubD rules for one dataset. The default worker count is 4. -->

```python
from rule_discovery import mine_rules
mine_rules("GPS")
```

### Imputation (`expr/imputation.py`)

<!-- Input a complete source dataset name and an existing missing CSV. If rules are absent, mining runs first; then scheme-2 filling is applied. -->

```python
from expr.imputation import run
run("glucose_T1", "glucose_T1_missing")
```

### Anomaly detection (`expr/detection.py`)

```python
from expr.detection import run
run("wave")
```

### Classification (`expr/classification.py`)

```python
from expr.classification import run
run("Trace")
```



## Datasets

- **glucose_T1**: [UC_HT_T1DM](https://github.com/fisiologiacuantitativauc/UC_HT_T1DM)
- **exchange_rate**: [multivariate-time-series-data](https://github.com/laiguokun/multivariate-time-series-data)
- **GPS**: [CDI25](https://github.com/CDI25/CDI25)
- **Motion**: [mems-calib](https://github.com/dusan-nemec/mems-calib/tree/master)
- **TIDE**: [NOAA Tides & Currents, San Francisco Station 9414290](https://www.tidesandcurrents.noaa.gov/stationhome.html?id=9414290)
- **SMAP**: [SMAP_MSL (TranAD)](https://github.com/imperial-qore/TranAD/tree/main/data/SMAP_MSL)
- **VALVE**: [skoltech-anomaly-benchmark-skab](https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab)
- **wave**: [east-atlantic-swan-wave-periods](https://www.kaggle.com/datasets/thedevastator/east-atlantic-swan-wave-periods)
- **Trace, Coffee, Lighting7**: [UCR Time Series Archive](https://www.cs.ucr.edu/~eamonn/time_series_data/)

## Tools

- **Motiflets**: Schäfer and Leser, “Motiflets: Simple and Accurate Detection of Motifs in Time Series,” PVLDB 2022. 
- **GrammarViz**: Senin et al., “GrammarViz 3.0: Interactive Discovery of Variable-Length Time Series Patterns,” TKDD 2018.
- **SetFinder**: Bagnall, Hills, and Lines, “Finding Motif Sets in Time Series,” 2014.
