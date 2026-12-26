# Testing on existing electric vehicle chargers hides forecast bias at new ones

Model code of the paper

> Yu, Y., Yuan, H., Tu, Y., Wang, H. (2026). Testing on existing electric vehicle chargers hides forecast bias at new ones. Manuscript. https://github.com/kion-86/NewCharger-Bias

The load of a new charger is forecast from comparable existing chargers. The code applies the same forecast to chargers that really opened and to existing chargers whose history is hidden (*masked* chargers), and compares the bias.

## Code

| Step | Scotland | Jeju | United States |
|---|---|---|---|
| Read the raw files | `parse_scotland`, `parse_scotland_official`, `scotland_ids` | `jeju_openings` | `evwatts_stage1_load`, `evwatts_stage1_explore` |
| Find new chargers | `scotland_openings`, `scotland_confirm_data` | `jeju_openings2`, `jeju_openings3` | `evwatts_stage1_openings` |
| Forecast from existing chargers, masked chargers, tests | `scotland_confirm` | `jeju_test` | `evwatts_test`; `evwatts_test_cars` (without heavy-duty chargers) |
| Learned models (boosted trees, random forest) | `scotland_forecaster_split` | | `evwatts_secondary` |
| Correction factors | `scotland_type_factors` | | |

The scripts are in `scripts/analysis/`. Start them through `run.py`, not directly.

## Use

Python 3.11.

```
pip install -r requirements.txt
python run.py fetch        # downloads the Scottish files
python run.py raw          # compares the raw files with data_manifest.csv
python run.py scotland     # or: jeju, us
```

Results are written to `work/results/`, the printed output to `work/logs/`.

## Data

No raw data are included. Put the files into `work/data_raw/`:

| Folder | Source |
|---|---|
| `chargeplace_scotland/`, `chargeplace_scotland_2024_2026/` | [Davies (2024)](https://doi.org/10.15129/1f431af7-5caa-4840-a9ab-c1f3b521e033) and [ChargePlace Scotland](https://chargeplacescotland.org/monthly-charge-point-performance/); `python run.py fetch` |
| `jeju_daily_sealed/` | [Korean public data portal](https://www.data.go.kr/data/15109752/fileData.do); save as `jeju_daily_20221130.csv` |
| `evwatts_sealed/` | [EV WATTS on Livewire](https://livewire.energy.gov/ds/evwatts/evwatts.public), free registration; four files, names unchanged |

`docs/` holds the protocols of the Jeju and US tests (in Chinese), and `results/scotland_type_factors.json` the Scottish correction factors. Both are inputs: the US test runs only if the protocol contains the checksum of the script, and both tests use the factors. Please do not change these files or the scripts.

## Licence

Code: MIT ([LICENSE](LICENSE)). Protocols and factors: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw data have their own terms.
