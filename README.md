# Progressive early fault detection for industrial robot actuator degradation with quantified lead time

I built this to catch a robot actuator going bad before it fails. It takes recent joint data (torque, velocity, acceleration) and gives a risk score. When the risk stays high, it raises an alarm. The point is the warning comes early: on my tests the median warning is 991 operations, about 1.3 hours, before severe degradation.

This is the code for my paper of the same title, presented at the 7th IEEE International Conference on Innovative Computing (ICIC 2026), UMT Lahore, 2–3 December 2026. First author: Aqeedat Hussain, Bahria University, Islamabad, Pakistan.

## How to run

```bash
pip install numpy pandas torch scikit-learn lightgbm matplotlib pyarrow
jupyter notebook MEAD_Progressive_Early_Fault_Detection.ipynb
```

The notebook is already executed, so you can read the results and figures on GitHub without running it. The full run takes a while on a normal laptop, most of it on the LSTM and TCN challengers.

## Data

The data comes from the ME-AD dataset (Giacomuzzo et al. 2026, "Anomaly Detection in Industrial Robotics: A Novel Dataset and Benchmark Method"). It is public. The file in `data/features_full.parquet` is the per-cycle feature table I worked from: 6,915 cycles from four robot runs, 24 features per cycle. The raw ME-AD recordings are not in this repo; the notebook says this plainly and fails with a clear error if the file is missing.

## What the notebook does

It loads the feature table, builds 10-cycle windows, calibrates each run on its first 200 healthy cycles, and trains a GRU (hidden size 64, focal loss) with leave-one-run-out over 5 seeds. Then it compares against LSTM, TCN, LightGBM and two reconstructed random-forest baselines, runs ablations, prices the alarm policy on a cost surface, checks which features matter, and works through the one run the model misses (run 1051) honestly. The last section runs deployment checks: latency, streaming vs batch, and exports the trained model to `outputs/best_model.pkl`.

Headline result: warning recall 0.614 ± 0.118, macro F1 0.650 ± 0.017, median lead 991 ± 1063 operations (~1.3 hours), false-alarm rate 0.049 ± 0.002.
