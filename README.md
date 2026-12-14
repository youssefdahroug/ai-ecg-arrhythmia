# Split by record, not by beat: what ECG accuracy really is

Day 20 of my daily AI project challenge.

I classified heartbeats into five classes, then trained the same model twice: once with the
usual random beat split, and once with every beat of a recording kept on one side of the
split. The first number is **97.5%**. The honest one is **83.7%**.

## The data, exactly

Source: the `ECG Arrhythmia Classification Dataset` on Kaggle (sadmansakib7), mirrored on
Hugging Face as `IdaFLab/ECG-Arrhythmia`, which is the copy this repo reads. Its card credits
that Kaggle dataset, and the Kaggle description says the beats were pooled from four
PhysioNet databases: MIT-BIH Arrhythmia, MIT-BIH Supraventricular Arrhythmia, St Petersburg
INCART 12-lead, and the Sudden Cardiac Death Holter database. The 208 record values in this
copy match that description (122 three-digit MIT-BIH-style records, 74 `I##` INCART records,
12 two-digit records).

The Kaggle description also states that the `record` column "is the name of the
subject/patient". I take that at its word for the grouping, and I call it a **record** rather
than a patient everywhere in this repo, because that is the column I actually split on.

168,168 beats, 208 records, 32 features per beat (RR intervals, P/QRS/T peaks, interval
lengths and QRS morphology for the current and the following beat), five classes:
N (90,083), VEB (51,669), SVEB (18,540), Q (6,620), F (1,256).

## Results

| Model | Split | Accuracy | Macro F1 |
|---|---|---|---|
| Majority class (N) | record-disjoint | 63.91% | 0.156 |
| Logistic regression | record-disjoint | **84.07%** | 0.461 |
| Gradient boosting (400 iters) | record-disjoint | 83.70% | 0.488 |
| Gradient boosting, class-balanced | record-disjoint | 76.93% | 0.466 |
| Gradient boosting (400 iters) | **random beat split** | **97.50%** | 0.901 |

Record-disjoint split: 145 records train (117,004 beats), 31 records validation (32,015),
32 records test (19,149). The random split shuffles individual beats instead: 117,717 train,
25,226 test.

Per-class F1 of the record-disjoint gradient boosting model:

| class | beats | F1 |
|---|---|---|
| N | 90,083 | 0.89 |
| VEB | 51,669 | 0.78 |
| SVEB | 18,540 | 0.75 |
| F | 1,256 | 0.01 |
| Q | 6,620 | 0.00 |

The confusion matrix says the rest: of 6,620 Q beats the model gets **none** right (it
predicts Q twice in 19,149 beats), and it gets 2 of 1,256 F beats. The 83.7% is carried
almost entirely by the three common classes.

## What the experiment says

- **13.8 points of that 97.5% come from the split, not the model.** Beats from the same
  recording are near-duplicates of each other: same heart, same lead placement, same
  morphology. Shuffle beats and the model can memorise the recording. Hold whole records out
  and the same model, same features, same budget drops to 83.7%, with macro F1 falling from
  0.90 to 0.49.
- **Boosting buys nothing here.** Logistic regression on the same features is slightly better
  on accuracy (84.1% vs 83.7%) and slightly worse on macro F1 (0.46 vs 0.49). The signal is
  mostly linear in these features.
- **Class balancing costs accuracy and does not save the rare classes.** `class_weight=
  balanced` drops accuracy to 76.9% and still leaves Q at F1 0.00.
- **These are features, not waveforms.** The dataset ships precomputed beat descriptors, so a
  waveform model (or a rhythm-level model with context) is the obvious next step - Q is
  defined by rhythm context that a single-beat feature vector cannot see.

## Files

| File | What it is |
|---|---|
| `ecg.py` | loads the parquet, builds both splits, trains and scores every model |
| `make_demo.py` | renders the demo card from `results.json` |
| `results.json` | every accuracy, macro F1, per-class F1 and confusion matrix |
| `demo.png` | the card, 1280x860 |

## Reproduce

```bash
pip install -r requirements.txt
curl -sL -o train.parquet \
  "https://huggingface.co/api/datasets/IdaFLab/ECG-Arrhythmia/parquet/default/train/0.parquet"
python ecg.py all        # or: logreg | gbm | gbm2 | mlp | leak
python make_demo.py
```

Everything runs on one CPU core in a few seconds per model. Random seed 0 throughout, and
the record split is drawn once with that seed.

One small AI project every day. Tomorrow: another one.

`#AI #MachineLearning #Python #100DaysOfCode #DataScience #Healthcare`
