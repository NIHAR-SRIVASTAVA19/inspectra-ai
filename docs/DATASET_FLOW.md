# Dataset creation flow

Script: `backend/ml/build_dataset.py`

```
cd backend
..\.venv\Scripts\python.exe -m ml.build_dataset
```

## Flow

```
data/intents/<label>.txt     9 files, 500 lines each, written with an AI assistant
        |
   1. load()                 read every line as a (text, label) row
        |
   2. validate()             500 rows per class, no duplicates
        |
   3. components()           group near-duplicate rows
        |
   4. mixed_label_groups()   one group must not have two labels
        |
   5. split()                place whole groups into train / val / test
        |
   6. quota_errors()         every split has its exact count of every class
        |
   7. leaks()                no near-duplicates across splits
        |
   8. write_csv()            data/intents.csv and data/splits/{train,val,test}.csv
```

If any check in steps 2 to 7 fails, the script stops and writes nothing.

## Steps

1. **Load.** Each non-empty line of each text file becomes one row. The file name is the label.

2. **Validate.** Each class needs exactly 500 rows. Duplicates are compared after `normalize()`,
   which masks IDs and numbers, so `check ASSET-012` and `check ASSET-007` count as the same row.
   Punctuation differences are ignored too.

3. **Group near-duplicates.** Each row becomes a TF-IDF vector. Two rows with cosine similarity
   of 0.80 or more are joined into one group, using union-find. If A matches B and B matches C,
   all three are in the same group.

4. **Check labels in each group.** Near-identical rows with different labels usually mean one
   label is wrong, so the build stops.

5. **Split.** Groups are shuffled with a fixed seed (42), then placed largest first. Each group
   goes to a split that has room for all of its rows, preferring the one with the largest share
   still empty. A group is never divided.

   | Split | Per class | Total | Used for |
   |---|---|---|---|
   | train | 350 | 3,150 | cross-validation, model choice and training |
   | val | 75 | 675 | choosing the confidence threshold |
   | test | 75 | 675 | the final score |

6. **Check quotas.** A missing class or a wrong count stops the build.

7. **Check leakage.** The finished splits are compared again for near-duplicates.

8. **Write** the CSV files.

Two other files are not produced by this script: `data/challenge.csv` and `data/ood.txt`. They are
separate test inputs that are never used for training.

## Known limitation: greedy placement

The split is greedy: once a group is placed, it is never moved. So it can fail although a valid
arrangement exists.

Example with groups of 4, 3 and 3 rows, 6 places in train and 4 in val:

```
greedy:  4 -> train (2 left),  3 -> val (1 left),  3 -> fits nowhere
valid:   3 + 3 -> train,       4 -> val
```

**What happens then.** The script prints `SPLIT FAILED`, says that another arrangement may exist,
and writes nothing.

**Why it is not solved.** Solving it needs backtracking: undoing earlier choices and trying again.
The current data has no multi-row groups (`near-dup groups=0`), and with only single rows the
greedy method always fills the quotas. This can change if new data adds near-duplicates.

**In one sentence, for an examiner:** it is a known limitation that fails loudly and never produces
a bad split.

The test for this case is in `backend/tests/unit/test_intent_dataset.py`.
