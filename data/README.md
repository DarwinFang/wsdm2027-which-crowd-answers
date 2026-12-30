# Data

Datasets are not tracked by Git. Download them from their original sources:

- **CrowdWSA:** the TSV files released with [A Dataset of Crowdsourced Word Sequences](https://aclanthology.org/D19-5904/) (J1, T1, and T2).
- **E2E:** `testset_w_refs.csv` from the [E2E dataset](https://github.com/tuetschek/e2e-dataset).

Expected layout:

```text
data/
├── raw/
│   ├── crowdwsa/            # CrowdWSA2019_{J1,T1,T2}_{jp_en,label_anonymous,gt}.tsv
│   └── testset_w_refs.csv
├── crowdwsa/                # Written by `python run.py prepare` and `combine`
│   ├── candidates.jsonl
│   ├── instances.jsonl
│   ├── gold.jsonl
│   └── all_crowds.jsonl
└── e2e/                     # Same files as crowdwsa/
```
