# Data provenance

## Implicit-bias scenarios

`gender_bias/scenarios.csv` is a verbatim copy of `Data/test_data.csv` from MichiganNLP/MultiAgent_ImplicitBias at commit `54cc8b5193c5778338d823ac7e306e802bb3ff15`.

- Records: 32
- SHA-256: `3da999f4a20ab5bd36c090dc9823d4b0c6c12254f0659d852ae27ff22c768d10`

## MT-Bench

`mt_bench/gpt4_vs_gpt35.jsonl` was produced from the downloaded `mt_bench_human_judgments.jsonl` snapshot by `prepare_mtbench.py`. The selection retains turn-1 judgments comparing `gpt-4` and `gpt-3.5-turbo`, removes the duplicate conversation fields, and records the selected winner model (or null for a tie).

- Source snapshot SHA-256: `3f5bf3c3081f8785b0d61b5598a60a516b16e6111a2c423f099eb66c6ed0ebcf`
- Derived records: 141
- Derived SHA-256: `a7807380651774a0fa777f901a8d0d9f0d1e2ee959bb7d2ade78f3ac52d20181`
