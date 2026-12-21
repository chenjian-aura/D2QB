# LLM baseline

## Configuration

From the repository root:

```bash
cp baseline/settings.example.json baseline/settings.json
```

Fill in an OpenAI-compatible `url`, `api_key`, and `model_name` for each agent
role. `settings.json` is git-ignored.

## Running

Prepare the source documents first (see [`prepare_data.md`](../prepare_data.md)).

```bash
python baseline/main.py \
  --input_file_path input/math/linear_algribra_duke.txt \
  --request_file input/math/math_pedagogical_requirements.txt \
  --config_file baseline/settings.json \
  --experiment_name baseline-combine2 \
  --combination_size 2
```

Or use the wrapper:

```bash
bash scripts/run_baseline.sh 2 baseline-combine2
```

## Arguments

| Argument | Meaning |
|---|---|
| `--input_file_path` | Source document |
| `--request_file` | Teaching request file |
| `--config_file` | Path to `settings.json` |
| `--experiment_name` | Namespace for `process/` and `output/` |
| `--combination_size` | Knowledge points per question: 2, 3, or 4 |
| `--knowledge_pair_total` | Number of knowledge combinations to request |
| `--question_multiplier` | Questions per idea |
| `--concurrent_workers` | Concurrency for proposer and generator |
| `--resume` | Skip already-generated output files |
| `--steps` | Run only selected steps (`chunk read graph propose ideas generate`) |

`--knowledge_tuple_size` is accepted as an alias for `--combination_size`.

## Output

Questions are written to `output/<experiment_name>/*.txt`; intermediate files
to `process/<experiment_name>/`. Both are git-ignored.
