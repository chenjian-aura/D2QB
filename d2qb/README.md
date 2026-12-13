# D2QB method

The full D2QB pipeline: request analysis → pedagogical knowledge graph →
IRD knowledge-tuple planning → memory-guided question generation.

## Entry point

Run from the repository root:

```bash
python d2qb/main.py \
  --input_file_path input/<domain>/<document>.txt \
  --request_file input/<domain>/<pedagogical_requirements>.txt \
  --config_file d2qb/settings.json \
  --experiment_name <name> \
  --knowledge_tuple_size 2
```

## Key arguments

| Argument | Meaning |
|---|---|
| `--analyze_system` | Run System 0 (request → requirement files) |
| `--reader_system` | Run System 1 (chunk → read → graph → evaluate) |
| `--propose_system` | Run System 2 (IRD tuple planning) |
| `--generate_system` | Run System 3 (idea → question → optional critique) |
| `--knowledge_tuple_size` | Knowledge points per question: 2, 3, or 4 |
| `--question_multiplier` | Questions per subtopic |
| `--threshold` | Shortest-path cutoff for the relevance matrix |
| `--related_selection_mode` | `top_p_temperature`, `top_p_random`, or `top_p_llm_selection` |
| `--critique` | Enable critique/revision after generation |
| `--memory` | Use idea history during generation |
| `--resume` | Skip already-generated output files |
| `--steps` | Run only selected steps (`analyze chunk read graph evaluate propose ideas generate`) |

## Artifacts

```
process/<experiment>/requirement/    # System 0 outputs
process/<experiment>/chunk/          # document chunks
process/<experiment>/graph/          # draft.json, graph.json
process/<experiment>/propose/        # knowledge_pair.json
process/<experiment>/generator/      # question_ideas.json, memory.json
process/<experiment>/log/            # token usage, pipeline log
output/<experiment>/*.txt            # final question bank
```

