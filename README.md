# D2QB: A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning

**Authors:** Jian Chen, Yixuan Wang, Hang Zhao, Bo Jiang, Aimin Zhou, Hong Qian<sup>†</sup>

**Affiliation:** East China Normal University, Shanghai, China; Shanghai Innovation Institute, Shanghai, China

**Contact:** {chenjian_04, yxwang, hzhao}@stu.ecnu.edu.cn, {bjiang}@deit.ecnu.edu.cn, {amzhou, hqian}@cs.ecnu.edu.cn

<sup>†</sup> Corresponding author.

# Abstract

The rise of large-scale personalized learning has increased the need for
question banks that are both scalable and personalized. However, existing
automatic generation methods still fall short in bank-level knowledge planning,
leading to poor knowledge allocation, limited personalization, and weak
scalability across disciplines and bank sizes.

In this work, we propose D2QB (Document-to-Question Bank), a unified framework
for personalized question bank generation across diverse disciplines. D2QB
simulates expert workflows by first transforming pedagogical requirements into
personalized instructional principles. Then, it constructs a Pedagogical
Knowledge Graph with importance and relevance annotations and introduces an
Importance–Relevance–Diversity (IRD) selection mechanism for intelligent
knowledge planning. Finally, a memory-guided question design strategy with a
refinement mechanism preserves question diversity and correctness during
large-scale generation.

Experiments across four disciplines show that D2QB achieves the highest average
rank among compared methods, including both existing frameworks and the
LLM-only baseline, on overall knowledge planning, pedagogical alignment, and
question quality preservation. D2QB also adapts to varying pedagogical
requirements while maintaining stable performance as question bank size and
knowledge combination complexity increase. These results indicate that D2QB
provides a scalable and reliable framework for automated personalized question
bank generation across disciplines.

# Methodology

![D2QB framework](assets/framework.png)

## Get Started

```bash
pip install -r requirements.txt
cp d2qb/settings.example.json d2qb/settings.json
# edit d2qb/settings.json with your model API credentials
```

Download and prepare the source documents first (see [prepare_data.md](prepare_data.md)).
Then run from the repository root:

```bash
python d2qb/main.py \
  --input_file_path input/math/linear_algribra_duke.txt \
  --request_file input/math/math_pedagogical_requirements.txt \
  --config_file d2qb/settings.json \
  --experiment_name math-tuple3 \
  --analyze_system true \
  --reader_system true \
  --propose_system true \
  --generate_system true \
  --question_multiplier 2 \
  --threshold 0.4 \
  --related_selection_mode top_p_llm_selection \
  --knowledge_tuple_size 3
```

Or use the wrapper:

```bash
bash scripts/run_d2qb.sh 3 math-tuple3
```

## Input

The pipeline requires two text files:

| Input | Description |
|---|---|
| Content document | The textbook chapter or lecture notes to generate questions from, e.g. `input/math/linear_algribra_duke.txt` |
| Teaching request | Student profile, exam focus, and question-type preferences, e.g. `input/math/math_pedagogical_requirements.txt` |

Teaching requests, human-annotated knowledge graphs, and rubrics are provided
under `input/`. The full source documents are **not** included; download and
prepare them from the original sources following [prepare_data.md](prepare_data.md).

### Data sources

| Domain | Source |
|---|---|
| Mathematics | [Interactive Linear Algebra](https://textbooks.math.gatech.edu/ila/), Georgia Institute of Technology |
| Computer science | [Hands-on-AA](https://github.com/boyu-ai/Hands-on-AA) |
| Medicine | [medical-books](https://github.com/scienceasdf/medical-books) |
| Philosophy | *A History of Western Philosophy*, Book Two |

Source documents were cleaned and, where needed, translated for pipeline input.
The teaching requests, human-annotated knowledge graphs, and rubrics under
`input/` were prepared for this work. Please consult each original source for
its license and redistribution terms before reusing the documents.

## Output

Final questions are written to:

```
output/<experiment_name>/<question_id>.txt
```

Each file contains:

```
## Question Content
...

## Reference Answer and Analysis
...

--knowledge_1--
<first knowledge point>
--knowledge_2--
<second knowledge point>
...
```

Intermediate artifacts (chunks, knowledge graph, knowledge tuples, question
ideas, memory, token logs) are written to `process/<experiment_name>/`.

## Model Configuration

All model and pipeline settings live in `d2qb/settings.json`
(created from `d2qb/settings.example.json`):

| Field | Description |
|---|---|
| `analyze_agent` | Model used to analyze the teaching request into instructional principles |
| `reader_agent` | Model used to read document chunks and extract knowledge |
| `evaluate_agent` | Model used to annotate knowledge importance and relevance |
| `selection_agent` | Model used for LLM-based knowledge-point selection |
| `generator_agent` | Model used for idea generation, question generation, and revision |
| `chunk_size` / `chunk_overlap` | Document chunking granularity |
| `alpha` / `beta` / `gamma` | Graph-weight combination coefficients |
| `threshold` | Relevance-matrix cutoff for candidate knowledge pairs |
| `knowledge_tuple_size` | Knowledge points per question: 2, 3, or 4 |

Each agent entry uses an OpenAI-compatible API:

```json
{
  "url": "https://api.example.com/v1",
  "api_key": "YOUR_API_KEY_HERE",
  "model_name": "your-model-name",
  "temperature": 0.7
}
```

You may use different models for different agent roles — for example, a stronger
model for generation and a cheaper one for evaluation.
