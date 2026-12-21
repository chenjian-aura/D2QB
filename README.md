<div align="center">

# A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning

**Jian Chen<sup>1</sup>, Yixuan Wang<sup>1</sup>, Hang Zhao<sup>1</sup>, Bo Jiang<sup>1</sup>, Aimin Zhou<sup>1,2</sup>,
Hong Qian<sup>1,2,*</sup>**<br>
<small><sup>1</sup>East China Normal University, Shanghai, China<br>
<sup>2</sup>Shanghai Innovation Institute, Shanghai, China<br>
<sup>*</sup>Corresponding author</small>

<a href='https://github.com/chenjian-aura/D2QB'><img src='https://img.shields.io/badge/GitHub-D2QB-blue'></a>
<a href='https://github.com/chenjian-aura/D2QB/raw/main/paper/main.pdf'><img src='https://img.shields.io/badge/Paper-PDF-orange'></a>

**Contact:** chenjian_04@stu.ecnu.edu.cn, hqian@cs.ecnu.edu.cn

</div>
<!-- markdown break: force parser to end html block -->

🎉 Welcome to **D2QB**! This is the official repository for our paper
**A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning**,
accepted to **AAAI 2027**.

## 🔔 Abstract

The rise of large-scale personalized learning has increased the need for question banks that are both scalable and personalized. However, existing automatic generation methods still fall short in bank-level knowledge planning, leading to poor knowledge allocation, limited personalization, and weak scalability across disciplines and bank sizes. In this work, we propose D2QB (Document-to-Question Bank), a unified framework for personalized question bank generation across diverse disciplines. D2QB simulates expert workflows by first transforming pedagogical requirements into personalized instructional principles. Then, it constructs a Pedagogical Knowledge Graph with importance and relevance annotations and introduces an Importance–Relevance–Diversity (IRD) selection mechanism for intelligent knowledge planning. Finally, a memory-guided question design strategy with a refinement mechanism preserves question diversity and correctness during large-scale generation. Experiments across four disciplines show that D2QB achieves the highest average rank among compared methods, including both existing frameworks and the LLM-only baseline, on overall knowledge planning, pedagogical alignment, and question quality preservation. D2QB also adapts to varying pedagogical requirements while maintaining stable performance as question bank size and knowledge combination complexity increase. These results indicate that D2QB provides a scalable and reliable framework for automated personalized question bank generation across disciplines.

## 🎓 Architecture

<div align="center">
<img src="assets/framework.png" width="900" />
</div>

Overview of D2QB. Pedagogical requirements are first transformed into instructional principles for personalized generation. Educational documents are then organized into a Pedagogical Knowledge Graph with importance and relevance annotations for intelligent knowledge planning. Candidate knowledge combinations are selected through the IRD mechanism, followed by memory-guided question design and refinement for scalable, high-quality question generation.

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
cp d2qb/settings.example.json d2qb/settings.json
# edit d2qb/settings.json with your model API credentials
```

Download and prepare the source documents first (see [prepare_data.md](prepare_data.md)),
then run from the repository root:

```bash
python d2qb/main.py \
  --input_file_path input/math/linear_algribra_duke.txt \
  --request_file input/math/math_pedagogical_requirements.txt \
  --config_file d2qb/settings.json \
  --experiment_name math-tuple2 \
  --analyze_system true \
  --reader_system true \
  --propose_system true \
  --generate_system true \
  --question_multiplier 2 \
  --threshold 0.4 \
  --related_selection_mode top_p_llm_selection \
  --knowledge_tuple_size 2
```

Or use the wrapper script:

```bash
bash scripts/run_d2qb.sh 2 math-tuple2
```

See [`d2qb/README.md`](d2qb/README.md) for all arguments and intermediate artifacts,
and [`evaluate/README.md`](evaluate/README.md) for evaluation usage and metrics.

---

## 📝 Input & Data

The pipeline requires two text files:

- **Content document**: The textbook chapter or lecture notes to generate questions from, e.g. `input/math/linear_algribra_duke.txt`
- **Teaching request**: Student profile, exam focus, and question-type preferences, e.g. `input/math/math_pedagogical_requirements.txt`

Teaching requests, human-annotated knowledge graphs, and rubrics are provided
under `input/`. The full source documents are **not** included; download and
prepare them from the original sources following [prepare_data.md](prepare_data.md).

| Domain           | Source                                                                                                |
| ---------------- | ----------------------------------------------------------------------------------------------------- |
| Mathematics      | [Interactive Linear Algebra](https://textbooks.math.gatech.edu/ila/), Georgia Institute of Technology |
| Computer science | [Hands-on-AA](https://github.com/boyu-ai/Hands-on-AA)                                                 |
| Medicine         | [medical-books](https://github.com/scienceasdf/medical-books)                                         |
| Philosophy       | *A History of Western Philosophy*, Volume 2                                                           |

Source documents were cleaned and, where needed, translated for pipeline input.

---

## 📦 Output

Final questions are written to `output/<experiment_name>/<question_id>.txt`:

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

Intermediate artifacts are written to `process/<experiment_name>/`.

---

## ⚙️ Configuration

All model and pipeline settings live in `d2qb/settings.json` (created from
`d2qb/settings.example.json`). Each agent entry uses an OpenAI-compatible API:

```json
{
  "url": "https://api.example.com/v1",
  "api_key": "YOUR_API_KEY_HERE",
  "model_name": "your-model-name",
  "temperature": 0.7
}
```

Key fields: `analyze_agent`, `reader_agent`, `evaluate_agent`, `selection_agent`,
`generator_agent`, `chunk_size` / `chunk_overlap`, `alpha` / `beta` / `gamma`,
`threshold`, and `knowledge_tuple_size`. See `d2qb/settings.example.json` for
defaults. You may use different models for different agent roles.

---

## 💭 Citation

If you find this repository useful, please consider citing our work:

```bibtex
@inproceedings{chen2027d2qb,
  author    = {Jian Chen and Yixuan Wang and Hang Zhao and Bo Jiang and Aimin Zhou and Hong Qian},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI)},
  title     = {A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning},
  year      = {2027},
  address   = {Montreal, Canada}
}
```
