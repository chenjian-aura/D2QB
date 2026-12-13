# Preparing the source documents

This repository ships the teaching requests, human-annotated knowledge graphs,
and rubrics under `input/`, but **not the full source documents**. Download and
prepare the documents from the original sources below, then place each one at
the exact path expected by the pipeline.

All files must be plain UTF-8 text with a `.txt` extension.

| Domain | Place the file at | Source |
|---|---|---|
| Mathematics | `input/math/linear_algribra_duke.txt` | [Interactive Linear Algebra](https://textbooks.math.gatech.edu/ila/), Georgia Institute of Technology |
| Computer science | `input/Hands-on-AA-main/Hanson-AA-translate.txt` | [Hands-on-AA](https://github.com/boyu-ai/Hands-on-AA) |
| Medicine | `input/medicine/content_english.txt` | [medical-books](https://github.com/scienceasdf/medical-books) |
| Philosophy | `input/philosophy/History-of-Western-Philosophy-Book-Two_clean.txt` | *A History of Western Philosophy*, Book Two |

## Preparation notes

### Mathematics

Export the textbook content to plain text. The pipeline expects the core theory,
formulas, tables, examples, and selected solutions; interactive frontend
content, contributor metadata, and the index can be omitted.

### Computer science

The original Hands-on-AA material is written in Chinese. The pipeline expects an
English plain-text version, preserving the chapter and section structure so that
the teaching request and human graph remain aligned with the document.

### Medicine

The medical-books repository contains LaTeX sources for open medical books.
Convert the relevant book to an English plain-text file.

### Philosophy

Obtain Book Two of *A History of Western Philosophy* and convert it to plain
text. Remove page headers, footers, and other extraction artifacts.

## Licensing

The documents are **not** redistributed in this repository. Check the license
and terms of each original source before downloading, converting, or reusing
the text. The teaching requests, human annotation graphs, and rubrics included
under `input/` were prepared for this work.

## Verify

After placing the four documents:

```bash
ls input/math/linear_algribra_duke.txt \
   input/Hands-on-AA-main/Hanson-AA-translate.txt \
   input/medicine/content_english.txt \
   input/philosophy/History-of-Western-Philosophy-Book-Two_clean.txt
```

Then follow the commands in `README.md`.
