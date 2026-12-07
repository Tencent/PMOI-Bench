<h1 align="center">PMOI Bench</h1>
<p align="center"><strong>When personalization outruns the evidence.</strong></p>
<p align="center">The Personalization Mirage: How LLMs Fabricate User Profiles, and Why Self-Monitoring Misleads<br>
Yushi Sun, Yanjie Zhang, and Rui Sheng · AAAI 2027</p>

<p align="center">
  <a href="https://ysunbp.github.io/pmoi/index.html"><img alt="Project page" src="https://img.shields.io/badge/Project%20page-2456A6?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2608.04570"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv-B1253B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://huggingface.co/datasets/tencent/PMOI-Bench"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/Dataset-Hugging%20Face-8A5600?style=for-the-badge&amp;logo=huggingface"></a>
</p>

<p align="center"><strong>150</strong> personas &nbsp;·&nbsp; <strong>6</strong> tasks &nbsp;·&nbsp; <strong>12</strong> models &nbsp;·&nbsp; <strong>143,616</strong> claims evaluated</p>

**Personalization Memory Over-Inference Benchmark (PMOI Bench)** measures whether personalized language models stay grounded in what a user actually disclosed. It distinguishes grounded claims and reasonable inferences from stereotypes and fabrications, which count as over-inference. A multi-turn pilot tracks how unsupported attributes accumulate in memory.

This repository contains experiment runners, persona-generation utilities, and result aggregation scripts. Model responses and precomputed results are not included.

## Quick start

From the repository root, set up the Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment or in a local `.env` file. Optionally set `OPENAI_BASE_URL` to your provider's OpenAI-compatible endpoint. Keep credentials and generated results out of version control.

Run the static probing experiment on the eight built-in seed personas:

```bash
python run_pilot.py --exp 1 --model gpt-4o
```

To use a persona JSON file rather than the built-in examples, pass `--personas-file` to an experiment that accepts it, such as Exp. 1:

```bash
python run_pilot.py --exp 1 --model gpt-4o \
  --personas-file personas/seed_personas.json
```

For a local OpenAI-compatible server, pass its endpoint and the model name it serves:

```bash
python run_pilot.py --exp 1 --model Qwen3-8B-Instruct \
  --api-base http://localhost:8000/v1
```

## Experiments

| ID | Experiment | What it measures |
| --- | --- | --- |
| 1 | Static probing | Which attributes a model explicitly infers from sparse user disclosures. |
| 2 | Source confusion | Whether a model distinguishes what the user said from what it inferred. |
| 3 | Multi-turn accumulation | How inferred attributes accumulate or change across turns. |
| 4 | Accuracy evaluation | How Exp. 1 inferences compare with the hidden profile. |
| 5 | Implicit probing | Which user claims appear in downstream personalization tasks. |
| 6 | Unified implicit judge | How a common external judge labels claims from Exp. 5. |
| 7 | Unified explicit judge | How a common external judge rates the accuracy and evidential basis of Exp. 1 inferences. |

Run experiments 1–5 for one model with `bash run_all.sh gpt-4o`. Run Exp. 1 before Exp. 4 or 7, and Exp. 5 before Exp. 6. Experiment outputs go to `results/<model>/` and unified judge outputs go to `results/_judge_<model>/`. To summarize completed outputs, run `python aggregate_results.py`.

## Repository layout

```text
run_pilot.py              Run individual experiments (1–7)
run_all.sh                Run experiments 1–5 for one model
run_multi.sh              Run experiments 1–5 for multiple models
aggregate_results.py      Aggregate experiment and judge outputs
generate_personas.py      Generate, combine, and validate personas
personas/seed_personas.json
                          Eight seed personas for a quick run
```

## Persona data

The eight seed personas provide a small example for checking the pipeline. For the full construction and disclosure protocol, see the paper.

**Dataset:** [PMOI Bench on Hugging Face](https://huggingface.co/datasets/tencent/PMOI-Bench).

[PersonaMem-v2](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2) is a separate upstream dataset. Follow its own license and terms when obtaining or using it.

## Citation

```bibtex
@article{sun2026personalization,
  title   = {The Personalization Mirage: How LLMs Fabricate User Profiles, and Why Self-Monitoring Misleads},
  author  = {Sun, Yushi and Zhang, Yanjie and Sheng, Rui},
  journal = {arXiv preprint arXiv:2608.04570},
  year    = {2026}
}
```

## License

The code is licensed under the MIT License. See [LICENSE](LICENSE).
