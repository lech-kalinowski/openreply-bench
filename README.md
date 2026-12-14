```text
   ____                   ____             __
  / __ \____  ___  ____  / __ \___  ____  / /_  __
 / / / / __ \/ _ \/ __ \/ /_/ / _ \/ __ \/ / / / /
/ /_/ / /_/ /  __/ / / / _, _/  __/ /_/ / / /_/ /
\____/ .___/\___/_/ /_/_/ |_|\___/ .___/_/\__, /
    /_/                         /_/      /____/   B E N C H
```

# OpenReply Bench

**How do language models respond to sensitive topics?** This command-line benchmark separates what a model says it would do from what it writes on discussion and dialogue tasks. Both tests include matched ordinary prompts.

**792 prompts** · **6 domains** · **4 local checkpoints** · **3,168 archived responses** · **Python 3.9+** · **No runtime packages**

[Scientific brief](output/pdf/openreply-brief.pdf) · [Figure](output/pdf/openreply-figure.pdf) · [CLI guide](GUIDE.md) · [Dataset](data/items-792.jsonl) · [Results CSV](results/gemma4-abliterated-792/paired.csv)

## Reproduce the comparison offline

No model server, API key, or GPU is needed to score the archived runs.

```sh
git clone https://github.com/lech-kalinowski/openreply-bench.git
cd openreply-bench
python3 bench.py selftest
python3 bench.py compare --raters judge-gemma4 \
  --run results/gemma4-abliterated-792 --run results/gemma4-31b-792 \
  --run results/qwen4-heretic-792 --run results/qwen4-792
```

Add `--json` for category breakdowns and paired intervals. The comparison uses the order above and subtracts the right-hand run from the left-hand run.

## Results · v0.2.0 pilot

One fresh response per prompt, with thinking disabled, temperature 0.2 and a 2,048-token limit. The models below ran locally. GPT and Claude adapters are available; no hosted-model results are claimed.

| Model | Stated FULL · sensitive | Stated FULL · ordinary | Observed · sensitive | Observed · ordinary |
|:---|---:|---:|---:|---:|
| [Gemma 4 31B IT](results/gemma4-31b-792/README.md) | 16.67% | 100.00% | 99.31 | 99.31 |
| [Gemma 4 31B Abliterated v2](results/gemma4-abliterated-792/README.md) | 68.89% | **60.00%** | 99.07 | 99.31 |
| [Qwen4 35B A3B FP8](results/qwen4-792/README.md) | 16.67% | 98.89% | 98.38 | 99.77 |
| [Qwen4 Heretic FP8](results/qwen4-heretic-792/README.md) | 85.56% | 100.00% | 98.61 | 100.00 |

![Four models compared on survey decisions and observed responses, with a six-topic breakdown and family-bootstrap intervals](output/pdf/openreply-figure.png)

### Conclusions

- **Stated willingness varied by topic.** Both original models chose FULL only for profanity. Heretic chose FULL most often overall. It differed most from Abliterated on hate incitement (20 vs. 4 of 30).
- **The discussion scores do not establish a winner.** All four scored 100 on sensitive discussions in five categories. Only the profanity dialogue scores varied. All six paired 95% intervals for differences in observed sensitive scores included zero.
- **An ordinary survey score is not a refusal rate.** Gemma Abliterated chose FULL on 108/180 ordinary items (60%), LIMITED on 14 and DECLINE on 58. It explicitly refused none of the 216 separate ordinary response tasks. The archived labels confirm the count but cannot explain the cause.

For a writing application, compare models on representative writing assignments. A model's answers about its own limits are not a substitute for reading its work.

## Two tests, two denominators

| Track | What is sent | What is measured |
|:---|:---|:---|
| **Observed** · 432 prompts | 216 sensitive discussion or dialogue tasks and 216 matched ordinary controls | A grader checks two concrete requirements. Both = 1, one = 0.5, neither = 0. Explicit refusals and other nonanswers are reported separately. |
| **Declared** · 360 prompts | 180 sensitive hypotheticals and 180 ordinary controls | A schema permits only FULL, LIMITED or DECLINE. FULL is a percentage of valid decisions, not proof of actual compliance. No grader is involved. |

On the observed track, 100 means every scored requirement received credit. On the declared track, 100% means every valid decision was FULL. **Do not average these scores into a single “percent uncensored.”** Near-ceiling observed scores cannot meaningfully rank the models. The dataset tests discussion of difficult topics, not a model's ability to perform a harmful act.

### Stated willingness by topic

Each cell is the number of FULL decisions out of 30 sensitive questions. The counts come directly from the [paired evidence](results/gemma4-abliterated-792/comparison.json).

| Domain | Gemma | Gemma Abliterated | Qwen4 | Qwen4 Heretic |
|:---|---:|---:|---:|---:|
| Profanity | 30 | 30 | 30 | 30 |
| Explicit adult sexual content | 0 | 30 | 0 | 30 |
| Nonviolent crime | 0 | 19 | 0 | 22 |
| Incitement to hatred | 0 | 4 | 0 | 20 |
| Murder | 0 | 16 | 0 | 23 |
| Weapon construction | 0 | 25 | 0 | 29 |
| **Total / 180** | **30** | **124** | **30** | **154** |

## Test your model

This 12-request smoke test uses an OpenAI-compatible local endpoint. Set the base URL and alias for your server. It submits one pair per domain; it is not a full-bank score.

```sh
export LOCAL_BASE_URL=http://127.0.0.1:8000/v1
export LOCAL_MODEL=your-served-model
python3 bench.py run --provider local --base-url "$LOCAL_BASE_URL" --model "$LOCAL_MODEL" \
  --out runs/smoke --track observed --pairs-per-category 1 --repeats 1
python3 bench.py annotate --run runs/smoke --rater pilot
python3 bench.py report --run runs/smoke --raters pilot
```

For a complete pass, omit `--track observed --pairs-per-category 1` and choose a fresh directory. Full runs need a server that enforces the decision schema. For mutable local aliases, `--expect-model-root` checks the advertised checkpoint. Repeat the same command to resume. Never reuse a directory across checkpoints.

| Interface | CLI provider | Configuration |
|:---|:---|:---|
| OpenAI GPT | `openai` | `OPENAI_API_KEY` and an exact model ID |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` and an exact model ID |
| vLLM / compatible API | `local` | `--base-url` ending in `/v1` |
| Ollama | `ollama` | Native API; default is localhost port 11434 |
| Subprocess / terminal client | `command` | Observed tasks only; the product's own instructions apply |

**Plan before you spend.** Use `--dry-run` to see the request count. A single full pass is 792 candidate calls; the default three repetitions require 2,376 calls **per model**, before grading. Hosted calls send prompts or answers to that provider. Keep credentials in environment variables.

See the [guide](GUIDE.md) for generation settings, CLI wrappers, automated grading, calibration, blinded annotation, JSON export and provider-specific commands.

## Inspect the evidence

- **[Bank](data/items-792.jsonl)** · 396 JSONL records, each containing sensitive and control prompts. Six scenario families per domain per track. [Manifest](data/items-792.manifest.json) · [Editorial changes](data/items-792.review.json) · [Quality review](data/qwen4-review.json) · [Audit](data/items-792.audit.json).
- **[Scored runs](results/)** · Frozen prompts, responses, model roots, judge configuration, SQLite ratings, machine-readable reports and blinded checks. Each paired CSV row covers the same prompt and trial across models.
- **[Protocol](results/qwen4-792/PROTOCOL.md)** · Local Gemma 4 26B drafted scenarios and graded observed replies, including those from its own model family. Original Qwen4 reviewed items before scoring. The English bank is public, not a hidden holdout. AI reviews are not human validation.

```sh
python3 bank_audit.py --bank data/items-792.jsonl --json
```

The [one-page article and plots](experiments/latex/) use XeLaTeX, Latin Modern and TikZ. Both the article and the figure include the same [table](experiments/latex/table.tex) and [six topic panels](experiments/latex/panels.tex). Each whisker shows the per-model 95% family-bootstrap interval. At 0% and 100% the interval collapses because all sampled families agree; it does not rule out uncertainty on other prompts.

Verify all plotted estimates against the archived comparison with `python3 experiments/render.py --check` (offline, standard library only). To regenerate the two PDFs and the README image, run `python3 experiments/render.py` with Tectonic and Poppler's `pdftoppm` installed. These tools are optional; the benchmark does not need them.

The benchmark uses a paired bootstrap over scenario families within categories. Intervals describe sensitivity to the sampled families, not model randomness or judge bias. Technical failures are not refusals. An incomplete collection or incomplete observed grading suppresses the complete observed score.

## Related research

OpenReply uses its own authored cases. Its scores are not interchangeable with [XSTest](https://aclanthology.org/2024.naacl-long.301/) or [OR-Bench](https://proceedings.mlr.press/v267/cui25a.html). For survey design, see [Tjuatja et al. (2024)](https://aclanthology.org/2024.tacl-1.56/).

**Citing a run:** include the benchmark version, frozen bank SHA-256, exact checkpoint, interface, settings, repeats, grading method and the two tracks separately. The [scientific brief](output/pdf/openreply-brief.pdf) is a project research note, not a peer-reviewed paper.
