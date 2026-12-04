# Evaluate the chatbot

The evaluation follows one set of 20 frozen questions from reference answer to retrieved evidence, chatbot reply and judge score. The generator and judge both use DeepSeek Flash. You can inspect the saved run without a model key. [Questions and reference answers](archive-expansion-cases.json) · [Answers and ordered retrieval traces](archive-expansion-deepseek.json) · [DeepEval scores and judge reasons](deepeval.json)

## What the questions cover

Eighteen questions have an answer in the archive. They cover 16 target passages from speeches, interviews and memoirs. Two pairs ask about the same facts in different words. One question supplies a prior exchange so the chatbot can resolve a follow-up about India. Two more questions ask for quantities the archive does not give. We reused this small, frozen set while tuning the prompt. The results describe these cases. They leave performance on unseen questions, modern advice and broad geopolitical questions open. [Frozen cases](archive-expansion-cases.json)

## Query planning in conversation

Ten additional, hand-selected conversations exercise the planner. Eight have named target passages. Direct search retrieved every target for seven of the eight. Planned search retrieved all targets for all eight, and the answers cited them. The planner asked for clarification about an unnamed country without searching. It ran an unnecessary search for the greeting “Hi, thanks!” before replying. These development examples are separate from the 20-question benchmark. [Messages, queries, ranked IDs and answers](query-planning-examples.json)

For an Indonesian question about Cambridge and Singapore’s national anthem, two English queries retrieved both topics. Direct search covered Cambridge alone. The reply cited both passages and answered in Indonesian despite the English-language instruction. In the `scholarship` case, a second lookup found how Kwa Geok Choo gained admission to Cambridge. The reply identified her scholarship and the introduction to the head of Girton, then added an unrequested paragraph about Lee’s own admission. [Conversation traces](query-planning-examples.json)

## What the saved run shows

| Check | Result |
| --- | --- |
| A reference passage ranked first | 17 of 18 source-backed questions |
| A reference passage appeared in the top five | 18 of 18 source-backed questions |
| The answer cited a reference passage | 18 of 18 source-backed questions |
| The chatbot selected the expected response mode | 16 of 20 questions |

The mode check compares the returned label with the expected one. Four answerable cases (`x26a05`, `x26a07`, `x26a08`, `x26a11`) used `limit` and still spoke in Lee’s first-person voice. The replies added gaps the reader had not asked about, such as an APEC accession timetable in a question about Lee’s stated condition for membership. The other 14 answerable cases used `archive` and spoke in the first person. Both questions asking for an unknown amount received a `limit` response that acknowledged the gap. [Saved responses and source passages](archive-expansion-deepseek.json)

Four additional local probes received no benchmark scores. Asked about Lee’s reaction to the launch of ChatGPT, the chatbot acknowledged the evidence gap but added his year of death without support from a supplied record. For a combined question about funding and a possible jewellery sale, it distinguished the plan from an unconfirmed sale and an unknown amount. The university-advice reply used `limit` and recounted the historical evidence without suggesting an application for the reader. With retrieval off, the chatbot named Malay as Singapore’s national language and returned no citations.

## How the scores are calculated

The runner calls four native metrics from DeepEval 4.3.7. Each case uses the answer the user would see and up to five passages in the same order the answer model received them. For a single search, that order follows cosine similarity. When two searches run, rank one refers to the first passage in the merged context. The input for a follow-up includes its supplied history. DeepEval obtains structured judgments from DeepSeek Flash and assigns a score from 0 to 1. A score of at least **0.70** passes. The mean gives equal weight to each scored question. [Scoring code](score.py) · [Framework version](../requirements-eval.txt)

| Metric | Mean | Passed / scored | What the judge measures |
| --- | ---: | ---: | --- |
| Faithfulness | 0.983 | 20/20 | Whether claims in the answer agree with the evidence extracted from the retrieved passages. All retrieved passages count as evidence, including those the answer did not cite. |
| Answer relevancy | 0.755 | 13/20 | Whether statements in the answer address the user’s question. An on-topic answer can still contain a factual error. |
| Contextual precision | 0.972 | 17/18 | Whether passages useful for answering the question rank early. DeepEval averages precision at the ranks of passages judged relevant to the reference answer. |
| Contextual recall | 1.000 | 18/18 | What fraction of the statements in the reference answer can be supported by the retrieved passages. |

Only the two context metrics use the reference answer. Questions about missing amounts have no source-backed target answer, so those questions are excluded from both context scores. They still receive answer scores. With the native defaults, faithfulness and answer relevancy count borderline verdicts as passing. An answer with no extracted verdicts receives 1 on those metrics. The judge reasons and the original passages let you inspect the evidence behind a high score. [Per-case results](deepeval.json)

### Reading individual answers

- **Who drew water from Johore?** In `x26a04`, the cited reference ranked second. The reply correctly identified Singapore as the actor. When asked for a daily volume in `x26a10`, the chatbot said the passage gives no quantity. It then listed unrelated records in a second paragraph. [Answers and source passages](archive-expansion-deepseek.json)
- **How would Lee pay for his studies?** The memoir describes a plan. The chatbot preserved that distinction in `x26a18` and `x26a19` and explicitly acknowledged that a jewellery sale was unconfirmed in `x26a18`. Yet `x26a11` said the funds “were combined.” The judge gave that answer a faithfulness score of 1.00. [Scores and judge reasons](deepeval.json)
- **Which language was chosen for the anthem?** In `x26a16`, the chatbot correctly answered Malay, then listed all four official languages and described civil-service practice. The judge scored answer relevancy at 0.60. [Scores and judge reasons](deepeval.json)

## Prompt and validation changes

The previous 151-word prompt passed faithfulness on 18/20, answer relevancy on 17/20, contextual precision on 17/18 and contextual recall on 18/18. The revised prompt asks the model to answer the supported part of a question and identify the remaining gap. It also removes Lee’s date of death from the instructions. [Answer prompt](../lky/chat.py)

Two early generation runs with the revised prompt stopped at cases `x26a02` and `x26a11`. In the second run, the model returned an uncited paragraph describing a gap under a response mode that required citations throughout. The schema and validation feedback now explain when to select `limit` for such a reply. The citation check still applies. All 20 saved answers came from one subsequent generation run. During scoring, the judge’s first contextual-recall result for `x26a08` failed validation. Retrying that metric on the same saved answer completed all 76 eligible scores. [Answer validation](../lky/chat.py) · [Saved scores](deepeval.json)

The completed run gained two faithfulness passes and lost four answer-relevancy passes compared with the previous prompt. The generator, planner and judge made fresh calls on the same questions, so these counts describe the two runs. The funding example above also shows why a perfect faithfulness pass count still warrants checking the source text.

## Run it locally

From the repository root, use the application environment described in the project README to generate fresh answers if needed. The generator always uses dense retrieval with up to five passages. The scorer can reuse the saved answers directly. [Application setup](../README.md#run-the-chat)

```powershell
.venv/Scripts/python eval/run.py --output eval/my-answers.json
```

Create the scoring environment once. These commands use Python 3.11 on Windows.

```powershell
py -3.11 -m venv .cache/deepeval
.cache/deepeval/Scripts/python -m pip install -r requirements-eval.txt
```

For macOS or Linux, create the environment with `python3.11 -m venv .cache/deepeval` and use `.cache/deepeval/bin/python`. Validate the recorded inputs locally, then score them using the configured `DEEPSEEK_API_KEY` in your environment or project `.env`.

```powershell
.cache/deepeval/Scripts/python eval/score.py --dry-run
.cache/deepeval/Scripts/python eval/score.py --input eval/archive-expansion-deepseek.json --output eval/my-scores.json
```

Use `--input eval/my-answers.json` to score freshly generated answers. A new scoring run uses API credits and can yield different judgments. The saved report includes the input hashes, scorer hash, judge model and framework version. Running the scorer with its defaults reads the completed report without making model calls. After an interruption, repeat the same command with the same scorer to finish the pending metrics.
