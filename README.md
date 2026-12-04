# What Would Lee Kuan Yew Do?

An English-language historical chatbot for exploring Lee Kuan Yew’s speeches, articles, interviews and memoirs. Ask about a documented decision, follow up on its reasoning, or apply a principle to a modern question. The chat identifies archive-based paraphrases, modern interpretations and questions beyond the record. Numbered references open the original source at a passage or page.

[Read three saved answers](examples/chat-examples.md) · [Inspect the source catalogue](data/archive.json) · [Inspect the evaluation](eval/README.md)

## Follow a question through the code

Try asking why Lee stopped making the product Basrai Brothers needed. The Streamlit chat passes the original question and recent history to `Chatbot.ask`, the same entry point used by the evaluation runner. [Streamlit UI](app.py)

1. **Plan the search.** Live chat makes one extra model call to prepare English search queries. A clear question can go straight to retrieval as written. The planner can resolve a reference from history, split two independent topics, or ask for clarification. A greeting can receive a reply immediately. [Query planner](lky/query_plan.py)
2. **Find the evidence.** BGE embeds each query and NumPy ranks the passages by cosine similarity, with a cutoff of 0.45. A turn can run up to two searches. In the Basrai example, the first can identify the product as glue. If the reason Lee stopped producing it is still missing, the model can request a second search using a term from a first-search passage. [BGE search](lky/retrieval.py) · [Search orchestration](lky/chat.py)
3. **Answer the original question.** When two searches run, the app alternates between their ranked lists and keeps up to five unique passages. For a dependent search, it first moves the passage that supplied the second search term to the front of the first list so that evidence reaches the answer model. The model receives the original message, history and selected passages as JSON in `input`. Its system prompt, `INSTRUCTIONS`, goes in a separate API field called `instructions`. A dependent lookup adds instructions for requesting a second search. The app validates citation IDs and links each one to its source. [Answer prompt](lky/chat.py#L244) · [API call](lky/chat.py#L118)

## Run the chat

The demo runs on Python 3.11 with local BGE search and DeepSeek Flash. From the repository root in PowerShell, run the following commands.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# In .env, set LLM_PROVIDER=deepseek and enter DEEPSEEK_API_KEY.
.venv/Scripts/python -m streamlit run app.py
```

On macOS or Linux, create the environment with `python3.11 -m venv .venv`, use `.venv/bin/python` for the commands above and copy the example with `cp -n .env.example .env`. Keep an existing `.env` if one is already configured. Open the local URL printed by Streamlit.

FastEmbed caches the `BAAI/bge-small-en-v1.5` model on disk. The chatbot builds the passage vectors in memory as a NumPy array. Streamlit shares the cached chatbot across sessions and rebuilds the vectors on first use after a restart. Without a model key, archive-only mode uses one local search, with earlier user questions for follow-ups, and displays matching passages with source links.

To generate answers with OpenAI, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in your local `.env`. [Environment settings](.env.example)

## Sources and results

The catalogue holds **43 English editorial notes on 17 works from 1962–2013**, including speeches, articles, interviews and memoirs. Each note points to a page or paragraph in a primary source. A reader can trace how Lee financed his education, why he accepted separation from Malaysia, or what changed his view of India between 2000 and 2005. [Source catalogue](data/archive.json)

The evaluation uses **20 frozen questions**. A reference passage ranked first for 17 of the 18 source-backed questions. All 18 answers cited a reference passage. Two further questions asked for amounts missing from the archive. The chatbot declined to give either figure. When asked how much the jewellery sale raised, the chatbot said the memoir confirmed neither a sale nor a price. A separate answer to a question about the same plan said the funds had already been combined. [Questions and references](eval/archive-expansion-cases.json) · [Answers, queries and retrieved passages](eval/archive-expansion-deepseek.json)

On these answers, **20/20 passed DeepEval’s faithfulness check and 13/20 passed answer relevancy** at the 0.70 threshold. The evaluation guide also covers contextual precision, contextual recall and ten additional conversations. In one conversation the planner retrieved passages for both parts of an Indonesian question. In another, two successive searches found how Kwa Geok Choo was admitted to Cambridge. The reply also included details about Lee’s admission that the user had not asked for. [Evaluation](eval/README.md)

## Run the evaluation

```powershell
.venv/Scripts/python -m unittest discover -s tests
.venv/Scripts/python eval/run.py --output eval/my-answers.json
```

The first command runs the offline tests. The second generates fresh answers using the configured DeepSeek API key. To score answers, install the separate evaluation environment and run the DeepEval command in the guide. You can also inspect the saved answers and scores directly. [Evaluation guide](eval/README.md)
