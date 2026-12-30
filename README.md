# Netira

[![CI](https://github.com/MaxSiominDev/Netira/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaxSiominDev/Netira/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-2458cb)
![Linux, macOS and Windows](https://img.shields.io/badge/Linux%20%7C%20macOS%20%7C%20Windows-tested-25715c)

Netira is a Python CLI for investigating how antisemitic narratives circulate across public Telegram channels. Give it one channel. It follows up to five direct leads and produces a report that ties each relationship and assessment to the posts behind it.

**[Open the interactive report](https://maxsiomindev.github.io/Netira/) · [Offline HTML](examples/demo/report.html) · [Markdown report](examples/demo/report.md) · [JSON dataset](examples/demo/dataset.json)**

The sample contains antisemitic language, and the original posts include contact details. To view it offline, download the HTML file from GitHub and open it locally.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/demo/preview-dark.png">
  <img src="examples/demo/preview-light.png" alt="Offline report showing 46 forwards between two channels and two posts queued for review because the publisher's stance is unclear.">
</picture>

## Try it without credentials

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Netira requires Python 3.12 or later.

```sh
git clone https://github.com/MaxSiominDev/Netira.git
cd Netira
uv sync --locked --no-dev
uv run --no-sync netira --demo
```

Open the printed `report.html` path. Select the connection marked **46**, then open a post to inspect its forward source. For the bundled Hebrew translation, run `uv run --no-sync netira --demo --language he`.

The demo replays [real posts saved on December 27, 2026](src/netira/demo_data/scenario.json). Channel selection is fixed and model replies are scripted. Netira recomputes metrics, validates evidence and renders the reports. The 14 model turns in the JSON are replay steps. After installation, the demo makes no Telegram or model requests.

## What the sample shows

**46 of 50 posts** from the seed, `@thewesternchauvinist7`, were forwarded from one other channel. That tells us where the seed obtained material. Does it also tell us what the publisher believes?

- [E11](examples/demo/report.md#e11) identifies a forward. [E1](examples/demo/report.md#e1) and [E4](examples/demo/report.md#e4) show the same passage in both channels, published 43 seconds apart.
- The seed's assessment is **insufficient evidence**. The cited forwards contain no independent comment establishing endorsement.
- The source channel's **conspiracy theories** assessment rests on two posts. Check [E3](examples/demo/report.md#e3) and [E4](examples/demo/report.md#e4) before relying on it. Excluding either post would put the result below the classification threshold.

The example covers 100 posts across two channels. One had no usable text. All 191 evidence records, including links, mentions, forwards, terms and quoted passages, are indexed by ID in `dataset.json`. IDs belong to one export.

## Run a live investigation

Live mode sends post text, channel identifiers, titles and evidence to the configured model provider. Charges may apply. [Telegram's content licensing terms](https://telegram.org/tos/content-licensing) restrict AI use of platform data and describe limited exceptions. Confirm permission for collection, processing and sharing before use.

1. Copy [`.env.example`](.env.example) to `.env` in the project root.
2. Set `NETIRA_TELEGRAM_API_ID` and `NETIRA_TELEGRAM_API_HASH` using [your Telegram application](https://core.telegram.org/api/obtaining_api_id).
3. Set `NETIRA_OPENAI_API_KEY` and choose a model available to your account in `NETIRA_LLM_MODEL`. The default configuration uses the OpenAI Responses API.

Replace `@channelname` with a public broadcast channel. This runs the full pipeline. On first use, answer the Telegram sign-in prompts in an interactive terminal.

```sh
uv run --no-sync netira --seed "@channelname"
```

| Option | Effect |
| --- | --- |
| `--posts 100` | Change the sample size per channel. The default is 50. |
| `--language he` | Request translated reports alongside English. Translation uses the model budget. |
| `--taxonomy path/to/file.yaml` | Use a custom taxonomy for a new investigation. |
| `--quiet` | Print just the output directory on stdout. Diagnostics go to stderr. |
| `--resume RUN_ID` | Continue a saved live run or regenerate its reports. |

For a compatible provider, set `NETIRA_LLM_BASE_URL`, `NETIRA_LLM_API_KEY` and `NETIRA_LLM_MODEL`. Choose `responses` or `chat_completions` for `NETIRA_LLM_API`. The endpoint must support tool calls and structured output. Custom URLs use the separate provider key.

Requesting a new translation on resume sends report text to the provider. The optional `--demo --live-llm` mode sends the saved sample for analysis while keeping the channel selection fixed. It does not connect to Telegram.

### Output and privacy

Live exports go to `data/runs/<run-id>/` by default. Demo runs use `data/demo/runs/<run-id>/`. Each replay gets a new ID and timestamp. The internal step ID also changes when you reuse the database.

| File | Contents |
| --- | --- |
| `report.md` | Summary, selection reasons, activity metrics, profiles and numbered citations |
| `report.html` | Interactive network, review queue, searchable posts and original evidence |
| `dataset.json` | Run metadata, request counts, messages, candidates, relationships, findings and gaps in coverage |

Successful translations add `report.<language>.md` and `report.<language>.html`. Keep `.env`, `data/telegram.session` and `data/netira.sqlite3` private. Review exports before sharing them. The HTML embeds the full dataset. If you change `NETIRA_DATA_DIR`, keep the new directory outside version control.

## Architecture

```mermaid
flowchart TD
    A["Public seed channel"] --> B["Telethon · metadata and recent posts"]
    B --> C["Python · forwards, links and mentions"]
    C --> D["Agent · inspect candidates and select up to five"]
    D --> E["Telethon · collect selected channels"]
    B --> F["Python metrics and agent profiles"]
    E --> F
    F --> G["Evidence checks and report synthesis"]
    G --> H["JSON · Markdown · HTML"]
```

Only the seed supplies discovery candidates. [Extraction](src/netira/extraction.py) scans its description and posts in Python. Links found in a selected channel can appear in the report, but they never trigger another hop. [SQLite](src/netira/storage/) records progress and validated results throughout the run.

### How the agent uses tools

The [agent loop](src/netira/ai/agent.py) gives the model a task-specific tool schema. The model returns a tool name and arguments. Netira validates the arguments, runs the local handler and sends the result back to the model. The model has no direct Telegram access.

| Stage | Tool | What Netira checks |
| --- | --- | --- |
| [Selection](src/netira/analysis/selection.py) | `get_candidate_evidence` | Choices must come from the inspected candidates. Each needs a rationale and references returned for that candidate. |
| [Classification](src/netira/analysis/classification.py) | `get_posts` | Each finding must cite verbatim text from the correct post and use a category in the active taxonomy. |
| [Profiling](src/netira/analysis/profile.py) | `check_terms` | Counts reflect distinct posts containing each expression. URLs and account names are excluded. |

Pydantic checks the response structure. Netira treats post text as untrusted input and limits what each tool can read. A malformed answer gets one correction attempt. If 49 of 50 classifications pass, Netira saves those 49 and asks for the missing post. Profiling waits for complete classification of text-bearing posts.

[Report synthesis](src/netira/reporting/synthesis.py) compares cited findings across channels. The model selects shared expressions and Python verifies the matching posts. Forward headers, mentions and links are observations. A thematic comparison is an inference. None alone establishes coordination or ownership.

### Taxonomy and stance

The [default taxonomy](src/netira/taxonomy/antisemitism.yaml) separates classic tropes, Holocaust denial or distortion, conspiracy theories, violent incitement and other anti-Jewish hate speech. A post may contain multiple narratives. A channel profile has one primary assessment for the sampled period.

The same claim can appear in an endorsement, a rebuttal or a news report. The model records the publisher's stance separately and can mark it unclear. A definite stance needs cited evidence outside bare quotes, forwards and poll answers.

In `endorsement` mode, two distinct endorsing posts are the minimum for a primary narrative. This keeps one post from defining the channel. A single finding of violent incitement still gets flagged for review. The taxonomy distinguishes insufficient evidence from a neutral assessment. For a study of what channels discuss regardless of stance, set `analysis_mode: topic` in a custom taxonomy.

## Model evaluation

Why is `gpt-6.1-terra` the default? It matched the reference labels on all 250 posts in our first comparison and covered every required evidence fragment. Its longest request took 51.9 seconds. Sol got one more profile right, but four of its five classification batches included a request longer than the CLI's 60-second default timeout.

| Model | Exact post labels | Findings with required excerpts | Profile decisions |
| --- | ---: | ---: | ---: |
| GPT-6 Luna | 248/250 | 185/200 | 6/7 |
| **GPT-6.1 Terra** | **250/250** | **200/200** | **6/7** |
| GPT-6.2 Sol | 250/250 | 200/200 | 7/7 |
| DeepSeek Flash | 248/250 | 198/200 | 7/7 |

![Longest request by classification batch in seconds. Luna and Terra stayed below 60 seconds in every batch. Sol exceeded 60 seconds in four batches and Flash in all five.](evaluation/holdout-latency.svg)

<details>
<summary>Method, limitations and how to run the evaluation</summary>

The December 29, 2026 comparison used [250 synthetic posts](evaluation/datasets/holdout/cases.jsonl), split evenly across English, Hebrew, Arabic, Russian and mixed-language text. All four models received the same five batches in the same order. The experiment allowed 180 seconds per attempt. The chart uses today's 60-second default as a reference.

- Exact labels require the full set of category and stance pairs. Unanswered posts count as misses.
- Excerpt coverage requires the correct labels and all annotated fragments in the cited passages. A valid shorter quote can miss this check.
- [Profile decisions](evaluation/datasets/holdout/profiles.jsonl) score the status and primary category. An eighth case with competing narratives was diagnostic only.

Terra marked a sample with no findings as inconclusive where the reference expected neutral. The comparison used analysis rules v4. The fallback logic has since changed. These historical scores cover classification and profiling on a controlled fixture. They do not measure live discovery, report quality or accuracy on Telegram.

With development dependencies installed, this command sends the synthetic examples to the configured provider and may incur charges.

```sh
uv run --no-sync python -m evaluation run --dataset holdout
```

</details>

## Reliability and limitations

- **Rate limits.** The default budgets are 60 Telegram collection requests and 40 model requests per investigation, with up to six tool calls per model task. Retries consume budget. Sign-in and connection setup sit outside the collection counter. Request limits do not cap token costs.
- **Recovery.** For a long FloodWait, the CLI prints a retry time. Follow the instructions on stderr. Resume keeps validated results and the remaining budget. Use the same data directory and analysis configuration. Check `issues` in the JSON for gaps.
- **Sample boundaries.** The [collector](src/netira/telegram/collector.py) skips service messages and groups album members into one post. Analysis covers text, captions and polls. Images, audio and video are outside its scope.
- **Metrics.** [Posts per day](src/netira/metrics.py) uses inclusive UTC dates through collection. Mean and median views exclude missing counts. Albums use the highest available view and forward counts. Forwarded post share measures incoming forwards. Forwards per 1,000 views measures onward sharing for posts with known forward counts and positive views.
- **Sparse data.** A text-based profile summarizes the topic and assessment in two sentences. Each of the three to five requested expressions must recur in at least two posts. The profile explains any shortfall. A textless sample receives an insufficient-evidence assessment without a generated summary.
- **Attribution.** Handles change owners and forward sources can be hidden. A matching quotation can still be misinterpreted. Check the original context before drawing conclusions.

## Testing

```sh
uv sync --locked
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync mypy
uv run --no-sync pytest
```

The default suite excludes browser tests. To exercise the interactive report, install Chromium and run the browser suite separately.

```sh
uv run --no-sync playwright install --only-shell chromium
uv run --no-sync pytest -m browser tests/browser
```

[CI](.github/workflows/ci.yml) runs the Python suite on Linux, macOS and Windows, with Python 3.12 through 3.15 on Linux.
