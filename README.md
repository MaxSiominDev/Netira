# Netira

[![CI](https://github.com/MaxSiominDev/Netira/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaxSiominDev/Netira/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-2458cb)
![Linux, macOS and Windows](https://img.shields.io/badge/Linux%20%7C%20macOS%20%7C%20Windows-tested-25715c)

Netira is a Python CLI for investigating how antisemitic narratives circulate across public Telegram channels. Give it one channel and it follows up to five direct leads. Each finding in the report links back to the posts behind it.

**[Open the interactive report](https://maxsiomindev.github.io/Netira/)** · [Offline HTML](examples/demo/report.html) · [Markdown](examples/demo/report.md) · [JSON](examples/demo/dataset.json)

The demo replays saved Telegram posts with a fixed set of channels and scripted model replies. The sample contains antisemitic language and original contact details.

<a href="https://maxsiomindev.github.io/Netira/">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/demo/preview-dark.png">
  <img src="examples/demo/preview-light.png" alt="Offline report showing 46 forwards between two channels and two posts queued for review because the publisher's stance is unclear.">
</picture>
</a>

## Follow a claim across two channels

Two channels published the same text 43 seconds apart. Why did they get different assessments?

1. Select the connection marked **46** in the [report](https://maxsiomindev.github.io/Netira/). The seed channel, `@thewesternchauvinist7`, forwarded 46 of its 50 sampled posts from one source.
2. Compare seed post [12357](examples/demo/report.md#e1) with source post [2539](examples/demo/report.md#e4). The [forward header](examples/demo/report.md#e11) tells you how the text reached the seed. The seed added no comment, so its stance on the claim remains unclear.
3. Read [E3](examples/demo/report.md#e3) and [E4](examples/demo/report.md#e4). These are the only two posts supporting the source channel's **antisemitic conspiracy theories** assessment. Excluding either would put the result below the two-post threshold.

The seed's profile says **insufficient evidence**. Repeated forwarding tells us a lot about distribution. Deciding whether the publisher endorses a claim takes [a different kind of evidence](DESIGN.md#interpreting-a-forward).

## Try it without credentials

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Netira requires Python 3.12 or later.

```sh
git clone https://github.com/MaxSiominDev/Netira.git
cd Netira
uv sync --locked --no-dev
uv run --no-sync netira --demo
```

Open the `report.html` path printed by the CLI. You should see two channels, 100 posts and **99 posts analyzed**. One post had no usable text. For the bundled Hebrew translation, run `uv run --no-sync netira --demo --language he`.

After installation, the demo runs offline. It replays [posts saved on December 27, 2026](src/netira/demo_data/scenario.json), recomputes metrics, checks citations and builds fresh reports. The 14 model turns in the JSON are replay steps.

## Run a live investigation

Follow the installation steps above. Live runs send post text, channel identifiers, titles and evidence to your model provider. Charges may apply. [Telegram's content licensing terms](https://telegram.org/tos/content-licensing) restrict AI use of platform data and describe limited exceptions. Confirm permission to collect, process and share the data before you start.

1. Copy [`.env.example`](.env.example) to `.env` in the project root.
2. Set `NETIRA_TELEGRAM_API_ID` and `NETIRA_TELEGRAM_API_HASH` from [your Telegram application](https://core.telegram.org/api/obtaining_api_id).
3. Set `NETIRA_OPENAI_API_KEY`. The default model is `gpt-6.1-terra` via the Responses API. If needed, set `NETIRA_LLM_MODEL` to a model available to your account.

Replace `@channelname` with a public broadcast channel. This command runs the full investigation. On first use, sign in to Telegram at the terminal prompts.

```sh
uv run --no-sync netira --seed "@channelname"
```

| To do this | Use |
| --- | --- |
| Sample 100 posts per channel instead of 50 | `--posts 100` |
| Add a Hebrew translation alongside English | `--language he` |
| Start with a different set of categories | `--taxonomy path/to/file.yaml` |
| See requests and tool calls as the run progresses | `--verbose` |
| Print only the output directory on stdout | `--quiet` |

<details>
<summary>Use another provider or try a live model without Telegram</summary>

For a compatible endpoint, set `NETIRA_LLM_BASE_URL`, `NETIRA_LLM_API_KEY` and `NETIRA_LLM_MODEL`. Set `NETIRA_LLM_API` to `responses` or `chat_completions`. The provider must support tool calls and structured output. Custom endpoints use the separate provider key.

With model credentials configured, you can analyze the saved sample without a Telegram login.

```sh
uv run --no-sync netira --demo --live-llm
```

Channel selection stays fixed. This command sends the saved posts to your provider and may incur charges.

</details>

## Read the results

The CLI prints a run ID and the paths to the files. Live runs use `data/runs/<run-id>/` by default. Demo runs use `data/demo/runs/<run-id>/`.

| File | Where to start |
| --- | --- |
| [report.html](examples/demo/report.html) | Open locally to explore the network, search posts and review uncertain findings. |
| [report.md](examples/demo/report.md) | Read the summary, selection reasons, activity metrics and channel profiles. Follow a numbered citation to its source. |
| [dataset.json](examples/demo/dataset.json) | Look up a citation in `evidence`. Check `issues` for gaps and `run` for request counts. |

Citation IDs belong to one export. Keep the report and dataset together. The HTML embeds the entire dataset, including posts you might never see in the summary. Inspect it before sharing.

Keep `.env`, `data/telegram.session` and `data/netira.sqlite3` private. If you change `NETIRA_DATA_DIR`, keep the new directory outside version control.

<details>
<summary>How to read the activity metrics</summary>

**Forwarded posts** counts posts the channel forwarded from other sources. **Forwards per 1,000 views** measures onward sharing. Netira divides total forwards by total views and multiplies by 1,000, using only posts with known forward counts and positive views.

For **posts per day**, Netira divides the sample size by the number of UTC calendar days from the oldest sampled post through collection day. Mean and median views exclude missing counts. For albums, Netira takes the highest available view count and the highest available forward count.

</details>

### Resume an interrupted run

If Telegram requests a long wait and you still have collection requests left, Netira prints a retry time. Once the wait ends, replace `RUN_ID` with the original run ID. Use the same data directory and analysis settings.

```sh
uv run --no-sync netira --resume RUN_ID
```

A live run keeps its validated results and remaining budget. If 49 of 50 classifications passed, Netira can [retry the missing post](DESIGN.md#repairing-one-result-in-a-batch-of-50). A new translation on resume sends report text to your provider and uses the same budget. If a budget runs out, resuming won't replenish it.

## Architecture

```mermaid
flowchart LR
    A["Seed channel"] --> B["Selected channels"]
    A --> C["Activity metrics"]
    A --> D["Agent analysis"]
    B --> C
    B --> D
    C --> E["Dataset and reports"]
    D --> E
```

[Telethon](src/netira/telegram/client.py) reads public broadcast channels. Python [extracts forwards, links and mentions](src/netira/extraction.py) from the seed's posts and description. The agent can inspect those leads through local tools. Only the seed supplies candidates, so discovery stops after one hop.

The model explains its choices, classifies posts and proposes comparisons. Pydantic checks the response structure. Python verifies citation IDs and quoted text, [calculates metrics](src/netira/metrics.py) and renders the reports. [SQLite](src/netira/storage/) saves progress between runs.

The [design notes](DESIGN.md) walk through [one tool call](DESIGN.md#one-tool-call-two-model-requests), [the Telegram request budget](DESIGN.md#what-counts-against-the-request-budget) and [what a citation check can miss](DESIGN.md#when-a-valid-quote-supports-a-bad-claim).

### Taxonomy and stance

A publisher can quote a claim to challenge it. The [default taxonomy](src/netira/taxonomy/antisemitism.yaml) separates the narrative in a passage from the publisher's stance. It covers classic tropes, Holocaust denial or distortion, conspiracy theories, violent incitement and other anti-Jewish hate speech.

A primary narrative requires endorsement in at least two distinct posts. A single finding of violent incitement still gets flagged for review. To study which narratives appear regardless of stance, use `analysis_mode: topic` in a custom taxonomy.

## Model evaluation

Why choose Terra when Sol got one more channel profile right? In the first comparison, both matched all 250 synthetic post labels. Terra's longest request took 51.9 seconds. Four of Sol's five batches included a request longer than the CLI's 60-second timeout.

![Longest request by classification batch in seconds. Luna and Terra stayed below 60 seconds in every batch. Sol exceeded 60 seconds in four batches and Flash in all five.](evaluation/holdout-latency.svg)

The experiment allowed 180 seconds per attempt. These timings and scores describe one controlled test. They don't estimate accuracy on Telegram. See the [four-model comparison](DESIGN.md#choosing-the-default-model) for the fixtures, scoring rules, missed cases and instructions for running your own evaluation.

## Reliability and limitations

- **Coverage.** Netira reads text, captions and polls. It skips service events and [counts each album once](DESIGN.md#one-album-two-forward-headers). Images, video and audio can change the meaning of a caption.
- **Attribution.** Handles can change owners and forward sources can be hidden. A matching quotation can still be misread. Check the original context before inferring intent or coordination.
- **Sparse samples.** A text-based profile gives a two-sentence summary and aims for three to five expressions that recur in at least two posts. It explains any shortfall. A channel with no usable text gets an insufficient-evidence assessment without a generated summary.
- **Request limits.** The defaults are 60 Telegram collection attempts and 40 model requests per investigation, with six tool calls per model task. Retries count. Telegram sign-in and connection setup sit outside the collection budget. These limits don't cap token costs.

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
