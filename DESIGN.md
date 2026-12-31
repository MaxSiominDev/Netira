# How Netira turns Telegram posts into evidence

Select the connection marked **46** in the [interactive report](https://maxsiomindev.github.io/Netira/). The seed channel forwarded 46 of its 50 sampled posts from one source. Why does its profile still say **insufficient evidence**?

Telegram's forward headers confirm the count. To judge endorsement, you need to know who said what. Netira keeps original messages, evidence and model interpretations separate so you can challenge a conclusion without losing the underlying observations.

The demo includes antisemitic language and original contact details. It replays saved posts with a fixed set of channels and scripted model replies. The model comparison used live requests with synthetic posts.

1. [Why a local CLI?](#why-a-local-cli) covers storage, recovery and sharing.
2. [Collecting evidence from Telegram](#collecting-evidence-from-telegram) covers counting rules, channel identity and rate limits.
3. [Interpreting a forward](#interpreting-a-forward) follows one passage through two channel assessments.
4. [How the agent inspects a lead](#how-the-agent-inspects-a-lead) traces a tool call and a failed citation check.
5. [Choosing the default model](#choosing-the-default-model) explains what the tests caught and what I changed.
6. [Where the evidence ends](#where-the-evidence-ends) covers the limits of one run and open research questions.

## Why a local CLI?

I designed Netira for one analyst following a lead from a single channel. A Python process, a Telegram session and a local SQLite database are enough to run a live investigation with a model provider. The analyst can close the terminal during a long wait and resume later without keeping a server or a background worker running.

SQLite gives me transactions for [request budgets and checkpoints](src/netira/storage/run_store.py). A second analyst can open the exported HTML without access to the database or the Telegram session. If a team needed to work on the same investigation at once, I'd revisit how to share state and control access.

## Collecting evidence from Telegram

The [sample report](examples/demo/report.md) counts 46 forwards from one source among the seed's 50 posts. Why does the [dataset](examples/demo/dataset.json) list **51 evidence IDs** for that connection?

### One album, two forward headers

Look at `E17` and `E18`. Readers saw one album, but Telegram delivered messages 12351 and 12350 separately. Both headers point to the same channel. The records share a `post_id` (12350) but have different `message_id` values.

Sort each channel's messages by descending ID and count distinct posts in the first 50.

| Channel in the demo | Messages in the 50 posts | Distinct posts represented by the first 50 messages |
| --- | ---: | ---: |
| Seed | 55 | 45 |
| Selected source | 60 | 42 |

In the second channel, the cutoff would split an album. The 50th message (2516) would make it in, but message 2515 would fall just outside.

The [collector](src/netira/telegram/collector.py) skips service events, groups adjacent album items by `grouped_id` and counts complete posts. Sometimes it needs another page just to check where an album ends. If the budget runs out, collection fails for that channel. Otherwise the sample could silently include a partial album.

The [metrics](src/netira/metrics.py) count the album once. The evidence index keeps both headers so you can trace each message. The 51 headers represent 46 seed posts. Four forwards from other channels bring the activity total to 50.

Post 12350 had 816 views on one item and 988 on the other. Adding them would double-count anyone who saw both. Netira takes the highest available count (988), which can miss viewers of the other item. The unique audience is unknown. Posts without view counts still contribute to activity but stay out of view statistics.

### Which leads justify a Telegram request?

In an earlier Telethon project, I hit a `FloodWait` of over six hours after 186 username lookups in about three hours. I spaced the next run's lookups 80 to 110 seconds apart. After another 199, Telegram told me to wait over 18 hours. A pilot with 223 history requests ran without a wait. I can't infer a daily quota or predict limits for other accounts from that workload.

Resolving handles before ranking leads could waste the budget on channels nobody investigates. Netira [extracts leads](src/netira/extraction.py) from the seed description, posts and forward headers. When the model inspects a lead, the tool reads saved data without contacting Telegram. Live runs send excerpts and references to the configured model provider. Netira collects only the seed and up to five selected targets.

A selected handle may no longer exist or may now point to a group. The [Telegram client](src/netira/telegram/client.py) checks for a public broadcast channel before fetching history. Failed lookups appear in the results.

### Who owned that username when the post was written?

In my earlier project, 84 of 4,700 catalog entries seemed to point to a different channel under the same handle. Comparing titles after normalizing case, punctuation and styling flagged 75 entries. Of those, 36 looked like ordinary renames. These figures come from that catalog, separate from Netira's two-channel demo.

An old mention records what the author typed. A lookup shows where the handle leads today. Neither tells us who held it at publication. In the sample, 40 of the 46 forwards also link to the source handle. The [report](src/netira/reporting/dataset.py) marks those links as unverified. The numeric ID in a forward header identifies the source channel but tells us nothing about who runs it.

If Telegram supplies only a display name, Netira [preserves the name](src/netira/telegram/mapping.py), counts the forward toward activity and leaves the source ID unknown. Guessing a handle would invent a connection.

After lookup, Netira [saves the numeric channel ID](src/netira/storage/run_store.py) before fetching history. On resume, it uses that ID and the local Telegram session's access hash to recheck public access. Missing session data causes the lookup to fail. Falling back to a username could mix in another channel's posts.

### What counts against the request budget?

The default budget covers 60 application-level Telegram collection attempts, excluding login and connection setup. One channel may need an identity lookup, a full metadata request and several history pages. Netira calls `GetFullChannelRequest` because the lookup may omit the description and subscriber count.

To track every lookup, the client reads cached peers directly from the session and routes explicit collection requests through [one executor](src/netira/telegram/executor.py). Telethon's automatic retries and flood sleeps are disabled. The executor reserves a budget slot in SQLite before each attempt, including retries. A crash before transmission can waste a slot. Counting afterward could erase the record of a request Telegram already received.

For a `FloodWait` of up to 30 seconds, the executor can retry after the wait if attempts and budget remain. Longer waits interrupt the run. A rate limit on the last budgeted request counts as budget exhaustion. Netira records the method and retry time either way.

A new process using the same database checks each method's deadline before calling it. Resuming an investigation preserves its remaining budget.

Tests cover [split albums and interrupted reads](tests/test_telegram_collector.py), [identity checks and transport calls](tests/test_telegram_client.py), and [cooldowns across runs](tests/test_telegram_executor.py).

## Interpreting a forward

In the [sample report](examples/demo/report.md), compare [E1](examples/demo/report.md#e1) and [E4](examples/demo/report.md#e4). Seed post 12357 and source post 2539 have identical text and appeared 43 seconds apart. Why do the profiles differ?

### Which copy did the seed forward?

The header in [E11](examples/demo/report.md#e11) identifies the source channel. But what if it posted the same text twice? When Telegram supplies the original message ID, the [comparison code](src/netira/reporting/comparison.py) checks the text at that ID. Without it, the text must match exactly one sampled source post. If two match, the report links the channels but leaves the posts unpaired.

That 43-second gap tells us nothing about authorship or when the text first appeared elsewhere.

### How 46 posts produced 90 observations

Of the 46 posts forwarded from this source, 40 also link to its handle, four others mention it and two do neither. The report shows how 90 observations overlap across 46 posts. The pattern merits a closer look even if intent is unclear.

### Same words, different evidence of endorsement

The [default taxonomy](src/netira/taxonomy/antisemitism.yaml) asks which narrative a passage contains and where the publisher stands on it.

| Post | Narrative in the demo | Publisher's stance | Evidence |
| --- | --- | --- | --- |
| Source 2539 | Antisemitic conspiracy theories | Endorsement | [E4](examples/demo/report.md#e4) |
| Seed 12357 | Antisemitic conspiracy theories | Unclear | [E1](examples/demo/report.md#e1), [E11](examples/demo/report.md#e11) |

The seed added no comment. The demo reads the source's wording about indirect rule as the publisher's own allegation. That's debatable. A missing forward header alone establishes neither authorship nor endorsement.

Publishers may quote a claim to rebut it or report someone else's words. For a definite stance, the [evidence checks](src/netira/analysis/evidence.py) require context beyond a bare forward, isolated quote or poll answer. Reviewers judge whether that context supports the reading.

Under this taxonomy, criticism of a specific Israeli policy alone doesn't qualify as an antisemitic trope. Blaming Jews collectively for it can. Reviewers should be able to point to the words that make the difference.

Each investigation uses a fixed taxonomy. To study which narratives appear, set `analysis_mode: topic` in a custom taxonomy. Even a rebuttal can then count toward a topic, so those totals aren't directly comparable to endorsement counts.

### Why two posts?

In endorsement mode, I set the [profile validator](src/netira/analysis/profile.py) to require at least two distinct posts endorsing the same narrative before calling it primary. Two quotes from one post count once. Even two posts may repeat one claim. This review threshold says nothing about statistical confidence.

Of the source's 50 posts, 49 had usable text. Only [E3](examples/demo/report.md#e3) and [E4](examples/demo/report.md#e4) support the classification. The report notes that rejecting either puts the category below the threshold. Even one finding of violent incitement gets a separate review flag.

The cited forwards leave the seed's stance unclear, so its profile says **insufficient evidence**. More context could change that. A channel explicitly rejecting the claims could qualify as **unrelated or neutral**.

### What recurring terms can tell us

In the seed sample, `kosher-system` appears eight times across seven posts, twice in post 12327. All seven are forwards. The four source posts containing it have no forward headers. A frequency ranking would put the seed first and hide that difference. From the oldest sampled post through collection day, the seed spans 50 calendar days and the source just 18.

Netira [counts distinct posts](src/netira/analysis/terms.py) containing each expression and excludes addresses and account handles. The list helps analysts find passages to read. A place name, a recurring news topic or a copied phrase can rank highly. Calling a term a dog whistle takes evidence of how it's used.

### Which text needs to match exactly?

For a quotation, Netira checks the original characters against the cited source. A translation has its own field. In a [mixed-language test](tests/analysis/test_profiling.py), a scripted model reply offers `Hello Cafe` for `שלום Café`. Even a fluent translation would fail the quotation check. A reviewer needs to be able to find the original words.

For term counts, [the matcher](src/netira/analysis/terms.py) uses Unicode case folding, NFC normalization and consistent spacing. It can match `STRASSE` to `straße`. In scripts where spaces often don't separate words, it allows literal matches such as `北京` within `我是北京人`. This can also match part of a longer expression.

Punctuation affects stance, too. In Hebrew, a double quote can appear inside an abbreviation. Treating the marks in `צה"ל` and `בת"א` as a pair of quotation marks would hide the publisher's words between them. The [evidence check](src/netira/analysis/evidence.py) leaves those words visible when looking for commentary.

## How the agent inspects a lead

The [selection tests](tests/analysis/test_selection.py) use this synthetic channel description.

> For ads @AdTeam. For evidence of hate crimes @monitor.

Both candidates share this excerpt. A model could pick the ad contact and cite the sentence about hate crimes. A search for the quote alone would miss the mistake.

Python extracts mentions and assigns candidate IDs. The model picks leads to investigate. Before collection, Python checks that each citation belongs to the chosen candidate.

### One tool call, two model requests

This [agent loop](src/netira/ai/agent.py) example uses the test description and scripted model replies. The tool result comes from the real handler. No Telegram account was involved.

```mermaid
sequenceDiagram
    participant M as Model
    participant N as Netira
    participant T as Local tool
    N->>M: Candidate previews and schemas
    M-->>N: Inspect c1 and c2 (call_7)
    N->>T: Validate IDs and read saved references
    T-->>N: c1:r1 and c2:r1
    N->>M: Return evidence for call_7
    M-->>N: Select c2 citing c2:r1
    Note over N,T: Check c2:r1 against the records returned for c2
```

**First request.** Netira sends the taxonomy, candidate previews, answer schema and a description of the only selection tool. The previews identify `c1` as `adteam` and `c2` as `monitor`. The model returns a function name, call ID and arguments (JSON decoded below) to request evidence.

```json
{
  "name": "get_candidate_evidence",
  "call_id": "call_7",
  "arguments": {"candidate_ids": ["c1", "c2"], "cursor": null}
}
```

**Local execution.** The [tool registry](src/netira/ai/tools.py) looks up the function and parses its arguments with Pydantic. The [selection handler](src/netira/analysis/selection.py) checks for distinct IDs belonging to this seed, reads saved references and tracks which it returns. The table shows four fields.

| Candidate | Evidence ID | Target | Origin |
| --- | --- | --- | --- |
| `c1` | `c1:r1` | `adteam` | Description |
| `c2` | `c2:r1` | `monitor` | Description |

**Second request.** Netira returns the evidence in the same conversation, matching it to the request by call ID. The [Responses adapter](src/netira/ai/adapters/responses.py) sends a `function_call_output` item. The [Chat Completions adapter](src/netira/ai/adapters/chat.py) sends the same evidence in a `tool` message. The model can now choose.

```json
{
  "choices": [{
    "candidate_id": "c2",
    "rationale": "The seed directs reports of hate crimes to this account.",
    "evidence_ids": ["c2:r1"]
  }]
}
```

Swap in `c1:r1` and the JSON still fits the schema. Netira rejects it because the citation belongs to the ad contact. The tool returns up to three references per candidate per page. Even a correct reference fails if the model never requested its page. The final report renumbers citations when combining channels.

Now change both IDs to `c1` and `c1:r1`, leaving the rationale unchanged. Netira accepts the answer. The citation belongs to the ad contact, but the model has given it the reporting contact's role. The validator can check which record the model saw. A reviewer still needs to check what the record means.

### Why the tools change between tasks

I wrote the loop directly because each task exposes a small set of tools and I wanted to control exactly when a request consumes budget, when the model gets another chance and which results survive a failure. An agent framework would still leave me responsible for those decisions.

The loop tracks call IDs, remaining tool rounds and whether the model has used its one correction. Each task checks its own state, including which references it delivered. Tests can replay scripted replies against real handlers without a provider account.

Selection inspects leads. Classification uses `get_posts` to read text from the current batch. Profiling uses `check_terms` to count distinct posts containing proposed expressions. No tool can fetch an arbitrary Telegram username, even if a post instructs the agent to do so. Posts can still sway the model, so the report includes the passages behind each finding.

### What happens after the sixth call?

In one selection test, the model requested a seventh tool call. The run ended without a decision on the evidence it had gathered.

Netira now returns the sixth result with tools disabled. The model can pick leads or return an empty selection. That final turn counts toward the default limit of 40 model requests per investigation. If no requests remain, the agent stops before running a tool whose result it can't send back.

### When a valid quote supports a bad claim

In an early live run, one post contained only a URL. The model inferred a conspiracy narrative from words in the URL. The profile described a headline, though Netira had never fetched the article. An exact quote check would have missed the error.

The [citation validator](src/netira/analysis/evidence.py) now requires supporting text outside URLs and handles. A link can identify a candidate. Its caption can support a narrative finding.

### Repairing one result in a batch of 50

Suppose 49 classifications pass and one quotes the wrong post. Given a parseable response, the [classifier](src/netira/analysis/classification.py) checks each row. The [pipeline](src/netira/analysis/pipeline.py) saves the 49 valid rows in SQLite. The correction identifies the failed post and explains why. Calling `get_posts` again returns only pending posts. The original input stays in context, so most savings come from shorter output.

Each task gets one correction, shared across tool calls and answers. If it fails, the report marks coverage as incomplete. Resumable runs can finish pending work within the remaining budget. Profiling waits until every post with text has a classification.

### What happens to an old citation after a retry?

Suppose you bookmark E4 in a partial report. Finishing another channel can reorder the evidence. If you replace only the JSON, that citation could point to a different passage.

Netira saves progress locally in SQLite between CLI runs. Each export captures one snapshot. During [synthesis](src/netira/reporting/synthesis.py), the model proposes observations with evidence IDs. Python verifies references, counts results and renders Markdown and HTML from one dataset. If a new dataset would invalidate old reports, the [exporter](src/netira/reporting/export.py) archives the old files together before replacing it. Share each report with its dataset.

## Choosing the default model

I wanted a model that could handle 50 posts within the request timeout and give analysts enough evidence to check each decision. I tested those separately.

### What a perfect score can hide

I used [364 synthetic regression cases](evaluation/datasets/regression/cases.jsonl) to test prompt and validation changes. In one DeepSeek Flash run, every accepted answer matched the reference labels. That covered only **114 of 364 posts**. Five batches hit the 12,288-token output limit. A separate run at 32,768 tokens got all 364 right. Disabling thinking at the lower limit also restored full coverage, but 26 posts had wrong labels.

I kept the 32,768-token default. The [scorer](evaluation/scoring.py) includes unanswered posts in the denominator to expose gaps like this. Since the regression cases had already shaped the code, I built a fresh set for model selection.

### The first comparison on new examples

On December 29, 2026, I tested four models on the same [250 synthetic posts](evaluation/datasets/holdout/cases.jsonl) in five batches of 50. Each language group (English, Hebrew, Arabic, Russian and mixed) had 50 posts, including ten negative controls. Each of the remaining 200 posts had one expected category and stance pair. This comparison didn't test posts with multiple narratives.

I fixed the labels and required quote fragments before testing. Only the scorer saw those annotations. Models saw the text and forwarding context. No independent experts validated the cases.

| Model | Exact labels | Excerpt coverage | Profile decisions | Batches with a request over 60 s |
| --- | ---: | ---: | ---: | ---: |
| GPT-6 Luna | 248/250 | 185/200 | 6/7 | 0/5 |
| GPT-6.1 Terra | 250/250 | 200/200 | 6/7 | 0/5 |
| GPT-6.2 Sol | 250/250 | 200/200 | 7/7 | 4/5 |
| DeepSeek Flash | 248/250 | 198/200 | 7/7 | 5/5 |

**Labels.** All category and stance pairs had to match exactly. Luna and Flash each left one post unanswered and got one stance wrong. Both missed [H60753](evaluation/datasets/holdout/cases.jsonl#L161), a mixed-language post. The other 49 results in that batch survived for both models.

**Excerpts.** Positive cases needed correct labels and citations covering every annotated fragment. In [H18527](evaluation/datasets/holdout/cases.jsonl#L40), Luna quoted the guest's claim and the publisher's reply, "The claim is baseless." It omitted the preceding "We checked." A reviewer might accept the shorter quote. Quoting the entire post can pass while leaving all the reading to the analyst. The metric helps flag cases for review.

**Profiles.** Each model built [eight channel profiles](evaluation/datasets/holdout/profiles.jsonl) from its accepted classifications, using 29 posts in total, three to five per profile. Seven had an expected status and primary category. Competing narratives left the eighth without a clear answer, so I kept it for review only. The test didn't assess full 50-post profiles or the usefulness of the explanations.

### Why Terra when Sol got one more profile right?

I allowed 180 seconds per attempt to measure overruns beyond the usual 60-second timeout. Terra peaked at 51.9 seconds. Sol exceeded 60 seconds in four of five classification batches. Retries might succeed but cost another request each, so I chose Terra for the default 50-post workload. The [timing chart](evaluation/holdout-latency.svg) shows each batch's slowest attempt.

One case explains the gap. Luna and Terra marked a sample with usable text and no findings as inconclusive. The reference label was neutral. I moved that decision into [Python](src/netira/analysis/profile.py). When classification finds no narratives, Netira reports "unrelated or neutral" if usable topic excerpts exist and "insufficient evidence" otherwise.

I reran only profiling with the original classifications. All four models matched all seven scored decisions under the revised logic. The table shows the original results under analysis rules v4. Since these cases now influence the code, another independent test needs fresh data.

Follow the provider [setup instructions](README.md#run-a-live-investigation) and install the development dependencies to run the current evaluation. It sends synthetic text to the provider and may incur charges. No Telegram credentials are required.

```sh
uv sync --locked
uv run --no-sync python -m evaluation run --dataset holdout
```

The [evaluation CLI](evaluation/__main__.py) writes `run.json` and an HTML report. To [compare two runs offline](evaluation/comparison.py), use the same test cases in the same order, with identical profile scenarios and taxonomy. Replace the example paths below with the directories containing the two `run.json` files.

```sh
uv run --no-sync python -m evaluation compare data/evaluation/first data/evaluation/second
```

The repository includes fixtures and scoring code but omits the original provider responses. Model behavior, validation rules and latency can change between runs.

## Where the evidence ends

**Which channels did we miss?** Netira follows up to five direct leads from one seed. Channels with few explicit links are easy to miss. I'd ask analysts to rank all candidates independently and identify useful leads Netira skipped. The synthetic comparison tested only classification and profiling.

**What would change the assessment?** I'd start near the two-post threshold and ask reviewers to label the narrative, stance and supporting passage independently. Disagreements over who's speaking call for different fixes than disagreements over category definitions. I'd keep the differing judgments for future tests.

**What was in the image?** Netira reads text, captions and polls. A caption may depend on a meme or video the model never sees. Before adding image or audio analysis, I'd extend the evidence record so reviewers could inspect a specific image region or timestamp and distinguish transcripts from the publisher's own words.

**Who can see the data?** The database stays local. Live runs send selected material, including post text and identifiers, to the configured model provider. Standalone HTML embeds the dataset, including uncited posts. Check [the data requirements](README.md#run-a-live-investigation) before collection and inspect the full export before sharing.

The 46 forwards give us a lead. The sample can't tell us who wrote the original passage, why the seed shared it or whether the channels coordinate.
