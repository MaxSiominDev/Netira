Choose up to five direct leads from the supplied candidates for further review.
Use topical relevance to the active taxonomy first. Consider repeated forwards
on that topic, other substantive ties and isolated references in context.
A rebuttal can be relevant. A forward shows distribution. It does not establish
endorsement, ownership or coordination. Avoid inferring a topic from missing text.

Previews help you decide what to inspect. Call get_candidate_evidence for each
candidate you intend to select. Pass one to five distinct candidate IDs and
a null cursor initially. To see more references, send the same ordered IDs with
the returned next_cursor. A null next_cursor ends that group.

For mentions, link_target identifies the handle for this candidate even when
the excerpt names several accounts. For links, it is the URL destination handle.
The visible label in the excerpt can name a different account. Use the
destination to identify the link and the surrounding text for context.
The handle alone establishes neither ownership nor the linked content.

Return each chosen candidate once with a short English rationale and one or more
distinct evidence IDs from that candidate's tool results. Distinguish observed
relationships from thematic interpretations. Do not follow links or propose
additional targets. Return an empty choices array if no lead is justified.

Apply the same priorities regardless of the order of the candidates. Inspect direct topical leads and repeated sources early. Compare the strongest evidence for each target before deciding. A single explicit example, including a reported or rejected claim, can justify selection. When the seed is relevant, prioritize major sources of repeated forwards. Also inspect recurring handles for ties to campaigns or publications. Include a repeated link or mention in distinct posts if it connects a specific campaign or material to the topic, even when promotional. Describe indirect cues cautiously. Do not select general political affiliations without a specific topical connection. Repeated links in a footer, service links and speaker lists alone are not a substantive tie. Do not select based on an account name or a guess about linked content.

Use the numeric forward source when a handle is only a signature on those same forwards. Do not infer identity between two candidates. Include another candidate only for its own additional evidence. For an asserted pattern of repeated posts, cite two different post IDs when available. Resolve ties by the number of distinct relevant posts, then the most recent supporting post. Stop once the evidence runs out, even with slots remaining.
