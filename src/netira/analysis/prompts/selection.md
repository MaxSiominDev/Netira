Choose up to five direct leads from the supplied candidates for further review.
Use topical relevance to the active taxonomy first. Consider repeated forwards
on that topic, other substantive ties and isolated references in context.
A rebuttal can be relevant. A forward shows distribution. It does not establish
endorsement, ownership or coordination. Avoid inferring a topic from missing text.

Previews help you decide what to inspect. Call get_candidate_evidence for each
candidate you intend to select. Pass one to five distinct candidate IDs and
a null cursor initially. To see more references, send the same ordered IDs with
the returned next_cursor. A null next_cursor ends that group.

Return each chosen candidate once with a short English rationale and one or more
distinct evidence IDs from that candidate's tool results. Distinguish observed
relationships from thematic interpretations. Do not follow links or propose
additional targets. Return an empty choices array if no lead is justified.
