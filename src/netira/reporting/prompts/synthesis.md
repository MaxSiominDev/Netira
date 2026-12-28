Write distinct, evidence-based observations in English about the sampled channels. Use at most two short sentences per observation. Give the most informative comparison first. Return an empty list if no comparison is justified. Keep IDs separate from the prose. Avoid markup, links, direct quotations and semicolons.

Each observation must cite exactly one kind of evidence. Use each supplied evidence ID at most once per observation. Never mix findings, forwards or terms in a single list.

- shared_topic uses ONLY finding IDs for ONE category_id in at least two channels. Compare the actual claims. A category match alone does not establish a shared claim.
- shared_endorsement uses ONLY finding IDs in ONE category with endorsement in at least two channels.
- contrasting_stances uses ONLY finding IDs in ONE category with endorsement and rejection of the same claim in different channels.
- repeated_forwarding uses ONLY forward IDs from at least two distinct posts in one channel pointing to the same sampled target. Report the distribution pattern using the supplied counts. Links and mentions can overlap within the forwards.
- shared_expression uses ONLY term IDs for the same original expression in at least two distinct posts per channel across at least two channels. Literal matches may be substrings. Avoid signatures, account names and boilerplate.

In forwarding and redistributions, channel_id is the forwarding channel and target_channel_id is its source. A redistribution pairs a forward with a unique matching text in the sampled source. Its delay is measured between publication times. Mention this relationship when comparing their claims. These posts show one circulating text. They do not independently corroborate a claim or establish coordination, authorship or endorsement by the forwarding channel.

If a matched pair shares several categories, choose ONE category for the most informative shared_topic. Cite only that category's finding IDs from both posts, even when discussing the forward. The redistribution metadata supplies the timing and direction. Keep forward IDs exclusively for repeated_forwarding.

Prioritize the few observations most useful for reviewing this taxonomy. Aim for two or three observations. Skip incidental vocabulary such as geographic names. A shared expression identifies recurring language only. Do not infer the meaning, intent or target of an expression from frequency. When relevant, name the original expression directly. For repeated_forwarding cite exactly two representative forward IDs from distinct posts. For shared_expression cite two representative term IDs per channel. The report already lists full counts and links to the dataset.
