"use strict";

const icons={
 moon:'M20 14A9 9 0 0 1 10 3a9 9 0 1 0 10 11Z',
 sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M17 12a5 5 0 1 0-10 0 5 5 0 1 0 10 0',
 print:'M6 9V3h12v6M6 18H3V9h18v9h-3M6 14h12v7H6zM17 11.5h1',
 info:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM12 11v5m0-9v.4',
 calendar:'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2ZM7 3v4m10-4v4M3 10h18',
 network:'M10 5a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0M2 17a3 3 0 1 0 6 0 3 3 0 1 0-6 0m14 0a3 3 0 1 0 6 0 3 3 0 1 0-6 0M11 7l-5 7m8-7 4 7m-10 3h8',
 overview:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 list:'M4 5h.2M4 12h.2M4 19h.2M9 5h12M9 12h12M9 19h12',
 expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
 flag:'M5 22V4c6-5 9 4 15-1v11c-6 5-9-4-15 1',
 search:'M18 10.5A7.5 7.5 0 1 1 3 10.5a7.5 7.5 0 1 1 15 0Zm-2 5.5 5 5',
 x:'M5 5l14 14M5 19 19 5',back:'M21 12H3m8-8-8 8 8 8',next:'M9 5l7 7-7 7',
 narratives:'M4 20v-8M10 20V4m6 16V9m5 11H2',
 findings:'M13 2l2.8 7.2L22 12l-6.2 2.8L13 22l-2.8-7.2L4 12l6.2-2.8ZM5 2v5M2.5 4.5h5',
 evidence:'M4 4h16v13H9l-5 4zM8 9h8m-8 4h5',
 channels:'M3 7l9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5',
 doc:'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h4',
};

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const root = document.documentElement;
const {data, language, translations, channelNames} = JSON.parse($("#data").textContent);
const {run, taxonomy, evidence, discovery, relationships, observations} = data;
const channels = data.channels.map(c => ({...c, rawTitle: c.title, title: channelNames[c.channel_id]}));
const {forwarding = [], redistributions = []} = data;
root.lang = language;
root.dir = /^(ar|he|fa|ur)(-|$)/i.test(language) ? "rtl" : "ltr";
const rtl = root.dir === "rtl";
const t = text => Object.hasOwn(translations, text) ? translations[text] : text;
const label = key => t(key[0].toUpperCase() + key.slice(1).replaceAll("_", " "));
function number(n) {
    if (n == null) return t("Unknown");
    if (n > 0 && n < 0.01) return "<0.01";
    return n.toLocaleString("en", {maximumFractionDigits: 2});
}
const byId = new Map(channels.map(c => [c.channel_id, c]));
const names = new Map(taxonomy.categories.map(c => [c.id, t(c.name)]));
const categories = taxonomy.categories.filter(c => c.role === "narrative");
const endorsement = taxonomy.analysis_mode === "endorsement";
function assessment(c) {
    if (!c.profile) return t("Unknown");
    const category = names.get(c.profile.primary_category) ?? label(c.profile.classification_status);
    return c.profile.classification_status === "unrelated" ? taxonomy.name + " · " + category : category;
}

function el(tag, cls, ...children) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    node.append(...children);
    return node;
}

function svg(tag, attributes, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    node.append(...children);
    return node;
}

const icon = key => svg("svg", {class: "icon", viewBox: "0 0 24 24", "aria-hidden": true},
    svg("path", {d: icons[key]}));
const row = (...children) => el("span", "row", ...children);
const text = value => el("bdi", "clipped", value);
const note = (...children) => el("p", "subtle", ...children);
const empty = msg => el("p", "noresults", t(msg));
const tag = key => el("span", "tag " + key, label(key));
const heading = key => el("h3", "", t(key));
const count = n => el("span", "count", n);

function button(cls, click, ...children) {
    const node = el("button", cls, ...children);
    node.onclick = click;
    return node;
}

function translateControls() {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
        const node = walker.currentNode;
        if (node.parentNode.tagName === "SCRIPT") continue;
        const key = node.nodeValue.trim();
        if (key) node.nodeValue = node.nodeValue.replace(key, () => t(key));
    }
    for (const attr of ["aria-label", "placeholder", "title"]) {
        for (const node of $$(`[${attr}]`)) node.setAttribute(attr, t(node.getAttribute(attr)));
    }
}

translateControls();
$$("[data-icon]").forEach(node => node.append(icon(node.dataset.icon)));
$("#print").onclick = () => window.print();
$("#scheme").onclick = () => {
    const dark = root.dataset.scheme === "light";
    root.dataset.scheme = dark ? "dark" : "light";
    const toggle = $("#scheme");
    toggle.replaceChildren(icon(dark ? "sun" : "moon"));
    toggle.title = t(dark ? "Switch to light mode" : "Switch to dark mode");
    toggle.setAttribute("aria-label", toggle.title);
};

const detail = $("#detail");
const large = $("#large");
const trail = [];
function show(title, ...content) {
    if (!detail.open) trail.length = 0;
    trail.push({title, content});
    showCurrent();
}

function showCurrent() {
    const {title, content} = trail.at(-1);
    $("#detailtitle").textContent = title;
    $("#detailbody").replaceChildren(...content);
    $("#back").hidden = trail.length < 2;
    if (!detail.open) detail.showModal();
    detail.scrollTop = 0;
    $("#detail [data-close]").focus({preventScroll: true});
}

$("#back").onclick = () => { trail.pop(); showCurrent(); };
$$("[data-close]").forEach(node => node.onclick = () => node.closest("dialog").close());
for (const modal of [detail, large]) {
    modal.onclick = event => {
        if (event.target !== modal) return;
        const box = modal.getBoundingClientRect();
        if (event.clientX < box.left || event.clientX > box.right ||
            event.clientY < box.top || event.clientY > box.bottom) modal.close();
    };
}

function switchMode(selector, onChange) {
    const buttons = $$(selector);
    for (const btn of buttons) btn.onclick = () => {
        buttons.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
        onChange(btn);
    };
}

function fields(message) {
    const result = [];
    if (message.text) result.push({field: "message_text", value: message.text});
    if (message.poll) {
        result.push({field: "poll_question", value: message.poll.question.text});
        message.poll.answers.forEach((a, index) => result.push({field: "poll_answer", value: a.text, index}));
    }
    return result;
}

const records = new Map();
for (const c of channels) {
    for (const post of c.posts) {
        const body = post.messages.flatMap(m => fields(m).map(f => f.value)).join("\n");
        const review = Boolean(post.review_peers?.length) || post.findings.some(f => f.needs_review);
        records.set(`${c.channel_id}/${post.post_id}`, {c, post, body, review, refs: []});
    }
}
for (const [id, source] of Object.entries(evidence)) {
    records.get(`${source.channel_id}/${source.post_id}`)?.refs.push(id);
}
const posts = [...records.values()];
const record = (channel, post) => records.get(`${channel}/${post}`);
const flagged = posts.filter(p => p.review);
const analyzed = posts.filter(p => p.post.classification_status === "analyzed");
const cite = id => button("cite", () => openEvidence(id), id);
const cites = ids => el("span", "citations", ...ids.map(cite));
const channelButton = c => button("row matrixname", () => openChannel(c), face(c), text(c.title));

function highlight(body, quote) {
    const start = quote ? body.indexOf(quote) : -1;
    const block = el("blockquote", "");
    if (start < 0) block.append(body);
    else block.append(body.slice(0, start), el("mark", "", quote), body.slice(start + quote.length));
    return block;
}

function translation(source) {
    if (source.language !== "en" && !source.translation) return "";
    const original = source.translation || source.quote || source.term;
    if (!original || (!source.translation && !Object.hasOwn(translations, original))) return "";
    return note(t("Translation"), " · ", t(original));
}

function destination(source) {
    if (source?.kind === "mention") return " → @" + source.target;
    return source?.kind === "link" ? " → t.me/" + source.target : "";
}

function openEvidence(id) {
    const source = evidence[id];
    if (source.post_id != null) {
        openPost(records.get(`${source.channel_id}/${source.post_id}`), id);
    } else {
        const c = byId.get(source.channel_id);
        show(t("Evidence") + " " + id, channelButton(c), note(label(source.field), destination(source)),
            highlight(c.description || "", source.quote));
    }
}

function timestamp(value) {
    return new Date(value).toISOString().slice(0, 19).replace("T", " ") + " UTC";
}

function forwardSource(message) {
    const source = message.forward_channel_id;
    const parts = [];
    if (source != null) {
        if (byId.has(source)) parts.push(byId.get(source).rawTitle);
        parts.push("ID " + source);
    } else {
        parts.push(message.forward_name || t("Unknown"));
    }
    if (message.forward_message_id != null) parts.push(t("Message") + " " + message.forward_message_id);
    if (message.forward_published_at) parts.push(timestamp(message.forward_published_at));
    return t("Forwarded from") + " " + parts.join(" · ");
}

function openPost({c, post, refs}, id) {
    const source = evidence[id];
    const parts = [channelButton(c), note(t("Post"), " #", post.post_id, " · ", label(post.classification_status))];
    if (post.review_peers?.length) {
        parts.push(el("p", "notice", t("Identical text received different narrative labels. Compare the posts before drawing conclusions.")));
        if (!post.findings.length) parts.push(note(t("No findings")));
        for (const peer of post.review_peers) {
            const other = record(peer.channel_id, peer.post_id);
            parts.push(note(postLink(other), " · ", narrativeLabels(other)));
        }
    }
    for (const m of post.messages) {
        const info = note("#", m.message_id, " · ", timestamp(m.published_at));
        if (m.is_forwarded) info.append(" · ", forwardSource(m));
        if (m.media_type) info.append(" · ", m.media_type);
        if (source?.message_id === m.message_id && source.kind !== "forward") {
            info.append(" · ", label(source.field), destination(source));
            if (source.answer_index != null) info.append(" [", source.answer_index, "]");
        }
        const url = refs.map(ref => evidence[ref]).find(e => e.message_id === m.message_id && e.url)?.url;
        if (/^https:\/\/t\.me\/[a-zA-Z][a-zA-Z0-9_]{0,31}\/\d+$/.test(url)) {
            const link = el("a", "textlink", t("Open in Telegram"));
            link.href = url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            info.append(" · ", link);
        }
        parts.push(info);
        // A forward cites the header. Its excerpt comes from the caption or poll question.
        const excerptField = source?.kind === "forward"
            ? (m.text?.trim() ? "message_text" : "poll_question")
            : source?.field;
        for (const {field, value, index} of fields(m)) {
            const selected = source?.message_id === m.message_id &&
                excerptField === field && source.answer_index === (index ?? null);
            parts.push(highlight(value, selected ? source.quote : null));
        }
    }
    if (source?.term) parts.push(note(t("Matched term"), " · ", source.term, " · ", label(source.method)));
    if (source) parts.push(translation(source));
    for (const f of post.findings) {
        const badges = el("div", "row wrap", names.get(f.category_id));
        if (f.stance) badges.append(tag(f.stance));
        if (f.needs_review) badges.append(count(t("Needs review")));
        parts.push(badges, el("p", "", t(f.rationale)), cites(f.evidence_ids));
    }
    const others = refs.filter(ref => evidence[ref].kind !== "finding");
    if (others.length) parts.push(heading("Supporting evidence"), cites(others));
    show(id ? t("Evidence") + " " + id : t("Post") + " #" + post.post_id, ...parts);
}

function postLink(item) {
    return button("textlink", () => openPost(item), el("bdi", "", item.c.title), " #", item.post.post_id);
}

function narrativeLabels(item) {
    const labels = new Set(item.post.findings.map(f => names.get(f.category_id)));
    return [...labels].join(", ") || t("No findings");
}

function postList(list, reference = item => item.refs[0]) {
    return list.map(item => {
        const first = reference(item);
        return button("snippet", () => openPost(item, first),
            row(text(item.c.title), first || "#" + item.post.post_id),
            el("span", "original", item.body || t("Textless")));
    });
}


const palette = ["#3569df", "#8156c8", "#158472", "#c46730", "#bd486f", "#397694"];
const colors = new Map([...new Set(channels.map(assessment))].map((key, i) => [key, palette[i]]));
const initial = c => Array.from(c.title.trim())[0] || "#";

function face(c) {
    const node = el("span", "face", initial(c));
    node.style.setProperty("--face", colors.get(assessment(c)));
    return node;
}

function dateRange(dates) {
    dates.sort();
    const first = dates[0], last = dates.at(-1);
    return (first === last ? first : first + " / " + last) + " UTC";
}

function published(list) {
    if (!list.length) return t("No posts collected.");
    const dates = list.flatMap(p => p.messages.map(m => m.published_at.slice(0, 10)));
    return t("Published") + " · " + dateRange(dates);
}

function observation(metrics) {
    const {observation_start: start, observation_end: end, observation_days: days} = metrics;
    if (days) return t("Observation period") + " · " + dateRange([start, end]);
    const collected = t("Collected") + " · " + end + " UTC";
    return start ? t("Observation period") + " · " + t("Unknown") + " · " + collected : collected;
}

const coverage = c => c.posts.length ? analyzed.filter(p => p.c === c).length + "/" + c.posts.length : t("Unknown");

function support(profile, detailed = false) {
    if (!profile?.posts_analyzed) return "";
    const {classification_status: status, narratives, primary_category} = profile;
    if (status !== "classified" && status !== "unrelated") return "";
    const n = status === "classified" ? narratives[primary_category].qualifying_post_ids.length :
        new Set(Object.values(narratives).flatMap(stats => stats.qualifying_post_ids)).size;
    const label = t(endorsement ? "Endorsing posts" : "Matching posts");
    const ratio = label + " · " + n + "/" + profile.posts_analyzed;
    if (!detailed || status !== "classified" || n !== 2) return ratio;
    return ratio + " · " + t("Check both cited posts. Excluding either would put this category below the two-post minimum.");
}

function assessmentDetails(c) {
    const {profile} = c;
    const ids = c.supporting_evidence_ids;
    const legacyTopic = evidence[ids[0]]?.kind === "topic";
    const topics = legacyTopic ? ids : c.topic_evidence_ids;
    const parts = [el("strong", "", assessment(c))];
    if (ids.length && !legacyTopic) parts.push(" ", cites(ids));
    const counts = support(profile, true);
    if (counts) parts.push(el("br"), counts);
    if (counts && profile.classification_status === "unrelated") {
        const title = t("Analyzed posts");
        parts.push(" · ", button("textlink", () => show(title, channelButton(c),
            ...postList(analyzed.filter(p => p.c === c))), title));
    }
    if (profile?.summary) {
        parts.push(el("br"), t(profile.summary.first));
        if (topics?.length) parts.push(" ", cites(topics));
        parts.push(" ", t(profile.summary.second));
    }
    return el("span", "", ...parts);
}

function openChannel(c) {
    const {profile, metrics} = c;
    const parts = [
        el("h2", "row", face(c), text(c.title)),
        note(c.username ? "@" + c.username.replace(/^@/, "") + " · " : "", number(c.subscribers), " ", t("Subscribers")),
        note(published(c.posts)),
        note(observation(metrics), " · ", t("Analyzed posts"), " ", coverage(c)),
        el("p", "original", c.description || ""),
        heading("Assessment"), assessmentDetails(c),
    ];
    const lead = discovery.find(d => d.outcome === "included" && d.resolved_channel_id === c.channel_id);
    if (lead?.rationale) parts.push(heading("Selection rationale"),
        note(lead.candidate_id, " · ", lead.target), el("p", "", t(lead.rationale)), cites(lead.evidence_ids));
    if (profile?.terms.length) {
        parts.push(heading("Recurring terms"), note(t("Recurring vocabulary describes the sample. A term alone does not establish a narrative or endorsement.")));
        for (const term of profile.terms) {
            const termPosts = posts.filter(p => p.c === c && term.post_ids.includes(p.post.post_id));
            const reference = item => item.refs.find(id => term.evidence_ids.includes(id));
            const termLink = button("textlink", () => show(term.term, ...postList(termPosts, reference)), term.term);
            parts.push(note(termLink, " · ", term.count, " · ", label(term.method)), cites(term.evidence_ids));
            parts.push(translation(term));
        }
    }
    if (profile?.shortfall_reason) parts.push(note(t(profile.shortfall_reason)));
    const stats = [
        ["Posts per day", number(metrics.average_posts_per_day)],
        ["Views available", c.posts.length ? number(metrics.posts_with_known_views) + "/" + c.posts.length : t("Unknown")],
        ["Mean views", number(metrics.mean_views)],
        ["Median views", number(metrics.median_views)],
        ["Forwarded posts", c.posts.length ? `${metrics.forwarded_posts}/${c.posts.length}` : t("Unknown")],
        ["Forwards per 1,000 views", number(metrics.forwards_per_1000_views)],
    ];
    for (const [title, value] of stats) parts.push(note(t(title), " · ", value));
    parts.push(heading("Posts"), ...postList(posts.filter(p => p.c === c)));
    show(t("Channel profile"), ...parts);
}

function table(target, columns, rows) {
    $(target).replaceChildren(
        el("thead", "", el("tr", "", ...columns.map(title => el("th", "", title)))),
        el("tbody", "", ...rows.map(values => el("tr", "", ...values.map(value => el("td", "", value))))),
    );
}

table(".strip", ["Channel", "Subscribers", "Analyzed posts", "Assessment", "Posts for review", ""].map(t),
    channels.map(c => [
        channelButton(c),
        number(c.subscribers),
        el("div", "", coverage(c), el("div", "small", published(c.posts))),
        el("div", "", assessment(c), " ", c.profile?.needs_review ? count(t("Needs review")) : "",
            el("div", "small", support(c.profile))),
        flagged.filter(p => p.c === c).length,
        button("textlink", () => openChannel(c), t("View profile")),
    ])
);

$("#review .count").textContent = flagged.length;
for (const item of flagged.slice(0, 3)) {
    const f = item.post.findings.find(f => f.needs_review);
    const id = f?.evidence_ids[0];
    const badge = item.post.review_peers?.length ? count(t("Conflicting labels")) :
        f.stance ? tag(f.stance) : count(names.get(f.category_id));
    $(".reviewlist").append(button("review", () => openPost(item, id),
        el("span", "row reviewtop", face(item.c), text(item.c.title), el("span", "ref", id || "#" + item.post.post_id), icon("next")),
        el("span", "reviewcopy", evidence[id]?.quote || item.body), badge));
}
if (!flagged.length) $(".reviewlist").append(empty("No posts flagged for review."));
$("#allReview").hidden = !flagged.length;

const query = $("#query"), who = $("#who"), topic = $("#topic"), stance = $("#stance");
const flagButton = $("#flagged");
function options(select, all, pairs) {
    select.add(new Option(t(all), ""));
    for (const [id, title] of pairs) select.add(new Option(title, id));
}
options(who, "All channels", channels.map(c => [c.channel_id, c.title]));
options(topic, "All narratives", categories.map(c => [c.id, names.get(c.id)]));
options(stance, "All stances", ["endorsement", "rejection", "reporting", "unclear"].map(s => [s, label(s)]));
stance.hidden = !endorsement;

function results() {
    const q = query.value.trim().toLowerCase();
    const evidenceId = /^e\d+$/.test(q) ? q.toUpperCase() : null;
    const source = evidence[evidenceId];
    const inChannel = c => !who.value || c.channel_id === Number(who.value);
    const reviewOnly = flagButton.matches("[aria-pressed=true]");
    if (source?.post_id === null) {
        const c = byId.get(source.channel_id);
        const visible = inChannel(c) && !topic.value && !stance.value && !reviewOnly;
        $("#found").textContent = t("Description") + " · " + Number(visible);
        $("#results").replaceChildren(visible ?
            button("postrow", () => openEvidence(evidenceId), el("span", "ref", evidenceId),
                row(face(c), text(c.title)), el("bdi", "preview clipped", source.quote || c.description),
                tag(source.field)) : empty("No matching evidence."));
        return;
    }
    const findingId = source?.kind === "finding" ? evidenceId : null;
    const rows = [];
    for (const item of posts) {
        const {c, post, refs, body, review} = item;
        if (!inChannel(c) || (reviewOnly && !review)) continue;
        const hit = evidenceId ? refs.includes(evidenceId) :
            body.toLowerCase().includes(q) || String(post.post_id).includes(q);
        if (!hit) continue;

        // A disagreement flags the whole post, including posts with no findings.
        const conflict = post.review_peers?.length;
        const matches = post.findings.filter(f =>
            (!topic.value || f.category_id === topic.value) &&
            (!stance.value || f.stance === stance.value) &&
            (!findingId || f.evidence_ids.includes(findingId)) &&
            (!reviewOnly || conflict || f.needs_review));
        if ((topic.value || stance.value || findingId) && !matches.length) continue;

        const id = evidenceId ?? matches[0]?.evidence_ids[0] ?? refs[0];
        const positions = new Set(matches.map(f => f.stance).filter(Boolean));
        const badge = conflict ? count(t("Conflicting labels")) :
            positions.size === 1 ? tag([...positions][0]) : tag(post.classification_status);
        rows.push(button("postrow", () => openPost(item, id), el("span", "ref", id || "#" + post.post_id),
            row(face(c), text(c.title)), el("bdi", "preview clipped", body || t("Textless")),
            badge, el("span", "date", post.messages[0].published_at.slice(0, 10))));
    }
    $("#found").textContent = posts.length ? rows.length + "/" + posts.length : "0";
    $("#results").replaceChildren(...(rows.length ? rows : [empty("No matching posts.")]));
}

query.oninput = results;
who.onchange = topic.onchange = stance.onchange = results;
flagButton.onclick = () => {
    flagButton.setAttribute("aria-pressed", String(!flagButton.matches("[aria-pressed=true]")));
    results();
};
function reset(flag) {
    query.value = who.value = topic.value = stance.value = "";
    flagButton.setAttribute("aria-pressed", String(flag));
    results();
}
$("#reset").onclick = () => reset(false);
$("#allReview").onclick = () => {
    reset(true);
    $("#evidence").scrollIntoView();
};
results();

function matrix(mode) {
    const columns = [t("Channel"), ...categories.map(c => names.get(c.id))];
    const rows = channels.map(c => {
        const sample = analyzed.filter(p => p.c === c);
        const cells = categories.map(category => {
            const match = f => f.category_id === category.id &&
                (mode === "presence" || f.stance === "endorsement");
            const matches = sample.filter(p => p.post.findings.some(match));
            const reference = item => item.post.findings.find(match).evidence_ids[0];
            const total = sample.length;
            const share = total ? matches.length / total : 0;
            const ratio = total ? matches.length + "/" + total : t("Unknown");
            const title = names.get(category.id);
            const cell = button("cell l" + Math.ceil(share * 4),
                () => show(title, channelButton(c), el("h3", "", label(mode)), note(ratio),
                    ...(matches.length ? postList(matches, reference) : [empty("No matching posts.")])),
                total ? Math.round(100 * share) + "%" : t("Unknown"), el("span", "", total ? ratio : ""));
            cell.setAttribute("aria-label", [c.title, title, label(mode), ratio].join(", "));
            cell.disabled = !total;
            return cell;
        });
        return [channelButton(c), ...cells];
    });
    table(".heatmap", columns, rows);
}
$("#narratives .switch").hidden = !endorsement;
switchMode("[data-mode]", btn => matrix(btn.dataset.mode));
matrix("presence");


function targetName(edge) {
    return byId.get(edge.target_channel_id)?.title || edge.target;
}

function edgeSources(edge) {
    const posts = new Set(edge.evidence_ids.map(id => evidence[id].post_id));
    const description = posts.delete(null);
    return {count: posts.size, description};
}

function identity(edge) {
    if (!edge.verified) return t("Unverified handle");
    return byId.has(edge.target_channel_id) ? t("Verified identity") : t("Outside the sample");
}

function openEdge(edge) {
    const target = byId.get(edge.target_channel_id);
    const parts = [
        channelButton(byId.get(edge.channel_id)), note(label(edge.kind)),
        target ? channelButton(target) : text(edge.target), note(edge.target, " · ", identity(edge)),
    ];
    const pair = forwarding.find(p => p.channel_id === edge.channel_id && p.target_channel_id === edge.target_channel_id);
    if (pair) {
        parts.push(note(t("Forwarded posts"), " · ", pair.posts, "/", pair.total),
            note(t("Of these forwards, posts with a link to the same channel"), " · ", pair.links),
            note(t("Of these forwards, posts mentioning the same channel"), " · ", pair.mentions));
    }
    const lead = discovery.find(d => d.target === edge.target && edge.channel_id === channels[0].channel_id);
    if (lead?.rationale) parts.push(heading("Selection rationale"),
        note(lead.candidate_id, " · ", lead.target), el("p", "", t(lead.rationale)), cites(lead.evidence_ids));
    if (lead?.outcome) parts.push(note(label(lead.outcome), lead.error_code ? " · " + lead.error_code : ""));
    parts.push(heading("Supporting evidence"), note(t("Distinct posts"), " · ", edgeSources(edge).count,
        " · ", t("References"), " · ", edge.evidence_ids.length));
    for (const id of edge.evidence_ids) {
        const ref = evidence[id];
        const item = records.get(`${ref.channel_id}/${ref.post_id}`);
        parts.push(button("snippet", () => openEvidence(id), row(el("span", "ref", id),
            item ? "#" + ref.post_id : label(ref.field), destination(ref)), ref.quote || item?.body || t("Textless")));
    }
    show(t("Connection details"), ...parts);
}

const links = $(".links");
for (const edge of relationships) {
    const from = byId.get(edge.channel_id);
    const to = byId.get(edge.target_channel_id);
    const {count, description} = edgeSources(edge);
    links.append(button("linkrow", () => openEdge(edge),
        row(face(from), text(from.title)), el("span", "small",
            count ? count + " " : "", label(edge.kind), description ? " · " + t("Description") : "", rtl ? " ←" : " →"),
        el("span", "endpoint", row(to ? face(to) : "", text(targetName(edge))), el("small", "", identity(edge))),
        icon("next")));
}
if (!relationships.length) links.append(empty("No observed links"));

const sampled = relationships.filter(e => byId.has(e.target_channel_id) && e.channel_id !== e.target_channel_id);
const positions = {
    1: [[340,160]],
    2: [[170,140],[510,165]],
    3: [[340,155],[110,215],[565,90]],
    4: [[340,160],[140,75],[520,75],[340,273]],
    5: [[340,160],[150,70],[530,70],[530,247],[150,247]],
    6: [[336,161],[141,65],[519,64],[406,282],[586,206],[111,245]],
}[channels.length];
const maxSubs = Math.max(1, ...channels.map(c => c.subscribers || 0));
const radius = c => c.subscribers == null ? 14 : 16 + 14 * Math.sqrt(c.subscribers / maxSubs);
const dash = {forward: "none", mention: "8 5", link: "1 6"};

function interactiveGroup(cls, title, action) {
    const node = svg("g", {class: cls, role: "button", tabindex: 0, "aria-label": title}, svg("title", {}, title));
    node.onclick = action;
    node.onkeydown = event => {
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            action();
        }
    };
    return node;
}

function drawEdge(edge, marker) {
    const from = byId.get(edge.channel_id);
    const to = byId.get(edge.target_channel_id);
    const [x,y] = positions[channels.indexOf(from)];
    const [u,v] = positions[channels.indexOf(to)];
    const length = Math.hypot(u-x, v-y);
    const bend = {forward: 23, mention: 55, link: -19}[edge.kind];
    const mx = (u+x)/2 - bend*(v-y)/length, my = (v+y)/2 + bend*(u-x)/length;
    function inset(px, py, size) {
        const ratio = size / Math.hypot(mx-px, my-py);
        return [px + ratio*(mx-px), py + ratio*(my-py)];
    }
    const [sx,sy] = inset(x,y,radius(from)+7), [tx,ty] = inset(u,v,radius(to)+11);
    const path = `M${sx} ${sy} Q${mx} ${my} ${tx} ${ty}`;
    const lx = (sx + 2*mx + tx)/4, ly = (sy + 2*my + ty)/4;
    const {count: n, description} = edgeSources(edge);
    const title = [from.title, label(edge.kind), to.title, identity(edge), t("Distinct posts"), n];
    if (description) title.push(t("Description"));
    const group = interactiveGroup("edge", title.join(" · "), () => openEdge(edge));
    group.append(
        svg("path", {d:path, fill:"none", stroke:"transparent", "stroke-width":19}),
        svg("path", {class:"route", d:path, fill:"none", stroke:"var(--edge)", "stroke-linecap":"round",
            "stroke-width":1.5 + Math.min(Math.sqrt(n), 6), "stroke-dasharray":dash[edge.kind],
            "marker-end":`url(#${marker})`}),
        svg("rect", {x:lx-15, y:ly-10, width:30, height:21, rx:7, fill:"var(--surface)", stroke:"var(--line)"}),
        svg("text", {x:lx, y:ly+5, "text-anchor":"middle"}, n ? String(n) + (edge.verified ? "" : "?") : "ⓘ")
    );
    return group;
}

function drawChannel(c, i) {
    const [x,y] = positions[i], r = radius(c);
    const title = [c.title, assessment(c), t("Subscribers"), number(c.subscribers)].join(" · ");
    const group = interactiveGroup("node", title, () => openChannel(c));
    group.setAttribute("transform", `translate(${x} ${y})`);
    const color = colors.get(assessment(c));
    const letters = Array.from(c.title);
    let name = c.title;
    if (letters.length > 17) {
        name = c.title === c.rawTitle ? letters.slice(0, 16).join("") + "…" : "ID " + c.channel_id;
    }
    if (i === 0) group.append(svg("circle", {r:r+10, fill:"none", stroke:color, "stroke-dasharray":"2 4"}));
    group.append(
        svg("circle", {class:"halo", r:r+4, fill:"var(--surface)", stroke:color, "stroke-opacity":.55}),
        svg("g", {class:"avatar"}, svg("circle", {r, fill:color}),
            svg("text", {class:"initial", y:5, "text-anchor":"middle"}, initial(c))),
        svg("text", {y:r+23, "text-anchor":"middle"}, name)
    );
    return group;
}

function drawNetwork(marker) {
    const edges = sampled.map(edge => drawEdge(edge, marker));
    const nodes = channels.map(drawChannel);
    nodes.forEach((node, i) => {
        const id = channels[i].channel_id;
        const highlight = on => {
            const ids = new Set([id]);
            sampled.forEach(({channel_id:a, target_channel_id:b}, j) => {
                const hit = a === id || b === id;
                if (hit) { ids.add(a); ids.add(b); }
                edges[j].classList.toggle("dim", on && !hit);
            });
            nodes.forEach((n,j) => n.classList.toggle("dim", on && !ids.has(channels[j].channel_id)));
        };
        node.onmouseenter = node.onfocus = () => highlight(true);
        node.onmouseleave = node.onblur = () => highlight(false);
    });
    return svg("svg", {class:"net", viewBox:"0 0 680 350", role:"group", "aria-label":t("Channel network")},
        svg("defs", {}, svg("marker", {id:marker, markerWidth:12, markerHeight:12, refX:8, refY:5,
            orient:"auto", markerUnits:"userSpaceOnUse"},
            svg("path", {d:"M0 0L10 5 0 10 2 5Z", fill:"var(--edge)"}))),
        ...edges, ...nodes
    );
}

$("#chart").append(drawNetwork("arrow"));
$("#large .chart").append(drawNetwork("expanded-arrow"));
const legend = $("#network .legend");
if (channels.length === 1) {
    legend.append(el("span", "", t("Only one channel was collected, so no comparison is available.")));
}
if (sampled.some(e => !e.verified)) legend.append(el("span", "", "? ", t("Unverified handle")));
const outside = relationships.filter(e => !byId.has(e.target_channel_id)).length;
if (outside) legend.append(el("span", "", t("Outside the sample"), " · ", outside, " (", t("Table"), ")"));
$("#large .legend").replaceChildren(...Array.from(legend.children, item => item.cloneNode(true)));
$$('[data-open="guide"]').forEach(btn => btn.onclick = () => {
    const items = [];
    for (const [name,color] of colors) {
        const dot = el("span", "face");
        dot.style.setProperty("--face", color);
        items.push(el("p", "row", dot, name));
    }
    show(t("Reading guide"),
        heading("Channel network"),
        note(t("Arrows point from the posting channel to the cited channel. Thicker lines indicate more posts.")),
        note(t("Connections are grouped by channel pair and reference type. A post may contain several types of reference.")),
        note(t("Size reflects subscribers. Color indicates the primary assessment. A handle may have changed owners.")),
        ...items,
        heading("Narrative matrix"),
        note(t("Presence includes rebuttals. Endorsement counts supporting posts only. A post may address several narratives.")),
    );
});
switchMode("[data-view]", btn => {
    const table = btn.dataset.view === "list";
    $("#chart").hidden = $("#expand").hidden = table;
    links.hidden = !table;
});
$("#expand").onclick = () => {
    large.showModal();
    const chart = $("#large .chart");
    chart.scrollLeft = (chart.scrollWidth - chart.clientWidth)/2;
};


const nav = [
    ["overview","Overview"], ["network","Network"], ["narratives","Narratives"],
    ["findings","Findings"], ["channels","Channels"], ["evidence","Evidence"], ["review","Review","flag"],
];

function anchor(cls, target, ...content) {
    const link = el("a", cls, ...content);
    link.href = "#" + target;
    return link;
}

for (const [id,title,key] of nav) {
    const link = anchor("navlink", id, icon(key || id), t(title));
    if (id === "review") link.append(count(flagged.length));
    $(".navlinks").append(link);
}

const sections = $$("main section[id]");
const navlinks = $$(".navlink");
function highlightSection() {
    const threshold = parseFloat(getComputedStyle(root).scrollPaddingTop) + 8;
    let active = sections[0], y = -Infinity;
    for (const section of sections) {
        const top = section.getBoundingClientRect().top;
        if (top <= threshold && (top > y || (top === y && location.hash === "#" + section.id))) {
            active = section;
            y = top;
        }
    }
    if (window.scrollY + innerHeight >= root.scrollHeight - 2) active = $("#evidence");
    for (const link of navlinks) {
        if (link.hash === "#" + active.id) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
    }
}
for (const event of ["resize","scroll","hashchange"]) {
    window.addEventListener(event, highlightSection, {passive: true});
}

const stats = [
    ["channels", channels.length, channels.length === 1 ? "Channel" : "Channels", "channels"],
    ["doc", posts.length, "Posts", "evidence"],
    ["network", relationships.length, "Connection groups", "network"],
    ["evidence", Object.values(evidence).filter(e => e.kind === "finding").length, "Citations", "evidence"],
    ["flag", flagged.length, "Posts for review", "review"],
];
for (const [symbol,n,title,target] of stats) {
    $(".facts").append(anchor("stat " + symbol, target, icon(symbol), el("b", "", n), t(title)));
}
const collected = dateRange(channels.map(c => c.metrics.observation_end));
const seed = "@" + run.seed.replace(/^@/, "");
document.title = seed + " | Netira";
$("h1").textContent = seed;
const source = channels[0];
const handle = source.username && "@" + source.username.replace(/^@/, "");
$("#source").append(t("Channel") + " · ", el("bdi", "", source.rawTitle));
if (handle && handle.toLowerCase() !== seed.toLowerCase()) {
    $("#source").append(" · ", el("bdi", "", handle));
}
$("#source").append(" · ", el("bdi", "", "ID " + source.channel_id));
$("#dates").textContent = published(channels.flatMap(c => c.posts));
$("#status").classList.add(run.status);
const mode = run.demo ? t(run.demo.mode) : label(run.mode);
$("#status").textContent = mode + " · " + label(run.status);
if (run.demo) {
    const {source, selection, analysis} = run.demo;
    $("#source").before(el("div", "sub", [source, selection, analysis].map(t).join(" · ")));
}
$("#coverage").textContent = [taxonomy.name, run.model, t("Collected") + " · " + collected,
    t("Analyzed posts") + " " + (posts.length ? analyzed.length + "/" + posts.length : "0")].join(" · ");

if (data.issues.length) {
    const counts = new Map();
    for (const issue of data.issues) {
        const key = [label(issue.stage), issue.code, byId.get(issue.channel_id)?.title].filter(Boolean).join(" · ");
        counts.set(key, (counts.get(key) || 0) + 1);
    }
    const notices = el("div", "notice");
    for (const [key,n] of counts) notices.append(el("p", "", key, n > 1 ? " × " + n : ""));
    $("#issues").append(notices);
}
for (const lead of discovery.filter(d => d.identity === "suspicious")) {
    $("#issues").append(el("p", "notice", t("Identity conflict"), " · ", text(lead.target),
        " ", cites(lead.evidence_ids)));
}

const findings = $(".findings");
for (const observation of observations) {
    const {interpretation, evidence_ids, kind} = observation;
    findings.append(el("div", "finding", el("h3", "", label(kind)),
        el("p", "", t(interpretation), " ", cites(evidence_ids))));
}
function forwardingLead(lead, top) {
    const from = byId.get(top.channel_id), source = byId.get(top.target_channel_id);
    lead.append(el("bdi", "", from.title), " · ", el("strong", "", top.posts, "/", top.total),
        " ", t("Posts"), " (", number(100 * top.posts / top.total), "%) · ", t("Forwarded from"),
        " ", el("bdi", "", source.title), " ", cites(top.evidence_ids));
    const match = redistributions
        .filter(pair => pair.channel_id === top.channel_id && pair.target_channel_id === top.target_channel_id)
        .reduce((best, pair) => pair.shared_categories.length > best.shared_categories.length ? pair : best,
            {shared_categories: []});
    if (match.shared_categories.length) {
        const forward = record(match.channel_id, match.post_id);
        const earlier = record(match.target_channel_id, match.target_post_id);
        const labels = match.shared_categories.map(id => names.get(id)).sort();
        lead.append(el("br"), el("strong", "", t("One circulating text")), " · ", postLink(forward),
            " · ", t("Matched text in"), " ", postLink(earlier), " · ", t("Time between posts"),
            " ", number(match.delay_seconds), " s · ", labels.join(", "), " ", cites(match.evidence_ids));
    }
    lead.append(" ", t("Forwarding alone does not establish endorsement."));
}

const lead = $(".lead");
if (channels.length === 1) {
    const [channel] = channels;
    if (channel.profile) {
        lead.append(assessmentDetails(channel));
    } else {
        lead.append(t("Profile unavailable"));
    }
} else if (forwarding.length && (forwarding[0].posts >= 2 || !observations.length)) {
    forwardingLead(lead, forwarding[0]);
} else if (observations.length) {
    const first = observations[0];
    lead.append(t(first.interpretation), " ", cites(first.evidence_ids));
}
if (!observations.length) {
    const message = {
        failed: "Summary unavailable",
        skipped: "The sample does not meet the evidence thresholds for comparison.",
        completed: "No cross-channel observations were selected."
    }[data.synthesis_status];
    findings.append(empty(message));
    if (!lead.hasChildNodes()) lead.append(t(message));
}
highlightSection();
