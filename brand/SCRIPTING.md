# Writing a Hidden Why episode

Benchmarks (2026-10-26, /Users/friday/.temp/.cache/rb/benchmarks/NOTES.md): The Infographics Show for long-form
(median 396K views), Zack D. Films for Shorts (median 10M).

## Voice
The narrator is the smartest friend in the room: second person, short sentences, no lecture.
Open a loop in the first 5 seconds ("If you just said Santa, you're not alone. And it's backwards."),
and close it only in THE REVEAL. Every section ends on a question or a turn ("But here's the problem.").
Shocking is good, untrue never: every fact checked against 2+ sources, listed in meta.json.

## Structure (sections and music stay as they are)
cold_open (3-4 shots, the myth + the stakes) -> sting -> THE ORDINARY (why nobody notices) ->
THE STORY (people, places, dates; time anchors like "By 9:45 AM...") -> THE REVEAL (the twist,
shown with a code-drawn diagram) -> TODAY -> outro (one-line answer, "That's the hidden why", next episode tease).

## Length
Target 8-12 minutes from episode 5 on (about 1,200-1,700 words, 50-80 shots); a new picture every 6-10 s.

## Pictures
Shot-specific prompts: name the subject, place, era, light and camera; negatives for logos/text/brands.
Numbers, dates, maps and labels are never painted: use a diagram (pipeline/diagram.py).

## Title and thumbnail
Title: a plain question or a stakes statement with a time anchor; 40-70 characters.
Thumbnail: `"layout": "face"`: `plane` is ONE person with an extreme emotion (shock, panic, disbelief)
filling the frame, painted for the topic; `text` is a 2-4 word statement, one *word* in yellow
("IT WAS *NEVER* SANTA"); optional zoom bubble with the key detail.

## Description
YouTube description 300+ characters for every video, Shorts too (the dashboard refuses to queue
shorter ones): the hook line, 2-3 sentences of the real explanation (myth vs truth), the channel
line, then hashtags.

## Engagement rules (owner, 9 Nov 2026: US audience, highest RPM; was India, 31 Oct)
- Shot 1: the most surprising fact in under 3 s, over a bright close-up (a face, an eye, the strange object), never a dark wide scene.
- Topics US viewers see in their own lives first (homes, cars, stores, food, everyday objects); nothing only people outside the US, UK, Canada and Australia would know.
- The last line flows back into the first, so the Short loops.
- 25-40 s. Shorts are cut every ~2 s automatically (build.py Split), with a whoosh on each cut and a hit on the reveal.

## Reach rules (owner, 31 Oct 2026, from the first week's numbers)
Winners (1,100-1,300 views): golf ball dimples, bubble wrap, jeans pocket: objects viewers own. Losers
(2-23 views): obscure history and disasters, and repeats (airplane windows 5x). Viewers left at 34-36%.
- Topics: everyday objects, the body, food and things seen daily ("Why does your ___ ___?"). No history,
  disasters or far-away places.
- Never repeat a topic or a near-twin of one: check every slug in episodes/ first.
- 20-30 s (55-80 words). Hold the answer until the second-last line; every line before it raises the stakes.
- The second-last line flows back into the first (loop). The LAST line is always exactly
  "Subscribe for a new why every day." (Hindi: "रोज़ एक नया 'क्यों' जानने के लिए सब्सक्राइब करो।"). Say subscribe, never follow.

## Engagement + learning loop (owner, 1 Nov 2026: fully automatic)
- Read `config/learnings/hidden-why.md` (the weekly review's findings from our own numbers) before writing; follow it.
- Every Short's meta.json carries `youtube.comment`: one short question viewers will answer, ending with 👇. The dashboard posts it as the channel's comment once the Short is live and adds the Short to its series playlist.
