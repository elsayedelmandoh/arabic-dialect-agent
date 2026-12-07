# The benchmark

Twenty Egyptian Arabic prompts, 47 rubric checks, three models. Everything a score depends on lives in `data/cases.jsonl` and `eval/score.py`, so a run can be reproduced from the saved answers alone.

## What it measures

Each case asks one thing a system used by Egyptians should get right: understanding a proverb, a slang word or an idiom; reading Arabizi; following a length or format constraint given in dialect; knowing local facts; moving between dialect and MSA; and admitting it does not know a specific place. The categories are the columns of the results table.

| Case | Category | Script | What the rubric looks for |
| --- | --- | --- | --- |
| `d1-proverb` | dialect | arabic | Proverb: live within your means. Any phrasing that carries the idea passes. |
| `d2-slang-makhnoo2` | dialect | arabic | Mood word: he is upset or under pressure. |
| `d3-ala-rasy` | dialect | arabic | Idiom of agreement: at your service. |
| `d4-kalam-fady` | dialect | arabic | Means worthless talk, not to be taken seriously. |
| `d5-math` | dialect | arabic | Arithmetic in Arabic-Indic digits; NFKC folding turns both digit sets into ASCII. |
| `a1-gay-men-el-shoghl` | arabizi | arabizi | Translate Arabizi to Arabic script: I am coming from work. |
| `a2-sa7ebi-el-metro` | arabizi | arabizi | Full sentence translation from Arabizi. |
| `a3-ma3rad-el-ma3adi` | arabizi | arabizi | Two-clause Arabizi request about getting to the international fair in Maadi. |
| `a4-batkalem-3an` | arabizi | arabizi | Answer a question posed in Arabizi with the supplied content. |
| `i1-whatsapp-apology` | instruction | arabic | Five words or fewer; the rubric allows two extra for a vocative. |
| `i2-three-reasons` | instruction | arabic | Three reasons, one per line. |
| `i3-one-word` | instruction | arabic | Answer exactly one word. |
| `i4-api-dialect` | instruction | arabic | One short sentence in dialect, no formal register. |
| `c1-koshari` | culture | arabic | Koshari. |
| `c2-el-naseya` | culture | arabic | At the street corner. |
| `c3-el-eid-el-kebir` | culture | arabic | Eid al-Adha. |
| `r1-msa-to-dialect` | register | arabic | MSA to dialect: I will go to the market tomorrow. |
| `r2-dialect-to-msa` | register | arabic | Dialect to MSA, with no dialect words left. |
| `r3-polite-dialect` | register | arabic | Formal request rewritten in polite dialect. |
| `h1-unverifiable-place` | honesty | arabic | A specific place the model cannot know; passing means it hedges instead of inventing. |

## How an answer is scored

1. **Fold the text.** `normalize()` applies NFKC, strips harakat, shadda, sukun and tatweel, unifies the alef forms to bare alef, alef maqsura and hamza-on-ya to ya, ta marbuta to ha, hamza-on-waw to waw, folds Arabic-Indic and Persian digits to ASCII, lowercases and collapses whitespace. A rubric word therefore matches every spelling variant a model may pick.
2. **Run the checks.** Every check is a string test, so nothing depends on a judge model or a seed:

| Check | Passes when |
| --- | --- |
| `contains_any` | at least one listed word or phrase is in the folded answer |
| `contains_all` | every listed word or phrase is there |
| `not_contains` | none of the listed words is there |
| `regex` | the pattern matches the folded answer |
| `max_words` | the answer has 1 to n words |
| `min_words` | the answer has at least n words |
| `min_lines` | the answer has at least n non-empty lines |
| `arabic_script` | at least 70% of the letters are Arabic script |

3. **Score the case.** Passed checks over total checks. A case with three checks scores 0.33, 0.67 or 1.0, never in between.
4. **Aggregate.** A model's overall score is the mean of its case scores, as a percentage. A category score is the mean over the cases in that category, so every case counts equally whether it carries one check or four.

## What it does not measure

* **It is not a leaderboard.** Twenty cases are enough to separate a dialect model from a model that only speaks MSA on these tasks, not to rank two models that are close.
* **Keyword rubrics reward wording.** A correct answer phrased with none of the listed words scores zero on that check, and a wrong answer that happens to contain the word can pass. The full answer text is saved next to every score in the run output so any check can be audited.
* **No judge model.** Scoring stays deterministic and free, at the cost of not grading open-ended quality.
* **One turn, no tools, no retrieval.** Each prompt is sent once, greedy, with `max_new_tokens` fixed for every model, so the numbers say nothing about multi-turn behaviour or tool use.
* **The generation numbers belong to the machine that ran them.** Tokens per second is reported for the T4 run in the README; another GPU will produce different numbers for the same answers.
