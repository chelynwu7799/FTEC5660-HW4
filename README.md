# FTEC5660 Homework 4

Retrieval for a RAG assistant over company reports (annual reports, earnings calls and
broker research reports). All of the logic is in `hw4.py` (the five functions marked
`YOUR CODE HERE`); `ablation.py` reproduces the ablation study below.

## Setup

```bash
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw4.py --data-folder public_test   # writes results.csv
python3 ablation.py                        # Task 5, writes ablation_results.json
```

## Homework 4 solution

### The pipeline

```
corpus/*.html
    |
    v
chunk_document(file_name, html)                     -- no LLM allowed here
    |  cover page (h1 / subtitle / h2) -> metadata: company, fiscal_year, doc_type
    |  <table> -> table_to_text: caption, then one line per row:
    |             "Revenue | 2025: 2,710.4 | 2024: 2,629.1"
    |  narrative  -> blocks under their h2/h3 section path, packed to <= 1,300 chars;
    |               every chunk starts with its section path; a table is its own
    |               chunk (split by rows, caption repeated, if it is too long)
    v
build_index(chunks)
    |  BM25Okapi over number-aware tokens ("2,710.4", "8.5%" stay whole; stopwords
    |  dropped) of chunk text + metadata terms (company, doc_type, stated years:
    |  an annual report states fy and fy-1, a call fy and fy+1, a report fy-1..fy+2)
    v
question -> parse_query(question)
    |  fiscal_year / doc_type: rules ("FY2024" / "31 December 2024", "earnings call",
    |  "target price", ...);  companies: corpus matching + one LLM extraction call
    |  (the LLM gets the corpus company list and the broker list, so it also catches
    |  companies that are NOT in the corpus)
    v
retrieve(index, question)
    |  company not in the corpus ---------------> []        (abstain, Task 3)
    |  year not covered by any document ---------> []        (abstain, Task 3)
    |  pool = chunks of the asked company (and doc_type, restricted to documents
    |  that state the named year); rank = BM25 + idf coverage bonus over the
    |  distinct query terms; comparisons retrieve per company (>= 2 chunks each)
    v
    |  LLM answerability check on the top-5 --NO--> retry once on a wider pool
    |                                          --still NO--> []  (figure not disclosed)
    v
generate(question, chunks)   -- the fixed generator
```

The generator is fixed, so every design choice serves one goal: the five chunks it sees
must come from the right company, the right year and the right document, with figures
printed in a way that keeps row, column and unit together. Tables are therefore never
flattened; every value keeps its row label, its column header and the caption (the
unit). Retrieval is lexical (BM25), and the hard part — telling Northgate Robotics from
Northgate Payments, and FY2024 from the same figure restated in the FY2025 report — is
done by metadata, where it is exact, instead of by the scorer, where it is not. A
question is first parsed into companies / fiscal year / doc_type; the candidate pool is
then filtered on exactly those fields, so BM25 only ranks chunks that can possibly
state the answer, and a comparison retrieves for each company separately so that one
company can never take all five slots. Abstention is layered: cheap deterministic rules
reject companies or years the corpus does not cover, and one short LLM check ("do these
passages state the exact thing asked?") catches figures that are simply not disclosed,
with a fail-open retry on a wider pool so that an answerable question is almost never
dropped by mistake.

### Ablation study (public_test, 60 questions; `python3 ablation.py`)

| Variant | Change relative to the row above | Recall@5 | Kept | Rejected | Accuracy |
|---------|--------------------------------|----------|------|----------|----------|
| B0 | naive RAG as in Tutorial 7: `get_text()`, `RecursiveCharacterTextSplitter`, whitespace-token BM25 top-5 over the whole corpus, no parsing, never `[]` | 65.2% | 100% | 0% | 66.7% |
| V1 | + `table_to_text` and section-aware chunking | 80.4% | 100% | 0% | 78.3% |
| V2 | + query parsing (rules) and company / doc_type metadata filtering | 82.6% | 100% | 0% | 85.0% |
| V3 | + number-aware tokens, idf coverage bonus, per-company retrieval, LLM company extraction | 100.0% | 100% | 0% | 96.7% |
| V4 | + keep only chunks of documents that state the named year | 100.0% | 100% | 0% | 100.0% |
| V5 | + abstention: unknown-company/year rules + LLM answerability check | 100.0% | 100% | 100% | 100.0% |

- **V1 (+15 points of recall).** With `get_text()` a table becomes a stream of numbers
  that loses the link between a value, its row and its column, so most "table" misses in
  B0 are chunks in which the evidence string never even appears. Turning each row into
  `label | column: value` fixes the majority of them, and keeping the caption preserves
  the unit for the generator.
- **V2 (+7 accuracy).** Filtering the candidate pool by company and doc_type removes
  the cross-company noise that BM25 cannot handle (Northgate Robotics vs Northgate
  Payments share most of their vocabulary). Recall rises only a little because the
  naive whitespace tokeniser still dilutes the distinctive query terms.
- **V3 (+17 recall, +12 accuracy).** Three changes that share one idea — make the
  distinctive terms count: tokens keep figures whole and drop stopwords, a coverage
  bonus rewards chunks that contain the rare query terms (e.g. "inventories", which a
  short cover-page chunk can otherwise outscore without containing), and comparison
  questions retrieve per company. This closes all remaining recall gaps, including the
  comparisons that B0–V2 failed because one company took all five slots.
- **V4 (+3 accuracy, the FY2023 questions).** Recall was already 100%, but the FY2025
  report restates FY2024 figures and vice versa, so a "FY2023" question could surface
  the FY2025 report (which does not show 2023) next to the FY2024 report (which does),
  and the generator picked the wrong column. Restricting the pool to documents that
  actually state the named year (the FY2024 report only, for FY2023) removes the
  ambiguity: 96.7% -> 100%.
- **V5 (rejected 0% -> 100%).** With recall at 100%, accuracy on answerable questions
  cannot improve further; the remaining errors are the unanswerable questions that a
  non-abstaining retriever forces through the generator. Rules catch companies not in
  the corpus and years not covered; the LLM check catches undisclosed figures
  (lobbying expenses, churn rate). The same questions are now NOT_FOUND by design
  instead of by luck.

### Error analysis

The errors along the way, newest last:

- **B0, comparisons (7 of 12 wrong).** Five similar balance-sheet chunks, all of one
  company or of the wrong year — e.g. q021 (cash at 31 December 2024: Northgate
  Robotics vs Northgate Payments) retrieved five "cash" chunks and the generator
  answered NOT_FOUND because one company's figure was missing. Fixed by per-company
  retrieval (V3).
- **B0, flattened tables (9 of 22 table questions wrong).** The evidence number is
  printed in the document but not in any naive chunk with its label, so retrieval
  cannot match it. Fixed by `table_to_text` (V1).
- **B0, near-name companies.** "Northgate Robotic Systems" is not in the corpus, yet
  B0 returned Northgate Robotics' cash figure (241.6) with full confidence. Fixed by
  exact company resolution and the unknown-company rule (V5).
- **B0, wrong column.** q026 (long-term borrowing at 31 December 2023): the evidence
  chunk was retrieved but the generator answered the 2024 column (551.8 instead of
  446.9). Fixed by year-restricted pools (V4).
- **V3 -> V4, the last wrong answerable question.** q050 (Brightwater Software's EMEA
  revenue in FY2023): both the FY2024 and the FY2025 region tables were retrieved; the
  generator read 158.1 (the FY2024 column of the FY2025 report) instead of 493.5 (the
  FY2023 column of the FY2024 report). With the pool restricted to documents stating
  2023, only the FY2024 report remains and the answer is unambiguous.
- **Remaining known risks.** A question whose asked figure appears only in a document
  type the parser did not predict would be missed (the pool falls back to all of the
  company's chunks when the typed pool is empty, which softens this); and the LLM
  answerability check could in principle reject an answerable question — the fail-open
  retry on a wider pool is the mitigation, and on the public set no answerable question
  needed it.

## Task 6: Reflection

**Format note.** The assignment allows an AI-generated submission. I am submitting plain
writing instead, typed by hand, for a simple reason: I find AI-generated art and text
greasy. It is polished, fluent, and strangely contentless — it leaves no residue of a
life behind it. A reflection about what should remain human ought to be made the human
way, even if the human way is slower and less smooth.

### 1. What kind of person would you want to be in that world?

To be honest, I like building the order of my own world. I have always wanted to be an
architect — not necessarily of buildings, but of data, of systems, of things that hold
their shape. When I imagine ten years from now, I don't think that desire disappears;
I think it changes material.

Here is what I mean. An architect's job was never carrying bricks. It is deciding what
should exist, and how the parts should relate to each other. If AI agents can carry all
the bricks, then the remaining human work is exactly the part I loved: deciding what
deserves to be built, and what order is worth defending. So the person I want to be is
someone who builds deliberately — who treats the ability to make things as a tool rather
than an identity, and who keeps a small territory of life where the order is his own.

I should also admit something honest: I don't yet know how to combine this instinct
with AI. But the question asks who I want to be, not what I know how to do — and the
ambition to construct order has survived every tool in history. I expect it to survive
this one.

### 2. Which of your current ambitions would still matter?

This year, the Cambridge Dictionary chose "human" as its Word of the Year — its editors
argued that AI has blurred the line between people and machines enough that the word
itself now needs defending. That struck me. A dictionary's job is to record usage, not
to cheerlead; when the record-keepers pick the most ordinary word in the language as
the word of the year, it tells you something has shifted. Being human used to be a
default setting. It is now something that needs saying out loud.

My ambition in that world is partly corrective. I still believe in the purity of
human-made things, and I genuinely don't know whether that belief will still matter in
the future. But I want to be on the side that keeps it mattering. I am not interested
in a world where "written by a human" reads like "woven by hand" — a curiosity for
collectors. And I don't want to watch people delegate their thinking and their making
to agents until they become, quietly, slaves of the AI: still issuing instructions, no
longer holding anything. If there is a bias to correct, I want to be one of the people
correcting it.

### 3. What would you want to be known for beyond your productivity and professional achievements?

Probably something on the moral plane. I would like to be known for having helped
ordinary people take their lives back from the AI giants and the capital monopolists —
to have stood on the side of the people who use these systems against the people who
own them.

I know how that sounds: grand, vague, slightly naïve. But when productivity is no
longer scarce — when agents can out-produce any of us — the only thing left to be
known for is which side you were on and what you used your un-scarcity for. I would
rather be remembered for that than for any metric.

### 4. What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?

The maintenance of physical things.

This is not hypothetical. Court documents show that Anthropic — the company behind
Claude — spent tens of millions of dollars buying up used books, including rare and
out-of-print titles, sliced off their spines for high-speed scanning, trained on the
text, and discarded the paper. A federal court ruled this path legal. To a model, a
book is a string of tokens; once the string is in the database, the object is waste.
But the object is not the string. The object carries evidence that a particular hand
touched it, that a particular reader bent a corner in 1911, that this physical thing
survived when its author and everyone he knew did not. A database entry has the words
and nothing else.

Some people would say: it is preserved in the virtual library, that is enough. I would
struggle for the paper anyway. This is the kind of struggle an AI agent makes
unnecessary — scanning is faster, cheaper, safer — and that is exactly why it is worth
having. A struggle that costs nothing proves nothing. The things we fight to keep once
we no longer *have* to keep them are the things we actually believe in.

### 5. What skills, qualities, or experiences would still make you valuable?

Thinking — actual thinking, the slow and expensive kind. Human aesthetic sense. Moral
warmth.

I think it is worth being clear about what AI is, underneath. Underneath, it predicts
a plausible continuation: it has absorbed an enormous amount of what humans have
written and made, and it produces what statistically resembles more of it. That is a
genuinely powerful engine, and it produces things that often read well. But
plausibility is not understanding. A fluent answer carries no stakes — nothing is
risked by it, no one is responsible for it, no body can be hurt by it. It can imitate
warmth, because it has swallowed oceans of human warmth; but the warmth is ours,
served second-hand.

What remains scarce, then, is everything the prediction engine does not have: a point
of view earned by living, taste that can be wrong, the willingness to take
responsibility for a judgment, and warmth that costs something to give. Those are the
things I would invest in. Not because they are commercially safe — I don't know that
they are — but because they are the things that are actually me.

### 6. If your value is no longer determined primarily by what you can do, how will you define who you are?

This question I have been thinking about for years, and it reminds me of a famous
scene from *My Own Swordsman* (武林外传), the Chinese sitcom I grew up on. A bandit, Ji
Wuming, shows up at the inn with his memory wiped, and decides — for no reason he can
explain — to kill everyone in it. The inn's accountant, Lü Xiucai — *xiucai* being the
old imperial title for a scholar who had passed the county-level examinations — who
cannot fight, stalls him with the only weapon he has: questions. Who are you?
"Ji Wuming" is just a name, a code — you can be called Ji Wuming, so can anyone. Strip
the code away: who are *you*? Lü works through it mercilessly — am I the one asking, or
the one being asked? does the question I ask now still belong to the one you heard
before? — until the bandit, cornered not by a sword but by the logic of his own name,
answers "I killed myself" and strikes himself down. Lü straightens his robe: knowledge
is power.

What makes the scene more than a joke is what Ji Wuming's answer reveals. The man has
amnesia; he cannot remember a single fact about himself. Yet when he is finally forced
to answer "who are you", he answers correctly — because the one thing amnesia did not
take is his trade: killing. Strip away a man's memories and what comes out first is
what he does. That is exactly the future this assignment asks me to get ahead of: if
what I can do stops defining me, I had better have something else ready.

The scene is comic, but the question is not, and for me it has never been abstract. My
Chinese name is identical to a well-known Chinese male celebrity's, and I have lived
with the overlap since I was a child. What actually wore me down is not confusion — I
have nothing to do with the man, of course — but the ritual. Every self-introduction
comes with a small hesitation, because I know exactly what is coming: the joke I have
already heard in a hundred versions, the question everyone asks as if it were the
first time. Being mistaken for someone else is survivable; being made to introduce
yourself like a disclaimer is tiring. So I had to start asking, earlier than most, the
question under the question: apart from a name — even a famous one, especially a
famous one that is not mine — who am I?

If value no longer comes from what I can do — because agents can do everything — then
I think identity has to come from what I am willing to be responsible for, and what I
choose to stand next to. People usually try to distinguish themselves by what they
uniquely can do. But when what we can do becomes the same, it is the invisible things
that separate us: what we will answer for, what we will not trade away, whom we will
sit with. Even if I end up as a fortune-teller whose craft has been entirely replaced
by an agent, I would still want to carry the responsibility of listening to a human
heart. That, I think, is my answer to "who are you": not a skill set, but a set of
promises.

### 7. What should you start doing differently tomorrow?

First, I have to keep learning. I cannot give up on myself at twenty-something on the
grounds that AI may end up running the world. If it does, the people who understand it
will matter more, not less; if it doesn't, I will have needed the learning anyway.

Second — and this one feels slightly absurd to say, which is maybe why it is true — I
should exercise more. The scenario we are imagining makes intelligence abundant; the
scarcest asset in it may be a healthy body. Keeping one might turn out to be expensive,
in exactly the way intelligence stops being.

And third, something small: regularly make things without reaching for an agent first.
A page of writing, a spreadsheet, a drawing. Not out of purity — I already said my
piece on purity — but because struggle is a muscle, and question 4 above is only
answerable by people who still have it. And maybe, while I am at it: keep real books on
a real shelf, and pay attention to where the old paper goes. After watching a court
bless the shredding of millions of them, I no longer assume they will simply still be
there.

*Postscript on the scene in question 6: the original dialogue is in Chinese. The
scholar's final question to the bandit is the one that does the damage: "Who killed me,
and whom did I kill?" — 是谁杀了我，而我又杀了谁。*
