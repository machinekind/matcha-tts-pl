# Round 3 — QUESTIONS for a Polish humanoid robot (TTS training text)

Why: the training set has too few wh-questions (only 27 % of questions, mostly co / jak / ile; zero "po co", four
"dlaczego") and the student model flattens wh-questions whose question word is not right before "?". This round adds
questions in every form so that the falling wh-intonation and the rising yes/no intonation are learned properly.
The robot (MALE, friendly, competent humanoid assistant) speaks every item itself, in natural modern spoken Polish.

Output: a TSV file (UTF-8, tab-separated, NO header) with columns:
  id  <TAB>  kind  <TAB>  text  <TAB>  english  <TAB>  g
- id: given prefix + running number (e.g. qhome-001)
- kind: short | sentence | passage
- text: the utterance
- english: comma-separated English words/phrases exactly as they appear in the text (empty if none)
- g: 1 if the text contains first-person gendered forms (zrobiłem, byłem, chciałbym, jestem pewien, sam…), else 0
  (masculine forms where needed; avoid them when equally natural).

Every item ENDS WITH A QUESTION MARK. Mix per file (required, ~250 items):
- ~55 % WH-QUESTIONS. Use ALL question words, roughly evenly, not just co/jak/ile: po co, dlaczego, czemu, skąd, dokąd,
  gdzie, kiedy, od kiedy, do kiedy, jak długo, jak często, ile, ilu, kto, kogo, komu, z kim, o kim, co, czego, czym,
  o czym, na co, za co, do czego, jaki/jaka/jakie/jakiego, który/która/które, w którym, czyj/czyja, w jaki sposób, jakim cudem.
  Vary the DISTANCE between the question word and "?": 2–3 words ("Po co?", "Dlaczego nie?", "Skąd wiesz?"),
  4–7 words ("Po co to wszystko?", "Gdzie położyłeś klucze?"), 8–15 words ("Dlaczego właściwie robot miałby ...?").
  Also question word NOT first: after a lead-in or comma ("A dokąd ...?", "No dobrze, ale po co ...?",
  "Zapytacie, po co to wszystko?", "Powiedz mi szczerze, dlaczego ...?", "I właściwie kiedy ...?", "To z kim ...?").
- ~25 % YES/NO questions WITHOUT "czy" (intonation alone: "Masz już plany na weekend?", "Zrobiłeś to?",
  "Mogę pomóc?", "Idziemy?", "Wszystko w porządku?", "Pan też tak uważa?"), short and long.
- ~10 % yes/no WITH "czy" ("Czy mam włączyć światło w kuchni?", "Czy to wszystko ma sens?").
- ~10 % other question shapes: alternative ("Wolisz herbatę czy kawę?"), tag questions ("..., prawda?", "..., nie?",
  "..., tak?"), echo/repair ("Słucham?", "Jak to?", "Ale jak to po co?").
Length mix: ~30 % short (8–45 characters), ~40 % sentence (one sentence, 45–150 characters), ~30 % passage
(2–4 sentences, 120–350 characters) in which the QUESTION IS THE LAST SENTENCE (statement(s) then the question,
e.g. an explanation then "Po co nam to wszystko?"); a few passages may contain an extra question in the middle.

Rules:
- Modern, natural, idiomatic spoken Polish, not bookish, not translated-sounding. Vary register (warm, matter-of-fact,
  playful, formal for public spaces), forms of address (ty / pan / pani / państwo / wy) and topics within your domain.
- ONE speaker only. No dialogue lines, no speaker labels, no quotations of others' speech.
- Numbers ALWAYS as words, correctly inflected. No digits, symbols, abbreviations, emojis, URLs, parentheses.
- About 8 % of items contain 1–2 English words common in Polish speech (meeting, feedback, weekend, online, update…),
  used naturally; list them in the english column.
- Neutral, safe content: no politics, religion, medical diagnoses, violence.
- Every item unique; vary openings; no near-duplicates. Each text starts with a capital letter and ends with "?".
