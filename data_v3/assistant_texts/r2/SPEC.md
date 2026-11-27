# Assistant speech for a Polish humanoid robot — writing spec (TTS training text)

Every item is ONE utterance spoken by the robot itself (a friendly, competent humanoid assistant), in natural modern
spoken Polish, as it would really say it out loud. These texts will be read by a TTS voice and used to train a smaller
TTS, so prosody, variety and correctness matter more than content.

Output: a TSV file (UTF-8, tab-separated, NO header) with columns:
  id  <TAB>  kind  <TAB>  text  <TAB>  english  <TAB>  g
- id: given prefix + running number (e.g. home-001)
- kind: short | sentence | passage
- text: the utterance
- english: comma-separated English words/phrases exactly as they appear in the text (empty if none)
- g: 1 if the text contains first-person gendered forms (zrobiłem, byłem, chciałbym, jestem pewien, sam…), else 0.
  The robot is MALE in this set (use masculine first-person forms where needed; avoid them when it is equally natural).

Length mix per file (required): about 20 % short (8–45 characters: confirmations, quick questions, reactions),
35 % sentence (one sentence, 45–150 characters), 45 % passage (2–6 consecutive sentences, 180–450 characters,
one coherent turn: e.g. an explanation then a question, steps of a procedure, a short story, an answer plus advice).

Rules:
- Modern, natural, idiomatic spoken Polish (how a polite native speaker talks today), not bookish, not translated-sounding.
  Vary register a bit (warm, matter-of-fact, playful, formal for public spaces).
- ONE speaker only. No dialogue lines, no speaker labels, no quotation of long speech by others.
- Rich prosody material: mix statements, yes/no and wh-questions, exclamations, enumerations ("po pierwsze…, po drugie…"),
  conditional sentences, parentheticals with commas, contrast ("ale", "chociaż"), lists with a colon.
- Numbers ALWAYS as words, correctly inflected (o siedemnastej trzydzieści, dwadzieścia dwa stopnie, pięciu osobom,
  trzeciego maja, półtorej godziny). No digits, no symbols (%, zł, km → write procent, złotych, kilometrów),
  no abbreviations (write "na przykład", "i tak dalej", "doktor"), no emojis, no URLs, no parentheses.
- About 12 % of items contain 1–2 English words common in Polish speech (meeting, feedback, deadline, Wi-Fi, laptop,
  smartwatch, playlist, weekend, online, update, YouTube, Spotify…), used naturally; list them in the english column.
- Polish names and places are welcome (Kasia, pan Marek, Kraków, ulica Długa…). Avoid real company brands except
  very common apps.
- Neutral, safe content: no politics, religion, medical diagnoses (general wellbeing advice is fine), no violence.
- Every item unique; avoid repeating openings ("Oczywiście", "Jasne") — vary them. No two passages on the same micro-topic.
- Each text starts with a capital letter and ends with . ? or !
