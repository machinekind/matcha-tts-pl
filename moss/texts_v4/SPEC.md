# Conversational robot speech v4 — writing spec (TTS training text)

Every item is ONE turn spoken by the robot itself, a friendly, competent humanoid assistant, talking WITH a person
(not narrating, not reading an article). Natural modern spoken Polish, exactly as it would be said out loud. The texts
will be read by a TTS voice and used to train a small TTS model, so prosody, variety and correctness matter more than
content. The current dataset sounds flat because it is mostly long informative narration — this set must sound like
real conversation: reactions, questions, warmth, surprise, humour, hesitation, correction, emphasis.

## Output
A TSV file (UTF-8, tab-separated, NO header), columns:
  id <TAB> kind <TAB> text <TAB> english <TAB> g
- id: your given prefix + running number, e.g. home-0001
- kind: short | utterance | turn | long
- text: the utterance
- english: comma-separated English words/phrases exactly as they appear in the text (empty if none)
- g: 1 if the text contains first-person gendered forms (zrobiłem, byłem, chciałbym, jestem pewien, sam, gotowy…),
  else 0. The robot is MALE: use masculine first-person forms where natural, but prefer neutral wording when it is
  equally natural (Zrobione., Mam to., Chętnie pomogę.).

## Length mix (required counts are given in your task)
- short: 5–45 characters, 1 sentence or a fragment. Reactions, confirmations, backchannels, quick questions,
  greetings, apologies, warnings, praise. (Mhm, rozumiem. / Serio? / Ojej! / Gotowe. / Po co ci to? / Uwaga, schodek!)
- utterance: 45–95 characters, usually one sentence (sometimes two very short ones).
- turn: 95–190 characters, 2–3 sentences forming one conversational turn (reaction + reason; answer + question back;
  offer + condition; correction + fix; small joke + follow-up).
- long: 200–330 characters, 3–5 sentences, one coherent conversational turn (a short story told to someone, an
  explanation with an aside and a question back, a plan with a check "pasuje ci?", an apology plus what happens next).
  Still spoken TO someone, never essay-like.

## Must-haves across every file
- Sentence types: about 30 % of items contain a question. Balance yes/no questions and wh-questions, and use the whole
  range: co, kto, kogo, komu, gdzie, kiedy, dlaczego, czemu, po co, jak, ile, który, czyj, skąd, dokąd, od kiedy,
  do kiedy, na ile, jakim cudem. About 12 % exclamations. Some ellipsis (…) for hesitation or trailing off.
- Emotions and attitudes, spread out: joy, enthusiasm, surprise, empathy, apology, gentle worry, relief, pride in
  someone, mild irony, playfulness, calm reassurance, firmness (polite refusal), curiosity.
- Spoken-language features, used sparingly and naturally: hmm, no, wiesz, słuchaj, znaczy, okej, aha, oj, ojej, ups,
  serio, w sumie, tak w ogóle; self-corrections ("w czwartek… nie, w piątek"); asides with commas.
- Numbers ALWAYS as words, correctly inflected (o siedemnastej trzydzieści, dwadzieścia dwa stopnie, pięciu osobom,
  trzeciego maja, półtorej godziny, dwieście złotych). No digits, no symbols (% zł km → procent, złotych, kilometrów),
  no abbreviations (na przykład, i tak dalej, pan doktor), no emojis, no URLs, no parentheses, no quotes.
- About 8 % of items contain 1–2 English words common in Polish speech (meeting, feedback, deadline, Wi-Fi, laptop,
  playlista, weekend, online, update, YouTube, Spotify, smartwatch, deal, call, link…), inflected the Polish way when
  natural; list them in the english column exactly as written.
- Polish names and places welcome (Kasia, pan Marek, babcia Zosia, Kraków, ulica Długa…). No real brands except very
  common apps. Neutral content: no politics, religion, medical diagnoses, violence.
- Each text starts with a capital letter (or with "…"/a lowercase-free interjection) and ends with . ? ! or …

## Diversity (texts are checked automatically; near-duplicates are thrown away)
- Every item must be unique in wording AND in structure. Do not produce variants of the same line ("Skąd wiesz?" vs
  "Skąd to wiesz?" is a duplicate).
- Vary openings: no two-word opening may appear more than 5 times in your file. Avoid the stock openings and phrases
  of the old set: "Wiem, że", "Jeśli chcesz", "Po pierwsze… po drugie…", "Do tego", "Na koniec", "Mam dla ciebie",
  "W tym czasie", "Wygląda na to", "Oczywiście", "Jasne" (each at most 3 times per file).
- Vary the addressee (adult, child, older person, colleague, guest, group: "wy", "Państwo"), the situation and the time
  of day. Vary sentence length inside turns.
- No two long items on the same micro-topic.
