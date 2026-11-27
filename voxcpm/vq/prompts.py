"""
VoxCPM2 voice-design prompt bank (E77). One goal: move away from flat, averaged intonation toward natural, rich, varied,
conversational, human prosody. Ids: f/m + style + number. Styles: "direct" (attribute lists, rephrasings of the user's seed
prompt), "scene" (an evocative persona / situation), "base" (the descriptions behind the published voices, for reference).
"""

ANCHOR_TEXT = ("Dzień dobry. Jestem asystentem, który pomaga w codziennych sprawach: przypominam o spotkaniach, odpowiadam "
               "na pytania i opowiadam, jaka będzie pogoda. Wszystko jasne?")

# Anchor texts. The anchor's prosody is copied into every cloned clip (anchor + continuation), and the a0 enumeration
# is flat by design. Each new anchor packs several intonation shapes into ~10 s: exclamation, yes/no rise,
# wh-question fall, contrast, suspense pause, emphasis, tag question. Gender-neutral (no first-person past tense), so the
# same text serves female and male voices. a0 = the anchor of the published voices (reference).
ANCHORS = {
    "a0": ANCHOR_TEXT,
    # warm greeting -> suspense -> wh-question -> emphatic exclamation
    "a1": "Cześć! Jak dobrze cię widzieć. Słuchaj, mam dla ciebie niespodziankę… ale najpierw powiedz, jak minął ci dzień? "
          "Bo mój, szczerze mówiąc, był po prostu niesamowity!",
    # storytelling: gloomy -> sudden turn -> rhetorical question -> joy -> tag question
    "a2": "Wyobraź sobie, że rano leje deszcz i wszyscy są ponurzy, a tu nagle wychodzi słońce. I co? Cała ulica się "
          "uśmiecha! Prawda, że to piękne?",
    # the assistant's own domain, but alive: news -> yes/no offer -> contrast -> reassurance
    "a3": "Dzień dobry! Mam dobrą wiadomość: jutro będzie ciepło i słonecznie. Może wybierzemy się na spacer? A jeśli "
          "wolisz zostać w domu, to też nie problem, na pewno coś wymyślimy.",
    # emphasis and rhythm: question -> contrastive stress -> short sequence -> agreement check -> call to action
    "a4": "Wiesz, co jest w tym najlepsze? To, że wcale nie trzeba się spieszyć. Najpierw kawa, potem rozmowa, a dopiero "
          "później obowiązki. Zgoda? No to do dzieła!",
    # the user's text (2026-10-29): greeting -> good news -> calm reassurance -> wh-question -> unhurried invitation
    "a5": "Dzień dobry! Mam dla ciebie dobrą wiadomość. Wszystko jest już gotowe i możemy spokojnie ruszać dalej. Od czego "
          "chcesz zacząć? Przyjrzyjmy się temu razem, krok po kroku, bez pośpiechu.",
}

PROMPTS = {
    # ---- female, direct ----
    "f_direct_01": "Young adult female voice, medium pitch, clear articulation, warm tone, lively conversational, rich, varied intonation, moderate speaking rate.",
    "f_direct_02": "Young woman, mid-pitched, warm and clear, natural conversational delivery with lively, expressive pitch movement and a relaxed, moderate pace.",
    "f_direct_03": "Female voice in her twenties, warm timbre, crisp diction, highly expressive melodic intonation with natural rises and falls, unhurried tempo.",
    "f_direct_04": "A young woman speaking naturally, as in a real conversation: dynamic intonation, genuine emphasis on key words, warm, full-bodied voice, moderate rate.",
    "f_direct_05": "Expressive young female speaker, rich vocal tone, wide natural pitch range, engaging and animated but never theatrical, clear and articulate.",
    "f_direct_06": "Warm, resonant female voice, late twenties, lively and engaged, varied melody across each sentence, natural pauses, conversational and human.",
    "f_direct_07": "Young female voice with deep warmth and clarity, speaking with natural, musical intonation, light smile in the voice, moderate pace, studio-quality recording.",
    "f_direct_08": "Clear young woman's voice, medium pitch, vivid and varied prosody, stressing words the way people do in everyday talk, friendly and relaxed.",
    "f_direct_09": "Natural, spontaneous-sounding young female voice, rich timbre, dynamic pitch contours, expressive yet grounded, close-mic, clean and quiet background.",
    "f_direct_10": "Female, 25 years old, warm alto-leaning mid voice, lively intonation with clear question rises, confident, conversational, moderate speed.",
    "f_direct_11": "Young adult woman, bright yet warm voice, articulate, emotionally engaged delivery with lots of melodic variation, sounds like talking to a friend.",
    "f_direct_12": "Female speaker with a full, rich, slightly husky warm voice, expressive and lively intonation, natural rhythm, never monotone.",
    # ---- female, scene ----
    "f_scene_01": "Cheerful young woman, warm smile in her voice, like a tour guide welcoming visitors on a sunny morning.",
    "f_scene_02": "A young woman telling her best friend an exciting piece of news over coffee, animated, warm, laughing slightly between phrases.",
    "f_scene_03": "A kind young primary-school teacher reading aloud to children, playful, melodic, full of curiosity and gentle emphasis.",
    "f_scene_04": "A popular radio host in her late twenties chatting on a morning show, upbeat, natural, warm, effortlessly expressive.",
    "f_scene_05": "A young woman passionately describing her favourite travel memory, eyes shining, voice rising and falling with emotion.",
    "f_scene_06": "A friendly barista greeting a regular customer, warm, playful, sincere, with a lively sing-song lilt.",
    "f_scene_07": "A young audiobook narrator bringing a story to life, rich warm voice, expressive phrasing, captivating and natural.",
    "f_scene_08": "A helpful young woman at a museum information desk, genuinely delighted to answer questions, bright, warm and engaging.",
    "f_scene_09": "A young woman leaving a cheerful, chatty voice message for her sister, relaxed, spontaneous and full of feeling.",
    "f_scene_10": "An enthusiastic young science YouTuber explaining something fascinating, curious, animated, warm and clear.",
    "f_scene_11": "A young woman hosting a cosy podcast, intimate, warm, conversational, with natural emphasis and gentle humour.",
    "f_scene_12": "A cheerful young nurse calmly reassuring a patient, warm, kind, melodic and expressive, with a smile you can hear.",
    # E83 (GPU sweep): more of the everyday, close, laughing situations the listener liked (barista, beer news, voice
    # message); some carry recording cues ("quiet room", "close microphone") to test whether they cut the baked-in noise
    "f_scene_13": "A young woman laughing with her best friend about a funny mishap at work, playful, warm, bursting with energy, recorded close in a quiet room.",
    "f_scene_14": "A lively young woman cheering on a friend before a big exam, encouraging, warm, bright, with quick little laughs, clean studio sound.",
    "f_scene_15": "A young woman telling a funny story at a family dinner, animated, warm, with natural laughter and big melodic swings.",
    "f_scene_16": "A friendly young flight attendant chatting with a passenger, warm, playful, sincere, crisp and clear, quiet cabin.",
    "f_scene_17": "A young woman excitedly describing a concert she just saw, breathless joy, varied melody, close microphone, no background noise.",
    "f_scene_18": "A friendly barista greeting a regular customer in a quiet café before opening, warm, playful, sincere, lively sing-song lilt, close-mic recording.",
    # ---- male, direct ----
    "m_direct_01": "Young adult male voice, medium pitch, clear articulation, warm tone, lively conversational, rich, varied intonation, moderate speaking rate.",
    "m_direct_02": "Young man, mid-low pitch, warm and clear, natural conversational delivery with lively, expressive pitch movement and a relaxed, moderate pace.",
    "m_direct_03": "Male voice in his late twenties, warm resonant timbre, crisp diction, expressive melodic intonation with natural rises and falls, unhurried tempo.",
    "m_direct_04": "A young man speaking naturally, as in a real conversation: dynamic intonation, genuine emphasis on key words, warm, full-bodied voice, moderate rate.",
    "m_direct_05": "Expressive young male speaker, rich baritone-leaning voice, wide natural pitch range, engaging and animated but never theatrical, clear and articulate.",
    "m_direct_06": "Warm, deep, resonant male voice, around thirty, lively and engaged, varied melody across each sentence, natural pauses, conversational and human.",
    "m_direct_07": "Young male voice with deep warmth and clarity, speaking with natural, musical intonation, light smile in the voice, moderate pace, studio-quality recording.",
    "m_direct_08": "Clear young man's voice, medium pitch, vivid and varied prosody, stressing words the way people do in everyday talk, friendly and relaxed.",
    "m_direct_09": "Natural, spontaneous-sounding young male voice, rich timbre, dynamic pitch contours, expressive yet grounded, close-mic, clean and quiet background.",
    "m_direct_10": "Male, 28 years old, warm mid-pitched voice, lively intonation with clear question rises, confident, conversational, moderate speed.",
    "m_direct_11": "Young adult man, bright yet warm voice, articulate, emotionally engaged delivery with lots of melodic variation, sounds like talking to a friend.",
    "m_direct_12": "Male speaker with a full, rich, slightly gravelly warm voice, expressive and lively intonation, natural rhythm, never monotone.",
    # ---- male, scene ----
    "m_scene_01": "Cheerful young man, warm smile in his voice, like a tour guide welcoming visitors on a sunny morning.",
    "m_scene_02": "A young man telling his best friend an exciting piece of news over a beer, animated, warm, laughing slightly between phrases.",
    "m_scene_03": "A kind young teacher explaining something to curious kids, playful, melodic, full of enthusiasm and gentle emphasis.",
    "m_scene_04": "A popular radio host in his late twenties chatting on a morning show, upbeat, natural, warm, effortlessly expressive.",
    "m_scene_05": "A young man passionately describing his favourite mountain hike, eyes shining, voice rising and falling with emotion.",
    "m_scene_06": "A friendly young bartender greeting a regular, warm, playful, sincere, with an easy, lively lilt.",
    "m_scene_07": "A young audiobook narrator bringing an adventure story to life, rich warm voice, expressive phrasing, captivating and natural.",
    "m_scene_08": "A helpful young guide at a science centre, genuinely delighted to answer questions, bright, warm and engaging.",
    "m_scene_09": "A young man leaving a cheerful, chatty voice message for his brother, relaxed, spontaneous and full of feeling.",
    "m_scene_10": "An enthusiastic young science YouTuber explaining something fascinating, curious, animated, warm and clear.",
    "m_scene_11": "A young man hosting a cosy late-night podcast, intimate, warm, conversational, with natural emphasis and gentle humour.",
    "m_scene_12": "A friendly young football commentator describing a beautiful goal to a friend, excited but warm, full of natural melody.",
    # E83 (see the female block)
    "m_scene_13": "A young man laughing with his best friend about a funny mishap at work, playful, warm, bursting with energy, recorded close in a quiet room.",
    "m_scene_14": "A lively young coach cheering on his team at half-time, encouraging, warm, energetic but friendly, clean studio sound.",
    "m_scene_15": "A young man telling a funny story at a family dinner, animated, warm, with natural laughter and big melodic swings.",
    "m_scene_16": "A friendly young waiter chatting with regulars at a small bistro, warm, playful, sincere, crisp and clear.",
    "m_scene_17": "A young man excitedly describing a concert he just saw, breathless joy, varied melody, close microphone, no background noise.",
    "m_scene_18": "A young man telling his best friend exciting news over coffee in a quiet café, animated, warm, laughing slightly between phrases, clean close-mic recording.",
    # ---- the descriptions behind the published voices (voxcpm/voices/*.json) ----
    "f_base_01": "Female, teenager, energetic, optimistic, confident, ready to help, speaks crip Polish, mid/high-pitch timbre, mid/fast tempo.",
    "m_base_01": "Voice of a dog, fast, energetic, crazy, mid/high pitch.",
    "m_base_02": "Male, teenager, energetic, optimistic, ready to help, speaks crip Polish.",
}

CFGS = [2.0, 2.5, 3.0, 3.5, 4.0]
