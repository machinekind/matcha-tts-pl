#!/usr/bin/env python3
"""
Sentence set for distilling one VoxCPM2 voice into Matcha (~3.8k sentences, ~5 h of this voice's speech).

Mix:
  spoken   40 %  modern spoken Polish: YODAS transcripts (whisper-checked set + questions from the raw set), whole sentences only
  literary 27 %  Wolne Lektury prose: rich vocabulary, long sentences, dialogue punctuation
  domain   21 %  robot / assistant lines: hand-written + templates (times, dates, numbers as words, rooms, objects, people)
  english  12 %  Polish sentences with English words (tech, work, apps, everyday), the English spans kept in a column
  (+ questions and exclamations boosted inside spoken/literary to ~20 %)

Numbers are always written as words (the checker can compare them, and Matcha's espeak front end gets exactly what was
said). First-person past forms are masculine (the voice is male) – a female voice needs a `--gender f` variant of the
domain lines. Output: TSV id | cat | text | english (comma-separated English spans).

  python3 voxcpm/build_texts.py --out data_v3/syn_fav2/texts.tsv
"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
D = REPO / "dgx-mirror/data"

# ---------------------------------------------------------------- numbers as Polish words
U = "zero jeden dwa trzy cztery pięć sześć siedem osiem dziewięć".split()
T = "dziesięć jedenaście dwanaście trzynaście czternaście piętnaście szesnaście siedemnaście osiemnaście dziewiętnaście".split()
X = ["", "", "dwadzieścia", "trzydzieści", "czterdzieści", "pięćdziesiąt", "sześćdziesiąt", "siedemdziesiąt", "osiemdziesiąt", "dziewięćdziesiąt"]
C = ["", "sto", "dwieście", "trzysta", "czterysta", "pięćset", "sześćset", "siedemset", "osiemset", "dziewięćset"]


def plural(n, forms):
    one, few, many = forms
    if n == 1:
        return one
    return few if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else many


def num(n, gender="m"):
    """cardinal, nominative/accusative (inanimate); gender f/n changes the final 1 / 2"""
    if n < 10:
        w = [U[n]]
    elif n < 20:
        w = [T[n - 10]]
    elif n < 100:
        w = [X[n // 10]] + ([U[n % 10]] if n % 10 else [])
    elif n < 1000:
        w = [C[n // 100]] + (num(n % 100).split() if n % 100 else [])
    else:
        k = n // 1000
        w = (["tysiąc"] if k == 1 else num(k).split() + [plural(k, ("tysiąc", "tysiące", "tysięcy"))]) + (num(n % 1000).split() if n % 1000 else [])
    if gender == "f" and w[-1] == "dwa" and n % 100 != 12:
        w[-1] = "dwie"
    if n == 1:
        w = [{"m": "jeden", "f": "jedna", "n": "jedno", "fa": "jedną"}[gender]]
    elif gender == "fa" and w[-1] == "dwa":
        w[-1] = "dwie"
    return " ".join(w)


def many_n(lo, hi):
    """a number whose noun takes the genitive plural (5 stopni, 25 minut): the verb stays singular (jest, zostało)"""
    while True:
        n = random.randint(lo, hi)
        if n != 1 and not (n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14)):
            return n


def qty(n, forms, gender="m"):
    return f"{num(n, gender)} {plural(n, forms)}"


HOUR_NOM = ("pierwsza druga trzecia czwarta piąta szósta siódma ósma dziewiąta dziesiąta jedenasta dwunasta trzynasta czternasta piętnasta "
            "szesnasta siedemnasta osiemnasta dziewiętnasta dwudziesta").split() + ["dwudziesta pierwsza", "dwudziesta druga", "dwudziesta trzecia"]
HOUR_LOC = ("pierwszej drugiej trzeciej czwartej piątej szóstej siódmej ósmej dziewiątej dziesiątej jedenastej dwunastej trzynastej czternastej "
            "piętnastej szesnastej siedemnastej osiemnastej dziewiętnastej dwudziestej").split() + ["dwudziestej pierwszej", "dwudziestej drugiej", "dwudziestej trzeciej"]
ORD_GEN = ("pierwszego drugiego trzeciego czwartego piątego szóstego siódmego ósmego dziewiątego dziesiątego jedenastego dwunastego trzynastego "
           "czternastego piętnastego szesnastego siedemnastego osiemnastego dziewiętnastego dwudziestego").split()
ORD_GEN += [f"dwudziestego {x}" for x in ORD_GEN[:9]] + ["trzydziestego", "trzydziestego pierwszego"]
MONTH_GEN = "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split()
WEEKDAY_ACC = ["w poniedziałek", "we wtorek", "w środę", "w czwartek", "w piątek", "w sobotę", "w niedzielę"]
MINUTES = ["", " pięć", " dziesięć", " piętnaście", " dwadzieścia", " trzydzieści", " czterdzieści", " czterdzieści pięć", " pięćdziesiąt"]


def hour_loc():
    return random.choice(HOUR_LOC[5:21]) + random.choice(MINUTES)


def date():
    return random.choice(WEEKDAY_ACC) if random.random() < 0.4 else f"na {random.choice(ORD_GEN)} {random.choice(MONTH_GEN)}"


# ---------------------------------------------------------------- domain vocabulary (robot at home / office)
ROOM_GEN = ["kuchni", "salonu", "sypialni", "łazienki", "gabinetu", "przedpokoju", "pokoju dziecięcego", "garażu", "jadalni", "pralni", "piwnicy", "biura"]
ROOM_LOC = ["kuchni", "salonie", "sypialni", "łazience", "gabinecie", "przedpokoju", "pokoju dziecięcym", "garażu", "jadalni", "pralni", "piwnicy", "biurze"]
OBJ_ACC = ["kubek", "talerz", "książkę", "pilota", "kurtkę", "torbę", "laptopa", "klucze", "paczkę", "butelkę wody", "koc", "poduszkę", "okulary",
           "telefon", "ładowarkę", "parasol", "szklankę", "list", "gazetę", "zakupy", "plecak", "buty", "sweter", "tabletki", "herbatę", "ręcznik"]
OBJ_GEN = ["kluczy", "telefonu", "pilota", "okularów", "portfela", "ładowarki", "książki", "parasola", "kurtki", "notesu", "długopisu", "słuchawek", "rękawiczek"]
PERSON_GEN = ["mamy", "taty", "babci", "dziadka", "Ani", "Tomka", "pani Kasi", "pana Marka", "szefa", "lekarza", "sąsiada", "Oli", "Piotra", "cioci Basi", "hydraulika"]
DOCTOR_GEN = ["dentysty", "lekarza rodzinnego", "okulisty", "fryzjera", "fizjoterapeuty", "weterynarza", "kardiologa", "dermatologa"]
WEATHER = ["jest pochmurno", "świeci słońce", "pada deszcz", "wieje silny wiatr", "jest mgła", "pada śnieg", "jest bezchmurnie", "zanosi się na burzę", "mży"]
EVENTS = ["spotkanie z zespołem", "wizyta u dentysty", "trening", "odbiór dzieci ze szkoły", "rozmowa z klientem", "kolacja z rodzicami",
          "wyjazd na lotnisko", "lekcja angielskiego", "przyjęcie urodzinowe Ani", "przegląd samochodu", "zebranie w szkole", "odbiór paczki"]
ASK_VERB = ["włączył muzykę", "przeczytał najnowsze wiadomości", "zamówił taksówkę", "przypomniał ci o tym później", "zgasił światło", "zrobił listę zakupów",
            "sprawdził prognozę pogody", "puścił coś spokojnego", "odczytał ostatnią wiadomość", "nastawił budzik", "otworzył okno", "zamknął drzwi na klucz",
            "włączył odkurzacz", "podlał kwiaty", "zadzwonił po pomoc", "przygotował plan dnia", "przeczytał przepis jeszcze raz", "zapisał to w kalendarzu"]
STOPIEN = ("stopień", "stopnie", "stopni"); METR = ("metr", "metry", "metrów"); KM = ("kilometr", "kilometry", "kilometrów")
MIN = ("minuta", "minuty", "minut"); MINACC = ("minutę", "minuty", "minut"); GODZ = ("godzina", "godziny", "godzin"); GODZACC = ("godzinę", "godziny", "godzin")
ZL = ("złoty", "złote", "złotych"); GR = ("grosz", "grosze", "groszy"); PRZYP = ("przypomnienie", "przypomnienia", "przypomnień"); WYNIK = ("wynik", "wyniki", "wyników")
JAJKO = ("jajko", "jajka", "jajek"); GRAM = ("gram", "gramy", "gramów"); KG = ("kilogram", "kilogramy", "kilogramów"); PIETRO_LOC = ["parterze", "pierwszym piętrze", "drugim piętrze", "trzecim piętrze", "czwartym piętrze"]
PACZKA = ("paczka", "paczki", "paczek"); OSOBA = ("osoba", "osoby", "osób")

R = random.choice
TEMPLATES = [
    lambda: f"Na zewnątrz jest {qty(many_n(5, 32), STOPIEN)} i {R(WEATHER)}.",
    lambda: f"Rano będzie minus {qty(many_n(5, 15), STOPIEN)}, więc ubierz się ciepło.",
    lambda: f"Ustawiam temperaturę w {R(ROOM_LOC)} na {qty(random.randint(17, 25), STOPIEN)}.",
    lambda: f"W {R(ROOM_LOC)} jest teraz {qty(many_n(16, 27), STOPIEN)}.",
    lambda: f"Poziom naładowania baterii wynosi {num(random.randint(5, 99))} procent.",
    lambda: f"Zostało mi {num(many_n(5, 30))} procent baterii, niedługo muszę się naładować.",
    lambda: f"Do celu zostało jeszcze {qty(many_n(5, 900), METR)}.",
    lambda: f"Najbliższa apteka jest {qty(random.randint(2, 15), KM)} stąd.",
    lambda: f"Jest {R(HOUR_NOM[5:22])}{R(MINUTES)}.",
    lambda: f"{R(['Obudzę cię jutro', 'Przypomnę ci o tym', 'Zadzwonię do ciebie', 'Wrócę do ładowania', 'Zacznę sprzątanie'])} o {hour_loc()}.",
    lambda: f"{R(EVENTS).capitalize()} zaczyna się o {hour_loc()}.",
    lambda: f"Przypominam: {R(EVENTS)} o {hour_loc()}.",
    lambda: f"Twoja wizyta u {R(DOCTOR_GEN)} jest zaplanowana {date()}.",
    lambda: f"Czy mam przełożyć {R(['spotkanie', 'wizytę', 'rozmowę', 'trening', 'kolację'])} {date()}?",
    lambda: f"Ustawiłem minutnik na {qty(random.choice([1, 2, 3, 4, 5, 7, 8, 10, 12, 15, 20, 25, 30, 40, 45]), MINACC, 'fa')}.",
    lambda: f"Do końca prania zostało {num(many_n(5, 59))} minut.",
    lambda: f"Podróż zajmie mniej więcej {qty(random.randint(2, 9), GODZACC, 'fa')}.",
    lambda: f"To kosztuje {qty(random.randint(2, 499), ZL)} i {qty(random.randint(2, 99), GR)}.",
    lambda: f"Rachunek za prąd wynosi {qty(random.randint(60, 900), ZL)}.",
    lambda: f"Mam dla ciebie {qty(random.randint(2, 9), PRZYP, 'n')} na dzisiaj.",
    lambda: f"Znalazłem {qty(random.randint(2, 40), WYNIK)} dla hasła {R(['pierogi ruskie', 'naprawa roweru', 'kino w centrum', 'apteka całodobowa', 'pogoda w górach', 'tanie loty do Rzymu'])}.",
    lambda: f"Do tego ciasta weź {qty(random.randint(2, 6), JAJKO, 'n')} i {num(random.choice([100, 150, 200, 250, 300, 400, 500]))} gramów mąki.",
    lambda: f"Na kolację będzie {qty(many_n(5, 12), OSOBA, 'f')}, więc przygotuję więcej talerzy.",
    lambda: f"Pod drzwiami czekają {qty(random.randint(2, 4), PACZKA, 'f')}.",
    lambda: f"Zaniosę {R(OBJ_ACC)} do {R(ROOM_GEN)}.",
    lambda: f"Czy mam przynieść {R(OBJ_ACC)} z {R(ROOM_GEN)}?",
    lambda: f"Odłożyłem {R(OBJ_ACC)} na miejsce w {R(ROOM_LOC)}.",
    lambda: f"Nie mogę znaleźć {R(OBJ_GEN)}. Sprawdzę jeszcze w {R(ROOM_LOC)}.",
    lambda: f"Twoje {R(['klucze', 'okulary', 'słuchawki', 'rękawiczki'])} leżą na {R(['stole w ', 'półce w ', 'parapecie w ', 'szafce w '])}{R(ROOM_LOC)}.",
    lambda: f"{R(['Włączam', 'Wyłączam', 'Przyciemniam'])} światło w {R(ROOM_LOC)}.",
    lambda: f"Czy chcesz, żebym {R(ASK_VERB)}?",
    lambda: f"Mogę {R(['zadzwonić do', 'napisać do', 'wysłać wiadomość do'])} {R(PERSON_GEN)}, jeśli chcesz.",
    lambda: f"Wysłałem wiadomość do {R(PERSON_GEN)}.",
    lambda: f"Dzwoni {R(['mama', 'tata', 'babcia', 'Ania', 'Tomek', 'szef', 'kurier', 'pani Kasia', 'pan Marek'])}. Odebrać?",
    lambda: f"Winda jest na {R(PIETRO_LOC)}, zaraz przyjedzie.",
    lambda: f"Waga pokazuje {qty(random.randint(50, 110), KG)} i {num(random.choice([100, 200, 300, 400, 500, 600, 700, 800, 900]))} gramów.",
    lambda: f"Przed nami {qty(random.randint(2, 30), ('dzień', 'dni', 'dni'))} do {R(['wakacji', 'urodzin Ani', 'świąt', 'końca projektu', 'przeprowadzki'])}.",
]

# hand-written assistant lines (masculine first person); mixed statement / question / exclamation, short and long
DOMAIN_HAND = """
Dzień dobry! Jak ci minęła noc?
Cześć, miło cię znowu widzieć.
Oczywiście, już się tym zajmuję.
Przepraszam, nie dosłyszałem. Możesz powtórzyć trochę głośniej?
Nie jestem pewien, czy dobrze zrozumiałem. Chodzi ci o jutrzejsze spotkanie?
Gotowe! Wszystko jest na swoim miejscu.
Uwaga, podłoga w kuchni jest mokra.
Proszę się odsunąć, będę przejeżdżał.
Zatrzymałem się, bo coś blokuje mi drogę.
Czy mogę w czymś jeszcze pomóc?
Niestety tego nie potrafię, ale mogę poszukać kogoś, kto pomoże.
Ta czynność wymaga potwierdzenia przez człowieka.
Wykryłem dym w kuchni! Proszę sprawdzić kuchenkę.
Drzwi wejściowe są otwarte od dziesięciu minut. Zamknąć je?
Spokojnie, wszystko jest pod kontrolą.
Świetny pomysł! Zapiszę go, żeby nie umknął.
Hmm, to trudne pytanie. Daj mi chwilę do namysłu.
Szczerze mówiąc, nie wiem. Ale mogę to sprawdzić.
Nie ma sprawy, to żaden kłopot.
Dziękuję, bardzo mi miło.
Trzymaj się poręczy, schody są strome.
Podać ci coś do picia? Może wodę albo herbatę?
Wolisz herbatę czarną czy zieloną?
Jak się dzisiaj czujesz? Wyglądasz na zmęczonego.
Może zrobisz sobie krótką przerwę? Pracujesz już trzy godziny bez przerwy.
Przypominam, żeby wziąć leki po śniadaniu.
Ktoś dzwoni do drzwi. Sprawdzę, kto to.
Kurier zostawił paczkę u sąsiada.
Lodówka jest otwarta. Zamknę ją.
Skończyło się mleko. Dopisać je do listy zakupów?
Lista zakupów: chleb, masło, jajka, pomidory i coś słodkiego.
Zamówienie zostało złożone. Dostawa jutro przed południem.
Pranie jest gotowe do rozwieszenia.
Zmywarka skończyła pracę, mogę rozładować naczynia.
Odkurzyłem salon i przedpokój. Sypialnię zostawiłem na później.
Wróciłem do stacji ładującej. Będę gotowy za godzinę.
Mam słaby sygnał sieci. Spróbuję jeszcze raz za chwilę.
Aktualizacja systemu zakończyła się pomyślnie.
Coś poszło nie tak. Spróbuję ponownie.
Nie rozpoznaję tej osoby. Czy mam ją wpuścić?
To zależy od tego, na czym ci bardziej zależy: na czasie czy na cenie.
Najszybciej będzie pojechać tramwajem, a potem przejść kawałek pieszo.
Jutro ma padać, więc lepiej weź parasol.
Dobranoc! Śpij dobrze i do zobaczenia rano.
Miłego dnia!
Brawo, udało ci się!
Ojej, to musiało boleć. Przynieść lód?
Nie martw się, każdemu się zdarza.
Pamiętaj, że jutro jest niedziela i sklepy są zamknięte.
Chcesz posłuchać wiadomości czy prognozy pogody?
Która piosenka ci się najbardziej podobała?
Czy wiesz, że ośmiornice mają trzy serca?
Ciekawostka na dziś: miód nigdy się nie psuje.
Opowiedzieć ci jakiś dowcip?
Zgadnij, co dzisiaj przygotowałem na śniadanie!
Nie, tego nie mogę zrobić. To mogłoby być niebezpieczne.
Wolę zapytać, zanim coś zmienię. Czy na pewno chcesz usunąć te pliki?
Mogę mówić wolniej, jeśli tak będzie ci wygodniej.
Jestem robotem, więc nie jem, ale chętnie pomogę w gotowaniu.
Moja bateria wystarczy jeszcze na kilka godzin pracy.
Kiedy skończysz, daj mi znać, a posprzątam ze stołu.
Przepraszam za pomyłkę. Już poprawiam.
Rozumiem. W takim razie zostawię to na jutro.
Czy mógłbyś podać mi tę książkę z górnej półki?
Proszę bardzo, oto twoja kawa. Uważaj, jest gorąca.
Dzieci już śpią, więc będę pracował cicho.
Pies domaga się spaceru. Mam go wypuścić do ogrodu?
Kot znowu siedzi na klawiaturze.
Jeśli chcesz, mogę przeczytać tę bajkę jeszcze raz.
Dawno, dawno temu, za siedmioma górami, żyła sobie mała wiewiórka.
Zrobiłem zdjęcie tego dokumentu i zapisałem je w folderze domowym.
Czy to wszystko na dziś?
Tak, oczywiście.
Nie, dziękuję.
Chwileczkę, już sprawdzam.
Już jestem!
Słucham?
Na pewno?
W porządku, zrobione.
Do zobaczenia wieczorem!
Zaraz wracam, idę po ręcznik.
Uważaj na próg przy wejściu do łazienki.
Przestawiłem krzesła, żeby łatwiej było odkurzyć pod stołem.
Rośliny na parapecie potrzebują wody. Podleję je po obiedzie.
Rozmowa z przychodnią jest zaplanowana na jutro rano.
Pani Kasia prosiła, żeby oddzwonić przed piątą.
Autobus odjeżdża za siedem minut. Jeśli wyjdziesz teraz, zdążysz.
Korki są dziś wyjątkowo duże, lepiej wyjechać wcześniej.
Nie widzę przeszkód, możemy iść dalej.
Skręcam w lewo, potem prosto korytarzem aż do końca.
Przepraszam, czy może pan przepuścić? Niosę gorące naczynia.
Czy ktoś widział moją ładowarkę? Zostawiłem ją chyba w kuchni.
Zauważyłem, że kran w łazience cieknie. Wezwać hydraulika?
Temperatura w lodówce jest za wysoka. Sprawdzę uszczelkę.
Wczoraj poszło ci świetnie, jestem pod wrażeniem.
Jeżeli coś będzie nie tak, po prostu powiedz „stop”.
Mówisz poważnie? To wspaniała wiadomość!
Naprawdę? Nie wiedziałem o tym.
No proszę, kto by pomyślał!
Ach, rozumiem, o to chodziło.
To bardzo miłe z twojej strony, dziękuję.
Przykro mi, że tak wyszło. Może jutro będzie lepiej.
Gratulacje z okazji awansu! Należało ci się.
Wszystkiego najlepszego z okazji urodzin!
Dziś mija rok, odkąd tu pracuję. Szybko zleciało.
Przygotowałem krótkie podsumowanie dnia. Chcesz posłuchać?
Najpierw umyjemy warzywa, potem je pokroimy, a na końcu wrzucimy do garnka.
Zupa powinna gotować się jeszcze około kwadransa.
Piekarnik jest już nagrzany. Możesz wstawić ciasto.
Nie dodawaj więcej soli, zupa jest już wystarczająco słona.
Bezpieczeństwo ludzi jest dla mnie najważniejsze.
Gdyby ktoś mnie zapytał, co jest najważniejsze w pracy z ludźmi, odpowiedziałbym, że cierpliwość i uważne słuchanie.
Każdy dzień zaczynam od sprawdzenia, czy wszystkie czujniki działają poprawnie.
Nie lubię się chwalić, ale w układaniu naczyń w zmywarce jestem naprawdę dobry.
Możesz mi zaufać, nikomu nie powiem.
Czy mam zapamiętać tę osobę na przyszłość?
Kto będzie dziś na obiedzie?
Gdzie mam położyć te dokumenty?
Ile osób przyjdzie na przyjęcie?
Dlaczego pytasz? Coś się stało?
Jak długo mam czekać?
Co mam zrobić najpierw: posprzątać czy przygotować kolację?
Kiedy ostatnio podlewaliśmy storczyka?
Skąd wiesz? Przecież nikt ci nie mówił.
Który płaszcz wybierasz, szary czy granatowy?
Po co ci ta drabina? Mogę pomóc.
""".strip().splitlines()

# ---------------------------------------------------------------- Polish sentences with English words ({...} = English span)
EN_HAND = """
Mamy {call} z klientem o dziesiątej, nie spóźnij się.
Dzięki za {feedback}, na pewno go uwzględnimy.
{Deadline} mija w piątek, więc musimy się pospieszyć.
Pracuję w dziale {machine learning} od trzech lat.
Na {weekend} zapowiadają słońce i dwadzieścia pięć stopni.
Połącz telefon z robotem przez {Bluetooth}.
Wrzuciłem poprawkę na {GitHub} i otworzyłem {pull request}.
Nasz {startup} szuka inwestorów na kolejną rundę.
{Software update} zajmie około dziesięciu minut.
Obejrzyj ten film na {YouTube}, jest naprawdę dobry.
Wszystkie dane są zapisywane w {cloud}, więc nic nie zginie.
Sygnał {Wi-Fi} jest słaby, spróbuj zrestartować {router}.
{OK}, poproszę {Google} o prognozę pogody.
Model jest dostępny na {Hugging Face}, każdy może go pobrać.
Zostałem zbudowany przez firmę {Machinekind}.
W {Machinekind} budujemy roboty, które pomagają ludziom w domu.
Po {lunchu} mamy {daily} całego zespołu.
Zrobiłem {backup} wszystkich zdjęć na zewnętrzny dysk.
Wyślę ci {link} do spotkania na {Teams}.
Ta prezentacja potrzebuje lepszego {designu}.
Podeślij mi {draft} do końca dnia, rzucę okiem.
Mamy {bug} w nowej wersji aplikacji.
Po {deployu} wszystko działa bez zarzutu.
Włączyłem tryb {smart home} dla całego mieszkania.
Twój {smartwatch} pokazuje, że spałeś tylko pięć godzin.
Zapisz się na {newsletter}, będziesz na bieżąco.
Ten {podcast} o historii jest naprawdę ciekawy.
Stworzyłem dla ciebie {playlist} na wieczór.
Film jest już dostępny na {Netflix}.
Włączam {Spotify} i puszczam twoją ulubioną muzykę.
Napisz do niego na {WhatsApp}, szybciej odpisze.
Sprawdź drogę w {Google Maps}, bo są korki.
Masz nowego {maila} od szefa.
Zamówiłem jedzenie przez {Uber Eats}, będzie za pół godziny.
Wolę pracować w trybie {home office}.
Ten projekt to dla nas {game changer}.
Nie ma sensu robić tego {last minute}.
W piątek jest {happy hour} w biurze.
Na {open space} jest dziś bardzo głośno.
Umówmy się na krótki {brainstorming} po południu.
To jest nasz {know-how}, nie możemy go oddać.
Przeczytaj {case study} przed spotkaniem.
Mamy nowy {dashboard} ze statystykami sprzedaży.
{Performance review} odbędzie się w przyszłym tygodniu.
Trzeba zrobić {code review}, zanim wypuścimy wersję.
Nowy {framework} jest szybszy od poprzedniego.
Uczę się {deep learning} z kursu {online}.
Wszystko działa {offline}, nie potrzebujesz internetu.
Spotkanie odbędzie się {online}, link wyślę rano.
To zdjęcie zebrało tysiąc lajków w jeden dzień.
Ten {influencer} poleca nową kawiarnię na rogu.
Idziemy w sobotę na {escape room}, dołączysz?
Rano chodzę na {fitness}, a wieczorem czytam.
{Stand-up} był tak śmieszny, że płakaliśmy ze śmiechu.
Ten film ma {happy end}, więc spokojnie możesz oglądać.
Kupiłem nowy {laptop} do pracy.
Naładuj {power bank} przed wyjazdem.
Zeskanuj kod {QR}, żeby zapłacić.
Wpisz hasło do {Wi-Fi}, jest na naklejce pod routerem.
Mój {feed} jest pełen zdjęć z wakacji.
To był naprawdę {fair play} z jego strony.
Mam {déjà vu}, jakbyśmy już tu byli.
Zróbmy {research}, zanim podejmiemy decyzję.
Ten {insight} bardzo nam pomoże w kampanii.
Nasz {target} to młodzi rodzice z dużych miast.
{Onboarding} nowych pracowników trwa tydzień.
Mam {one-on-one} z menedżerką o czternastej.
Wrzuć to na {Slacka}, żeby wszyscy widzieli.
Zapiszę notatki w {Notion}.
Zadanie jest już w {Jirze}, przypisałem je tobie.
Zrobiłem makietę w {Figmie}.
Tabela jest w {Excelu}, w drugiej zakładce.
Wyślę ci prezentację w {PowerPoint}.
Zapytaj {ChatGPT}, jeśli nie jesteś pewien.
Ten robot działa na {open source}.
Nowy {release} wychodzi w czwartek.
Ustaw {reminder} na jutro rano.
Kliknij {Enter}, żeby zatwierdzić.
Przytrzymaj {power button} przez pięć sekund.
Zrób {restart} i spróbuj jeszcze raz.
Mamy {sprint planning} w poniedziałek.
Ten {feature} jest jeszcze w fazie testów.
Dostałem {invite} na konferencję w Berlinie.
Tego lata jadę na festiwal {Open'er}.
Zarezerwowałem nocleg przez {Booking}.
Pojedziemy {Boltem}, będzie szybciej.
Lubisz {sushi} czy wolisz pizzę?
Zamówmy {burgery} na kolację.
Poproszę {cheeseburgera} i duże frytki.
Ten {smoothie} jest pyszny.
Wypijesz {cappuccino}?
Na śniadanie zjem {pancakes} z owocami.
Poranny {jogging} dobrze mi robi.
Mój {coach} mówi, że robię postępy.
Czy wiesz, jak zrobić {selfie} tym telefonem?
Wrzuć zdjęcie na {Instagram}.
Znalazłem to na {LinkedIn}.
Ten {thriller} trzymał mnie w napięciu do końca.
Ta piosenka to prawdziwy {hit}.
Mam nowy {headset}, słychać mnie lepiej?
Podłączę {pendrive} i skopiuję pliki.
Możesz włączyć {subtitles}? Nie wszystko słyszę.
{Machinekind} to polska firma robotyczna.
Czy {update} zainstalował się poprawnie?
Wyłącz {autoplay}, bo filmy same się włączają.
Mój {screen time} wczoraj wyniósł sześć godzin.
Włącz {dark mode}, będzie mniej męczyć oczy.
Mamy {kick-off} projektu w środę rano.
Jaki jest nasz {budget} na ten kwartał?
Nie zapomnij o {follow-upie} po spotkaniu.
Ten {template} przyda się w kolejnych raportach.
""".strip().splitlines()

APPS = ["WhatsApp", "Messenger", "Slack", "Teams", "Zoom", "Spotify", "Netflix", "YouTube", "Gmail", "Instagram", "Facebook", "TikTok", "LinkedIn",
        "Signal", "Telegram", "Discord", "Dropbox", "Google Drive", "OneDrive", "Notion", "Trello", "Figma", "Canva", "Outlook", "Google Maps", "Duolingo"]
MEETINGS = ["call", "meeting", "standup", "briefing", "workshop", "webinar", "kick-off", "one-on-one", "demo", "retro"]
DOCS = ["feedback", "update", "link", "draft", "summary", "brief", "deck", "invite", "follow-up", "roadmap"]
TECH = ["backup", "update", "restart", "reset", "deploy", "code review", "research", "benchmark", "upgrade", "refactoring", "debugging", "hotfix"]
FREE = ["lunch", "brunch", "squash", "escape room", "stand-up", "fitness", "jogging", "grill", "kebab", "sushi"]
EN_TEMPLATES = [
    (lambda a: f"Otwieram {{{a}}}.", APPS), (lambda a: f"Sprawdziłem to na {{{a}}}.", APPS), (lambda a: f"Wysłać to przez {{{a}}}?", APPS),
    (lambda a: f"Masz trzy nowe powiadomienia z {{{a}}}.", APPS), (lambda a: f"Czy mam zainstalować {{{a}}} na nowym telefonie?", APPS),
    (lambda m: f"Mamy {{{m}}} o {hour_loc()}.", MEETINGS), (lambda m: f"Przełożyłem {{{m}}} {date()}.", MEETINGS),
    (lambda m: f"Ile potrwa dzisiejszy {{{m}}}?", MEETINGS), (lambda m: f"Nie zdążę na {{{m}}}, możesz mnie usprawiedliwić?", MEETINGS),
    (lambda d: f"Wyślij mi {{{d}}} do końca dnia.", DOCS), (lambda d: f"Czekam jeszcze na {{{d}}} od zespołu.", DOCS),
    (lambda t: f"Trzeba zrobić {{{t}}}, zanim zaczniemy.", TECH), (lambda t: f"Zaplanowałem {{{t}}} na noc, żeby nikomu nie przeszkadzał.", TECH),
    (lambda f: f"{R(WEEKDAY_ACC).capitalize()} idziemy na {{{f}}}, dołączysz?", FREE), (lambda f: f"Może wyskoczymy na {{{f}}} po pracy?", FREE),
]


# ---------------------------------------------------------------- corpora
FUNC_END = set("że żeby żebym a i w we z ze na do o od po za przez dla to ten ta te jak czy nie się bo ale oraz lub albo który która które "
               "jakiś jakieś jakiejś tak no też jeszcze już tam tu właśnie gdzie kiedy jeśli jeżeli aby niż prostu przykład jakby raczej czyli "
               "natomiast mianowicie typu taki taka takie".split())
VERBISH = re.compile(r"(ł|ła|ło|li|ły|łem|łam|łeś|liśmy|my|cie|ją|ać|eć|ić|yć|uje|ują|ają|ę|esz|isz|ysz|asz|a)$")
VERB_WORDS = set("jest są był była było były będzie może można trzeba ma mam masz mają wiem wiesz warto chodzi proszę dziękuję".split())
BAD_CH = re.compile(r"[0-9qxvQXV/\\@#%&*_=+<>\[\]{}|~^$]")


def words(t):
    return re.findall(r"[a-ząćęłńóśźż]+", t.lower())


def clean(t):
    t = re.sub(r"\s+", " ", t.strip().lstrip("-–—").strip())
    return t


def ok_sentence(t, vocab, lo, hi):
    if not (lo <= len(t) <= hi) or BAD_CH.search(t) or not t[0].isupper() or t[-1] not in ".?!":
        return False
    w = words(t)
    if len(w) < 4 or w[-1] in FUNC_END or any(vocab[x] < 3 for x in w):
        return False
    if not any(x in VERB_WORDS or (len(x) > 3 and VERBISH.search(x) and not x.endswith(("ia", "ja", "ka", "na", "ra", "ta", "la", "da", "wa", "sa", "za", "ga", "ba", "pa", "ma", "cha", "ca"))) for x in w):
        return False   # a clause needs something verb-like: drops the noun-phrase fragments of cut YODAS segments
    return t.count("\"") % 2 == 0 and t.count("(") == t.count(")") and "..." not in t and "…" not in t


def read(name):
    f = D / name / "matcha_train.txt"
    return [clean(l.rstrip("\n").split("|")[-1]) for l in f.open(encoding="utf-8")] if f.exists() else []


def pick(pool, n, qshare):
    q = [t for t in pool if t[-1] in "?!"]; s = [t for t in pool if t[-1] == "."]
    random.shuffle(q); random.shuffle(s)
    nq = min(len(q), int(n * qshare))
    return q[:nq] + s[:n - nq]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "data_v3/syn_fav2/texts.tsv")
    ap.add_argument("--n", type=int, default=3800)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    random.seed(a.seed)
    spoken = read("yodasw") + [t for t in read("yodas") if t.endswith("?")]
    literary = read("wl")
    vocab = Counter(w for t in spoken + literary + read("wl_q") + read("pl_ms8") + read("yodas") for w in words(t))
    for t in DOMAIN_HAND + [re.sub(r"[{}]", "", x) for x in EN_HAND]:   # own lines are trusted
        vocab.update({w: 3 for w in words(t)})
    spoken = sorted({t for t in spoken if ok_sentence(t, vocab, 30, 180)})
    literary = sorted({t for t in literary if ok_sentence(t, vocab, 40, 200)})
    n_sp, n_li, n_do, n_en = int(a.n * .40), int(a.n * .27), int(a.n * .21), int(a.n * .12)
    rows = [("spoken", t, "") for t in pick(spoken, n_sp, .20)] + [("literary", t, "") for t in pick(literary, n_li, .22)]
    dom = list(dict.fromkeys(DOMAIN_HAND)); seen = set(dom); tries = 0
    while len(dom) < n_do and tries < 100000:
        tries += 1; t = random.choice(TEMPLATES)()
        if t not in seen:
            seen.add(t); dom.append(t)
    rows += [("domain", t, "") for t in dom[:n_do]]
    en = list(dict.fromkeys(EN_HAND)); seen = set(en); tries = 0
    while len(en) < n_en and tries < 100000:
        tries += 1; f, pool = random.choice(EN_TEMPLATES); t = f(random.choice(pool))
        if t not in seen:
            seen.add(t); en.append(t)
    for t in en[:n_en]:
        spans = re.findall(r"\{([^}]*)\}", t)
        rows.append(("english", re.sub(r"[{}]", "", t), ",".join(spans)))
    random.shuffle(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        f.write("id\tcat\ttext\tenglish\n")
        for i, (c, t, e) in enumerate(rows):
            f.write(f"s{i:05d}\t{c}\t{t}\t{e}\n")
    cnt = Counter(c for c, _, _ in rows); chars = sum(len(t) for _, t, _ in rows)
    print(f"{len(rows)} sentences -> {a.out}: {dict(cnt)}; pools spoken {len(spoken)}, literary {len(literary)}; "
          f"questions/exclamations {sum(t[-1] in '?!' for _, t, _ in rows)}; {chars} chars ≈ {chars / 14.4 / 3600:.1f} h at 14.4 chars/s")


if __name__ == "__main__":
    main()
