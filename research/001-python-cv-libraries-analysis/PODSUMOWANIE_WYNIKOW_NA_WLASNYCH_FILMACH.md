# Podsumowanie wyników na własnych filmach

Który model najlepiej nadaje się do liczenia powtórzeń i oceny techniki? Porównaliśmy je na 5 własnych nagraniach: pompki, OHP i podciąganie.

## Wniosek

**Wybieramy MediaPipe Pose Heavy.**

- Policzył poprawnie powtórzenia na wszystkich 5 nagraniach (z progiem wyprostu 150°, patrz niżej).
- Działa szybko: ok. 12 ms na klatkę, czyli ok. 85 FPS (MacBook M5 Pro, CPU).
- Stawia łokieć dużo lepiej niż MediaPipe Full: średni błąd względem modelu referencyjnego spadł o połowę.

Jakość wyniku mocno zależy od nagrania. Na lepszych filmach spodziewamy się dokładniejszych punktów, ale tego jeszcze nie sprawdziliśmy.

## Porównane modele

| Model | Poprawnie policzone nagrania | Czas na klatkę | Uwagi |
|---|:---:|:---:|---|
| **MediaPipe Heavy** | **5/5** | **12 ms** | wybrany |
| MediaPipe Full | 5/5 | 9 ms | zsuwa łokieć przy rękach nad głową |
| YOLO11x-Pose | 5/5 | 32 ms (GPU) | licencja AGPL, trudniej przenieść na telefon |
| RTMPose Lightweight | 4/5 | 36 ms | zgubił 2 z 11 pompek, najbardziej skaczący sygnał na części nagrań |

Powtórzenia według modeli:

| Nagranie | Ręcznie | MP Heavy | MP Full | YOLO11x | RTMPose |
|---|:---:|:---:|:---:|:---:|:---:|
| Pompki (z boku) | 11 | 11 | 11 | 11 | 9 |
| OHP (z przodu) | 9 | 9 | 9 | 9 | 9 |
| Podciąganie z przodu | 5 | 5 | 5 | 5 | 5 |
| Podciąganie z tyłu | 3 | 3 | 3 | 3 | 3 |
| Podciąganie z błędem | 1 | 1 | 1 | 1 | 1 |

## Dokładność punktów (ViTPose jako „sędzia”)

Nie mamy ręcznie oznaczonych stawów, więc jako przybliżony wzorzec posłużył **ViTPose+ Large**: duży model, za wolny do działania na żywo (ok. 121 ms na klatkę na Macu). Policzył powtórzenia zgodnie z liczeniem ręcznym na wszystkich 5 nagraniach.

Odległość punktów od ViTPose, w % długości tułowia (średnia z 5 nagrań, **mniej = lepiej**):

| Model | Łokieć | Łokieć w gorszych klatkach* | Nadgarstek | Bark | Biodro | Kolano | Różnica kąta łokcia |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **MediaPipe Heavy** | 4,1 | 12,0 | **4,7** | 5,0 | 8,5 | 5,1 | 5,7° |
| MediaPipe Full | 8,1 | 48,9 | 7,3 | 7,1 | 9,6 | 6,3 | 7,3° |
| RTMPose Lightweight | **4,0** | 33,3 | 5,8 | **3,8** | 6,4 | **3,7** | **4,6°** |
| YOLO11x-Pose | 5,5 | **11,3** | 5,3 | 5,5 | **4,3** | 6,0 | 6,5° |

\* 95. percentyl: tylko w 5% klatek błąd jest większy.

Co z tego wynika:

- **Heavy zamiast Full to duża poprawa.** Błąd łokcia spada z 8,1 do 4,1, a duże „odjazdy” z 48,9 do 12,0.
- **RTMPose jest przeciętnie równie blisko lub bliżej,** ale częściej mocno się myli (33,3), działa 3 razy wolniej i zgubił 2 pompki.
- **Słaby punkt Heavy to pompki:** kąt łokcia różni się tam od ViTPose o ok. 13° (RTMPose ok. 5°, YOLO ok. 18°). Na dole ruchu Heavy stawia łokieć trochę za nisko. Powtórzenia nadal liczy dobrze, ale przy ocenie głębokości pompki trzeba o tym pamiętać.
- **Biodra** u MediaPipe odbiegają najbardziej, częściowo dlatego, że definiuje ten punkt trochę inaczej niż pozostałe modele.

ViTPose też może się mylić, więc to miara zgodności z mocniejszym modelem, a nie prawdziwy błąd.

## Próg wyprostu: 150° zamiast 165°

Każdy model stawia stawy trochę inaczej, więc ta sama wyprostowana ręka daje inny kąt. Z progami z `docs/adr/000-exercises` (165°, w podciąganiu 160°) MediaPipe Heavy gubi po jednym powtórzeniu w pompkach (10/11) i OHP (8/9).

**Dla MediaPipe Heavy proponujemy:**

| Ćwiczenie | Pozycja wyprostu | Było |
|---|:---:|:---:|
| Pompki | łokieć ≥ 150° | 165° |
| OHP | łokieć ≥ 150° | 165° |
| Podciąganie (zwis) | łokieć ≥ 145° | 160° |

Progi dobrane na 5 nagraniach jednej osoby. Trzeba je potwierdzić na kolejnych.

## Co analizujemy poza liczeniem

| Ćwiczenie | Parametry | Wykrywane problemy |
|---|---|---|
| Pompki | łokieć, biodro, kolano, głowa, linia ciała (tylko strona bliżej kamery) | za płytko, biodra opadają lub w górze, ugięte kolana |
| OHP | łokcie, barki, kolana, przechył barków i rąk | wybicie z nóg, jedna strona wyżej |
| Podciąganie | przechył barków i rąk | jedna strona wyżej |

Przykładowe wyniki z MediaPipe Heavy:

- **OHP:** w powtórzeniach 5, 7 i 8 wyraźne wybicie z nóg (w 1 na granicy progu), w 8 i 9 prawa ręka wyżej o ok. 10°.
- **Pompki:** w większości biodra lekko opadają (11–14°), w dwóch ostatnich odchylenie rośnie do 25–27°.

Progi dla linii ciała i kolan w OHP pochodzą z dokumentacji projektu. Pozostałe są wstępne (góra pliku `technique.py`).

## Ograniczenia

- **Mała próbka:** 5 nagrań, jedna osoba. Powtórzenia policzone ręcznie z klatek.
- **Brak pomiaru wzorcowego kątów.** ViTPose to tylko przybliżony wzorzec; ręcznie oznaczonych stawów ani czujników nie mieliśmy.
- **Światło:** lampa w kadrze rozmywa dłonie i przedramiona (podciąganie). Przechył rąk na nagraniu z tyłu jest przez to niewiarygodny.
- **Kąty są w 2D,** więc zależą od ustawienia kamery. Odchylenia łokci w głąb (3D) nie da się na razie wiarygodnie zmierzyć: Full i Heavy dawały przeciwne wyniki.
- **Telefon:** czasy zmierzone tylko na Macu. Heavy jest największym wariantem MediaPipe (ok. 30 MB), więc szybkość na telefonie trzeba sprawdzić.

## Jak nagrywać

- Całe ciało w kadrze, telefon stoi nieruchomo i prosto.
- Lampa **poza kadrem**, najlepiej za telefonem.
- Oryginalny plik (np. przez AirDrop), nie z komunikatora.
- Ujęcia: pompki z boku, OHP z przodu lub lekko z ukosa.

## Jak uruchomić

Nagrania trzeba mieć lokalnie w `my_recordings/` (pliki `.mp4` nie trafiają do repozytorium).

```bash
cd research/001-python-cv-libraries-analysis
source .venv/bin/activate

python compare_my_recordings.py              # pomiary i raport w my_results/
python compare_my_recordings.py --live ohp   # podgląd 4 modeli na żywo (spacja = pauza, q = wyjście)

pip install transformers scipy               # tylko raz, do porównania z ViTPose
python vitpose_reference.py                  # uruchamiać po compare_my_recordings.py
```

Nazwy nagrań: `push_up`, `ohp`, `pull_up_front`, `pull_up_back`, `pull_up_front_wrong`.

Nowe nagranie dodaje się do listy `VIDEOS` w `compare_my_recordings.py` (sekunda startu i końca, liczba powtórzeń).

| Plik | Zawartość |
|---|---|
| `compare_my_recordings.py` | porównanie modeli i podgląd na żywo |
| `technique.py` | kąty i ocena powtórzeń |
| `vitpose_reference.py` | porównanie modeli z ViTPose |
| `my_results/vitpose_comparison.csv` | odległości od ViTPose dla każdego nagrania |
| `my_results/summary.csv` | czasy i liczba powtórzeń |
| `my_results/reps_*.csv` | ocena każdego powtórzenia |
| `my_results/angles_*.png` | wykresy kątów w czasie |

## Następne kroki

1. Nagrać nowe filmy w lepszych warunkach, także z celowymi błędami.
2. Potwierdzić na nich progi dla MediaPipe Heavy.
3. Zmierzyć MediaPipe Heavy na telefonie.
