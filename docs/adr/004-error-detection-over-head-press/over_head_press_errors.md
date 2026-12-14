# Błędy techniki w wyciskaniu nad głowę (OHP)

Dokument do issue #10. Zawiera listę błędów techniki OHP, wzory do ich wykrywania z punktów MediaPipe Pose, wstępne progi oraz metodę porównania z nagraniem wzorcowym.

Założenia:

- ustawienie kamery z [`over_head_press.md`](../000-exercises/over_head_press.md): ukos od przodu 30–45°, cała sylwetka w kadrze, telefon nieruchomo, 1–2 s bezruchu w pozycji startowej,
- model: MediaPipe Pose, współrzędne 2D obrazu (oś $y$ skierowana w dół).

Wariant modelu: [ADR-001](../001-python-cv-libraries-analysis.md) wskazuje Lite, a [podsumowanie na własnych nagraniach](../../../research/001-python-cv-libraries-analysis/PODSUMOWANIE_WYNIKOW_NA_WLASNYCH_FILMACH.md) wybiera Heavy. Wartości podajemy dla Full, bo tylko dla niego są zapisane punkty ze wszystkich nagrań, oraz dla Heavy tam, gdzie są dostępne (własne nagranie).

Dane, na których sprawdzono wzory:

- **nagrania wzorcowe:** 3 nagrania z YouTube z przewodnika, 8 powtórzeń poprawnej techniki,
- **własne nagranie:** OHP od przodu z [podsumowania](../../../research/001-python-cv-libraries-analysis/PODSUMOWANIE_WYNIKOW_NA_WLASNYCH_FILMACH.md), 9 powtórzeń, w tym wybicie z nóg i nierówne wyciskanie.

Wartości wskaźników pochodzą ze skryptu [`ohp_reference_metrics.py`](../../../research/002-error-detection-ohp/ohp_reference_metrics.py) i są zebrane w [§3](#3-wartości-na-nagraniach). Liczby cytowane z `reps_ohp.csv` pochodzą z wyników dołączonych do podsumowania.

## 1. Typowe błędy

1. **Niepełny zakres ruchu.** Dwa przypadki: na górze ręce nie dochodzą do pełnego wyprostu, albo na dole sztanga nie wraca do obojczyków i kolejne powtórzenie zaczyna się z połowy.
2. **Praca nóg (push press).** Ugięcie kolan tuż przed wyciśnięciem i wybicie sztangi nogami. To inne ćwiczenie, a nie ścisłe OHP.
3. **Nadmierne odchylenie tułowia do tyłu.** Ćwiczący odchyla się, żeby wycisnąć ciężar klatką zamiast barkami. Obciąża odcinek lędźwiowy.
4. **Przechył sztangi i nierówne wyciskanie.** Jedna ręka prostuje się bardziej lub wyżej niż druga.
5. **Złe ustawienie łokci w pozycji startowej.** Przedramiona nie są pionowe: łokcie uciekają na boki albo zostają za sztangą, więc nadgarstek nie jest nad łokciem.

## 2. Matematyczny opis błędów technicznych

### 2.0. Oznaczenia wspólne

| Symbol | Znaczenie | Punkty MediaPipe |
| :--- | :--- | :--- |
| $S$ | środek barków | 11, 12 |
| $H$ | środek bioder | 23, 24 |
| $W$ | środek nadgarstków, przybliżenie położenia sztangi | 15, 16 |
| $L$ | długość tułowia w pozycji startowej | 11, 12, 23, 24 |
| $x^{ref}$ | wartość wielkości $x$ w pozycji startowej (mediana z 1–2 s bezruchu) | |

Kąt w wierzchołku $B$ dla trzech punktów $A$, $B$, $C$ liczymy tak samo jak w dokumentach pompek i podciągania:

$$\angle(A,B,C)=\arccos\left(\frac{(A-B)\cdot(C-B)}{\|A-B\|\cdot\|C-B\|}\right)$$

Długość tułowia, przez którą dzielimy wszystkie odległości (wynik nie zależy wtedy od wzrostu ani odległości od kamery):

$$L=\|S^{ref}-H^{ref}\|$$

Używamy wartości z pozycji startowej, a nie z bieżącej klatki, bo przy rękach nad głową barki się unoszą i $\|S-H\|$ rośnie (na nagraniach o 7–23%).

**Wysokość sztangi** nad barkami, w długościach tułowia:

$$h(t)=\frac{y_S(t)-y_W(t)}{L}$$

**Fazy powtórzenia** wyznaczamy z $h$:

| Faza | Warunek |
| :--- | :--- |
| Pozycja startowa (rack) | $h\le 0{,}25$ |
| Wyciskanie | $h$ rośnie od 0,25 do 0,75 |
| Góra | $h\ge 0{,}75$; moment szczytowy to maksimum $h$ |
| Opuszczanie | $h$ maleje do 0,25 |

Na wszystkich nagraniach $h$ w pozycji startowej wynosi od −0,08 do 0,07, a na górze 0,88–1,08, więc progi 0,25 i 0,75 leżą daleko od obu skrajnych położeń. Tak wyznaczone fazy dały 3, 1 i 4 powtórzenia na nagraniach wzorcowych oraz 9 na własnym, czyli tyle, ile policzono ręcznie.

### 2.1. Niepełny zakres ruchu

Punkty: barki (11, 12), łokcie (13, 14), nadgarstki (15, 16), nos (0), uszy (7, 8).

**Góra.** Kąt w łokciu dla każdej ręki:

$$\theta_L=\angle(P_{11},P_{13},P_{15}),\qquad \theta_R=\angle(P_{12},P_{14},P_{16})$$

O wyniku decyduje słabsza ręka, a z każdej bierzemy największy wyprost osiągnięty w powtórzeniu:

$$\theta_{top}=\min\left(\max_t\theta_L(t),\ \max_t\theta_R(t)\right)$$

| Kategoria | $\theta_{top}$ |
| :--- | :---: |
| A) Prawidłowo | 155°–180° |
| B) Akceptowalne | 150° do poniżej 155° |
| C) Częściowo błędnie | 135° do poniżej 150° |
| D) Błędnie | poniżej 135° |

Dodatkowo nadgarstki muszą być nad głową (warunek z przewodnika): $y_W<\min(y_{\text{nos}},y_{\text{uszy}})$.

Wartości $\theta_{top}$ przy pełnym wyproście zależą od wariantu modelu:

| Model | Nagrania wzorcowe | Własne nagranie |
| :--- | :---: | :---: |
| MediaPipe Full | 167–179° | 172–180° |
| MediaPipe Heavy | brak zapisanych punktów | 160–169° |
| MediaPipe Lite | 160–167° | brak zapisanych punktów |

Na tym samym powtórzeniu Heavy daje kąt o 8–15° mniejszy niż Full, a Lite o 2–19° mniejszy. Dolna granica kategorii A to 155°, żeby mieściły się w niej wyniki wszystkich trzech wariantów z zapasem ok. 5°. Granica 150° między B i C jest zgodna z `exercise_comparison.ipynb` i z [podsumowaniem](../../../research/001-python-cv-libraries-analysis/PODSUMOWANIE_WYNIKOW_NA_WLASNYCH_FILMACH.md): oba źródła uznają 165° z przewodnika za zbyt ostre i proponują 150°.

**Dół.** Kąta łokcia w pozycji startowej nie używamy: ramię jest tam skierowane w stronę kamery, więc kąt 2D jest zaniżony i różny dla obu rąk (na nagraniach wzorcowych różnica lewa–prawa to 11–34° przy poprawnej technice; na własnym nagraniu od przodu 1–8°). Zamiast tego sprawdzamy, czy sztanga wróciła na wysokość startową:

$$\Delta h_{bottom}=\min_{t\in\text{dół}}h(t)-h^{ref}$$

| Kategoria | $\Delta h_{bottom}$ |
| :--- | :---: |
| A) Prawidłowo | do 0,10 |
| B) Akceptowalne | powyżej 0,10–0,20 |
| C) Częściowo błędnie | powyżej 0,20–0,35 |
| D) Błędnie | powyżej 0,35 (sztanga zawraca mniej więcej na wysokości nosa) |

Na wszystkich nagraniach $\Delta h_{bottom}\le 0{,}01$ w każdym powtórzeniu. Żadne nagranie nie zawiera niepełnego zakresu ruchu, więc progi B–D dla obu wskaźników nie są sprawdzone.

### 2.2. Praca nóg (push press)

Punkty: biodra (23, 24), kolana (25, 26), kostki (27, 28).

Analizujemy okno od 0,5 s przed opuszczeniem pozycji startowej do momentu szczytowego. Oba sygnały wygładzamy medianą z 5 klatek.

Ugięcie kolan względem pozycji startowej (większe z dwóch nóg):

$$\theta_{knee}=\angle(\text{biodro},\text{kolano},\text{kostka}),\qquad D_{knee}=\max_{L,R}\left(\theta_{knee}^{ref}-\min_t\theta_{knee}(t)\right)$$

Obniżenie bioder względem pozycji startowej:

$$D_{hip}=\frac{\max_t y_H(t)-y_H^{ref}}{L}$$

| Kategoria | $D_{knee}$ | $D_{hip}$ |
| :--- | :---: | :---: |
| A) Prawidłowo | poniżej 8° | poniżej 0,05 |
| B) Akceptowalne | 8°–12° | 0,05–0,08 |
| C) Częściowo błędnie | powyżej 12°–20° | powyżej 0,08–0,12 |
| D) Błędnie | powyżej 20° | powyżej 0,12 |

Push press zgłaszamy, gdy **oba** wskaźniki są co najmniej w kategorii C. Powody:

- Kolano ugina się w stronę kamery, więc w ujęciu od przodu kąt 2D zmienia się mniej niż w rzeczywistości. Obniżenie bioder jest pionowe i widać je z każdej strony, ale wymaga nieruchomej kamery.
- Sam kąt kolana potrafi skoczyć na jednej klatce. Na nagraniu `ohp_thrall` MediaPipe Lite dał bez wygładzania 33,5°, a po medianie z 5 klatek 7,0°.

Wartości na nagraniach z widocznymi nogami (MediaPipe Full i Heavy, na nagraniach wzorcowych także Lite):

| Powtórzenia | $D_{knee}$ | $D_{hip}$ |
| :--- | :---: | :---: |
| Nagrania wzorcowe, 4 powtórzenia | 3,2–7,0° | 0,001–0,037 |
| Własne nagranie, powtórzenia bez wybicia (1–4, 6, 9) | 0,6–8,6° | −0,038 do 0,054 |
| Własne nagranie, wybicie z nóg (5, 7, 8) | 15,3–32,8° | 0,110–0,368 |

Reguła „oba wskaźniki co najmniej C” zgłasza na własnym nagraniu dokładnie powtórzenia 5, 7 i 8, na obu modelach. Między największą wartością bez wybicia a najmniejszą z wybiciem jest wyraźny odstęp: 8,6° i 15,3° dla kolan, 0,054 i 0,110 dla bioder. Granice C (12° i 0,08) leżą w tym odstępie. Dwa powtórzenia bez wybicia wypadają w kategorii B i nie są zgłaszane: powtórzenie 1 (biodra 0,054) i powtórzenie 9 (kolana 8,6°).

**Porównanie ze stałymi progami.** Przewodnik i `technique.py` z podsumowania używają stałego progu kąta kolan 170° oraz opadu bioder powyżej 8% długości tułowia, połączonych spójnikiem „lub”. Różnice:

- W `reps_ohp.csv` (wiersze MediaPipe) powtórzenia bez wybicia mają minimum kąta kolan 172–177°, czyli tylko 2–7° nad progiem. Zapas zależy od tego, jak prosto ktoś stoi na starcie. Dlatego mierzymy zmianę względem pozycji startowej.
- Powtórzenie 1 jest w `reps_ohp.csv` oznaczone jako wybicie z nóg na podstawie samych bioder (10–11% przy progu 8%), a podsumowanie opisuje je jako graniczne. U nas ma $D_{knee}$ = 4,7° (A) i $D_{hip}$ = 0,054 (B), więc nie jest zgłaszane. Wartości bioder różnią się, bo tam poziom odniesienia to 20. percentyl z całego nagrania i maksimum bez wygładzania, a tu mediana z pozycji startowej i sygnał wygładzony.

### 2.3. Nadmierne odchylenie tułowia do tyłu

Punkty: barki (11, 12), biodra (23, 24), pięty (29, 30), palce stóp (31, 32).

Nachylenie tułowia względem pionu w obrazie i jego zmiana względem pozycji startowej:

$$\varphi(t)=\operatorname{atan2}\left(x_S-x_H,\ y_H-y_S\right),\qquad \Delta\varphi(t)=\varphi(t)-\varphi^{ref}$$

Kierunek „do przodu” w obrazie wyznaczamy ze stóp, bo stoją nieruchomo:

$$f=\operatorname{sign}\left(x_{\text{palce}}-x_{\text{pięta}}\right)$$

Odchylenie do tyłu (dodatnie, gdy barki przesuwają się przeciwnie do kierunku, w który patrzy ćwiczący):

$$B_{lean}=-f\cdot\Delta\varphi,\qquad B_{max}=\max_t B_{lean}(t)$$

| Kategoria | $B_{max}$ (stopnie w obrazie) |
| :--- | :---: |
| A) Prawidłowo | do 6° |
| B) Akceptowalne | powyżej 6°–10° |
| C) Częściowo błędnie | powyżej 10°–15° |
| D) Błędnie | powyżej 15° |

**Kamera widzi tylko część odchylenia.** Przy kamerze ustawionej pod kątem $\alpha$ od przodu rzeczywiste odchylenie $\beta$ daje w obrazie:

$$\tan B_{lean}=\tan\beta\cdot\sin\alpha$$

| $B_{max}$ w obrazie | Rzeczywiste odchylenie przy $\alpha=45°$ | przy $\alpha=30°$ |
| :---: | :---: | :---: |
| 6° | 8,5° | 11,9° |
| 10° | 14,0° | 19,4° |
| 15° | 20,8° | 28,2° |

Na nagraniach wzorcowych największe $\lvert\Delta\varphi\rvert$ w powtórzeniu wynosi 2,4–6,2°. Na dwóch nagraniach od przodu sięga 6,2° (wzorcowe) i 5,8° (własne), choć odchylenia do tyłu z przodu w ogóle nie widać. Około 6° to więc poziom szumu (punkty barków przesuwają się, gdy ręce idą nad głowę), i dlatego kategoria A sięga do 6°.

Wnioski dla ustawienia kamery:

- Do oceny odchylenia tułowia lepsze jest 45° niż 30°, bo przy 30° próg 6° w obrazie odpowiada już 12° rzeczywistego odchylenia.
- Ujęcie od przodu, dopuszczone w [podsumowaniu](../../../research/001-python-cv-libraries-analysis/PODSUMOWANIE_WYNIKOW_NA_WLASNYCH_FILMACH.md) („z przodu lub lekko z ukosa”), nie pozwala wykryć tego błędu: dla $\alpha=0°$ odchylenie nie zmienia obrazu.

Żadne nagranie nie zawiera nadmiernego odchylenia, więc progi B–D nie są sprawdzone.

Uwagi:

- Wskaźnik opisuje nachylenie całego tułowia, a nie lordozę lędźwiową. MediaPipe nie wyznacza krzywizny kręgosłupa (to samo zastrzeżenie co w dokumencie podciągania).
- Kierunku ze stóp nie dało się sprawdzić na danych: zapisane wyniki (także z własnych nagrań) zawierają 17 punktów COCO, bez stóp.

### 2.4. Przechył sztangi i nierówne wyciskanie

Punkty: barki (11, 12), łokcie (13, 14), nadgarstki (15, 16).

**Przechył sztangi.** Nachylenie linii nadgarstków względem poziomu:

$$\psi(t)=\arctan\left(\frac{y_{16}-y_{15}}{x_{16}-x_{15}}\right)$$

Stałego progu dla $\psi$ nie da się ustawić. Przy ujęciu skośnym jeden koniec sztangi jest dalej od kamery, a im wyżej sztanga, tym mocniej perspektywa „przechyla” jej obraz. Przy równym wyciskaniu $\psi$ zmienia się między pozycją startową a górą (MediaPipe Full) o −10…−13° na ukosie 45°, +3° na ukosie 30° oraz +7° i +4° na dwóch nagraniach od przodu.

Stały próg 7° dla przechyłu nadgarstków na górze, użyty w `technique.py`, działa na własnym nagraniu od przodu, ale na nagraniu wzorcowym z ukosu 45° sam przechył na górze wynosi 8–11° (Full) przy równym wyciskaniu, więc zgłosiłby błąd w każdym poprawnym powtórzeniu.

Dlatego porównujemy przechył z własnym wzorcem użytkownika **na tej samej wysokości sztangi**. Wzorzec $\psi^{wz}(h)$ zapisujemy z powtórzenia kalibracyjnego (pierwsze poprawne powtórzenie albo powtórzenie z samym gryfem):

$$E_{tilt}=\max_h\left\lvert\psi(h)-\psi^{wz}(h)\right\rvert$$

W najprostszej wersji wystarczą dwa punkty: pozycja startowa i góra.

| Kategoria | $E_{tilt}$ |
| :--- | :---: |
| A) Prawidłowo | do 3° |
| B) Akceptowalne | powyżej 3°–6° |
| C) Częściowo błędnie | powyżej 6°–10° |
| D) Błędnie | powyżej 10° |

Wartości $E_{tilt}$ w wersji dwupunktowej, z pierwszym powtórzeniem nagrania jako kalibracyjnym:

| Powtórzenia | Full | Heavy | Lite |
| :--- | :---: | :---: | :---: |
| Równe wyciskanie, wszystkie nagrania | do 2,5° | do 0,9° | do 2,9° |
| Własne nagranie, powt. 8 (prawa ręka wyżej) | 6,0° | 8,8° | – |
| Własne nagranie, powt. 9 (prawa ręka wyżej) | 5,1° | 9,3° | – |

Kategoria A (do 3°) obejmuje wszystkie powtórzenia z równym wyciskaniem. Na Heavy oba powtórzenia z błędem trafiają do C. Na Full powtórzenie 8 leży na samej granicy C, a 9 wypada w B i nie jest zgłaszane. Full pokazuje więc ten sam przechył jako mniejszy; to kolejny argument za Heavy, zgodny z uwagą z podsumowania, że Full zsuwa łokieć przy rękach nad głową.

**Nierówny wyprost rąk.** Różnica kątów łokci w górnej pozycji (mediana z klatek, w których $h\ge h_{top}-0{,}05$):

$$E_{asym}=\lvert\theta_L-\theta_R\rvert$$

| Kategoria | $E_{asym}$ |
| :--- | :---: |
| Niewielka asymetria | 0°–10° |
| Umiarkowana asymetria | powyżej 10°–20° |
| Duża asymetria | powyżej 20° |

Progi są takie same jak dla asymetrii łokci w dokumencie podciągania. Wskaźnik liczymy tylko na górze; w pozycji startowej różnica wynosi 11–34° przy poprawnej technice (patrz 2.1).

Przy równym wyciskaniu $E_{asym}$ wynosi 0,8–4,6° dla MediaPipe Full i 1,2–3,5° dla Heavy, ale 4,3–19,8° dla Lite. Z modelem Lite poprawne powtórzenia trafiałyby więc do „umiarkowanej asymetrii”, co wyklucza ten wariant przy ocenie symetrii.

W powtórzeniach 8 i 9 własnego nagrania $E_{asym}$ wynosi tylko 5,4–6,8° (Heavy), czyli „niewielka asymetria”. Nierówne wyciskanie widać tam w przechyle sztangi, a nie w kątach łokci, więc oba wskaźniki są potrzebne i nie zastępują się nawzajem.

**Odrzucony wskaźnik:** różnica czasu, w którym lewa i prawa ręka osiągają wyprost. Na tym samym nagraniu Full daje 0,27–0,33 s, a Lite 0,00–0,03 s, więc wynik zależy od modelu, a nie od ruchu.

### 2.5. Ustawienie łokci w pozycji startowej

Punkty: łokcie (13, 14), nadgarstki (15, 16).

Odchylenie przedramienia od pionu, osobno dla każdej ręki:

$$\gamma=\operatorname{atan2}\left(\lvert x_{\text{nadg}}-x_{\text{łok}}\rvert,\ y_{\text{łok}}-y_{\text{nadg}}\right)$$

Bierzemy medianę z ostatnich 0,5 s pozycji startowej i gorszą z dwóch rąk:

$$E_{forearm}=\max(\gamma_L,\gamma_R)$$

| Kategoria | $E_{forearm}$ |
| :--- | :---: |
| A) Prawidłowo | do 15° |
| B) Akceptowalne | powyżej 15°–25° |
| C) Częściowo błędnie | powyżej 25°–35° |
| D) Błędnie | powyżej 35° |

Na nagraniach wzorcowych $E_{forearm}$ = 2,4–20,8°; dwa z ośmiu powtórzeń (szeroki chwyt, ujęcie od przodu) wypadają w kategorii B. Na własnym nagraniu: 2,2–8,7° (Full) i 6,2–13,2° (Heavy), wszystkie w A. Żadne nagranie nie zawiera złego ustawienia łokci, więc progi B–D nie są sprawdzone.

Z jednej kamery 2D nie da się odróżnić łokci uciekających na boki od łokci zostających za sztangą, bo oba przypadki przesuwają łokieć w poziomie względem nadgarstka. Wskazówka dla użytkownika jest w obu przypadkach taka sama: „ustaw łokcie pod nadgarstkami”.

### 2.6. Podsumowanie

| Błąd | Wskaźnik | Rodzaj wyniku | Kiedy liczony | Punkt odniesienia |
| :--- | :--- | :--- | :--- | :--- |
| Niepełny wyprost | $\theta_{top}$ | kąt | góra | stały próg |
| Niepełny powrót | $\Delta h_{bottom}$ | odległość / długość tułowia | dół | pozycja startowa |
| Praca nóg | $D_{knee}$, $D_{hip}$ | kąt i odległość / długość tułowia | przed i w trakcie wyciskania | pozycja startowa |
| Odchylenie tułowia | $B_{max}$ | kąt | całe powtórzenie | pozycja startowa |
| Przechył sztangi | $E_{tilt}$ | kąt | całe powtórzenie | powtórzenie kalibracyjne |
| Nierówny wyprost | $E_{asym}$ | różnica kątów | góra | stały próg |
| Ustawienie łokci | $E_{forearm}$ | kąt | pozycja startowa | stały próg |

## 3. Wartości na nagraniach

Punkty szkieletu są zapisane w repozytorium, więc tabele można odtworzyć bez filmów i bez instalowania bibliotek:

```
python research/002-error-detection-ohp/ohp_reference_metrics.py
python research/002-error-detection-ohp/ohp_reference_metrics.py --model mediapipe_heavy
python research/002-error-detection-ohp/ohp_reference_metrics.py --model mediapipe_lite
```

Wartości są liczone względem pozycji startowej danego nagrania, $L$ to długość tułowia. $E_{tilt}$ jest liczone względem pierwszego powtórzenia nagrania, które zastępuje powtórzenie kalibracyjne. Kolumna „ocena” w wyniku skryptu wymienia błędy od kategorii C.

### 3.1. Nagrania wzorcowe (poprawna technika)

Trzy nagrania z [`over_head_press.md`](../000-exercises/over_head_press.md), 8 powtórzeń, MediaPipe Full. Punkty: `research/001-python-cv-libraries-analysis/results/exercise_benchmark/`.

| nagranie | ujęcie | powt. | $h$ start | $h$ góra | $\Delta h_{bottom}$ | $\theta_{top}$ [°] | $E_{asym}$ [°] | asym. łokci start [°] | Δ przechył start→góra [°] | $E_{tilt}$ [°] | $D_{knee}$ [°] | $D_{hip}$ | $\Delta\varphi$ [°] | $E_{forearm}$ [°] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ohp_nasm` | ukos 45° | 1 | +0,02 | 0,91 | 0,00 | 178 | 3,2 | 23,2 | −10,4 | wz. | 5,5 | 0,001 | +4,0 | 2,4 |
| `ohp_nasm` | ukos 45° | 2 | +0,06 | 0,93 | −0,02 | 179 | 1,9 | 29,6 | −10,5 | 0,3 | 3,7 | 0,003 | +4,6 | 5,4 |
| `ohp_nasm` | ukos 45° | 3 | +0,04 | 0,91 | −0,01 | 178 | 0,8 | 25,9 | −12,9 | 2,5 | 4,5 | 0,017 | +4,3 | 7,8 |
| `ohp_thrall` | ukos ~30° | 1 | +0,07 | 0,95 | −0,09 | 167 | 3,0 | 12,5 | +3,3 | wz. | 3,2 | 0,012 | −2,4 | 14,3 |
| `ohp_scott_herman` | przód, bez nóg | 1 | −0,05 | 1,08 | −0,04 | 169 | 2,2 | 10,9 | +6,6 | wz. | – | (0,238) | +6,2 | 10,8 |
| `ohp_scott_herman` | przód, bez nóg | 2 | −0,07 | 1,03 | −0,08 | 168 | 4,6 | 28,2 | +7,1 | 1,2 | – | (0,274) | +5,7 | 13,2 |
| `ohp_scott_herman` | przód, bez nóg | 3 | −0,07 | 1,07 | −0,11 | 168 | 1,1 | 32,4 | +7,0 | 1,3 | – | (0,255) | +5,6 | 17,4 |
| `ohp_scott_herman` | przód, bez nóg | 4 | −0,08 | 1,08 | (−0,25) | 170 | 1,8 | 33,9 | +7,0 | 1,3 | – | (0,246) | +5,5 | 20,8 |

Żadne z 8 powtórzeń nie dostaje zgłoszenia błędu na modelu Full. Na Lite wszystkie trzy powtórzenia `ohp_nasm` dostają „nierówny wyprost” ($E_{asym}$ = 14,0–19,8°), co jest błędem modelu, a nie ćwiczącego (§2.4).

Uwagi do tabeli:

- „wz.” oznacza powtórzenie użyte jako kalibracyjne dla $E_{tilt}$.
- $D_{hip}$ dla `ohp_scott_herman` jest w nawiasach, bo jest nieważne: nóg nie ma w kadrze, a kamera się rusza. Potwierdza to wymagania z przewodnika (pełna sylwetka, nieruchomy telefon).
- $\Delta h_{bottom}$ ostatniego powtórzenia w nagraniu jest w nawiasach, bo obejmuje odłożenie sztangi.
- $\Delta\varphi$ jest podane ze znakiem z obrazu, bez przeliczenia na kierunek przód–tył.
- Skrypt wypisuje dodatkowo zmianę długości tułowia, zapas nadgarstków nad głową, różnicę czasu wyprostu i czasy obu faz.

### 3.2. Własne nagranie z błędami

Nagranie OHP od przodu z [podsumowania](../../../research/001-python-cv-libraries-analysis/PODSUMOWANIE_WYNIKOW_NA_WLASNYCH_FILMACH.md), 9 powtórzeń. Punkty: `research/001-python-cv-libraries-analysis/my_results/keypoints/`. Kolumna „opis w podsumowaniu” powtarza to, co o powtórzeniach napisał autor nagrania.

MediaPipe Heavy:

| powt. | $\theta_{top}$ [°] | $E_{asym}$ [°] | $E_{tilt}$ [°] | $D_{knee}$ [°] | $D_{hip}$ | $E_{forearm}$ [°] | ocena według §2 | opis w podsumowaniu |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | 160 | 2,0 | wz. | 4,7 | 0,054 | 9,1 | bez błędów | wybicie z nóg na granicy progu |
| 2 | 164 | 3,5 | 0,9 | 0,6 | −0,010 | 9,6 | bez błędów | bez uwag |
| 3 | 165 | 1,2 | 0,3 | 2,8 | −0,038 | 9,6 | bez błędów | bez uwag |
| 4 | 168 | 3,3 | 0,2 | 3,0 | 0,000 | 10,2 | bez błędów | bez uwag |
| 5 | 167 | 2,3 | 0,8 | 17,9 | 0,232 | 8,9 | praca nóg | wybicie z nóg |
| 6 | 166 | 3,3 | 0,6 | 3,4 | 0,005 | 6,2 | bez błędów | bez uwag |
| 7 | 169 | 1,6 | 0,8 | 32,8 | 0,365 | 6,6 | praca nóg | wybicie z nóg |
| 8 | 164 | 6,8 | 8,8 | 31,2 | 0,118 | 13,2 | praca nóg, przechył sztangi | wybicie z nóg, prawa ręka wyżej |
| 9 | 168 | 5,4 | 9,3 | 8,6 | 0,012 | 10,2 | przechył sztangi | prawa ręka wyżej |

MediaPipe Full, te same powtórzenia:

| powt. | $\theta_{top}$ [°] | $E_{asym}$ [°] | $E_{tilt}$ [°] | $D_{knee}$ [°] | $D_{hip}$ | $E_{forearm}$ [°] | ocena według §2 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 172 | 4,3 | wz. | 3,7 | 0,051 | 6,9 | bez błędów |
| 2 | 174 | 1,4 | 1,2 | 0,9 | −0,005 | 3,9 | bez błędów |
| 3 | 175 | 1,8 | 1,1 | 2,1 | 0,008 | 4,3 | bez błędów |
| 4 | 176 | 1,2 | 0,5 | 1,7 | −0,006 | 4,8 | bez błędów |
| 5 | 174 | 1,5 | 0,1 | 15,3 | 0,223 | 5,7 | praca nóg |
| 6 | 178 | 2,5 | 0,9 | 1,9 | 0,002 | 2,2 | bez błędów |
| 7 | 177 | 2,2 | 0,9 | 29,6 | 0,368 | 8,7 | praca nóg |
| 8 | 179 | 4,2 | 6,0 | 28,8 | 0,110 | 8,7 | praca nóg, przechył sztangi |
| 9 | 180 | 2,2 | 5,1 | 8,5 | 0,016 | 5,7 | bez błędów ($E_{tilt}$ w kategorii B) |

Wynik:

- **Praca nóg:** oba modele zgłaszają powtórzenia 5, 7 i 8, zgodnie z opisem. Powtórzenie 1, opisane jako graniczne, ma biodra w kategorii B i nie jest zgłaszane.
- **Przechył sztangi:** Heavy zgłasza powtórzenia 8 i 9, zgodnie z opisem. Full zgłasza tylko 8, a 9 ocenia jako akceptowalne (§2.4).
- **Pozostałe błędy** (niepełny zakres, odchylenie tułowia, ustawienie łokci) nie występują w nagraniu i żaden wskaźnik ich nie zgłasza.

Zastrzeżenie: nagrania nie ma w repozytorium, więc opis błędów pochodzi wyłącznie z podsumowania, a jego część powstała z `technique.py` na tych samych punktach szkieletu. To zgodność dwóch metod i opisu autora, a nie niezależna ocena techniki.

## 4. Metoda porównania z nagraniem wzorcowym

Issue wymaga wyboru między progami dla faz ruchu a porównywaniem całych przebiegów w czasie. Propozycja dotyczy OHP, ale nadaje się do wspólnego `reference_comparison.md`.

**Wybór: progi dla faz ruchu, liczone względem pozycji startowej użytkownika.**

1. Z 1–2 s bezruchu na początku serii zapisujemy wartości odniesienia: $L$, $h^{ref}$, kąty kolan, wysokość bioder, nachylenie tułowia.
2. Powtórzenie dzielimy na fazy według wysokości sztangi $h$ (§2.0).
3. W każdej fazie liczymy wskaźniki, które jej dotyczą (§2.6), i przypisujemy kategorię A–D.
4. Nagrania służą do **ustawienia progów**: kategoria A musi obejmować wartości z poprawnej techniki (§3.1), a kategorie C i D wartości z nagrań z błędami (§3.2). Nie porównujemy użytkownika z nagraniem klatka po klatce.

Dlaczego nie porównywanie przebiegów (np. DTW między krzywą kąta użytkownika a wzorcową):

| Kryterium | Progi dla faz | Porównanie przebiegów |
| :--- | :--- | :--- |
| Komunikat dla użytkownika | każdy wskaźnik odpowiada jednej wskazówce („wyprostuj ręce do końca”) | jedna liczba „odległość od wzorca”, bez informacji, co poprawić |
| Feedback w trakcie ruchu | tak, faza po fazie | dopiero po zakończeniu powtórzenia |
| Wrażliwość na ustawienie kamery | mała dla wielkości liczonych względem pozycji startowej | duża: krzywe 2D z przodu, z ukosu 30° i 45° różnią się przy tej samej technice (§2.4, §3) |
| Wrażliwość na wariant modelu | progi da się ustawić z zapasem (§2.1) | szczytowy kąt łokcia z Full i Heavy różni się o 8–15° przy tym samym ruchu |
| Potrzebne dane wzorcowe | kilka poprawnych powtórzeń do ustawienia progów | wiele powtórzeń, różne osoby i tempa; mamy 17 powtórzeń od 4 osób |

Jedyny wyjątek to przechył sztangi (§2.4): tam wzorcem jest krzywa $\psi^{wz}(h)$, ale pochodzi z powtórzenia kalibracyjnego **tego samego użytkownika i tego samego ustawienia kamery**, a nie z cudzego nagrania.

Do porównywania przebiegów warto wrócić, gdy powstanie większy własny zbiór nagrań (issue #8). Nadaje się wtedy do oceny powtarzalności techniki w serii, czyli do wskaźnika z `Opis_projektu.md`, a nie do wykrywania konkretnych błędów.

## 5. Ograniczenia

- **Sprawdzone są progi tylko dwóch błędów.** Praca nóg i przechył sztangi są sprawdzone na jednym nagraniu z błędami (9 powtórzeń, jedna osoba, ujęcie od przodu). Dla niepełnego zakresu ruchu, odchylenia tułowia i ustawienia łokci znamy tylko zakres poprawnej techniki (granica kategorii A), a granice B/C/D są szacunkowe. Potrzebne są nagrania z tymi błędami (issue #8; podsumowanie też wymienia je jako następny krok).
- **Opis błędów na własnym nagraniu nie jest niezależny** (zastrzeżenie w §3.2).
- **Mało danych:** 4 nagrania, 17 powtórzeń, 4 osoby. Nogi widać na trzech nagraniach. Żadne nagranie z błędami nie jest zrobione z zalecanego ukosu 30–45°.
- **Heavy tylko na jednym nagraniu.** Dla nagrań wzorcowych zapisane są punkty Full i Lite, bez Heavy. Jeśli zespół zostaje przy Heavy, trzeba je przeliczyć. Wymaga to filmów oraz dodania Heavy do `pose_compare.py`; obecnie ten wariant jest tylko w `compare_my_recordings.py`.
- **Tylko 2D.** Kąty 3D z MediaPipe mają inny zakres niż 2D (`exercise_comparison.ipynb`, §4.6), a według podsumowania głębokość łokci z Full i Heavy dawała przeciwne wyniki.
- **Błędy, których z jednej kamery i punktów szkieletu nie wykryjemy:** odgięte nadgarstki, unoszenie barków do uszu na górze, przeprost samego odcinka lędźwiowego, brak napięcia brzucha.
