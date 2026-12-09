## 1. Typowe błędy

**1. Brak pełnego zakresu ruchu.** - I tutaj wyróżniamy dwa rodzaje, schodzimy maksymalnie do połowy zamiast do końca, a drugi to jest to, ze schodzimy do końca raz ale idziemy w górę jedynie do połowy, a nie do pełnego rozprostu rąk.

**2. Słaba praca centrum** - oznacza nadmierne wygięcie w odcinku lędzwiowym, rozluźnieny brzuch, rozluźnione pośladki i wygięcie pośladków. Rozwiązanie, to napięcie brzuchu, i praca obręczy brakowej.

**3. Nakładanie nogi na nogę** - nogi powinny być oddzielne. Zresztą może to być niezdrowe haha.

**4. Pseudodynamiczne pompki** - różnego rodzaju cuda niewidy, skorki przy robieniu pompek lub klaskanie między powtórzeniami nie jest jednoznaczne z poprawą techniki, a może jedynie zaszkodzić technice. 

**5. Brak pracy łopatek** - wyróżnamy dwa. Łopatki są sklejone razem i się nie ruszają lub są za bardzo wypchnięte do przodu.  

**6. Za bardzo podniesione barki** - sytuacja, w której barki dotykaja praktycznie uszu podczas pompek. 

**7. Uciekające łokcie do zewnątrz** - sytuacja gdzie łokiec nie jest w tej samej linii co nadgarstek.

**8. Zadarta głowa** - albo za mocno do góry albo za bardzo do dołu. Głowa powinna być na przedłużeniu kręgosłupa

**9. Złe tempo** - za bardzo szybkie pompki. Poporawny czas to:
    * Faza ekscentryczna - opadanie - (1.5 - 3 s)
    * Faza izometryczna - pazua na dole - (0 - 1 s) - Można od razu odbić.
    * Faza koncentryczna - do góry (0.5 - 1.5 s)


## 2. Matematyczny opis ruchu

### 2.1. Zakres ruchu ramion

### Wykorzystywane punkty

| Nazwa punktu | Oznaczenie MediaPipe |
|---|---:|
| `left_shoulder` | 11 |
| `right_shoulder` | 12 |
| `left_elbow` | 13 |
| `right_elbow` | 14 |
| `left_wrist` | 15 |
| `right_wrist` | 16 |

### Wzór matematyczny

Do określenia zakresu ruchu wykorzystujemy kąt w stawie łokciowym.

Dla lewej ręki:

\[
\theta_L=\angle(left\_shoulder,left\_elbow,left\_wrist)
\]

Dla prawej ręki:

\[
\theta_R=\angle(right\_shoulder,right\_elbow,right\_wrist)
\]

- A = left_shoulder
- B = left_elbow
- C = left_wrist

Kąt między trzema punktami obliczamy ze wzoru:

\[
\theta=\arccos\left(
\frac{(A-B)\cdot(C-B)}
{\|A-B\|\cdot\|C-B\|}
\right)
\]

Analizujemy dwa momenty ruchu:

- Pozycja górna: maksymalny wyprost ramion.
- Pozycja dolna: maksymalne zgięcie ramion.

### Zakres wartości

Przyjmujemy początkowe progi dla kąta łokcia:

| Kategoria | Pozycja górna | Pozycja dolna |
|---|---:|---:|
| A) Prawidłowo | 160°–180° | 70°–100° |
| B) Akceptowalne | 150°–159° | 101°–110° |
| C) Częściowo błędnie | 130°–149° | 111°–130° |
| D) Błędnie | Poniżej 130° | Powyżej 130° |

Oceniamy oba warunki niezależnie. Powtórzenie jest prawidłowe pod względem zakresu ruchu tylko wtedy, gdy użytkownik osiąga odpowiednią głębokość i pełny wyprost.

---

### 2.2. Stabilizacja tułowia

### Wykorzystywane punkty

| Nazwa punktu | Oznaczenie MediaPipe |
|---|---:|
| `left_shoulder` | 11 |
| `right_shoulder` | 12 |
| `left_hip` | 23 |
| `right_hip` | 24 |
| `left_ankle` | 27 |
| `right_ankle` | 28 |

Dodatkowo wyznaczamy trzy punkty pomocnicze:

Środek barków:

\[
S=\frac{P_{left\_shoulder}+P_{right\_shoulder}}{2}
\]

Środek bioder:

\[
H=\frac{P_{left\_hip}+P_{right\_hip}}{2}
\]

Środek kostek:

\[
A=\frac{P_{left\_ankle}+P_{right\_ankle}}{2}
\]

### Wzór matematyczny

Podstawą oceny jest kąt w biodrach:

\[
\theta_{body}=\angle(S,H,A)
\]

W poprawnej pozycji punkty powinny znajdować się w przybliżeniu na jednej prostej:

\[
\theta_{body}\approx180^\circ
\]

Obliczamy odchylenie:

\[
E_{body}=|180^\circ-\theta_{body}|
\]

Dodatkowo obliczamy odległość bioder od prostej łączącej barki i kostki:

\[
d_H=\frac{|(A-S)\times(H-S)|}{\|A-S\|}
\]

Normalizacja:

\[
E_H=\frac{d_H}{\|A-S\|}
\]

Dzięki temu wynik jest niezależny od skali obrazu.

### Zakres wartości

Dla odchylenia kątowego:

| Kategoria | Wartość \(E_{body}\) |
|---|---:|
| A) Prawidłowo | 0°–5° |
| B) Akceptowalne | Powyżej 5°–10° |
| C) Częściowo błędnie | Powyżej 10°–20° |
| D) Błędnie | Powyżej 20° |

Dla znormalizowanej odległości bioder:

| Kategoria | Wartość \(E_H\) |
|---|---:|
| A) Prawidłowo | 0–0,02 |
| B) Akceptowalne | Powyżej 0,02–0,05 |
| C) Częściowo błędnie | Powyżej 0,05–0,10 |
| D) Błędnie | Powyżej 0,10 |

Oba parametry należy analizować łącznie. Pierwszy określa odchylenie kątowe, drugi odchylenie bioder od linii ciała.

---

### 2.3. Prawidłowe ustawienie głowy

### Wykorzystywane punkty

| Nazwa punktu | Oznaczenie MediaPipe |
|---|---:|
| `left_ear` | 7 |
| `right_ear` | 8 |
| `left_shoulder` | 11 |
| `right_shoulder` | 12 |
| `left_hip` | 23 |
| `right_hip` | 24 |

Wykorzystujemy jeden widoczny punkt ucha, najlepiej po stronie skierowanej do kamery, oraz środki barków i bioder.

### Wzór matematyczny

Wyznaczamy:

\[
E=P_{left\_ear}
\]

\[
S=\frac{P_{left\_shoulder}+P_{right\_shoulder}}{2}
\]

\[
H=\frac{P_{left\_hip}+P_{right\_hip}}{2}
\]

Obliczamy kąt:

\[
\theta_{head}=\angle(E,S,H)
\]

Odchylenie od pozycji referencyjnej:

\[
E_{head}=|180^\circ-\theta_{head}|
\]

### Zakres wartości

| Kategoria | Wartość \(E_{head}\) |
|---|---:|
| A) Prawidłowo | 0°–10° |
| B) Akceptowalne | Powyżej 10°–15° |
| C) Częściowo błędnie | Powyżej 15°–25° |
| D) Błędnie | Powyżej 25° |

Małe odchylenie oznacza, że głowa znajduje się blisko przedłużenia tułowia.

Duże odchylenie wskazuje na nadmierne opuszczenie lub uniesienie głowy.

---

### 2.4. Prawidłowe ustawienie barków 

### Wykorzystywane punkty

| Nazwa punktu | Oznaczenie MediaPipe |
|---|---:|
| `left_ear` | 7 |
| `left_shoulder` | 11 |
| `left_hip` | 23 |
| `right_ear` | 8 |
| `right_shoulder` | 12 |
| `right_hip` | 24 |

### Wzór matematyczny

Chcemy wykrywać nadmierne unoszenie barków w kierunku uszu.

Dla lewej strony:

\[
d_{ES,L}=\|P_{left\_ear}-P_{left\_shoulder}\|
\]

Długość tułowia:

\[
L_{torso,L}=\|P_{left\_shoulder}-P_{left\_hip}\|
\]

Normalizacja:

\[
E_{shrug,L}=\frac{d_{ES,L}}{L_{torso,L}}
\]

Analogicznie dla prawej strony.

Wartość referencyjną wyznaczamy podczas przyjętej prawidłowej pozycji:

\[
E_{shrug}^{ref}
\]

Następnie obliczamy względne zmniejszenie odległości:

\[
D_{shrug}=
\frac{E_{shrug}^{ref}-E_{shrug}^{current}}
{E_{shrug}^{ref}}\cdot100\%
\]

Im większe dodatnie \(D_{shrug}\), tym większe zmniejszenie odległości ucha od barku względem pozycji referencyjnej.

### Zakres wartości

| Kategoria | Wartość \(D_{shrug}\) |
|---|---:|
| A) Prawidłowo | Poniżej 5% |
| B) Akceptowalne | 5%–10% |
| C) Częściowo błędnie | Powyżej 10%–20% |
| D) Błędnie | Powyżej 20% |

Wartości odnoszą się do zmniejszenia znormalizowanej odległości względem pozycji referencyjnej.

Uwaga: jest to wskaźnik pośredni. Zmiana pozycji głowy również wpływa na odległość ucha od barku, dlatego sam parametr nie potwierdza jednoznacznie unoszenia barków.

---

### 2.5. Prawidłowe ustawienie nóg

### Wykorzystywane punkty

| Nazwa punktu | Oznaczenie MediaPipe |
|---|---:|
| `left_hip` | 23 |
| `right_hip` | 24 |
| `left_knee` | 25 |
| `right_knee` | 26 |
| `left_ankle` | 27 |
| `right_ankle` | 28 |

### Wzór matematyczny

Najpierw obliczamy odległość między kolanami:

\[
d_K=\|P_{left\_knee}-P_{right\_knee}\|
\]

Następnie odległość między kostkami:

\[
d_A=\|P_{left\_ankle}-P_{right\_ankle}\|
\]

Wyznaczamy szerokość bioder:

\[
L_{hips}=\|P_{left\_hip}-P_{right\_hip}\|
\]

Normalizujemy obie odległości:

\[
E_K=\frac{d_K}{L_{hips}}
\]

\[
E_A=\frac{d_A}{L_{hips}}
\]

Dzięki temu otrzymujemy dwa parametry opisujące rozdzielenie nóg.

### Zakres wartości

Dla obu parametrów przyjmujemy wstępne progi:

| Kategoria | \(E_K\) i \(E_A\) |
|---|---:|
| A) Prawidłowo | 0,30–0,80 |
| B) Akceptowalne | 0,15–0,30 lub 0,80–1,00 |
| C) Częściowo błędnie | 0,05–0,15 lub 1,00–1,20 |
| D) Błędnie | Poniżej 0,05 lub powyżej 1,20 |

Wartości są orientacyjnymi zakresami do walidacji, a nie uniwersalnymi normami ustawienia nóg.

Oba parametry należy analizować osobno.

Dodatkowo sama odległość między kolanami i kostkami nie wystarcza do wykrycia skrzyżowania nóg. Należy sprawdzić również wzajemne położenie lewej i prawej kończyny w widoku od przodu lub od tyłu.

---

### 2.6. Podsumowanie

| Obszar | Główny parametr | Rodzaj wyniku |
|---|---|---|
| Zakres ruchu ramion | \(\theta_{elbow}\) | Kąt |
| Stabilizacja tułowia | \(E_{body}, E_H\) | Kąt i stosunek odległości |
| Ustawienie głowy | \(E_{head}\) | Kąt |
| Ustawienie barków | \(D_{shrug}\) | Procentowa zmiana stosunku odległości |
| Ustawienie nóg | \(E_K, E_A\) | Stosunek odległości |
