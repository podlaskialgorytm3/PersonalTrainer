## 1. Typowe błędy

1. Niepełny zakres ruchu - Dotyczy dwóch faz. Fazy dolnej - niepełny wyprost stawu łokciowego. Fazy górnej - głowa musi być nad drążkiem, zaczynając już od brody.

2. Wygięcie w odcinku lędzwiowym - krótko mówiąc ręce muszą mieć kąt półpełny względem tułowia.

3. Unoszenie barków - oznacza brak depresji (obniżenia) i retrakcji (ściągnięcia) łopatek, przez co barki podchodzą wysoko w kierunku uszu, a pracę głównych mięśni grzbietu (zwłaszcza najszerszego grzbietu) niepotrzebnie przejmują mięśnie czworoboczne oraz dźwigacz łopatki.

4. Brak rotacji zewnętrznej ramienia w górnej fazie - oznacza, że w szczytowym momencie ruchu łokcie uciekają na boki lub do tyłu zamiast kierować się w dół i lekko przed tułów, co wymusza rotację wewnętrzną barków, utrudnia pełne spięcie mięśni najszerszych grzbietu i zwiększa ryzyko konfliktu podbarkowego.

5. Krzyżowanie nóg - Ogólnie jeżeli drążek jest wyżej niż wzrost lub lekko wyżej tylko to jest okej. Ale jak jest mocno powyżej to nie krzyżuj. 

## 2. Matematyczny opis błędów technicznych

### 2.1. Niepełny zakres ruchu (Range of Motion)

Punkty:
- `left_shoulder` (11), `right_shoulder` (12)
- `left_elbow` (13), `right_elbow` (14)
- `left_wrist` (15), `right_wrist` (16)
- `chin` - punkt brody z Face Mesh
- `bar_position` - położenie drążka

Dla trzech punktów:
- \(A\): bark (shoulder)
- \(B\): łokieć (elbow)
- \(C\): nadgarstek (wrist)
Wzór na kąt:
\[
\boxed{
\theta=\arccos\left(
\frac{(A-B)\cdot(C-B)}
{\|A-B\|\cdot\|C-B\|}
\right)
}
\]

Po rozpisaniu współrzędnych 2D:
\[
\theta=\arccos\left(
\frac{
(x_A-x_B)(x_C-x_B)+(y_A-y_B)(y_C-y_B)
}{
\sqrt{(x_A-x_B)^2+(y_A-y_B)^2}
\sqrt{(x_C-x_B)^2+(y_C-y_B)^2}
}
\right)
\]

Kąt w stawie łokciowym:

\[
\theta_L=\angle(Shoulder_L,Elbow_L,Wrist_L)
\]

\[
\theta_R=\angle(Shoulder_R,Elbow_R,Wrist_R)
\]

Kąty obu łokci oceniamy osobno. Do ogólnego podsumowania można dodatkowo obliczyć:

\[
\theta_{elbow}=\frac{\theta_L+\theta_R}{2}
\]

Położenie brody względem drążka:

\[
\Delta y_{chin}=y_{chin}-y_{bar}
\]

Interpretacja:
- \(\Delta y_{chin}<0\) - broda znajduje się powyżej drążka,
- \(\Delta y_{chin}=0\) - broda znajduje się na wysokości drążka,
- \(\Delta y_{chin}>0\) - broda znajduje się poniżej drążka.

Warunki prawidłowego wykonania:

| Faza | Warunek prawidłowy | Błąd |
|---|---|---|
| Dolna | \(\theta_L,\theta_R \in [160^\circ,180^\circ]\) | przynajmniej jeden łokieć ma kąt poniżej \(160^\circ\) |
| Górna | \(\Delta y_{chin}<0\) | \(\Delta y_{chin}\geq0\) |

Warto dodatkowo oznaczyć asymetrię łokci:

\[
E_{asym}=|\theta_L-\theta_R|
\]

- \(0^\circ-10^\circ\) - niewielka asymetria,
- \(10^\circ-20^\circ\) - umiarkowana asymetria,
- powyżej \(20^\circ\) - duża asymetria.

Uwaga: jeśli używany jest wyłącznie MediaPipe Pose, punkt `nose` (0) jest tylko przybliżeniem położenia brody. Do sprawdzenia przekroczenia drążka należy użyć punktu `chin` z Face Mesh. Położenie brody i kąt łokcia są dwoma niezależnymi warunkami zakresu ruchu.

### 2.2. Nadmierne wygięcie tułowia / nieprawidłowa pozycja miednicy

Punkty:
- `left_shoulder` (11), `right_shoulder` (12)
- `left_hip` (23), `right_hip` (24)
- `left_knee` (25), `right_knee` (26)

Wykorzystujemy trzy punkty:
- \(S\): środek barków,
- \(H\): środek bioder,
- \(K\): środek kolan.
Najpierw wyznaczamy środki punktów:
\[
S=\left(
\frac{x_{LS}+x_{RS}}{2},
\frac{y_{LS}+y_{RS}}{2}
\right)
\]

\[
H=\left(
\frac{x_{LH}+x_{RH}}{2},
\frac{y_{LH}+y_{RH}}{2}
\right)
\]

\[
K=\left(
\frac{x_{LK}+x_{RK}}{2},
\frac{y_{LK}+y_{RK}}{2}
\right)
\]

Następnie obliczamy kąt w punkcie bioder \(H\):
\[
\boxed{
\theta_{torso}=\arccos\left(
\frac{(S-H)\cdot(K-H)}
{\|S-H\|\cdot\|K-H\|}
\right)
}
\]

Po rozpisaniu współrzędnych 2D:
\[
\theta_{torso}=\arccos\left(
\frac{
(x_S-x_H)(x_K-x_H)+(y_S-y_H)(y_K-y_H)
}{
\sqrt{(x_S-x_H)^2+(y_S-y_H)^2}
\sqrt{(x_K-x_H)^2+(y_K-y_H)^2}
}
\right)
\]

Kąt w biodrze, wyznaczony przez środek barków, bioder i kolan:

\[
\theta_{torso}=\angle(S,H,K)
\]

Przybliżony zakres dla pozycji zbliżonej do wyprostowanej:

| Faza | Zakres roboczy |
|---|---:|
| Dolna | \(160^\circ-180^\circ\) |
| Podciąganie | \(150^\circ-180^\circ\) |
| Górna | \(140^\circ-180^\circ\) |

Klasyfikacja odchylenia od pozycji wyprostowanej:

- \(160^\circ-180^\circ\) - tułów i biodra zbliżone do wyprostu,
- \(150^\circ-159^\circ\) - umiarkowane zgięcie w biodrze,
- poniżej \(150^\circ\) - wyraźne zgięcie w biodrze.

Ważne: ten kąt opisuje ustawienie tułowia względem uda, a nie bezpośrednio lordozę lędźwiową. MediaPipe Pose nie wyznacza krzywizny kręgosłupa, więc na jego podstawie nie można wiarygodnie rozpoznać samego przeprostu lędźwiowego.

### 2.3. Unoszenie barków w kierunku uszu

Punkty:
- `left_ear` (7), `right_ear` (8)
- `left_shoulder` (11), `right_shoulder` (12)

Wskaźnik pionowej odległości ucha od barku:

\[
d_L=|y_{LShoulder}-y_{LEar}|
\]

\[
d_R=|y_{RShoulder}-y_{REar}|
\]

Długość tułowia w obrazie:

\[
L_{torso}=\|S-H\|
\]

Znormalizowany wskaźnik odległości:

\[
E_{shoulder}=\frac{d_L+d_R}{2L_{torso}}
\]

Orientacyjna klasyfikacja:

- \(E_{shoulder}<0.08\) - bardzo mała odległość ucha od barku, możliwe nadmierne uniesienie barków,
- \(0.08\leq E_{shoulder}<0.12\) - strefa pośrednia,
- \(E_{shoulder}\geq0.12\) - większa odległość ucha od barku.

Wskaźnik należy obliczać przede wszystkim w dolnej fazie i podczas podciągania. Nie jest to bezpośredni pomiar depresji ani retrakcji łopatek. Wynik zależy od proporcji ciała, pochylenia głowy i perspektywy kamery, dlatego należy traktować go jako heurystykę, a nie samodzielny dowód błędu.

### 2.4. Nieprawidłowe ustawienie łokci w górnej fazie

Punkty:
- `left_elbow` (13), `right_elbow` (14)
- `left_shoulder` (11), `right_shoulder` (12)
- `left_hip` (23), `right_hip` (24)

W widoku frontalnym można ocenić, jak daleko łokcie przemieszczają się na boki względem barków.

Szerokość barków:

\[
W_S=|x_{RShoulder}-x_{LShoulder}|
\]

Średnie boczne odchylenie łokci:

\[
E_{elbow}=
\frac{
|x_{LElbow}-x_{LShoulder}|+
|x_{RElbow}-x_{RShoulder}|
}{2W_S}
\]

Klasyfikacja w górnej fazie:

- \(E_{elbow}\leq0.35\) - łokcie pozostają stosunkowo blisko pionowej osi barków,
- \(0.35<E_{elbow}\leq0.50\) - umiarkowane odchylenie na boki,
- \(E_{elbow}>0.50\) - duże odchylenie łokci na boki.

Wartości te są progami roboczymi dla nagrania frontalnego. Nie mierzą bezpośrednio rotacji zewnętrznej kości ramiennej. Do oceny rotacji barku potrzebna jest analiza 3D lub dodatkowe punkty opisujące orientację kończyny.

### 2.5. Krzyżowanie nóg

Punkty:
- `left_knee` (25), `right_knee` (26)
- `left_ankle` (27), `right_ankle` (28)

W widoku frontalnym krzyżowanie nóg można wykrywać przez zmianę kolejności punktów po lewej i prawej stronie ciała.

Warunek zmiany kolejności kolan i kostek:

\[
(x_{LK}-x_{RK})(x_{LA}-x_{RA})<0
\]

- wynik mniejszy od \(0\) - kolejność punktów zmienia się, co wskazuje na możliwe skrzyżowanie nóg,
- wynik większy od \(0\) - kolejność punktów jest zachowana,
- wynik równy \(0\) - punkty nakładają się w osi \(x\), więc ocena jest niejednoznaczna.

Dodatkowo można obliczyć odległości:

\[
d_K=\|P_{LK}-P_{RK}\|,\qquad
d_A=\|P_{LA}-P_{RA}\|
\]

Nie należy klasyfikować samego małego odstępu między kostkami jako błędu. Skrzyżowanie nóg nie zawsze jest nieprawidłowe, szczególnie gdy wysokość drążka wymusza ugięcie nóg. W ocenie należy uwzględnić wysokość drążka i pozycję stóp.
