# Choix des capteurs : jumeau numérique d'un moteur DC (ventilateur)

Date d'accès de toutes les sources : **2026-12-02**.

**Règle suivie.** Seules les valeurs lues dans la fiche du fabricant (PDF ouvert et lu page par page) figurent dans les tableaux. Une valeur non lue est notée « non vérifié ». Les remarques marquées *(calcul)* ou *(remarque d'ingénierie)* sont des déductions de l'auteur, pas des valeurs de fiche.

**Non accessible lors de la consultation.** Le site analog.com ne répondait pas : les fiches ADXL345 et MAX31865 n'ont pas pu être ouvertes. Les pages produit Omron et pcb.com ont renvoyé 403. Les valeurs Omron et PCB viennent donc des PDF de catalogue du fabricant, ouverts à la place des pages produit.

---

## 1. Vibration : deux accéléromètres sur le même palier, direction radiale

### Besoin déduit des données

| Phénomène | Fréquence utile | Bande à couvrir |
|---|---|---|
| Balourd (1×fr) | fr ≈ 25 Hz | 25 Hz |
| Désalignement (2×fr, jusqu'à 5×fr) | jusqu'à ≈ 125 Hz | 125 Hz |
| Défauts de roulement (enveloppe dans la bande de résonance) | 1 à 6 kHz (typique) | ≥ 5 kHz, mieux 6 kHz |
| CWRU (validation) | échantillonnage 12 kHz et 48 kHz | bande ≥ 5 kHz pour comparer aux enregistrements |

Pour échantillonner un signal de bande B sans repliement, fe doit dépasser 2·B (Nyquist) et un filtre anti-repliement est nécessaire *(calcul)*. Pour B = 6 kHz, il faut fe ≥ 12 kHz, ce qui correspond à l'enregistrement CWRU à 12 kHz.

### 1a. Accéléromètre industriel IEPE : PCB Piezotronics **352C33**

Source : fiche de spécification « 352C33, ICP Accelerometer, Revision H, ECN 28610 », incluse dans le manuel d'installation du fabricant (page 11 du PDF).
URL : <https://Pcb.com/contentStore/docs/pcb_corporate/vibration/products/manuals/352c33.pdf>
Page 1 du PDF : titre du produit « High sensitivity, ceramic shear ICP accel., 100 mV/g, 0.5 Hz to 10k Hz, 10-32 top conn ».
La page produit pcb.com/products?m=352c33 a renvoyé 403 : non ouverte.

| Paramètre | Valeur lue | Unité |
|---|---|---|
| Sensibilité | 100 (±10 %) = 10,2 mV/(m/s²) | mV/g |
| Plage de mesure | ±50 g crête (±490 m/s²) | g |
| Bande passante ±5 % | 0,5 à 10 000 | Hz |
| Bande passante ±10 % | 0,3 à 15 000 | Hz |
| Fréquence de résonance | ≥ 50 | kHz |
| Résolution large bande (1 à 10 000 Hz) | 0,00015 (typique) | g rms |
| Bruit spectral à 1 kHz | 1,4 (typique) | µg/√Hz |
| Non-linéarité | ≤ 1 | % |
| Sensibilité transverse | ≤ 5 | % |
| Alimentation (excitation) | 18 à 30 V DC, courant constant 2 à 20 mA | |
| Tension de polarisation de sortie | 7 à 12 | V DC |
| Impédance de sortie | ≤ 200 | ohm |
| Plage de température | -54 à +93 | °C |
| Élément / géométrie | céramique, cisaillement | |
| Boîtier / fixation | titane, hermétique ; filetage 10-32 femelle, couple 10 à 20 in-lb | |
| Masse | 5,8 | g |
| Connecteur | 10-32 coaxial, sur le côté | |

Remarque du fabricant (spécification) : les valeurs sont données à température ambiante et les « valeurs typiques » sont repérées par la note [1].

**Voit les défauts de roulement : oui.** La réponse est plate à ±5 % jusqu'à 10 kHz et la résonance (≥ 50 kHz) est bien au-dessus de la bande d'enveloppe de 1 à 6 kHz. Elle couvre aussi le balourd et le désalignement (0,5 Hz à 125 Hz) : le bas de bande est à 0,5 Hz.

**Contrainte d'intégration.** Un IEPE a besoin d'une source de courant constant (2 à 20 mA, 18 à 30 V) et d'une sortie couplée en alternatif. Un ESP32 ne peut pas l'exciter directement : il faut un conditionneur IEPE ou une carte d'acquisition. Le manuel indique aussi que le montage dégrade la bande haute (stud > adhésif > aimant) : fixer par goujon sur le palier pour garder la bande de 10 kHz.

### 1b. Accéléromètre MEMS pour banc ESP32 : STMicroelectronics **IIS3DWB**

Source : fiche technique DS12569 Rev 8, juillet 2025.
URL : <https://www.st.com/resource/en/datasheet/iis3dwb.pdf>
Lue : pages 1, 5 (Table 3) et 6 (Table 4), plus les pages 8 et 9.

| Paramètre | Valeur lue | Unité |
|---|---|---|
| Axes / sortie | 3 axes, sortie numérique | |
| Plages (FS) | ±2 / ±4 / ±8 / ±16 | g |
| Sensibilité | 0,061 (±2 g), 0,122 (±4 g), 0,244 (±8 g), 0,488 (±16 g), tolérance -2 % / +2 % | mg/LSB |
| Bande passante (point à -3 dB) | min 5 ; typique 6,3 (« de dc à 6 kHz (±3 dB) » en page 1) | kHz |
| Fréquence d'échantillonnage (ODR) | 26,667 (typique) | kHz |
| Densité de bruit, 3 axes actifs | 75 (X, Y) ; 110 (Z), typique | µg/√Hz |
| Fréquence de résonance du capteur | 6,9 (X, Y) ; 7,0 (Z) | kHz |
| Interface | SPI (toutes les fonctions) ; I²C limité à un axe, non recommandé | |
| Fréquence d'horloge SPI | max 10 | MHz |
| Alimentation | 2,1 à 3,6 V ; courant typique 1,1 mA (max 1,3 mA) | |
| Plage de température | -40 à +105 | °C |
| Boîtier | LGA-14L, 2,5 × 3,0 × 0,83 mm | |

Applications citées par ST : surveillance vibratoire, surveillance de l'état, maintenance prédictive.

**Voit les défauts de roulement : oui, dans la bande 1 à 6 kHz.** La bande à -3 dB va au moins jusqu'à 5 kHz (min) et typiquement 6,3 kHz. Avec ODR = 26,667 kHz, le Nyquist est 13,3 kHz *(calcul)*, ce qui laisse de la marge pour le rééchantillonnage vers 12 kHz. Limites : (i) la résonance propre du capteur est à ≈ 6,9 kHz, donc une bande d'enveloppe centrée près de 6 à 7 kHz serait déformée ; (ii) les valeurs min/max de la fiche sont des résultats de caractérisation à 3σ, non testés en production (note 1 de la Table 3) ; (iii) le bruit de 75 µg/√Hz est supérieur à celui du PCB 352C33 (1,4 µg/√Hz à 1 kHz), donc moins sensible aux petits défauts.

**Compatibilité ESP32 : non vérifié.** La fiche ST ne cite pas l'ESP32. *(Remarque d'ingénierie)* : alimentation 2,1 à 3,6 V et SPI à 10 MHz max sont compatibles avec les niveaux 3,3 V d'un ESP32, mais cette compatibilité n'est pas écrite dans la fiche. La disponibilité d'une carte d'évaluation et le prix (« bas coût ») ne sont pas vérifiés.

**Capteur MEMS « bas de gamme » qui ne voit que balourd et désalignement : non vérifié.** Je n'ai pas pu ouvrir la fiche de l'ADXL345 d'Analog Devices (domaine inaccessible), donc je ne donne aucune valeur pour lui. Règle de décision utilisable sans cette fiche : tout accéléromètre dont la bande à -3 dB est inférieure à environ 2 kHz ne couvre que le balourd (25 Hz) et le désalignement (≤ 125 Hz), pas la bande d'enveloppe de 1 à 6 kHz. À confirmer sur la fiche avant de citer un nom de pièce dans le rapport.

---

## 2. Température de bobinage : deux sondes Pt100 au même endroit

### 2a. Sonde : JUMO **902210** (sonde RTD à isolant minéral, selon DIN EN IEC 60751)

Source : JUMO, fiche technique 902210, version V2.00/EN/2026-01-06, 13 pages (pages 1 à 8 lues).
URL : <https://www.jumo.net/attachments/JUMO/attachmentdownload?id=2888>

| Paramètre | Valeur lue |
|---|---|
| Type de base choisi | 902210/10, sonde à fils nus |
| Éléments de mesure | 1× Pt100 en 2, 3 ou 4 fils ; 2× Pt100 en 2 fils (code 2003) ou en 3 fils (code 2001) |
| Classe de tolérance (code d'ordre) | 1 = classe B (standard) ; 2 = classe A ; 3 = classe AA. Classes A et AA seulement en 3 ou 4 fils |
| Plage de température (code d'ordre) | 415 : -50 à +600 °C ; 150 : -200 à +600 °C |
| Diamètre du tube de protection | 1,9 mm, 3 mm ou 6 mm |
| Temps de réponse, Ø 1,9 mm, dans l'air à 3 m/s | t0,5 ≈ 7,2 s ; t0,9 ≈ 20,5 s |
| Temps de réponse, Ø 1,9 mm, dans l'eau à 0,4 m/s | t0,5 ≈ 0,7 s ; t0,9 ≈ 2,1 s |
| Gaine de câble (plage d'ambiance) | PVC -5 à +80 °C ; silicone -50 à +180 °C ; PTFE -50 à +260 °C |
| Courant de mesure, auto-échauffement | non vérifié : non indiqué dans les pages lues |

Exemple de code d'ordre construit à partir du schéma de la page 7, **non validé par JUMO** : `902210/10-415-1001-2-1.9-<longueur EL>-000` (1× Pt100, 3 fils, classe A, Ø 1,9 mm). Pour deux sondes au même endroit : soit deux sondes 1001, soit une sonde à double élément (code 2001, 2× Pt100 en 3 fils dans la même gaine). La double sonde garantit le même point de mesure mais laisse en commun les erreurs de contact et de montage ; c'est un choix à justifier.

Disponibilité et prix : non vérifiés. Pour un bobinage, la sonde doit être isolée électriquement et la tension de claquage de la gaine n'est pas vérifiée (non indiquée dans les pages lues).

### 2b. Tolérances IEC 60751, telles que citées par un fabricant

Source : TE Connectivity, FAQ « Platinum RTD Sensors ». Ce n'est pas une fiche technique, mais une page de fabricant qui donne les formules. La page indique que les spécifications IEC 60751 et DIN EN 60751 sont identiques.
URL : <https://www.te.com/en/products/sensors/temperature-sensors/resources/faqs-platinum-rtd-sensors.html>

| Classe | Tolérance (°C), |T| = valeur absolue de la température en °C | Plage de validité citée par TE |
|---|---|---|
| Classe A (F0.15) | ±(0,15 + 0,002·\|T\|) | -30 à +300 °C |
| Classe B (F0.3) | ±(0,3 + 0,005·\|T\|) | -50 à +600 °C |

TE rappelle aussi : « The base resistance value for a Pt100 RTD is 100 Ω at 0 °C ».

Application *(calcul)* : à 100 °C, classe A = ±0,35 °C ; classe B = ±0,80 °C. À 0 °C : ±0,15 °C et ±0,30 °C. La fiche JUMO ne donne que le nom des classes, pas les formules ; les formules viennent donc de TE seul. Les formules des classes de la norme elle-même ne sont pas vérifiées dans le texte de la norme IEC 60751 (payante, non consultée). Une recherche sur Heraeus a confirmé des noms de classe (F 0.15 (A), F 0.3 (B)) mais ses fiches n'ont pas pu être ouvertes (404) : ne pas les citer.

Mise en garde (Endress+Hauser, document non retenu pour les valeurs) : la classe A d'une sonde à couche mince peut ne pas être tenue à haute température ; vérifier la plage garantie de la sonde choisie.

### 2c. Convertisseur RTD-numérique pour ESP32 : Analog Devices (Maxim) **MAX31865**

**Fiche non ouverte : tout est « non vérifié ».**
URL de la fiche à ouvrir : <https://www.analog.com/media/en/technical-documentation/data-sheets/max31865.pdf> (site analog.com inaccessible lors de la consultation).

| Paramètre | Valeur |
|---|---|
| Résolution | non vérifié |
| Précision | non vérifié |
| Temps de conversion | non vérifié |
| Alimentation, interface | non vérifié |

Indications non lues à la source, issues d'un extrait de moteur de recherche de la page japonaise d'Analog Devices (ADC 15 bits, résolution nominale 0,03125 °C, précision totale 0,5 °C, conversion 21 ms max). **À confirmer sur la fiche anglaise avant de les écrire dans le rapport.** Aucune alternative du fabricant n'a été vérifiée à sa place.

---

## 3. Courant moteur : capteur à effet Hall, DC jusqu'à 10 à 15 A

### Capteur : Allegro MicroSystems **ACS724LLCTR-20AB-S** (variante « -T » : performances identiques)

Source : fiche ACS724-DS, Rev. 25, 31 mars 2026 (pages 1 à 12 lues).
URL : <https://www.allegromicro.com/-/media/files/datasheets/acs724-datasheet.pdf>

Choix de la variante : ±20 A bidirectionnel, 100 mV/A, couvre 15 A avec 25 % de marge. Alternative unidirectionnelle 0 à 20 A, 200 mV/A : ACS724LLCTR-20AU (erreur totale typique ±0,7 % contre ±0,8 %, pages 11 et 12).

| Paramètre | Valeur lue | Unité |
|---|---|---|
| Plage de courant (IPR) | -20 à +20 (bidirectionnel) | A |
| Sensibilité (Vcc = 5 V) | 100 (typique) | mV/A |
| Tension de sortie à courant nul | Vcc × 0,5 | V |
| Bande passante (-3 dB, petit signal, CL = 1 nF, CF = 0) | 120 (typique) | kHz |
| Temps de réponse / de montée | 4 / 3 (typique, CL = 1 nF) | µs |
| Bruit, densité | 150 (typique) | µA(rms)/√Hz |
| Bruit, valeur intégrée (CF = 4,7 nF, CL = 1 nF, BW = 18 kHz) | 25 (typique) | mA(rms) |
| Erreur totale, IP = IPR(max), 25 à 150 °C | ±0,8 (typ., 3σ) ; limites -2 à +2 | % |
| Erreur totale, IP = IPR(max), -40 à 25 °C | ±4 (typ., 3σ) ; limites -6 à +6 | % |
| Erreur de sensibilité, 25 à 150 °C | ±0,6 (typ.) ; limites ±1,5 | % |
| Erreur d'offset, 25 à 150 °C | ±5 (typ.) ; limites ±10 | mV |
| Non-linéarité | ±1,5 (max) | % |
| Dérive sur la durée de vie, erreur totale | ±1 (typ.) ; limites ±3 | % |
| Alimentation | 4,5 à 5,5 V ; courant 10 typ. / 14 max | mA |
| Sortie | ratiométrique à Vcc ; charge ≥ 4,7 kΩ ; CL ≤ 10 nF | |
| Résistance du conducteur primaire | 1,2 (typique) | mΩ |
| Isolation | 2400 Vrms (essai agence UL 60950-1, certification en attente selon la note de la fiche) ; tension de service 420 Vpk ou VDC | |
| Plage de température | -40 à +150 | °C |
| Boîtier | SOIC8 (suffixe LC), 3000 pièces par bobine (conditionnement) | |

Les valeurs « typiques » précédées de ± sont des valeurs 3σ (note 1 des tableaux de performances).

**Pour les données.** À 15 A, soit 75 % de la pleine échelle, la sortie varie de 1,5 V autour de 2,5 V *(calcul)*. La bande de 120 kHz couvre largement les ondulations de courant du moteur et un échantillonnage de plusieurs kHz ; on peut la réduire avec le condensateur sur la broche FILTER pour baisser le bruit (page 1).

**Points d'attention.**
- La fiche précise l'erreur « à IP = IPR(max) » en pourcentage de IPR(max) : à courant faible, l'erreur relative est plus grande, car le terme d'offset (±5 mV typ., soit environ 0,05 A à 100 mV/A *(calcul)*) domine.
- Alimentation 5 V : la sortie peut atteindre 4,5 V à pleine échelle *(calcul)*. *(Remarque d'ingénierie)* : un ADC d'ESP32 en 3,3 V exige un diviseur de tension ou un ADC externe ; la plage de l'ADC de l'ESP32 n'a pas été vérifiée ici.
- Le courant moteur est un courant continu avec ondulation ; le capteur mesure AC et DC (page 1).
- La fiche est celle d'un circuit intégré (boîtier SOIC8), pas d'un module : une carte d'évaluation est nécessaire. Non vérifié : disponibilité et prix.

---

## 4. Vitesse : codeur incrémental, jusqu'à 3000 tr/min

### Codeur : Omron **E6B2-CWZ6C**, résolution **600 P/R**

Source : catalogue Omron « E6B2-C Rotary Encoder », pages 1 à 3 lues.
URL : <https://assets.omron.com/m/4e9b785b62076bef/original/E6B2_C_Q085-E1-03A-pdf.pdf>
Les pages produit et la fiche de ia.omron.com ont renvoyé 403.

| Paramètre | Valeur lue (colonne E6B2-CWZ6C) | Unité |
|---|---|---|
| Résolutions disponibles (page 1) | 10, 20, 30, 40, 50, 60, 100, 200, 300, 360, 400, 500, 600, 720, 800, 1000, 1024, 1200, 1500, 1800, 2000 | P/R |
| Résolution retenue | 600 (la résolution se précise à la commande, ex. « E6B2-CWZ6C 100P/R ») | P/R |
| Fréquence de réponse maximale | 100 | kHz |
| Vitesse maximale admissible | 6000 | tr/min |
| Voies de sortie | A, B et Z | |
| Déphasage A-B | 90° ±45° (1/4 T ±1/8 T) | |
| Sortie | collecteur ouvert NPN ; tension appliquée 30 V DC max, courant absorbé 35 mA max, tension résiduelle 0,4 V max | |
| Temps de montée et de descente | 1 µs max (tension 5 V, charge 1 kΩ, câble 2 m) | |
| Alimentation | 5 V DC -5 % à 24 V DC +15 %, ondulation crête-crête ≤ 5 % | |
| Consommation | 70 mA max ; appel de courant d'environ 9 A pendant environ 0,3 ms à la mise sous tension | |
| Couple de démarrage | 0,98 mN·m max | |
| Inertie | 3 × 10⁻⁷ kg·m² max à 600 P/R | |
| Charge d'arbre | radiale 30 N ; axiale 20 N | |
| Température de fonctionnement | -10 à +70 °C | |
| Protection | IP50 (IEC 60529), protection contre l'inversion de polarité et le court-circuit de sortie | |

Formule de la fiche : vitesse de réponse électrique maximale (tr/min) = fréquence de réponse maximale ÷ résolution × 60 (note 3, page 2).

**Application aux données** *(calcul)*. À 3000 tr/min = 50 tr/s, 600 P/R donnent 30 kHz sur la voie A. C'est inférieur à 100 kHz. La vitesse maximale électrique serait 100 kHz ÷ 600 × 60 = 10 000 tr/min, mais la limite mécanique de 6000 tr/min s'applique avant. En comptant les fronts A et B (décodage en quadrature), on obtient 4 × 30 kHz = 120 kHz de fronts, ce qui dépasse la capacité de comptage logicielle en interruption d'un microcontrôleur ; un compteur matériel (périphérique PCNT de l'ESP32, non vérifié ici) ou la mesure de la période serait préférable.

**Points d'attention.** (i) La sortie NPN à collecteur ouvert exige une résistance de tirage vers la tension logique ; la tension appliquée admise est de 30 V, donc un tirage à 3,3 V est permis par la fiche *(remarque d'ingénierie)*. (ii) Une résolution plus faible (par exemple 100 P/R) abaisse la fréquence à 5 kHz et facilite la mesure, au prix d'une résolution angulaire moindre. (iii) Disponibilité et prix : non vérifiés. Une page de recherche indiquait que la variante CWZ3E 600 P/R était « DISCONTINUED » ; ce n'est pas la variante retenue, mais la disponibilité du CWZ6C doit être contrôlée.

---

## 5. Température ambiante : capteur numérique simple

### Capteur : Texas Instruments **TMP117**

Source : fiche TI SNOSD82D, « TMP117 High-Accuracy, Low-Power, Digital Temperature Sensor With SMBus- and I²C-Compatible Interface », juin 2018, révisée septembre 2022 (pages 1 à 6 lues).
URL : <https://www.ti.com/lit/ds/symlink/tmp117.pdf>

| Paramètre | Valeur lue | Unité |
|---|---|---|
| Précision, -20 à +50 °C | ±0,1 (max) | °C |
| Précision, -40 à +70 °C | ±0,15 (max) | °C |
| Précision, -40 à +100 °C | ±0,2 (max) | °C |
| Précision, -55 à +125 °C | ±0,25 (max) | °C |
| Précision, -55 à +150 °C | ±0,3 (max) | °C |
| Résolution | 16 bits, 0,0078125 (7,8125 m°C) par LSB | °C |
| Temps de conversion (mode ponctuel, 8 moyennes) | 13 min ; 15,5 typ. ; 17,5 max | ms |
| Interface | I²C et SMBus ; 4 adresses possibles par la broche ADD0 | |
| Alimentation | 1,8 à 5,5 V (-55 à +150 °C) ; 1,7 à 5,5 V (-55 à +70 °C) | V |
| Courant, cycle de 1 Hz, sans moyenne | 3,5 typ. (5 max) | µA |
| Plage de fonctionnement | -55 à +150 | °C |
| Dérive à long terme (1000 h à 150 °C) | ±0,03 | °C |
| Boîtiers | WSON 6 broches (2,0 × 2,0 mm) ; DSBGA 6 broches (1,53 × 1,00 mm) | |

Conditions de la précision : 8 moyennes, cycle de conversion de 1 Hz, plot thermique du WSON non soudé (page 6).

**Pour les données.** La température ambiante varie lentement : 1 mesure par seconde suffit. La précision de ±0,1 °C (max) entre -20 et +50 °C est bien meilleure que celle de la sonde Pt100 de classe B (±0,3 °C à 0 °C), ce qui convient pour servir de référence ambiante dans le calcul de l'élévation de température du bobinage. L'auto-échauffement dû au courant de 3,5 µA est faible ; la thermique du boîtier (RθJA 70,7 °C/W pour le WSON) n'est pas utilisée ici.

**Points d'attention.** (i) La fiche cite l'ESP32 nulle part ; une alimentation 1,7 à 5,5 V et le bus I²C sont compatibles avec un ESP32 en 3,3 V *(remarque d'ingénierie)*. (ii) Le composant est de très petite taille : il faut une carte d'évaluation (disponibilité non vérifiée). (iii) Une alternative plus simple à câbler (sortie 1-Wire) n'a pas été vérifiée.

---

## 6. Justification, liée aux données

| Grandeur | Contrainte tirée des données | Choix | Ce qui la satisfait |
|---|---|---|---|
| Vibration, balourd et désalignement | fr ≈ 25 Hz, jusqu'à 5 fr ≈ 125 Hz | 352C33 ; IIS3DWB | Les deux couvrent 25 à 125 Hz (352C33 : 0,5 Hz à 10 kHz ; IIS3DWB : de DC à 6 kHz) |
| Vibration, roulements | enveloppe en bande 1 à 6 kHz ; CWRU à 12 et 48 kHz | 352C33 ; IIS3DWB | 352C33 : ±5 % à 10 kHz, résonance ≥ 50 kHz. IIS3DWB : bande ≥ 5 kHz (min), 6,3 kHz (typ.), ODR 26,667 kHz, résonance du capteur à 6,9 kHz |
| Température de bobinage | classe A ou B, deux sondes au même endroit | JUMO 902210 (Pt100, classe A ou B) | Tolérances ±(0,15 + 0,002·\|T\|) et ±(0,3 + 0,005·\|T\|) °C (source TE) |
| Courant moteur | DC jusqu'à 10 à 15 A | ACS724LLCTR-20AB | ±20 A, 100 mV/A, 120 kHz, erreur totale ±0,8 % typ. / ±2 % max |
| Vitesse | jusqu'à 3000 tr/min | E6B2-CWZ6C, 600 P/R | 30 kHz sur la voie A à 3000 tr/min (calcul) ; limite 100 kHz et 6000 tr/min |
| Température ambiante | référence lente | TMP117 | ±0,1 °C (max) de -20 à +50 °C, 16 bits |

**Chaîne d'acquisition (calcul, à reprendre dans le rapport avec le filtre anti-repliement).** Pour la bande de 6 kHz des roulements, fe ≥ 12 kHz (CWRU : 12 kHz). Le courant, la vitesse (mesure de période) et les températures sont lents : quelques centaines de hertz au plus pour le courant, 1 Hz pour les températures.

---

## 7. Tableau récapitulatif

| Grandeur | Pièce et fabricant | Spécifications clés (fiche) | URL lue | Accès |
|---|---|---|---|---|
| Vibration (industriel, IEPE) | 352C33, PCB Piezotronics | 100 mV/g ±10 % ; ±50 g ; 0,5 à 10 000 Hz (±5 %) ; résonance ≥ 50 kHz ; 0,00015 g rms ; 18 à 30 V, 2 à 20 mA | https://Pcb.com/contentStore/docs/pcb_corporate/vibration/products/manuals/352c33.pdf | 2026-12-02 |
| Vibration (MEMS, banc ESP32) | IIS3DWB, STMicroelectronics | ±2 à ±16 g ; BW -3 dB min 5, typ. 6,3 kHz ; ODR 26,667 kHz ; 75 µg/√Hz ; SPI ; 2,1 à 3,6 V | https://www.st.com/resource/en/datasheet/iis3dwb.pdf | 2026-12-02 |
| Vibration (MEMS faible bande, balourd seul) | ADXL345, Analog Devices | non vérifié (fiche inaccessible) | non lue | 2026-12-02 |
| Temp. bobinage | 902210 (Pt100, classes A/B), JUMO | Pt100 ; classe A, B ou AA (code d'ordre) ; -50 à +600 °C ; Ø 1,9 mm : t0,9 ≈ 20,5 s dans l'air à 3 m/s | https://www.jumo.net/attachments/JUMO/attachmentdownload?id=2888 | 2026-12-02 |
| Tolérances IEC 60751 | FAQ de TE Connectivity | A : ±(0,15 + 0,002·\|T\|) ; B : ±(0,3 + 0,005·\|T\|) °C | https://www.te.com/en/products/sensors/temperature-sensors/resources/faqs-platinum-rtd-sensors.html | 2026-12-02 |
| Convertisseur RTD-numérique | MAX31865, Analog Devices | non vérifié (fiche inaccessible) | non lue | 2026-12-02 |
| Courant | ACS724LLCTR-20AB-S, Allegro | ±20 A ; 100 mV/A ; 120 kHz ; 150 µA/√Hz ; erreur totale ±0,8 % typ. ; 4,5 à 5,5 V | https://www.allegromicro.com/-/media/files/datasheets/acs724-datasheet.pdf | 2026-12-02 |
| Vitesse | E6B2-CWZ6C 600 P/R, Omron | 600 P/R ; 100 kHz max ; 6000 tr/min max ; NPN collecteur ouvert ; 5 à 24 V, 70 mA | https://assets.omron.com/m/4e9b785b62076bef/original/E6B2_C_Q085-E1-03A-pdf.pdf | 2026-12-02 |
| Temp. ambiante | TMP117, Texas Instruments | ±0,1 °C max (-20 à 50 °C) ; 7,8125 m°C/LSB ; 15,5 ms typ. ; I²C ; 1,7 à 5,5 V | https://www.ti.com/lit/ds/symlink/tmp117.pdf | 2026-12-02 |

---

## 8. Valeurs et points non vérifiés

1. **MAX31865** (résolution, précision, temps de conversion) : fiche inaccessible. Les chiffres vus dans un extrait de recherche ne sont pas à citer sans ouverture de la fiche.
2. **ADXL345** : fiche inaccessible ; aucune valeur donnée. L'affirmation « capteur MEMS bas de gamme qui ne voit que balourd et désalignement » n'est appuyée que par la règle de bande (< 2 kHz), pas par une fiche.
3. **Tolérances IEC 60751** : formules lues sur une FAQ de TE, pas dans le texte de la norme ni dans la fiche JUMO.
4. **JUMO 902210** : courant de mesure, auto-échauffement, tenue diélectrique : non indiqués dans les pages 1 à 8 lues (les pages 9 à 13 n'ont pas été lues).
5. **Disponibilité et prix** de tous les composants et cartes d'évaluation : non vérifiés.
6. **Compatibilité ESP32** (niveaux, ADC, compteur matériel) : remarques d'ingénierie, pas des valeurs de fiche.
7. **pcb.com et Omron (pages produit)** : refus 403 ; les valeurs viennent des PDF du fabricant. La révision du PDF Omron (Q085-E1-03A) n'est pas indiquée dans les pages lues.
8. Aucune de ces fiches ne dit si les valeurs sont issues de simulation ou d'essais ; ce sont des spécifications de fabricant (valeurs « typiques » ou « max » selon la colonne).

---

## 9. Contre-vérification (02/12/2026)

Le texte des PDF des fabricants a été extrait une seconde fois, indépendamment de la première lecture, pour vérifier ces valeurs :

- **ACS724LLCTR-20AB** :
  - 100 mV/A à Vcc = 5 V (p. 2 et 12) ;
  - bande passante 120 kHz (p. 5) ;
  - bruit 25 mA rms avec CF = 4,7 nF et BW = 18 kHz (p. 5) ;
  - erreur totale à IPR(max) : ±0,8 % typ. (3σ), limites ±2 %, de 25 à 150 °C ; ±4 % typ., limites ±6 %, de −40 à 25 °C (p. 12).
- **IIS3DWB** :
  - plages ±2/±4/±8/±16 g ;
  - densité de bruit jusqu'à 75 µg/√Hz en 3 axes, 60 µg/√Hz en 1 axe (p. 1) ;
  - bande à ±3 dB : 5 kHz min, 6,3 kHz typ. ;
  - ODR 26,667 kHz (p. 5).
- **PCB 352C33** : 100 mV/g et 0,5 Hz à 10 kHz (titre, p. 1). Les autres valeurs de son tableau (plage, résolution, résonance, bruit) sont dans une partie du PDF qui ne s'extrait pas en texte : elles reposent sur la première lecture seule.
- **TMP117** :
  - ±0,1 °C max de −20 à 50 °C (p. 1) ;
  - 7,8125 m°C par LSB (p. 6) ;
  - conversion 15,5 ms typ., de 13 à 17,5 ms (p. 6).
- **Tolérances IEC 60751 citées par TE** : classe A ±(0,15 + 0,002·|T|) °C de −30 à +300 °C ; classe B ±(0,3 + 0,005·|T|) °C de −50 à +600 °C.

Non revérifiés : MAX31865 (site inaccessible), JUMO 902210, Omron E6B2-CWZ6C.
