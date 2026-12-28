# Projet motor-twin-diagnosis — scripts MATLAB/Octave (partie signal)

Ces fichiers reprennent en MATLAB les résultats du code Python du projet (repliement spectral, quantification, analyse d'enveloppe CWRU). Ils n'utilisent aucune boîte à outils : MATLAB Online (licence de base) et GNU Octave sans paquet suffisent. Les paramètres des démonstrations logicielles sont **illustratifs, choisis**, pas issus d'une fiche technique.

Résultat de chaque fichier : **simulation logicielle**, sauf `demo_enveloppe_cwru.m` qui traite des **expériences physiques enregistrées par d'autres** (données CWRU, notre traitement).

## Scripts (à lancer)

| Fichier | Rôle | Équivalent Python | Type de résultat |
|---|---|---|---|
| `verifier_fonctions.m` | contrôles analytiques de toutes les fonctions ; erreur si un contrôle échoue | `tests/` (modules `signal` et `acquisition`) | simulation logicielle |
| `demo_repliement.m` | repliement 950 Hz → 50 Hz à fe = 1 kHz, filtre anti-repliement, raie 1× à 15 Hz à fe = 40 Hz ; écrit `outputs/matlab_repliement.png` | `scripts/demo_repliement.py` | simulation logicielle |
| `demo_quantification.m` | RSB en fonction du nombre de bits, bruit analogique, saturation ; écrit `outputs/matlab_quantification.png` | `scripts/demo_quantification.py` | simulation logicielle |
| `demo_enveloppe_cwru.m` | spectre d'enveloppe de 3 défauts de roulement et de l'enregistrement sain ; écrit `outputs/matlab_cwru.png` | `scripts/demo_cwru.py` | expérience physique (données CWRU enregistrées par d'autres) |

## Fonctions (appelées par les scripts, une fonction par fichier)

| Fichier | Rôle | Équivalent Python |
|---|---|---|
| `spectre_crete.m` | spectre monoface, amplitude **crête**, fenêtre de Hann périodique ou rectangulaire | `src/motor_twin/signal/spectrum.py` |
| `enveloppe_spectre.m` | passe-bande FFT, signal analytique, spectre de l'enveloppe | `src/motor_twin/signal/envelope.py` |
| `gain_passe_bande.m` | masque du passe-bande Butterworth aller-retour (module identique à `sosfiltfilt`) | `src/motor_twin/signal/envelope.py` |
| `butter_analogique.m` | gain complexe d'un Butterworth analogique passe-bas | `src/motor_twin/acquisition/chain.py` |
| `can_mid_rise.m` | quantificateur « mid-rise » avec saturation | `src/motor_twin/acquisition/chain.py`, `sampling.py` |
| `rsb_db.m` | rapport signal sur bruit (dB) | `src/motor_twin/acquisition/sampling.py` |
| `kurtosis_pearson.m` | kurtosis de Pearson (gaussienne = 3) | `src/motor_twin/signal/indicators.py` |
| `decimer_fft.m` | décimation par FFT (48 kHz → 12 kHz) | `scipy.signal.decimate` dans `scripts/demo_cwru.py` |
| `lire_manifest.m`, `lire_cwru.m` | lecture de `data/manifest.csv` et d'un enregistrement CWRU | `src/motor_twin/data/cwru.py` |
| `nouvelle_figure.m`, `remplir_texte.m`, `tableau_ligne.m`, `oui_non.m`, `controle.m` | mise en forme (figure, tableaux alignés avec accents, test) | sans objet |

Aucun script ne contient de fonction locale : Octave définit les fonctions locales d'un script seulement quand l'exécution atteint leur définition, alors que MATLAB les exige en fin de fichier ; les deux ne sont donc pas compatibles et chaque aide est un fichier à part.

## Exécution

Depuis la racine du dépôt, dans Octave 11 :

```
octave-cli --no-gui --eval "run('matlab/verifier_fonctions.m')"
octave-cli --no-gui --eval "run('matlab/demo_repliement.m')"
octave-cli --no-gui --eval "run('matlab/demo_quantification.m')"
octave-cli --no-gui --eval "run('matlab/demo_enveloppe_cwru.m')"
```

. Dans MATLAB Online : téléverser le dossier `matlab/` (et `data/` pour CWRU), puis `run('demo_repliement.m')`, etc. Les chemins sont relatifs au script (`fileparts(mfilename('fullpath'))`). Les figures sont écrites dans `outputs/matlab_*.png`. `demo_enveloppe_cwru.m` lit `data/manifest.csv` et `data/raw/cwru/` ; `MOTOR_TWIN_CWRU_DIR` peut désigner un autre dossier d'enregistrements.

Particularités d'Octave 11.3 sous Windows, constatées à l'exécution :

- `octave-cli` n'écrit pas une figure invisible (moteur fltk : « requires visible figure »). `nouvelle_figure.m` crée donc la figure visible sous Octave (une fenêtre apparaît quelques secondes) et invisible sous MATLAB. Le moteur `gnuplot` ne convient pas : il casse les titres sur plusieurs lignes.
- Après l'écriture d'un PNG, `octave-cli` renvoie le code de sortie 127 alors que le script est allé au bout et que le PNG est correct (comportement observé d'Octave avec fltk et `print`, reproduit avec un script de trois lignes sans notre code). `verifier_fonctions.m`, qui n'ouvre aucune figure, renvoie 0 si tout passe et 1 si un contrôle échoue (testé avec un échec volontaire).
- Un avertissement « using the fltk graphics toolkit is discouraged » est affiché ; il est sans effet sur les résultats.

## Fonctions toolbox délibérément évitées

| Fonction de toolbox | Remplacement en MATLAB de base |
|---|---|
| `butter`, `filtfilt`, `sosfiltfilt` | module du Butterworth passe-bande calculé analytiquement (`gain_passe_bande.m`, transformation bilinéaire) appliqué comme masque FFT à phase nulle ; gain analogique par les pôles (`butter_analogique.m`) |
| `hilbert` | signal analytique par le multiplicateur FFT (1, 2, …, 2, 1, 0, …) dans `enveloppe_spectre.m` |
| `hann` | fenêtre de Hann périodique écrite par sa formule dans `spectre_crete.m` |
| `pwelch` | non utilisé : un seul spectre FFT fenêtré avec correction du gain cohérent |
| `kurtosis` (Statistics Toolbox) | `kurtosis_pearson.m` (moments centrés) |
| `decimate` | masque FFT passe-bas puis un échantillon sur quatre (`decimer_fft.m`) |
| `designfilt`, `envspectrum`, `bearingFaultBands` | traitement écrit explicitement ; fréquences de défaut = multiples de fr publiés par le site CWRU |
| `sgtitle`, `tiledlayout`, `xline` | `title` à deux lignes, `subplot`, `plot` de segments |
| `strsplit`, tableaux de chaînes | `regexp(ligne, ',', 'split')`, chaînes entre apostrophes |

## Comparaison MATLAB / Python

**MATLAB lui-même n'a pas été lancé : seul GNU Octave 11.3 a exécuté ces fichiers** (le 2026-12-02). Les valeurs « MATLAB » ci-dessous sont celles qu'Octave a affichées. Les colonnes « Python » viennent de `uv run python scripts/demo_repliement.py`, `scripts/demo_quantification.py` et `scripts/demo_cwru.py`, lancés le même jour. Écart = MATLAB − Python (sauf mention). Tout est en **simulation logicielle** (paramètres illustratifs), sauf la partie CWRU (expérience physique, données enregistrées par d'autres).

### Repliement spectral (`demo_repliement.m`)

| Grandeur | Théorie | Python | MATLAB (Octave 11.3) | Écart MATLAB − Python |
|---|---|---|---|---|
| Fausse raie à fe = 1 kHz (Hz) | 50 | 50 | 50 | 0 |
| Amplitude sans filtre (mm/s) | 0,3 | 0,3 | 0,3 (écart à la théorie −1,1·10⁻¹⁶) | 0 |
| Amplitude avec filtre (mm/s) | 0,0029833 | 0,0029799 | 0,0029833 | +3,4·10⁻⁶ (+0,11 %) |
| Atténuation de la fausse raie (dB) | −40,049 | −40,058 | −40,049 | +0,009 dB |
| Rapport raie 1× filtre/brut | 1,0000 | 1,0000 | 1,0000 | 0 |
| Raie 1× apparente à fe = 40 Hz (Hz) | 15 | 15 | 15 | 0 |

- **Amplitude et atténuation avec filtre.** MATLAB retrouve exactement la théorie (écart 2·10⁻¹⁷ mm/s) parce qu'il applique le gain complexe du filtre analogique à chaque sinusoïde en régime établi. Python simule un filtre numérique bilinéaire sur la grille fine à 100 kHz, dont le gain à 950 Hz est un peu plus faible que celui du filtre analogique : la pré-distorsion en tan(π f / fs) donne un rapport de fréquences réduit multiplié par environ 1,00027, soit (1,00027)⁻⁴ ≈ 0,9989 sur le gain, ce qui correspond à l'écart observé (−0,11 %, −0,009 dB). Calcul fait à la main avec les valeurs du projet ; ce n'est pas une mesure séparée.
- **Raies sans filtre et 1×.** Les fréquences 25, 50 et 950 Hz tombent exactement sur des raies (Δf = 0,5 Hz), donc la fenêtre de Hann donne l'amplitude exacte dans les deux langages.

### Quantification (`demo_quantification.m`)

RSB en dB. Théorie : 25,76 / 37,80 / 49,84 / 61,88 / 73,92 / 85,96 / 98,00 (quantification seule) et 25,74 / 37,48 / 46,36 / 48,73 / 48,93 / 48,94 / 48,94 (avec bruit), pour N = 4, 6, 8, 10, 12, 14, 16 bits.

| N (bits) | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|
| Quantification seule, Python | 25,67 | 38,07 | 49,97 | 61,89 | 74,03 | 85,97 | 98,07 |
| Quantification seule, MATLAB | 25,67 | 38,07 | 49,97 | 61,89 | 74,03 | 85,97 | 98,07 |
| Écart MATLAB − Python | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |
| Avec bruit, Python | 25,65 | 37,77 | 46,41 | 48,76 | 48,98 | 48,91 | 48,91 |
| Avec bruit, MATLAB | 25,65 | 37,76 | 46,45 | 48,70 | 48,97 | 48,97 | 48,87 |
| Écart MATLAB − Python | 0,00 | −0,01 | +0,04 | −0,06 | −0,01 | +0,06 | −0,04 |

| Grandeur | Théorie | Python | MATLAB (Octave 11.3) | Écart MATLAB − Python |
|---|---|---|---|---|
| Croisement q²/12 = σ² (bits) | 7,85 | 7,85 | 7,85 | 0 |
| Part saturée (A = 1,25 FS, 12 bits) | 0,4097 | 0,4098 | 0,4098 | 0 |

- **Quantification seule.** Aucun tirage aléatoire : le même signal passe par le même quantificateur, donc les deux langages donnent les mêmes valeurs à 0,01 dB. L'écart à la théorie (jusqu'à +0,27 dB à N = 6) est celui de la formule 6,02 N + 1,76 dB, qui suppose une erreur de quantification uniforme ; il est le même en Python et en MATLAB.
- **Avec bruit.** Les générateurs aléatoires ne sont pas les mêmes (`rng(18)` en MATLAB/Octave, `numpy.random.default_rng` en Python, avec la même graine 18 mais des suites différentes) : les 10 000 tirages de bruit diffèrent, d'où des écarts de l'ordre de 0,05 dB, plus faibles que l'écart à la théorie. Les valeurs MATLAB varient d'ailleurs entre MATLAB et Octave, qui n'ont pas le même `rng`.
- **Saturation.** La part de l'échantillon hors plage dépend seulement de la sinusoïde, d'où l'accord à 10⁻⁴ (nombre fini d'échantillons).

### Analyse d'enveloppe CWRU (`demo_enveloppe_cwru.m`) — expérience physique, données CWRU enregistrées par d'autres

| Enregistrement (défaut) | Grandeur | Python | MATLAB (Octave 11.3) | Écart MATLAB − Python |
|---|---|---|---|---|
| 105.mat (BPFI) | fréquence attendue → mesurée (Hz) | 162,2 → 161,7 | 162,2 → 161,7 | 0 (même raie de la FFT) |
| | raie (unité du fichier) | 0,18290 | 0,1829 | < 0,01 % |
| | rapport raie / sain | 260,4 | 260,8 | +0,15 % |
| | kurtosis du signal passe-bande | 5,4736 | 5,4735 | −0,002 % |
| | identifié | oui | oui | — |
| 118.mat (BSF) | fréquence attendue → mesurée (Hz) | 141,1 → 143,7 | 141,1 → 143,7 | 0 |
| | rapport raie / sain | 14,3 | 14,3 | < 0,2 % |
| | kurtosis | 2,9874 | 2,9874 | 0,001 % |
| | identifié | non | non | — |
| 130.mat (BPFO) | fréquence attendue → mesurée (Hz) | 107,3 → 107,6 | 107,3 → 107,6 | 0 |
| | raie (unité du fichier) | 0,62837 | 0,6284 | < 0,01 % |
| | rapport raie / sain | 942,7 | 944,6 | +0,2 % |
| | kurtosis | 7,6141 | 7,6141 | 0,0001 % |
| | identifié | oui | oui | — |
| 97.mat (sain) | kurtosis passe-bande | 3,0759 | 3,0764 | +0,017 % |

(Python : valeurs de `run_demo`, imprimées avec plus de décimales. Les valeurs MATLAB sont celles du tableau d'Octave, à 4 chiffres, sauf les kurtosis, relus avec 6 décimales.)

- **Rapports raie / sain (+0,15 % et +0,2 %).** Les enregistrements de défaut, à 12 kHz, ne passent pas par la décimation : leur raie est la même à mieux que 0,01 % dans les deux langages. L'écart vient du niveau sain : l'enregistrement 97.mat (48 kHz) est décimé par un filtre FIR de `scipy.signal.decimate` en Python et par un masque FFT à 5 kHz en MATLAB. Vérifié en Python : en remplaçant `decimate` par ce masque FFT, l'amplitude saine aux trois fréquences devient 0,00041031 / 0,00070125 / 0,00066524, soit les valeurs MATLAB (0,0004103 / 0,0007013 / 0,0006652) au lieu de 0,00041112 / 0,00070245 / 0,00066656 ; l'écart est donc de l'ordre de −0,2 % sur le niveau sain, d'où +0,2 % sur le rapport.
- **Kurtosis des fichiers de défaut.** Écart de l'ordre de 10⁻⁵ à 10⁻⁴ en relatif : filtrage circulaire par FFT (MATLAB) contre `sosfiltfilt`, qui prolonge le signal aux extrémités ; seuls les bords de l'enregistrement diffèrent.
- **Kurtosis sain.** 3,0764 contre 3,0759 : s'ajoutent les deux causes (décimation FFT et filtrage circulaire) ; avec la seule décimation FFT et `sosfiltfilt`, Python donne 3,0763.
- **Décisions.** Les trois décisions « identifié » sont identiques ; 118.mat reste non identifié (raie à +1,86 % de la fréquence du site, rapport 14,3 supérieur à 3 mais écart de fréquence supérieur à 1 %).

### Fonctions dont le comportement MATLAB peut différer d'Octave

Vérifié seulement sous Octave 11.3 ; points à surveiller dans MATLAB Online (non testés) :

- `nouvelle_figure.m` : figure invisible sous MATLAB, visible sous Octave. Taille du PNG fixée par `PaperPosition` à 150 dpi : à contrôler dans MATLAB (900 × 1100 px, 900 × 850 px, 900 × 1000 px attendus).
- `legend`, `text` et polices : l'habillage des figures (position de la légende, largeur du texte) est celui d'Octave ; la mise en page peut légèrement changer dans MATLAB.
- Accents dans les sources (UTF-8, sans BOM) : corrects sous MATLAB Online ; un MATLAB de bureau Windows peut exiger l'encodage UTF-8 de l'éditeur.
- `rng(18)` : le générateur n'est pas le même dans MATLAB et dans Octave. Les valeurs qui dépendent du bruit (RSB « avec bruit », panneaux (b) et (c) de la figure de repliement) ne seront pas identiques à celles d'Octave ; les tableaux de théorie, de repliement et de CWRU n'en dépendent pas.
- Alignement des tableaux : Octave compte les octets, MATLAB les lettres ; `remplir_texte.m` donne le même résultat dans les deux cas.
