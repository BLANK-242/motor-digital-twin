# Données (`data/`)

Les fichiers téléchargés vont dans `data/raw/` (ignoré par git, ne jamais les committer). Ce dossier contient seulement `manifest.csv` et ce README.

## Jeu de données CWRU (Case Western Reserve University Bearing Data Center)

- **Origine : jeu de données public**, expérience physique enregistrée par d'autres (CWRU). Tout résultat obtenu avec ces fichiers est étiqueté « expérience physique (données CWRU enregistrées par d'autres) ».
- **Licence / conditions d'utilisation : non indiquées sur le site.** Les pages lues ne contiennent que la mention « © 2024 Case Western Reserve University » et un lien « Legal Notice » vers la politique générale de l'université (non lue en détail). Les fichiers ne sont donc pas redistribués ici : seuls leurs adresses et leurs empreintes SHA-256 sont dans `manifest.csv`.
- **Site lu et fichiers téléchargés entre le 2026-12-02 et le 2026-12-21.**

### Pages lues

- Accueil : https://engineering.case.edu/bearingdatacenter
- Fichiers de données : https://engineering.case.edu/bearingdatacenter/download-data-file
- Apparatus / procédures : https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures
- Normal Baseline Data : https://engineering.case.edu/bearingdatacenter/normal-baseline-data
- 12k Drive End Bearing Fault Data : https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data
- Bearing information : https://engineering.case.edu/bearingdatacenter/bearing-information

### Fichiers utilisés (téléchargés par `curl` depuis les liens du site)

40 fichiers principaux et 12 fichiers à 48 kHz pour l'étude de robustesse, tous vérifiés par SHA-256 (`manifest.csv`). URL : `https://engineering.case.edu/sites/default/files/<numéro>.mat`.

| Fichiers | Contenu (lien du site) | Charge 0 / 1 / 2 / 3 hp | `fs_hz` | Canaux |
|---|---|---|---|---|
| 97, 98, 99, 100 | Normal (sain) | 97 / 98 / 99 / 100 | 48000 (inférée) | DE, FE |
| 105–108, 169–172, 209–212 | Bague intérieure IR007 / IR014 / IR021 | ordre des numéros = 0, 1, 2, 3 hp | 12000 | DE, FE, BA |
| 118–121, 185–188, 222–225 | Bille B007 / B014 / B021 | idem | 12000 | DE, FE, BA |
| 130–133, 197–200, 234–237 | Bague extérieure @6:00 OR007 / OR014 / OR021 | idem | 12000 | DE, FE, BA |

**Jeu de robustesse « même chaîne ».** 12 enregistrements de défaut côté entraînement **à 48 kHz** (page « 48k Drive End Bearing Fault Data » ; `fs_hz = 48000` d'après le titre de la page, qui ne donne pas la fréquence autrement), 0,007 in : bague intérieure 109–112, bille 122–125, bague extérieure @6:00 135–138 (ordre 0, 1, 2, 3 hp), canaux DE et FE, clé `RPM` présente. Leur `split` vaut `r48_load<hp>` : ils sont **hors de l'analyse principale** (ni référence saine, ni comptes principaux) et servent à tester le résultat avec la même chaîne d'acquisition que les sains (décimés par 4 avec le même filtre FIR).

Tailles de défaut : 0,007 / 0,014 / 0,021 in (7, 14, 21 mils). Seul le canal DE est utilisé par l'évaluation (`scripts/demo_cwru_eval.py`).

Clés trouvées par `scipy.io.loadmat` : `X<n>_DE_time`, `X<n>_FE_time`, `X<n>_BA_time` (absente des fichiers sains) et `X<n>RPM`.

**Vitesse (`rpm` du manifeste).** Valeur de la clé `RPM` du fichier quand elle existe (1721 à 1797 tr/min selon les fichiers). **`98.mat` et `99.mat` n'ont pas de clé `RPM`** : on prend la vitesse approximative du site (1772 et 1750 tr/min). Pour `97.mat` et `100.mat` la valeur du fichier (1796, 1725) diffère un peu de celle du site (1797, 1730). Pour tous les fichiers de défaut la clé est présente.

**Particularité de `99.mat`.** Le fichier contient en plus de ses propres tableaux (`X099_DE_time`, `X099_FE_time`) une **copie** des tableaux de `98.mat` (`X098_DE_time`, `X098_FE_time`) et une variable `ans`. Le chargeur (`motor_twin.data.cwru`) retient les clés dont le préfixe est le numéro du fichier (`X099_`, `X099RPM`) et ne charge que les variables nécessaires.

**Sécurité des fichiers téléchargés** : `load_entry` vérifie le SHA-256 avant lecture, refuse les fichiers de plus de 64 Mo et les noms de fichier qui ne sont pas de la forme `<chiffres>.mat` ; une ligne de manifeste incomplète lève `ValueError`.

### Fréquence d'échantillonnage

- Le site indique « 12 000 échantillons par seconde », et 48 000 échantillons par seconde en plus pour les défauts côté entraînement (page Apparatus). La page « 12k Drive End Bearing Fault Data » donne 12 kHz pour les fichiers de défaut : `fs_hz = 12000`.
- **Pour les fichiers normaux (97 à 100), le site ne donne pas la fréquence d'échantillonnage**, et les fichiers ne contiennent pas `fs`. Elle est **déduite des données : 48 kHz** (`fs_hz = 48000`). C'est une valeur inférée, pas une valeur du site.
  - Méthode : on compare la forme du spectre de chaque fichier normal (log de la densité spectrale de Welch, de 50 Hz à 5,5 kHz) à celle de six fichiers de défaut à 12 kHz (105, 118, 130, 169, 185, 197).
  - Corrélation moyenne, fichier lu à 48 kHz : +0,46 (97), +0,40 (98), +0,41 (99), +0,39 (100). Lu à 12 kHz : −0,13, −0,13, −0,14, −0,13. Les résonances du banc ne s'alignent qu'à 48 kHz.
  - Pour comparer ces fichiers aux fichiers à 12 kHz, il faut d'abord les décimer d'un facteur 4.

### Découpage (`split`) : protocole « leave-one-load-out »

- La colonne `split` vaut `load<hp>` (`load0` à `load3`) pour chaque ligne : c'est le pli (fold) de validation croisée. À chaque pli, tous les enregistrements (sains et défectueux) de la charge retenue servent uniquement de test ; la référence saine est estimée sur les enregistrements sains des **trois autres** charges.
- Aucun réglage sur données défectueuses : `k = 4`, la bande 2–4 kHz et le critère de décision sont fixés à l'avance (voir `src/motor_twin/diagnosis/cwru_eval.py`).
- **Réserve** : la bande 2–4 kHz a été choisie en regardant les enregistrements à 0 hp ; le pli 0 hp n'est donc pas totalement vierge, les plis 1 à 3 hp le sont.
- Limite : un seul enregistrement sain par charge (10 s environ, soit environ 10 fenêtres de 1 s) ; les taux de fausses alarmes sont donc très peu précis.

### Géométrie des roulements (source : page Bearing information)

Dimensions en pouces (in), telles que données par le site. Les fréquences de défaut sont données par le site en « multiple de la vitesse de rotation » (rapports sans dimension `f_défaut / f_rotation`).

| | Roulement entraînement (DE) : « 6205-2RS JEM SKF » | Roulement ventilateur (FE) : « 6203-2RS JEM SKF » |
|---|---|---|
| Diamètre intérieur | 0,9843 in | 0,6693 in |
| Diamètre extérieur | 2,0472 in | 1,5748 in |
| Épaisseur | 0,5906 in | 0,4724 in |
| Diamètre de bille | 0,3126 in | 0,2656 in |
| Diamètre primitif | 1,537 in | 1,122 in |
| Bague intérieure (BPFI) | 5,4152 × | 4,9469 × |
| Bague extérieure (BPFO) | 3,5848 × | 3,0530 × |
| Cage (FTF) | 0,39828 × | 0,3817 × |
| Élément roulant (BSF) | 4,7135 × | 3,9874 × |

**Vérifications et convention BSF (côté entraînement) :**
- BPFO + BPFI = 3,5848 + 5,4152 = 9,000, soit 9 billes (`N_b·fr`).
- Avec `N_b = 9` et un angle de contact de 0°, les formules classiques retrouvent BPFO, BPFI et FTF.
- La valeur BSF du site (4,7135 ×) vaut **deux fois** la fréquence de rotation des billes de la formule classique `(D / 2d)·fr·(1 − (d/D)²·cos² φ)`, soit 2,357 × avec ces dimensions : un défaut de bille frappe les deux bagues à chaque tour de bille. Pour un défaut de bille, on cherche donc la raie à 2 × BSF classique dans le spectre d'enveloppe.

Ces valeurs sont recopiées dans `src/motor_twin/data/cwru.py` (constantes `CWRU_DE_BEARING`, `CWRU_FE_BEARING`).

### Autres informations du site

- Accéléromètres à la position 12 h côté entraînement et côté ventilateur, parfois sur la plaque de base (BA). Défauts ponctuels par électro-érosion ; SKF pour 7, 14 et 21 mils, équivalents NTN pour 28 et 40 mils.
- Vitesse et puissance relevées à la main (couple-mètre / codeur), selon le site.
- Le site ne donne pas d'unité de l'accélération dans les pages lues : non indiqué sur le site.

### Résultats de l'évaluation CWRU et limites

Pour les refaire : télécharger les fichiers dans `data/raw/cwru/`, puis lancer `uv run python scripts/demo_cwru_eval.py`. Le script écrit le rapport complet dans `outputs/cwru_evaluation.log`.

| Jeu | Défauts détectés | Classe correcte | Sains signalés à tort |
|---|---|---|---|
| Principal, défauts à 12 kHz | 36/36 | 26/36 | 0/4 |
| Robustesse, défauts à 48 kHz | 12/12 | 10/12 | (mêmes 4 sains) |

Ces comptes valent **pour ces enregistrements**, pas comme performances générales.

- **Chaînes d'acquisition différentes.** Dans le jeu principal, les sains passent par une chaîne à 48 kHz décimée alors que les défauts sont natifs à 12 kHz. Une partie du contraste peut venir de là, d'où le statut **exploratoire** du résultat et le jeu de robustesse à 48 kHz.
- **Très peu de sains** : 4 enregistrements, 35 s en tout. Aucun taux de fausses alarmes par heure n'est donné.
- **Mesures non indépendantes.** Le site n'associe pas de roulement à chaque fichier. Si chaque couple classe et taille correspond à un seul roulement mesuré à 4 charges, ce qui est probable mais non écrit sur le site, les 36 défauts ne représentent que 9 roulements.
- **Identification de la classe** (26/36) : résultat faible.
- **Spécificité des raies non tranchée.** Les trois fréquences témoins fixées à l'avance (1,63 ; 2,75 ; 6,83 × la rotation) tombent sur des raies de combinaison du roulement, donc elles ne mesurent pas le fond du spectre. Avec des témoins choisis après coup hors de ces raies (`clear_control_multiples`), une majorité de défauts dépasse encore le seuil, mais ce résultat dépend du choix des témoins. On ne peut donc pas dire si le détecteur réagit à la raie de défaut elle-même ou à une élévation plus large de l'enveloppe.
