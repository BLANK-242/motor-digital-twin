# Jumeau numérique d'un moteur à courant continu

*[English version](README.md)*

Quand un capteur de moteur donne une valeur étrange, est-ce la machine qui tombe en panne ou le capteur qui se trompe ? Ce projet répond à cette question sur un moteur à courant continu simulé. Un modèle physique (le **jumeau numérique**) prévoit ce que chaque capteur devrait indiquer. L'écart mesure − prévision (le **résidu**) sert à détecter un défaut, à l'identifier et à distinguer une panne de la machine d'une panne de capteur.

Une mauvaise réponse coûte cher : arrêter une machine saine à cause d'une sonde, ou croire une sonde pendant que la machine chauffe.

![Tableau de bord : une surcharge mécanique est diagnostiquée 10 s après son injection](docs/images/dashboard_overload.png)

Projet réalisé à deux, module Traitement du signal et capteurs, Master Systèmes Industriels Intelligents (S2I), ENSIAS, 2026-2027.

## Résultats

**Moteur simulé.** Trois machines de test jamais vues par le détecteur, seuils figés avant, 456 essais avec défaut et 30 essais sains.

| Question | Résultat |
|---|---|
| Le défaut est-il détecté ? | 448 sur 456 (98 %, IC 95 % : 97–99 %) |
| Fausses alarmes | 0 en 218,8 h de fonctionnement simulé (IC 95 % : jusqu'à 0,017 par heure) |
| En combien de temps ? | 32 s en médiane ; les 5 % les plus lents (dérives lentes) prennent 15 min ou plus |
| Accuse-t-on le mauvais élément ? | jamais sur les 448 essais détectés ; en cas de doute, la réponse est « indéterminé » |

![Matrice de confusion sur les machines de test](docs/images/confusion_matrix.png)

**Roulements réels**, jeu de données public [CWRU](https://engineering.case.edu/bearingdatacenter), enregistré par d'autres. Résultat exploratoire, car il n'existe que 4 enregistrements sains.

| Question | Résultat |
|---|---|
| Le roulement défectueux est-il détecté ? | 36 enregistrements défectueux sur 36, et 0 sain sur 4 signalé |
| Quelle partie du roulement ? | 26 sur 36 |

### Limites

- Aucun banc d'essai n'a été réalisé. Le moteur est simulé et ses paramètres sont choisis pour l'illustration : le premier tableau montre comment la méthode se comporte, pas ce qu'elle donnerait en usine.
- Les défauts du capteur de courant sont toujours détectés, mais identifiés dans 33 essais sur 72 seulement ; les 39 autres donnent « indéterminé ».
- Les 8 défauts manqués sont tous de petits décalages du capteur de vitesse.
- Une sonde ambiante fausse, ou le même décalage sur les deux sondes du bobinage, est prise pour un refroidissement dégradé.
- Sur les données CWRU, les défauts de bille et de bague extérieure sont confondus.

## Fonctionnement

![Flux de données : machine simulée, chaîne d'acquisition, jumeau, résidus, détecteur, diagnostic en 3 étapes](docs/images/architecture.png)

- **La machine et le jumeau sont deux modèles différents.** La machine simulée a ses propres paramètres et des effets que le jumeau ne modélise pas. Sinon, le jumeau serait testé contre lui-même.
- **Chaîne d'acquisition.** Filtre anti-repliement, échantillonnage, bruit, quantification et saturation du CAN, et défauts de capteur : dérive, décalage, blocage, bruit ajouté.
- **Diagnostic en 3 étapes.** (1) Chaque signal est-il plausible ? (2) Les deux sondes de température sont-elles d'accord ? (3) Quel défaut correspond à la signature des résidus ?
- **Vibrations.** Spectre de Welch, analyse d'enveloppe et fréquences de défaut de roulement, sur signaux simulés et sur les données CWRU.

Les équations, les signatures et le protocole d'évaluation sont dans [`docs/specification.md`](docs/specification.md) (en anglais).

## Installation

Il faut [uv](https://docs.astral.sh/uv/) (il installe Python lui-même si besoin ; Python ≥ 3.12).

```bash
git clone https://github.com/BLANK-242/motor-digital-twin.git
cd motor-digital-twin
uv sync
```

## Commandes

| Tâche | Commande |
|---|---|
| Tests | `uv run pytest` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format .` |
| Typage | `uv run pyright` |
| Présentation du paquet | `uv run python -m motor_twin` |
| Démo balourd (figure dans `outputs/`) | `uv run python scripts/demo_balourd.py` |
| Démo repliement et filtre anti-repliement | `uv run python scripts/demo_repliement.py` |
| Démo quantification, bruit et saturation | `uv run python scripts/demo_quantification.py` |
| Démo jumeau : machine simulée, jumeau recalé, résidus | `uv run python scripts/demo_jumeau.py` |
| Démo analyse d'enveloppe (roulement simulé) | `uv run python scripts/demo_enveloppe.py` |
| Démo enveloppe sur les données CWRU (fichiers dans `data/raw/cwru/`, voir `data/README.md`) | `uv run python scripts/demo_cwru.py` |
| Détection et fausses alarmes sur CWRU, leave-one-load-out (52 fichiers du manifeste dans `data/raw/cwru/`) | `uv run python scripts/demo_cwru_eval.py` |
| Diagnostic des voies lentes : évaluation sur machines d'apprentissage et de test (`--quick` : version courte) | `uv run python scripts/demo_diagnostic.py` |
| Diagnostic vibratoire : balourd, désalignement, roulement (`--quick`) | `uv run python scripts/demo_diagnostic_vibration.py` |
| Bilan d'incertitude d'une sonde Pt100 | `uv run python scripts/budget_incertitude.py` |
| **Tableau de bord** (simulation logicielle, s'ouvre dans le navigateur) | `uv run streamlit run src/motor_twin/dashboard/app.py` |

## Organisation

```
src/motor_twin/
  models/        modèles physiques (moteur CC, thermique 1er ordre, vibration 1 DDL), machine simulée distincte du jumeau, jumeau couplé et son recalage, défauts vibratoires
  acquisition/   chaîne de mesure simulée : filtre anti-repliement, échantillonnage, bruit, CAN (quantification, saturation), défauts capteurs, capteurs tirés de fiches techniques
  signal/        traitement du signal : spectre crête, DSP de Welch, analyse d'enveloppe, fréquences de défaut de roulement, indicateurs
  diagnosis/     résidus et seuils, contrôles de qualité, diagnostic en 3 étapes, scénarios de défauts et évaluation, diagnostic vibratoire
  data/          chargement des données publiques CWRU
  dashboard/     tableau de bord Streamlit (simulation logicielle)
tests/           tests pytest (dont les tests analytiques des modèles)
scripts/         démos qui produisent des figures étiquetées
matlab/          sous-ensemble MATLAB du traitement du signal, vérifié sous GNU Octave
data/raw/        jeux de données téléchargés (ignorés par git)
outputs/         figures et résultats générés (ignorés par git)
docs/            spécification technique (anglais), choix des capteurs, images
```

## Droits

© 2026, les auteurs du projet. Aucune licence libre n'a été choisie : le code est consultable, et pour le réutiliser il suffit d'ouvrir une *issue*. Les données CWRU appartiennent à leurs propriétaires et ne sont pas incluses.
