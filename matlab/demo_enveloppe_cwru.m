% DEMO_ENVELOPPE_CWRU  Analyse d'enveloppe de vibrations réelles de roulements (CWRU).
%
% Projet            : motor-twin-diagnosis
% Objet             : retrouver, dans le spectre de l'enveloppe, la fréquence de défaut
%                     d'un roulement (bague extérieure BPFO, bague intérieure BPFI, bille
%                     BSF) à partir d'enregistrements publics. Passe-bande autour de la
%                     résonance de structure, signal analytique, spectre de l'enveloppe en
%                     amplitude crête, comparé à l'enregistrement sain.
% Date              : 2026-12-02
% Équivalent Python : scripts/demo_cwru.py
% Type de résultat  : expérience physique (données CWRU enregistrées par d'autres) ;
%                     le traitement est le nôtre.
% Données           : Case Western Reserve University Bearing Data Center, accéléromètre
%                     côté entraînement (DE), 0 hp, défauts de 0,007 in. Fichiers dans
%                     data/raw/cwru/ (voir data/README.md pour les télécharger) ;
%                     fe et vitesse viennent de data/manifest.csv, jamais supposées.
% Lancer            : depuis la racine du dépôt,
%                       octave-cli --no-gui --eval "run('matlab/demo_enveloppe_cwru.m')"
%                     ou, dans MATLAB Online, après avoir téléversé matlab/ ET data/ :
%                       run('demo_enveloppe_cwru.m')
%                     Dossier de données alternatif : variable d'environnement
%                     MOTOR_TWIN_CWRU_DIR.
% Sortie            : tableau dans la console et outputs/matlab_cwru.png
% Fonctions utilisées (dossier matlab/) : lire_manifest, lire_cwru, decimer_fft,
%                     enveloppe_spectre, kurtosis_pearson, remplir_texte, oui_non,
%                     nouvelle_figure
%
% Fréquences de défaut : multiples de la fréquence de rotation fr = rpm/60 (Hz)
% publiés par le site CWRU pour le roulement côté entraînement :
%   BPFO 3,5848 fr (bague extérieure), BPFI 5,4152 fr (bague intérieure),
%   BSF 4,7135 fr (bille).
% Règle d'identification : raie à moins de 1 % de la fréquence du site et plus de
% 3 fois le niveau de l'enregistrement sain à la même fréquence.

clear;
clc;

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');

% ----- Paramètres -----
FE      = 12000;           % fe : fréquence d'échantillonnage de travail (Hz)
BANDE   = [2000 4000];     % passe-bande autour de la résonance de structure (Hz)
ORDRE   = 4;               % ordre du Butterworth
TOL     = 0.02;            % tolérance de recherche autour de la fréquence attendue (±2 %)
F_COUPURE_DECIM = 5000;    % coupure du filtre avant décimation 48 kHz -> 12 kHz (Hz)
% Défauts dans l'ordre d'affichage : emplacement (champ « fault_location » du manifeste),
% sigle, multiple de fr publié par CWRU, texte du titre de panneau
EMPLACEMENT = {'outer@6', 'inner', 'ball'};
SIGLE       = {'BPFO', 'BPFI', 'BSF'};
MULTIPLE    = [3.5848, 5.4152, 4.7135];
NOM_PANNEAU = {'(a) Bague extérieure (@6:00)', '(b) Bague intérieure', '(c) Bille'};
% ---------------------

% Dossier des données
dossier_cwru = getenv('MOTOR_TWIN_CWRU_DIR');
if isempty(dossier_cwru)
    dossier_cwru = fullfile(root, 'data', 'raw', 'cwru');
end

% Manifeste et présence des fichiers
entrees = lire_manifest(fullfile(root, 'data', 'manifest.csv'));
% Comme scripts/demo_cwru.py : enregistrements à 0 hp (pli « load0 »), sain et défauts de
% 0,007 in ; le manifeste décrit aussi les autres charges et tailles.
garder = false(1, numel(entrees));
for k = 1:numel(entrees)
    garder(k) = strcmp(entrees(k).split, 'load0') && ...
        (strcmp(entrees(k).defaut, 'none') || abs(entrees(k).taille_in - 0.007) < 1e-9);
end
entrees = entrees(garder);
manquants = '';
for k = 1:numel(entrees)
    if exist(fullfile(dossier_cwru, entrees(k).fichier), 'file') ~= 2
        manquants = [manquants ' ' entrees(k).fichier];
    end
end
if ~isempty(manquants)
    fprintf('Fichiers CWRU manquants dans %s :%s\n', dossier_cwru, manquants);
    fprintf('data/README.md explique comment les télécharger.\n');
    error('Enregistrements CWRU manquants :%s', manquants);
end

% ----- Traitement de chaque enregistrement -----
% Un enregistrement = structure : fichier, défaut, taille, rpm, f, A (spectre de
% l'enveloppe), kurt (kurtosis du signal passe-bande)
sain = [];
defauts = {};
for k = 1:numel(entrees)
    e = entrees(k);
    [x, rpm] = lire_cwru(fullfile(dossier_cwru, e.fichier), e.rpm);

    % Mise à fe = 12 kHz : le fichier sain est à 48 kHz (lu dans le manifeste)
    if e.fs_hz == 48000
        x = decimer_fft(x, e.fs_hz, 4, F_COUPURE_DECIM);
    elseif e.fs_hz ~= FE
        error('Fréquence d''échantillonnage inattendue dans %s : %g Hz', e.fichier, e.fs_hz);
    end

    [f, A, ~, xb] = enveloppe_spectre(x, FE, BANDE, ORDRE);

    rec = struct('fichier', e.fichier, 'defaut', e.defaut, 'taille_in', e.taille_in, ...
                 'rpm', rpm, 'f', f, 'A', A, 'kurt', kurtosis_pearson(xb));
    if strcmp(e.defaut, 'none')
        sain = rec;
    else
        defauts{end+1} = rec;
    end
end
if isempty(sain)
    error('Enregistrement sain absent du manifeste.');
end

% ----- Tableau et figure -----
fprintf('\nAnalyse d''enveloppe CWRU : expérience physique (données CWRU enregistrées par d''autres)\n');
fprintf('Traitement : passe-bande %g-%g Hz (ordre %d), fe = %g Hz, tolérance de recherche ±%g %%\n\n', ...
        BANDE(1), BANDE(2), ORDRE, FE, 100 * TOL);
fprintf('%s | %s | %s | %s | %s | %s | %s | %s | %s | %s\n', ...
        remplir_texte('fichier', 8), remplir_texte('défaut', 6), remplir_texte('attendu (Hz)', 12), ...
        remplir_texte('mesuré (Hz)', 11), remplir_texte('écart', 7), remplir_texte('raie', 9), ...
        remplir_texte('sain', 9), remplir_texte('rapport', 8), remplir_texte('kurtosis', 8), 'identifié');
fprintf('%s\n', repmat('-', 1, 112));

fig = nouvelle_figure(900, 1000);
TAILLE_TITRE = 9;          % police des titres (points)

for p = 1:3
    % Enregistrement de défaut correspondant à cet emplacement
    r = [];
    for k = 1:numel(defauts)
        if strcmp(defauts{k}.defaut, EMPLACEMENT{p})
            r = defauts{k};
        end
    end
    if isempty(r)
        error('Aucun enregistrement de défaut %s dans le manifeste.', EMPLACEMENT{p});
    end

    % Fréquence attendue f_exp = multiple * fr (Hz)
    fr = r.rpm / 60;
    f_exp = MULTIPLE(p) * fr;

    % Raie mesurée : plus grande amplitude dans f_exp*(1 ± TOL)
    dans = find(r.f >= f_exp * (1 - TOL) & r.f <= f_exp * (1 + TOL));
    if isempty(dans)
        error('Aucune raie de recherche dans %s', r.fichier);
    end
    [amp_raie, j] = max(r.A(dans));
    i_mes = dans(j);
    f_mes = r.f(i_mes);

    % Niveau sain à la même fréquence (± la plus grosse résolution Delta f)
    df = max(r.f(2) - r.f(1), sain.f(2) - sain.f(1));
    pres = find(abs(sain.f - f_mes) <= df);
    amp_sain = max(sain.A(pres));

    rapport = amp_raie / max(amp_sain, 1e-300);
    identifie = abs(f_mes / f_exp - 1) < 0.01 && rapport > 3;

    fprintf('%s | %s | %12.2f | %11.2f | %+6.2f%% | %9.4g | %9.4g | %8.1f | %8.2f | %s\n', ...
            remplir_texte(r.fichier, 8), remplir_texte(SIGLE{p}, 6), f_exp, f_mes, ...
            100 * (f_mes / f_exp - 1), amp_raie, amp_sain, rapport, r.kurt, ...
            lower(oui_non(identifie)));

    % Panneau : enveloppe saine (gris), défaut (bleu), multiples attendus (rouge)
    subplot(3, 1, p);
    plot(sain.f, sain.A, 'Color', [0.6 0.6 0.6]);
    hold on;
    plot(r.f, r.A, 'b');
    xlim([0 400]);
    yl = ylim;
    for n = 1:3
        if n * f_exp < 400
            plot([n*f_exp n*f_exp], yl, 'r--');
        end
    end
    ylim(yl);
    hold off;
    grid on;
    if p == 3
        xlabel({'Fréquence (Hz)', ...
                'gris : sain (97.mat) ; bleu : défaut ; tirets rouges : 1×, 2×, 3× la fréquence attendue'});
    else
        xlabel('Fréquence (Hz)');
    end
    ylabel({'enveloppe, crête', '(unité du fichier)'});
    taille = strrep(sprintf('%.3f', r.taille_in), '.', ',');
    ligne1 = sprintf('%s, %s in — %s', NOM_PANNEAU{p}, taille, r.fichier);
    ligne2 = sprintf('%s attendu %.1f Hz, mesuré %.1f Hz, rapport %.0f, identifié : %s', ...
                     SIGLE{p}, f_exp, f_mes, rapport, lower(oui_non(identifie)));
    if p == 1
        title({'Expérience physique (données CWRU enregistrées par d''autres) — traitement : notre code', ...
               ligne1, ligne2}, 'FontSize', TAILLE_TITRE);
    else
        title({ligne1, ligne2}, 'FontSize', TAILLE_TITRE);
    end
end

fprintf('\nColonnes « raie » et « sain » : amplitude crête de l''enveloppe, en unité du fichier.\n');
fprintf('Kurtosis passe-bande, enregistrement sain (%s) : %.2f\n', sain.fichier, sain.kurt);
fprintf('Identifié : raie à moins de 1 %% de la fréquence du site et plus de 3 fois le niveau sain.\n');

% Écriture du PNG (dossier outputs/ créé si besoin)
dossier = fullfile(root, 'outputs');
if exist(dossier, 'dir') ~= 7
    mkdir(dossier);
end
fichier_png = fullfile(dossier, 'matlab_cwru.png');
print(fig, '-dpng', '-r150', fichier_png);
close(fig);
fprintf('Figure écrite : %s\n', fichier_png);
