% DEMO_QUANTIFICATION  Quantification, bruit analogique et saturation d'un CAN.
%
% Projet            : motor-twin-diagnosis
% Objet             : mesurer le rapport signal sur bruit (RSB) d'une sinusoïde
%                     quantifiée sur N bits, sans bruit analogique puis avec un bruit
%                     analogique de 0,005 mm/s efficace, et le comparer à la théorie :
%                     le RSB croît de 6,02 dB par bit tant que la quantification domine,
%                     puis plafonne quand le bruit analogique domine. Montre aussi la
%                     saturation d'un signal dépassant la pleine échelle.
% Date              : 2026-12-02
% Équivalent Python : scripts/demo_quantification.py
% Type de résultat  : simulation logicielle (paramètres illustratifs, choisis, pas de
%                     fiche technique)
% Lancer            : depuis la racine du dépôt,
%                       octave-cli --no-gui --eval "run('matlab/demo_quantification.m')"
%                     ou, dans MATLAB Online, après avoir téléversé le dossier matlab/ :
%                       run('demo_quantification.m')
% Sortie            : tableaux dans la console et outputs/matlab_quantification.png
% Fonctions utilisées (dossier matlab/) : can_mid_rise, rsb_db, nouvelle_figure
%
% Formules (A : amplitude crête (mm/s), FS : pleine échelle (mm/s), N : bits,
%           q : pas (mm/s), sigma : bruit analogique efficace (mm/s))
%   q            = 2*FS / 2^N
%   RSB_quant    = 20*N*log10(2) + 10*log10(1,5) + 20*log10(A/FS)           (dB)
%   RSB_avec_bruit = 10*log10( (A^2/2) / (q^2/12 + sigma^2) )               (dB)
%   N_croisement = log2( 2*FS / (sigma*sqrt(12)) )   (q^2/12 = sigma^2)     (bits)
%   Part saturée d'une sinusoïde d'amplitude A_SAT > FS :
%                  1 - (2/pi)*asin(FS/A_SAT)
% RSB simulé = 10*log10( sum(ref^2) / sum((mesure - ref)^2) ), ref = sinusoïde propre.

clear;
clc;

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');

% ----- Paramètres (illustratifs : choisis, PAS issus d'une fiche technique) -----
FS_ADC    = 2;                 % pleine échelle du CAN : plage +/- FS_ADC (mm/s)
FE        = 1000;              % fe : fréquence d'échantillonnage (Hz)
F_SIGNAL  = 23.7;              % fréquence de la sinusoïde (Hz)
DUREE     = 10;                % durée de l'enregistrement (s)
A         = 0.99 * FS_ADC;     % amplitude crête du signal (mm/s)
NOISE_RMS = 0.005;             % bruit analogique, valeur efficace (mm/s)
BITS      = 4:2:16;            % résolutions testées N (bits)
A_SAT     = 1.25 * FS_ADC;     % amplitude du cas saturé (mm/s)
BITS_SAT  = 12;                % résolution du cas saturé (bits)
SEED      = 18;                % graine du générateur aléatoire
% ---------------------------------------------------------------------------------

Nech = round(FE * DUREE);      % nombre d'échantillons (10 000)
t    = (0:Nech-1)' / FE;       % instants (s)
ref  = A * sin(2*pi*F_SIGNAL*t);   % sinusoïde propre (mm/s)

rng(SEED);                     % générateur réglé une seule fois, avant tout tirage

% ----- RSB pour chaque nombre de bits -----
nb          = numel(BITS);
pas         = zeros(1, nb);    % q (mm/s)
theorie_q   = zeros(1, nb);    % RSB théorique, quantification seule (dB)
simule_q    = zeros(1, nb);    % RSB simulé, quantification seule (dB)
theorie_b   = zeros(1, nb);    % RSB théorique, avec bruit analogique (dB)
simule_b    = zeros(1, nb);    % RSB simulé, avec bruit analogique (dB)

for j = 1:nb
    N = BITS(j);
    pas(j) = 2 * FS_ADC / 2^N;

    % Quantification seule : on quantifie la sinusoïde propre
    y_propre = can_mid_rise(ref, N, -FS_ADC, FS_ADC);
    simule_q(j) = rsb_db(ref, y_propre);

    % Avec bruit analogique : le bruit s'ajoute AVANT le CAN
    y_bruit = can_mid_rise(ref + NOISE_RMS * randn(Nech, 1), N, -FS_ADC, FS_ADC);
    simule_b(j) = rsb_db(ref, y_bruit);

    theorie_q(j) = 20*N*log10(2) + 10*log10(1.5) + 20*log10(A / FS_ADC);
    theorie_b(j) = 10*log10((A^2 / 2) / (pas(j)^2 / 12 + NOISE_RMS^2));
end

% Croisement : q^2/12 = sigma^2
croisement = log2(2 * FS_ADC / (NOISE_RMS * sqrt(12)));

% ----- Cas saturé : amplitude 1,25 FS sur 12 bits -----
x_sat = A_SAT * sin(2*pi*F_SIGNAL*t);
[y_sat, sat] = can_mid_rise(x_sat, BITS_SAT, -FS_ADC, FS_ADC);
part_theorie = 1 - (2/pi) * asin(FS_ADC / A_SAT);
part_simulee = mean(sat);

% ----- Tableaux de résultats -----
fprintf('\nQuantification : théorie et simulation logicielle (MATLAB/Octave)\n');
fprintf('Paramètres illustratifs : fe = %g Hz, f = %g Hz, A = %.2f mm/s, FS = %g mm/s, bruit = %g mm/s eff., graine %d\n', ...
        FE, F_SIGNAL, A, FS_ADC, NOISE_RMS, SEED);

fprintf('\nRSB (dB), quantification seule\n');
fprintf('%s | %s | %s | %s | %s\n', remplir_texte(' N', 3), remplir_texte('q (mm/s)', 11), ...
        remplir_texte('théorie', 9), remplir_texte('MATLAB', 9), 'écart');
for j = 1:nb
    fprintf('%3d | %11.6f | %9.2f | %9.2f | %+7.2f\n', BITS(j), pas(j), ...
            theorie_q(j), simule_q(j), simule_q(j) - theorie_q(j));
end

fprintf('\nRSB (dB), avec bruit analogique de %g mm/s efficace\n', NOISE_RMS);
fprintf('%s | %s | %s | %s | %s\n', remplir_texte(' N', 3), remplir_texte('q (mm/s)', 11), ...
        remplir_texte('théorie', 9), remplir_texte('MATLAB', 9), 'écart');
for j = 1:nb
    fprintf('%3d | %11.6f | %9.2f | %9.2f | %+7.2f\n', BITS(j), pas(j), ...
            theorie_b(j), simule_b(j), simule_b(j) - theorie_b(j));
end

fprintf('\nCroisement q^2/12 = sigma^2 à N = %.2f bits\n', croisement);
fprintf('Saturation (A = %.2f mm/s, %d bits) : part théorique %.4f, simulée %.4f, écart %+.4f\n', ...
        A_SAT, BITS_SAT, part_theorie, part_simulee, part_simulee - part_theorie);

% ----- Figure -----
fig = nouvelle_figure(900, 850);
TAILLE_TITRE = 9;              % police des titres (points)

% (a) RSB en fonction du nombre de bits
subplot(2, 1, 1);
plot(BITS, theorie_q, 'b-', BITS, simule_q, 'bo', ...
     BITS, theorie_b, 'r--', BITS, simule_b, 'rs');
hold on;
plot([croisement croisement], [0 200], 'k:');
text(croisement + 0.2, 22, sprintf('croisement %.2f bits', croisement));
hold off;
xlim([3 17]);
ylim([0 200]);                         % marge en haut pour la légende
grid on;
xlabel('Nombre de bits N du CAN (bits)');
ylabel('RSB (dB)');
lg = legend('Théorie, quantification seule', 'Simulation, quantification seule', ...
            'Théorie, avec bruit analogique', 'Simulation, avec bruit analogique', ...
            'Location', 'northwest');
set(lg, 'FontSize', 8);
title({'Simulation logicielle — paramètres illustratifs (choisis, pas de fiche technique)', ...
       '(a) RSB d''une sinusoïde de 0,99 FS en fonction de la résolution du CAN'}, ...
      'FontSize', TAILLE_TITRE);

% (b) environ trois périodes du cas saturé
subplot(2, 1, 2);
K  = ceil(3 / F_SIGNAL * FE);          % nombre d'échantillons pour 3 périodes
tm = t(1:K) * 1000;                    % temps (ms)
ix = find(sat(1:K));                   % échantillons saturés
plot(tm, x_sat(1:K), 'Color', [0.6 0.6 0.6]);
hold on;
plot(tm, y_sat(1:K), 'b.-');
plot(tm(ix), y_sat(ix), 'r.', 'MarkerSize', 10);
plot([tm(1) tm(end)], [FS_ADC FS_ADC], 'r--');
plot([tm(1) tm(end)], [-FS_ADC -FS_ADC], 'r--');
hold off;
ylim([-1.5 * FS_ADC, 2.4 * FS_ADC]);   % marge en haut pour la légende (texte)
grid on;
xlabel('Temps (ms)');
ylabel('Vitesse (mm/s)');
% Légende écrite à la main (couleurs identiques aux courbes), dans la marge du haut
text(2, 3.9, 'gris : entrée du CAN', 'color', [0.4 0.4 0.4]);
text(2, 3.3, 'bleu : sortie du CAN', 'color', 'b');
text(57, 3.9, 'rouge : échantillons saturés', 'color', 'r');
text(57, 3.3, 'tirets rouges : pleine échelle ±FS', 'color', 'r');
title(sprintf('(b) Saturation du CAN %d bits : amplitude %.2f FS, part saturée %.1f %%', ...
              BITS_SAT, A_SAT / FS_ADC, 100 * part_simulee), 'FontSize', TAILLE_TITRE);

% Écriture du PNG (dossier outputs/ créé si besoin)
dossier = fullfile(root, 'outputs');
if exist(dossier, 'dir') ~= 7
    mkdir(dossier);
end
fichier_png = fullfile(dossier, 'matlab_quantification.png');
print(fig, '-dpng', '-r150', fichier_png);
close(fig);
fprintf('Figure écrite : %s\n', fichier_png);
