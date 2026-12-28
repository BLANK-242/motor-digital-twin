% DEMO_REPLIEMENT  Repliement spectral (aliasing) et filtre anti-repliement.
%
% Projet            : motor-twin-diagnosis
% Objet             : montrer qu'une composante parasite à 950 Hz, échantillonnée à
%                     fe = 1 kHz, se replie à |950 - 1000| = 50 Hz = 2x fr (fausse raie
%                     de « désalignement »), et que le filtre anti-repliement analogique
%                     (Butterworth d'ordre 4, fc = 300 Hz) l'atténue d'environ 40 dB AVANT
%                     l'échantillonnage. Montre aussi la raie 1x qui apparaît à 15 Hz
%                     quand on échantillonne à fe = 40 Hz.
% Date              : 2026-12-02
% Équivalent Python : scripts/demo_repliement.py
% Type de résultat  : simulation logicielle (paramètres illustratifs, choisis, pas de
%                     fiche technique)
% Lancer            : depuis la racine du dépôt,
%                       octave-cli --no-gui --eval "run('matlab/demo_repliement.m')"
%                     ou, dans MATLAB Online, après avoir téléversé le dossier matlab/ :
%                       run('demo_repliement.m')
% Sortie            : tableau dans la console et outputs/matlab_repliement.png
% Fonctions utilisées (dossier matlab/) : spectre_crete, butter_analogique,
%                     can_mid_rise, nouvelle_figure, remplir_texte, tableau_ligne, oui_non
%
% Méthode : le signal est la somme de deux sinusoïdes (régime établi), donc on connaît
% sa valeur à n'importe quel instant ; on évite ainsi toute boîte à outils.
% Le filtre analogique est appliqué par son gain complexe H(j*2*pi*f) sur chaque sinusoïde :
%   a*sin(w*t + theta)  devient  a*|H|*sin(w*t + theta + angle(H)).

clear;
clc;

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');

% ----- Paramètres (illustratifs : choisis, PAS issus d'une fiche technique) -----
FR        = 25;        % fr  : fréquence de rotation (Hz), soit 1500 tr/min
FE        = 1000;      % fe  : fréquence d'échantillonnage normale (Hz)
FE_LOW    = 40;        % fe trop basse du second cas (Hz)
FS_ANALOG = 100000;    % grille fine qui joue le rôle du temps continu (Hz), panneau (a)
T_TRANSIENT = 0.5;     % durée ignorée au début (s), régime transitoire éteint
T_WINDOW  = 2;         % durée analysée (s) : Delta f = 1/T_WINDOW = 0,5 Hz
F_HF      = 950;       % composante parasite (Hz), supérieure à fe/2 = 500 Hz
A_HF      = 0.3;       % amplitude crête du parasite (mm/s)
FC        = 300;       % fréquence de coupure du filtre anti-repliement (Hz)
ORDRE     = 4;         % ordre n du Butterworth
NOISE_RMS = 0.005;     % bruit de mesure, valeur efficace (mm/s), figure seulement
ADC_BITS  = 16;        % résolution du CAN (bits), figure seulement
ADC_FS    = 2;         % plage du CAN : +/- 2 mm/s, figure seulement
SEED      = 18;        % graine du générateur aléatoire
% Rotor à 1 degré de liberté avec balourd (valeurs illustratives)
M_ROTOR   = 10;        % m   : masse (kg)
C_AMORT   = 632.455532; % c  : amortissement (N.s/m)
K_RAID    = 4e6;       % k   : raideur (N/m)
M_BALOURD = 0.01;      % m_u : masse de balourd (kg)
E_BALOURD = 0.05;      % e   : excentricité (m)
% ---------------------------------------------------------------------------------

% Régime établi du rotor : amplitude X (m) du déplacement et déphasage phi (rad)
W   = 2 * pi * FR;                                            % pulsation (rad/s)
X   = M_BALOURD * E_BALOURD * W^2 / hypot(K_RAID - M_ROTOR * W^2, C_AMORT * W);
phi = atan2(C_AMORT * W, K_RAID - M_ROTOR * W^2);

% Vitesse du rotor : v1(t) = -W*X*sin(W*t - phi)*1e3  (mm/s)
%                          = a1*sin(W*t + p1) avec a1 = W*X*1e3 et p1 = pi - phi
a1 = W * X * 1e3;      % amplitude crête de la raie 1x (mm/s)
p1 = pi - phi;         % phase de la raie 1x (rad)
a2 = A_HF;             % amplitude crête du parasite (mm/s)
p2 = 0;                % phase du parasite (rad)

% Gains complexes du filtre anti-repliement aux deux fréquences
H1  = butter_analogique(FR, FC, ORDRE);
H2  = butter_analogique(F_HF, FC, ORDRE);
Hhf = abs(H2);         % |H(950 Hz)|, sans unité
H1x = abs(H1);         % |H(25 Hz)|, sans unité

% Signal à n'importe quel instant t (s), sans filtre puis avec filtre
v_brut = @(t) a1 * sin(2*pi*FR*t + p1) + a2 * sin(2*pi*F_HF*t + p2);
v_filt = @(t) a1*H1x * sin(2*pi*FR*t + p1 + angle(H1)) ...
            + a2*Hhf * sin(2*pi*F_HF*t + p2 + angle(H2));

% Instants d'échantillonnage : t_k = T_TRANSIENT + k/fe, k = 0..fe*T_WINDOW-1
N     = round(T_WINDOW * FE);
t_fe  = T_TRANSIENT + (0:N-1)' / FE;
N_low = round(T_WINDOW * FE_LOW);
t_low = T_TRANSIENT + (0:N_low-1)' / FE_LOW;

% ----- Mesures (sans bruit ni quantification, comme le tableau Python) -----
[f, A_brut] = spectre_crete(v_brut(t_fe), FE, 'hann');
[~, A_filt] = spectre_crete(v_filt(t_fe), FE, 'hann');
df = f(2) - f(1);                              % Delta f = fe/N (Hz)

% 1. Fausse raie : plus grande raie hors continu et hors raie 1x
candidats = find((f > 2*df) & (abs(f - FR) > 2*df));
[~, j]    = max(A_brut(candidats));
i_fausse  = candidats(j);
f_fausse  = f(i_fausse);
amp_brut  = A_brut(i_fausse);                  % 2. amplitude sans filtre
amp_filt  = A_filt(i_fausse);                  % 3. amplitude avec filtre

% 5. Raie 1x (bin le plus proche de fr), avec et sans filtre
[~, i_1x]  = min(abs(f - FR));
r1x        = A_filt(i_1x) / A_brut(i_1x);

% 6. Fréquence apparente de la raie 1x à fe = 40 Hz (plus grande raie hors continu)
[f_low, A_low] = spectre_crete(v_brut(t_low), FE_LOW, 'hann');
[~, j]         = max(A_low(2:end));
i_app          = j + 1;
f_apparente    = f_low(i_app);

% ----- Tableau de résultats -----
fprintf('\nRepliement spectral : théorie et simulation logicielle (MATLAB/Octave)\n');
fprintf('Paramètres illustratifs : fe = %g Hz, F_HF = %g Hz, fc = %g Hz, ordre %d, Delta f = %g Hz\n\n', ...
        FE, F_HF, FC, ORDRE, df);
fprintf('%s | %s | %s | %s | %s | %s\n', ...
        remplir_texte('grandeur', 32), remplir_texte('unité', 5), ...
        remplir_texte('théorie', 12), remplir_texte('MATLAB', 12), ...
        remplir_texte('écart', 12), 'écart rel.');
fprintf('%s\n', repmat('-', 1, 96));
alias_theorie = abs(F_HF - FE * round(F_HF / FE));
tableau_ligne('Fausse raie (fe = 1 kHz)', 'Hz', alias_theorie, f_fausse, false);
tableau_ligne('Amplitude sans filtre', 'mm/s', A_HF, amp_brut, false);
tableau_ligne('Amplitude avec filtre', 'mm/s', A_HF * Hhf, amp_filt, false);
tableau_ligne('Atténuation fausse raie', 'dB', 20*log10(Hhf), 20*log10(amp_filt / amp_brut), true);
tableau_ligne('Rapport raie 1x filtre/brut', '-', H1x, r1x, false);
tableau_ligne('Raie 1x apparente (fe = 40 Hz)', 'Hz', 15, f_apparente, false);
fprintf('\nLa fausse raie tombe à 50 Hz = 2× fr (±Δf) : %s\n', oui_non(abs(f_fausse - 2*FR) <= df));

% ----- Figure : spectres avec bruit et CAN 16 bits (panneaux b, c, d) -----
rng(SEED);                                      % générateur réglé une seule fois
bruit1 = NOISE_RMS * randn(N, 1);               % bruit de mesure (mm/s), cas sans filtre
bruit2 = NOISE_RMS * randn(N, 1);               % bruit de mesure (mm/s), cas avec filtre
[y_brut, ~] = can_mid_rise(v_brut(t_fe) + bruit1, ADC_BITS, -ADC_FS, ADC_FS);
[y_filt, ~] = can_mid_rise(v_filt(t_fe) + bruit2, ADC_BITS, -ADC_FS, ADC_FS);
[fb, Ab] = spectre_crete(y_brut, FE, 'hann');
[~,  Ac] = spectre_crete(y_filt, FE, 'hann');

% Panneau (a) : signal sur la grille fine (temps « continu »), avant échantillonnage
N_fin = round(T_WINDOW * FS_ANALOG);
t_fin = T_TRANSIENT + (0:N_fin-1)' / FS_ANALOG;
[f_fin, A_fin] = spectre_crete(v_brut(t_fin), FS_ANALOG, 'hann');

fig = nouvelle_figure(900, 1100);      % PNG de 900 x 1100 pixels
TAILLE_TITRE = 9;                      % police des titres (points), pour tenir dans 900 px

% (a) grille fine, échelle linéaire
subplot(4, 1, 1);
plot(f_fin, A_fin, 'b');
hold on;
plot([FE/2 FE/2], [0 0.65], 'r:');
text(FE/2 + 10, 0.5, 'fe/2 = 500 Hz', 'color', 'r');
text(FR + 15, a1, '1× fr (25 Hz)');
text(F_HF - 250, A_HF + 0.05, 'parasite 950 Hz');
hold off;
xlim([0 1100]);
ylim([0 0.65]);
grid on;
xlabel('Fréquence (Hz)');
ylabel('v crête (mm/s)');
title({'Simulation logicielle (MATLAB/Octave) — paramètres illustratifs, pas de fiche technique', ...
       '(a) Signal avant échantillonnage (grille fine 100 kHz, échelle linéaire)'}, ...
      'FontSize', TAILLE_TITRE);

% (b) fe = 1 kHz sans filtre
subplot(4, 1, 2);
semilogy(fb, Ab, 'b');
hold on;
for n = 1:3
    plot([n*FR n*FR], [1e-5 2], 'k:');
    text(n*FR + 3, 0.0015, sprintf('%d×', n), 'FontSize', 8);
end
text(110, 0.3, '950 Hz → 50 Hz = 2× fr', 'color', 'r');
hold off;
xlim([0 500]);
ylim([1e-5 2]);
grid on;
set(gca, 'XMinorGrid', 'off', 'YMinorGrid', 'off');
xlabel('Fréquence (Hz)');
ylabel('v crête (mm/s)');
title('(b) fe = 1 kHz, sans filtre, bruit + CAN 16 bits (pointillés : 1×, 2×, 3× fr)', ...
      'FontSize', TAILLE_TITRE);

% (c) fe = 1 kHz avec filtre
subplot(4, 1, 3);
semilogy(fb, Ac, 'b');
hold on;
for n = 1:3
    plot([n*FR n*FR], [1e-5 2], 'k:');
    text(n*FR + 3, 0.0015, sprintf('%d×', n), 'FontSize', 8);
end
text(110, 0.3, sprintf('atténuation mesurée %.1f dB (théorie %.1f dB)', ...
     20*log10(amp_filt/amp_brut), 20*log10(Hhf)), 'color', 'r');
hold off;
xlim([0 500]);
ylim([1e-5 2]);
grid on;
set(gca, 'XMinorGrid', 'off', 'YMinorGrid', 'off');
xlabel('Fréquence (Hz)');
ylabel('v crête (mm/s)');
title('(c) fe = 1 kHz, avec filtre anti-repliement (Butterworth ordre 4, fc = 300 Hz)', ...
      'FontSize', TAILLE_TITRE);

% (d) fe = 40 Hz sans filtre : 25 Hz -> 15 Hz et 950 Hz -> 10 Hz
subplot(4, 1, 4);
semilogy(f_low, A_low, 'b-o');
hold on;
text(f_apparente + 1, 0.5, sprintf('1× à %.0f Hz', f_apparente), 'color', 'r');
text(1, 0.5, sprintf('950 Hz → %.0f Hz', abs(F_HF - FE_LOW * round(F_HF / FE_LOW))), 'color', 'r');
hold off;
xlim([0 20]);
ylim([1e-4 3]);
grid on;
set(gca, 'XMinorGrid', 'off', 'YMinorGrid', 'off');
xlabel('Fréquence (Hz)');
ylabel('v crête (mm/s)');
title('(d) fe = 40 Hz, sans filtre, sans bruit : la raie 1× à 25 Hz se replie à 15 Hz', ...
      'FontSize', TAILLE_TITRE);

% Écriture du PNG (dossier outputs/ créé si besoin)
dossier = fullfile(root, 'outputs');
if exist(dossier, 'dir') ~= 7
    mkdir(dossier);
end
fichier_png = fullfile(dossier, 'matlab_repliement.png');
print(fig, '-dpng', '-r150', fichier_png);
close(fig);
fprintf('Figure écrite : %s\n', fichier_png);
