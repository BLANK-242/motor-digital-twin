% VERIFIER_FONCTIONS  Contrôles analytiques des fonctions du dossier matlab/.
%
% Projet            : motor-twin-diagnosis
% Objet             : vérifier chaque fonction sur un cas dont on connaît la réponse
%                     exacte (sinusoïde pure, porteuse modulée, gain théorique...).
%                     Une ligne par contrôle ; le script s'arrête sur une erreur
%                     (code de sortie non nul sous octave-cli) si un contrôle échoue.
% Date              : 2026-12-02
% Équivalent Python : tests/ (tests de src/motor_twin/signal/spectrum.py, envelope.py,
%                     indicators.py et de src/motor_twin/acquisition/)
% Type de résultat  : simulation logicielle
% Lancer            : depuis la racine du dépôt,
%                       octave-cli --no-gui --eval "run('matlab/verifier_fonctions.m')"
%                     ou, dans MATLAB Online, après avoir téléversé matlab/ :
%                       run('verifier_fonctions.m')
% Fonctions testées : spectre_crete, enveloppe_spectre, gain_passe_bande, can_mid_rise,
%                     butter_analogique, rsb_db, kurtosis_pearson, decimer_fft,
%                     remplir_texte, controle
%
% Chaque contrôle : nom, valeur attendue, valeur obtenue, tolérance (relative ou absolue),
% OK ou ÉCHEC.

clear;
clc;

echecs = 0;     % nombre de contrôles échoués
fprintf('%s | %s | %s | %s | %s\n', remplir_texte('contrôle', 48), remplir_texte('attendu', 14), ...
        remplir_texte('obtenu', 14), remplir_texte('tolérance', 9), 'résultat');
fprintf('%s\n', repmat('-', 1, 104));

% ----- 1. spectre_crete, Hann : 0,7 + 1,5*sin(2*pi*50*t), fe = 1000 Hz, N = 1000 -----
fs = 1000;                      % fe (Hz)
N  = 1000;
t  = (0:N-1)' / fs;
x  = 0.7 + 1.5 * sin(2*pi*50*t);
[f, A] = spectre_crete(x, fs, 'hann');
echecs = controle('Hann : raie à 50 Hz (amplitude crête)', 1.5, A(f == 50), 1e-9, echecs);
echecs = controle('Hann : continu (0 Hz)', 0.7, A(1), 1e-9, echecs);

% ----- 2. Même signal, fenêtre rectangulaire -----
[f, A] = spectre_crete(x, fs, 'rect');
echecs = controle('Rect : raie à 50 Hz (amplitude crête)', 1.5, A(f == 50), 1e-9, echecs);
echecs = controle('Rect : continu (0 Hz)', 0.7, A(1), 1e-9, echecs);

% ----- 3. N impair : N = 999, fs = 999 Hz, 1,5*sin à 50 Hz sur une raie -----
N  = 999;
t  = (0:N-1)' / N;
[f, A] = spectre_crete(1.5 * sin(2*pi*50*t), N, 'hann');
echecs = controle('N impair (999) : raie à 50 Hz', 1.5, A(f == 50), 1e-9, echecs);

% ----- 4. enveloppe_spectre : porteuse 3 kHz modulée à 70 Hz (profondeur 0,5) -----
fs = 12000;                     % fe (Hz)
N  = 2 * fs;                    % 2 s
t  = (0:N-1)' / fs;
x  = (1 + 0.5 * cos(2*pi*70*t)) .* cos(2*pi*3000*t);
[f, A] = enveloppe_spectre(x, fs, [2200 4200], 4);
zone = find(f >= 5 & f <= 400);
[amp, j] = max(A(zone));
echecs = controle('Enveloppe : raie à 70 Hz (profondeur 0,5)', 0.5, amp, 0.01 * 0.5, echecs);
echecs = controle('Enveloppe : fréquence de la plus grande raie', 70, f(zone(j)), 1e-9, echecs);

% ----- 5. gain_passe_bande : bornes (0,5) et centre géométrique (1) -----
f1 = 2200;
f2 = 4200;
Om1 = tan(pi * f1 / fs);
Om2 = tan(pi * f2 / fs);
f_centre = fs / pi * atan(sqrt(Om1 * Om2));        % centre géométrique (Hz)
echecs = controle('Passe-bande : gain à f1 (aller-retour)', 0.5, gain_passe_bande(f1, fs, [f1 f2], 4), 1e-12, echecs);
echecs = controle('Passe-bande : gain à f2 (aller-retour)', 0.5, gain_passe_bande(f2, fs, [f1 f2], 4), 1e-12, echecs);
echecs = controle('Passe-bande : gain au centre géométrique', 1, gain_passe_bande(f_centre, fs, [f1 f2], 4), 1e-12, echecs);
echecs = controle('Passe-bande : gain à 0 Hz', 0, gain_passe_bande(0, fs, [f1 f2], 4), 1e-12, echecs);

% ----- 6. can_mid_rise : 3 bits sur [-1, 1], q = 0,25 -----
x_in     = [-2 -1 -0.01 0 0.01 0.99 1 2]';
attendu  = [-0.875 -0.875 -0.125 0.125 0.125 0.875 0.875 0.875]';
[y, sat] = can_mid_rise(x_in, 3, -1, 1);
echecs = controle('CAN mid-rise 3 bits : niveaux', 0, max(abs(y - attendu)), 1e-14, echecs);
echecs = controle('CAN mid-rise : échantillons saturés (2 attendus)', 2, sum(sat), 0, echecs);

% ----- 7. butter_analogique : |H(j*2*pi*fc)| = 1/sqrt(2), pour n = 4, fc = 300 Hz -----
echecs = controle('Butterworth n=4 : gain à fc = 1/sqrt(2)', 1/sqrt(2), abs(butter_analogique(300, 300, 4)), 1e-12, echecs);
echecs = controle('Butterworth n=4 : gain à 0 Hz', 1, abs(butter_analogique(0, 300, 4)), 1e-12, echecs);
% à 950 Hz : |H|^2 = 1/(1 + (f/fc)^(2n))  (formule du module de Butterworth)
echecs = controle('Butterworth n=4 : gain à 950 Hz (formule)', 1/sqrt(1 + (950/300)^8), abs(butter_analogique(950, 300, 4)), 1e-12, echecs);

% ----- 8. rsb_db : erreur de 1 % de l'amplitude -> RSB = 40 dB -----
ref = sin(2*pi*(0:999)'/1000 * 7);     % sinusoïde propre sur 7 périodes entières
echecs = controle('RSB : signal x 1,01 -> 40 dB', 20*log10(1/0.01), rsb_db(ref, 1.01 * ref), 1e-9, echecs);

% ----- 9. kurtosis_pearson : sinusoïde = 1,5 ; bruit gaussien = 3 (tolérance statistique) -----
t = (0:9999)' / 10000;
echecs = controle('Kurtosis : sinusoïde (1,5)', 1.5, kurtosis_pearson(sin(2*pi*50*t)), 1e-3, echecs);
rng(18);
echecs = controle('Kurtosis : bruit gaussien (3, 100000 éch.)', 3, kurtosis_pearson(randn(100000, 1)), 0.1, echecs);

% ----- 10. decimer_fft : sinusoïde à 100 Hz (48 kHz -> 12 kHz) conservée, 7 kHz supprimée -----
fs = 48000;
t  = (0:fs-1)' / fs;               % 1 s
x  = sin(2*pi*100*t) + sin(2*pi*7000*t);
y  = decimer_fft(x, fs, 4, 5000);
[fy, Ay] = spectre_crete(y, fs / 4, 'rect');
echecs = controle('Décimation : longueur (48000/4)', 12000, numel(y), 0, echecs);
echecs = controle('Décimation : raie 100 Hz conservée', 1, Ay(fy == 100), 1e-9, echecs);
echecs = controle('Décimation : 7 kHz éliminé (aucun repli)', 0, max(Ay(fy > 150)), 1e-9, echecs);

% ----- 11. remplir_texte : compte les lettres, pas les octets -----
codes = double(remplir_texte('é', 6));
echecs = controle('Remplissage : « é » + espaces = 6 lettres', 6, sum(codes < 128 | codes >= 192), 0, echecs);

% ----- Bilan -----
fprintf('%s\n', repmat('-', 1, 104));
if echecs > 0
    error('verifier_fonctions : %d contrôle(s) en échec.', echecs);
else
    disp('Toutes les vérifications passent');
end
