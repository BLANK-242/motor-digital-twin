function G = gain_passe_bande(fa, fs, bande, ordre)
% GAIN_PASSE_BANDE  Gain d'amplitude du passe-bande Butterworth passé aller-retour.
%
% Projet            : motor-twin-diagnosis
% Objet             : masque fréquentiel du passe-bande de enveloppe_spectre.m, avec
%                     EXACTEMENT le module de scipy butter(ordre, bande, 'bandpass', fs=fs)
%                     appliqué dans les deux sens (sosfiltfilt élève le module au carré).
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/signal/envelope.py (Butterworth + sosfiltfilt)
% Type de résultat  : simulation logicielle (outil de calcul)
% Utilisation       : fonction appelée par enveloppe_spectre.m et verifier_fonctions.m
%                     (pas un script : on ne la lance pas directement).
%
% Entrées
%   fa     : fréquences |f| (Hz), vecteur ou scalaire, 0 <= fa <= fs/2
%   fs     : fréquence d'échantillonnage fe (Hz)
%   bande  : [f1 f2], bornes du passe-bande (Hz), 0 < f1 < f2 < fs/2
%   ordre  : ordre n du Butterworth passe-bas prototype (entier >= 1)
% Sortie
%   G : gain (sans unité), même taille que fa
%
% Formule (transformation bilinéaire avec pré-distorsion des fréquences)
%   Om   = tan(pi*fa/fs)         Om1 = tan(pi*f1/fs)        Om2 = tan(pi*f2/fs)
%   r    = (Om^2 - Om1*Om2) / (Om*(Om2 - Om1))
%   G    = 1 / (1 + r^(2*ordre))     (un seul passage : sqrt(G) ; aller-retour : G)
% avec fa : fréquence (Hz), fs : fréquence d'échantillonnage (Hz), n : ordre.
% Le facteur commun 2*fs s'annule dans r. G = 0 à fa = 0 (r infini).
% Aux bornes f1 et f2, G = 0,5 (-3 dB par passage, -6 dB aller-retour).

    if ~isreal(fs) || numel(fs) ~= 1 || ~isfinite(fs) || fs <= 0
        error('gain_passe_bande : fs doit être un scalaire réel fini strictement positif.');
    end
    if ~isreal(bande) || numel(bande) ~= 2 || any(~isfinite(bande(:)))
        error('gain_passe_bande : bande doit contenir deux fréquences réelles finies.');
    end
    f1 = bande(1);
    f2 = bande(2);
    if ~(0 < f1 && f1 < f2 && f2 < fs/2)
        error('gain_passe_bande : il faut 0 < f1 < f2 < fs/2.');
    end
    if ~isreal(ordre) || numel(ordre) ~= 1 || ~isfinite(ordre) || ordre < 1 || ordre ~= floor(ordre)
        error('gain_passe_bande : ordre doit être un entier >= 1.');
    end
    if ~isreal(fa) || any(~isfinite(fa(:))) || any(fa(:) < 0)
        error('gain_passe_bande : fa doit contenir des fréquences réelles finies >= 0.');
    end

    Om  = tan(pi * fa / fs);
    Om1 = tan(pi * f1 / fs);
    Om2 = tan(pi * f2 / fs);

    r = (Om.^2 - Om1 * Om2) ./ (Om * (Om2 - Om1));
    G = 1 ./ (1 + r.^(2 * ordre));
end
