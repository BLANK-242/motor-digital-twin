function H = butter_analogique(f, fc, n)
% BUTTER_ANALOGIQUE  Réponse en fréquence d'un Butterworth analogique passe-bas.
%
% Projet            : motor-twin-diagnosis
% Objet             : gain complexe du filtre anti-repliement (simulé) à la fréquence f.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/acquisition/chain.py (AntiAliasingFilter)
% Type de résultat  : simulation logicielle (outil de calcul)
% Utilisation       : H = butter_analogique(f, fc, n)
%                     Fonction appelée par demo_repliement.m et verifier_fonctions.m
%                     (pas un script).
%
% Entrées
%   f  : fréquence (Hz), scalaire ou vecteur réel >= 0
%   fc : fréquence de coupure à -3 dB (Hz), scalaire > 0
%   n  : ordre du filtre (entier >= 1)
% Sortie
%   H : réponse complexe H(j*2*pi*f), même taille que f (sans unité)
%
% Formule
%   wc  = 2*pi*fc                                   (rad/s)
%   p_k = wc * exp(j*pi*(2k + n - 1)/(2n)),  k = 1..n   pôles dans le demi-plan gauche
%   H(jw) = prod_k (-p_k) / (j*w - p_k),   w = 2*pi*f   (rad/s)
% Propriétés : |H(0)| = 1 et |H(j*wc)| = 1/sqrt(2) quel que soit n (-3 dB).

    if ~isreal(f) || any(~isfinite(f(:))) || any(f(:) < 0)
        error('butter_analogique : f doit être réel, fini et >= 0.');
    end
    if ~isreal(fc) || numel(fc) ~= 1 || ~isfinite(fc) || fc <= 0
        error('butter_analogique : fc doit être un scalaire réel fini > 0.');
    end
    if ~isreal(n) || numel(n) ~= 1 || n < 1 || n ~= floor(n)
        error('butter_analogique : n doit être un entier >= 1.');
    end

    w = 2 * pi * f;
    wc = 2 * pi * fc;

    H = ones(size(f));
    for k = 1:n
        p = wc * exp(1i * pi * (2*k + n - 1) / (2*n));
        H = H .* (-p) ./ (1i * w - p);
    end
end
