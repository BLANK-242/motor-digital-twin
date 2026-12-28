function [f, A, env, xb] = enveloppe_spectre(x, fs, bande, ordre)
% ENVELOPPE_SPECTRE  Passe-bande, enveloppe et spectre de l'enveloppe, sans toolbox.
%
% Projet            : motor-twin-diagnosis
% Objet             : analyse d'enveloppe (défauts de roulement) : passe-bande autour de
%                     la résonance de structure, signal analytique, spectre de l'enveloppe.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/signal/envelope.py (envelope, envelope_spectrum :
%                     Butterworth sosfiltfilt puis scipy hilbert)
% Type de résultat  : simulation logicielle (outil de calcul, valable pour tout signal)
% Utilisation       : [f, A, env, xb] = enveloppe_spectre(x, fs, [f1 f2], ordre)
%                     Cette fonction n'est pas un script : elle est appelée par
%                     demo_enveloppe_cwru.m et verifier_fonctions.m.
%
% Entrées
%   x      : signal réel, vecteur de N échantillons (unité du signal)
%   fs     : fréquence d'échantillonnage fe (Hz)
%   bande  : [f1 f2], bornes du passe-bande (Hz), 0 < f1 < f2 < fs/2
%   ordre  : ordre du Butterworth (entier >= 1, 4 par défaut)
% Sorties (colonnes)
%   f   : fréquences du spectre de l'enveloppe (Hz)
%   A   : amplitude CRÊTE du spectre de l'enveloppe (unité de x)
%   env : enveloppe |signal analytique| (unité de x, >= 0)
%   xb  : signal passe-bande (unité de x), utilisé pour le kurtosis
%
% Méthode : tout se passe dans le domaine fréquentiel sur l'enregistrement entier.
%   1. X = fft(x) ; masque G = gain_passe_bande(|f_k|) (phase nulle) ; xb = ifft(X.*G).
%   2. Signal analytique : on garde les fréquences positives (multiplicateur h comme
%      scipy hilbert) : env = |ifft(X.*G.*h)|.
%   3. Spectre de (env - moyenne) par spectre_crete (Hann), amplitude crête.
% ATTENTION : c'est un filtrage circulaire (FFT). Les bords de l'enregistrement
% diffèrent de scipy sosfiltfilt (qui prolonge le signal par symétrie) ; seules les
% premières et dernières millisecondes sont touchées.

    if nargin < 4
        ordre = 4;
    end

    % Validation des entrées
    if ~isvector(x) || ~isreal(x) || any(~isfinite(x(:)))
        error('enveloppe_spectre : x doit être un vecteur réel fini.');
    end
    x = x(:);
    N = numel(x);
    if N < 2
        error('enveloppe_spectre : x doit contenir au moins 2 échantillons.');
    end
    if ~isreal(fs) || numel(fs) ~= 1 || ~isfinite(fs) || fs <= 0
        error('enveloppe_spectre : fs doit être un scalaire réel fini strictement positif.');
    end
    if ~isvector(bande) || numel(bande) ~= 2 || ~isreal(bande) || any(~isfinite(bande(:)))
        error('enveloppe_spectre : bande doit contenir deux fréquences réelles finies.');
    end
    if ~(0 < bande(1) && bande(1) < bande(2) && bande(2) < fs/2)
        error('enveloppe_spectre : il faut 0 < f1 < f2 < fs/2.');
    end
    if ~isreal(ordre) || numel(ordre) ~= 1 || ~isfinite(ordre) || ordre < 1 || ordre ~= floor(ordre)
        error('enveloppe_spectre : ordre doit être un entier >= 1.');
    end

    % Fréquence de chaque raie de la FFT à deux faces, repliée sur [0, fs/2]
    fk = (0:N-1)' * fs / N;
    fa = min(fk, fs - fk);

    % Masque passe-bande (aller-retour, phase nulle) ; continu et Nyquist exclus
    G = gain_passe_bande(fa, fs, bande, ordre);
    G(1) = 0;
    if mod(N, 2) == 0
        G(N/2 + 1) = 0;
    end

    % Signal passe-bande
    X  = fft(x);
    xb = real(ifft(X .* G));

    % Multiplicateur du signal analytique (comme scipy.signal.hilbert)
    h = zeros(N, 1);
    h(1) = 1;
    if mod(N, 2) == 0
        h(2:N/2) = 2;
        h(N/2 + 1) = 1;
    else
        h(2:(N+1)/2) = 2;
    end

    % Enveloppe, puis spectre de l'enveloppe sans sa composante continue
    env = abs(ifft(X .* G .* h));
    [f, A] = spectre_crete(env - mean(env), fs, 'hann');
end
