function [f, A] = spectre_crete(x, fs, fenetre)
% SPECTRE_CRETE  Spectre monoface en amplitude crête (fonction, appelée par les scripts).
%
% Projet            : motor-twin-diagnosis
% Objet             : FFT fenêtrée, spectre monoface, amplitude CRÊTE.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/signal/spectrum.py (single_sided_spectrum)
% Type de résultat  : simulation logicielle (outil de calcul, valable pour tout signal)
% Utilisation       : [f, A] = spectre_crete(x, fs)            fenêtre de Hann par défaut
%                     [f, A] = spectre_crete(x, fs, 'rect')    fenêtre rectangulaire
%                     Cette fonction n'est pas un script : on l'appelle depuis un script
%                     (voir demo_*.m et verifier_fonctions.m).
%
% Entrées
%   x        : signal réel, vecteur de N échantillons (unité du signal, par ex. mm/s)
%   fs       : fréquence d'échantillonnage fe (Hz)
%   fenetre  : 'hann' (par défaut, Hann PÉRIODIQUE comme scipy get_window('hann', N))
%              ou 'rect'
% Sorties (vecteurs colonnes)
%   f : fréquences des raies, f_k = k*fs/N, k = 0..floor(N/2)   (Hz)
%   A : amplitude CRÊTE de chaque raie (même unité que x)
%
% Formule
%   w(n) = 0,5 - 0,5*cos(2*pi*n/N)            fenêtre de Hann périodique, n = 0..N-1
%   cg   = sum(w)/N                           gain cohérent (sans unité)
%   A_k  = 2*|X_k| / (N*cg),   X = fft(x.*w)  (facteur 2 sauf continu et Nyquist)
% Convention : une sinusoïde d'amplitude a placée sur une raie donne A = a (amplitude
% crête). La valeur efficace vaut a/sqrt(2) pour UNE seule raie sinusoïdale ; la valeur
% efficace du signal entier se calcule sur les échantillons, pas à partir de ce spectre.

    % Fenêtre par défaut
    if nargin < 3
        fenetre = 'hann';
    end

    % Validation des entrées
    if ~isvector(x) || ~isreal(x) || any(~isfinite(x(:)))
        error('spectre_crete : x doit être un vecteur réel fini.');
    end
    x = x(:);
    N = numel(x);
    if N < 2
        error('spectre_crete : x doit contenir au moins 2 échantillons.');
    end
    if ~isreal(fs) || numel(fs) ~= 1 || ~isfinite(fs) || fs <= 0
        error('spectre_crete : fs doit être un scalaire réel fini strictement positif.');
    end

    % Fenêtre (colonne)
    if strcmp(fenetre, 'hann')
        w = 0.5 - 0.5 * cos(2 * pi * (0:N-1)' / N);
    elseif strcmp(fenetre, 'rect')
        w = ones(N, 1);
    else
        error('spectre_crete : fenetre doit valoir ''hann'' ou ''rect''.');
    end

    % FFT du signal fenêtré, correction du gain cohérent
    cg = sum(w) / N;
    X = fft(x .* w);
    K = floor(N/2) + 1;                 % nombre de raies gardées (0 .. fs/2)
    A = abs(X(1:K)) / (N * cg);

    % Repli des fréquences négatives : on double tout sauf le continu
    % et, si N est pair, la raie de Nyquist.
    if mod(N, 2) == 0
        A(2:K-1) = 2 * A(2:K-1);
    else
        A(2:K) = 2 * A(2:K);
    end

    f = (0:floor(N/2))' * fs / N;
end
