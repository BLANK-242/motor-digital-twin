function k = kurtosis_pearson(x)
% KURTOSIS_PEARSON  Kurtosis de Pearson (non « excès » : une gaussienne donne 3).
%
% Projet            : motor-twin-diagnosis
% Objet             : indicateur d'impulsivité d'un signal vibratoire.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/signal/indicators.py (kurtosis)
% Type de résultat  : simulation logicielle (outil de calcul)
% Utilisation       : k = kurtosis_pearson(x)
%                     Fonction appelée par demo_enveloppe_cwru.m et verifier_fonctions.m
%                     (pas un script).
%
% Entrée  : x, vecteur réel (unité quelconque)
% Sortie  : k, sans unité
%
% Formule
%   k = mean((x - m).^4) / mean((x - m).^2)^2,   m = mean(x)
% Remplace la fonction kurtosis, qui demande la Statistics Toolbox sous MATLAB.

    if ~isvector(x) || ~isreal(x) || any(~isfinite(x(:))) || numel(x) < 2
        error('kurtosis_pearson : x doit être un vecteur réel fini d''au moins 2 échantillons.');
    end
    m = mean(x(:));
    d = x(:) - m;
    k = mean(d.^4) / mean(d.^2)^2;
end
