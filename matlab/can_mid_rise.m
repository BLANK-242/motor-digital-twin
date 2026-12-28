function [y, sat] = can_mid_rise(x, nbits, vmin, vmax)
% CAN_MID_RISE  Convertisseur analogique-numérique « mid-rise » (quantificateur).
%
% Projet            : motor-twin-diagnosis
% Objet             : quantification uniforme sur N bits, avec saturation.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/acquisition/chain.py (Adc) et sampling.py (quantize)
% Type de résultat  : simulation logicielle (outil de calcul)
% Utilisation       : [y, sat] = can_mid_rise(x, nbits, vmin, vmax)
%                     Fonction appelée par demo_repliement.m, demo_quantification.m et
%                     verifier_fonctions.m (pas un script).
%
% Entrées
%   x     : tension ou vitesse à convertir (unité du signal, par ex. mm/s)
%   nbits : nombre de bits N du CAN (entier >= 1)
%   vmin, vmax : bornes de la plage d'entrée (même unité que x)
% Sorties
%   y   : valeur quantifiée (même unité et même taille que x)
%   sat : booléens, vrai si l'échantillon est hors plage (x < vmin ou x > vmax)
%
% Formules
%   q   = (vmax - vmin) / 2^N       pas de quantification (même unité que x)
%   c0  = (vmin + vmax) / 2         centre de la plage
%   idx = floor((x - c0)/q), limité à [-2^(N-1), 2^(N-1) - 1]
%   y   = (idx + 0,5)*q + c0        niveau au milieu de chaque marche (mid-rise :
%                                   pas de niveau exactement nul)
% Exemple : N = 3 bits sur [-1, 1] donne q = 0,25 et des niveaux ±0,125 ... ±0,875.

    if ~isreal(x) || any(~isfinite(x(:)))
        error('can_mid_rise : x doit être réel et fini.');
    end
    if ~isreal(nbits) || numel(nbits) ~= 1 || nbits < 1 || nbits ~= floor(nbits)
        error('can_mid_rise : nbits doit être un entier >= 1.');
    end
    if ~(isreal(vmin) && isreal(vmax) && isfinite(vmin) && isfinite(vmax) && vmin < vmax)
        error('can_mid_rise : il faut vmin < vmax, réels et finis.');
    end

    q = (vmax - vmin) / 2^nbits;
    c0 = (vmin + vmax) / 2;

    idx = floor((x - c0) / q);
    idx = max(-2^(nbits-1), min(2^(nbits-1) - 1, idx));

    y = (idx + 0.5) * q + c0;
    sat = (x < vmin) | (x > vmax);
end
