function s = rsb_db(ref, mesure)
% RSB_DB  Rapport signal sur bruit (dB) d'une mesure par rapport à une référence.
%
% Projet            : motor-twin-diagnosis
% Objet             : RSB = énergie du signal de référence / énergie de l'erreur.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/acquisition/sampling.py (snr_db)
% Type de résultat  : simulation logicielle (outil de calcul)
% Utilisation       : s = rsb_db(ref, mesure)
%                     Fonction appelée par demo_quantification.m (pas un script).
%
% Entrées
%   ref    : signal de référence propre (vecteur, unité du signal)
%   mesure : signal mesuré (même taille et même unité que ref)
% Sortie
%   s : RSB en dB
%
% Formule
%   RSB = 10*log10( sum(ref.^2) / sum((mesure - ref).^2) )
% ref : sinusoïde propre ; mesure - ref : erreur (quantification et/ou bruit).

    if ~isreal(ref) || ~isreal(mesure) || any(size(ref) ~= size(mesure))
        error('rsb_db : ref et mesure doivent être réels et de même taille.');
    end
    erreur = mesure - ref;
    s = 10 * log10(sum(ref(:).^2) / sum(erreur(:).^2));
end
