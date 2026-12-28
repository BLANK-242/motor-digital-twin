function tableau_ligne(nom, unite, theorie, mesure, est_db)
% TABLEAU_LIGNE  Affiche une ligne alignée du tableau théorie / MATLAB / écart.
%
% Projet            : motor-twin-diagnosis
% Objet             : mise en forme de la console (colonnes de largeur fixe).
% Date              : 2026-12-02
% Équivalent Python : sans objet (mise en forme seulement)
% Type de résultat  : simulation logicielle (outil d'affichage)
% Utilisation       : tableau_ligne(nom, unite, theorie, mesure, est_db)
%                     Fonction appelée par demo_repliement.m (pas un script).
%
% Entrées
%   nom     : intitulé de la grandeur (texte, 32 caractères au plus)
%   unite   : unité (texte)
%   theorie : valeur théorique (même unité)
%   mesure  : valeur obtenue par le calcul (même unité)
%   est_db  : vrai si la grandeur est en dB (pas d'écart relatif)
% Écarts : écart = mesure - theorie (unité de la grandeur) ;
%          écart rel. = écart / |theorie| (sans unité, en %).
% Alignement : le remplissage des textes accentués est fait par remplir_texte.m.

    ecart = mesure - theorie;
    if est_db
        relatif = '          -';
    else
        relatif = sprintf('%10.4f %%', 100 * ecart / max(abs(theorie), 1e-300));
    end

    nom = remplir_texte(nom, 32);
    unite = remplir_texte(unite, 5);
    fprintf('%s | %s | %12.6g | %12.6g | %+12.4g | %s\n', ...
            nom, unite, theorie, mesure, ecart, relatif);
end
