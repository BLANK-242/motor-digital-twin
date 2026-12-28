function s = remplir_texte(s, largeur)
% REMPLIR_TEXTE  Complète un texte par des espaces jusqu'à `largeur` lettres.
%
% Projet            : motor-twin-diagnosis
% Objet             : aligner les colonnes des tableaux de la console avec des accents.
%                     Octave compte les OCTETS, pas les lettres, et « é » en fait deux :
%                     %-10s décalerait donc les colonnes. Ici on compte les lettres
%                     (les octets de suite 128..191 d'un caractère UTF-8 sont ignorés).
% Date              : 2026-12-02
% Équivalent Python : sans objet (mise en forme seulement)
% Type de résultat  : outil d'affichage
% Utilisation       : s = remplir_texte('unité', 8) ; appelée par tableau_ligne.m et les
%                     scripts demo_*.m (pas un script).
%
% Entrées : s (texte), largeur (nombre de lettres voulu).
% Sortie  : s complété à droite d'espaces (inchangé s'il est déjà plus long).
% Sous MATLAB, un caractère accentué est un seul code >= 192 : le résultat est le même.

    codes = double(s);
    nlettres = sum(codes < 128 | codes >= 192);
    s = [s, repmat(' ', 1, max(0, largeur - nlettres))];
end
