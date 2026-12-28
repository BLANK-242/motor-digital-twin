function n = controle(nom, attendu, obtenu, tol, n)
% CONTROLE  Compare une valeur obtenue à la valeur attendue et affiche OK ou ÉCHEC.
%
% Projet            : motor-twin-diagnosis
% Objet             : une ligne de verifier_fonctions.m.
% Date              : 2026-12-02
% Équivalent Python : assertions des tests dans tests/
% Type de résultat  : simulation logicielle (outil de test)
% Utilisation       : n = controle(nom, attendu, obtenu, tol, n)
%                     Fonction appelée par verifier_fonctions.m (pas un script).
%
% Entrées
%   nom     : intitulé du contrôle (texte)
%   attendu : valeur théorique
%   obtenu  : valeur calculée par la fonction testée (même unité)
%   tol     : tolérance absolue (même unité) : réussite si |obtenu - attendu| <= tol
%   n       : nombre d'échecs déjà comptés
% Sortie
%   n : nombre d'échecs mis à jour (n + 1 en cas d'échec)

    ecart = abs(obtenu - attendu);
    if ecart <= tol
        statut = 'OK';
    else
        statut = 'ÉCHEC';
        n = n + 1;
    end
    fprintf('%s | %s | %s | %s | %s\n', remplir_texte(nom, 48), ...
            remplir_texte(sprintf('%.9g', attendu), 14), ...
            remplir_texte(sprintf('%.9g', obtenu), 14), ...
            remplir_texte(sprintf('%.1e', tol), 9), statut);
end
