function s = oui_non(b)
% OUI_NON  Texte « oui » ou « NON » pour un booléen (fonction d'affichage).
%
% Projet            : motor-twin-diagnosis
% Objet             : rendre lisibles les tableaux de la console.
% Date              : 2026-12-02
% Équivalent Python : sans objet (mise en forme seulement)
% Type de résultat  : simulation logicielle (outil de calcul)
% Utilisation       : s = oui_non(b) ; appelée par demo_repliement.m et
%                     demo_enveloppe_cwru.m (pas un script).
%
% Entrée : b, booléen scalaire.  Sortie : 'oui' si b est vrai, 'NON' sinon.

    if b
        s = 'oui';
    else
        s = 'NON';
    end
end
