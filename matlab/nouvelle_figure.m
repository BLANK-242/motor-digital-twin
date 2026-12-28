function fig = nouvelle_figure(largeur_px, hauteur_px)
% NOUVELLE_FIGURE  Crée une figure invisible de taille donnée, prête pour print.
%
% Projet            : motor-twin-diagnosis
% Objet             : figure hors écran, identique sous MATLAB et sous Octave.
% Date              : 2026-12-02
% Équivalent Python : sans objet (mise en forme seulement)
% Type de résultat  : outil d'affichage
% Utilisation       : fig = nouvelle_figure(900, 1100)
%                     Fonction appelée par les scripts demo_*.m (pas un script).
%
% Entrées : largeur_px, hauteur_px, taille de l'image PNG écrite à 150 dpi (pixels).
% Sortie  : fig, identifiant de la figure.
% Remarque Octave : sans écran de bureau virtuel (octave-cli), le moteur graphique fltk
% refuse d'écrire une figure invisible (« rendering with fltk toolkit requires visible
% figure ») et le moteur gnuplot casse les titres sur deux lignes. Sous Octave la figure
% est donc créée visible (une fenêtre apparaît quelques secondes pendant le calcul) ;
% sous MATLAB elle reste invisible. Le test OCTAVE_VERSION n'est vrai que sous Octave.

    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        fig = figure('visible', 'on');
    else
        fig = figure('visible', 'off');
    end
    % Taille du PNG = PaperPosition (pouces) x résolution de print (150 dpi)
    set(fig, 'PaperUnits', 'inches', 'PaperPosition', [0 0 largeur_px/150 hauteur_px/150]);
end
