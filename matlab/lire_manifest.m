function entrees = lire_manifest(chemin)
% LIRE_MANIFEST  Lit data/manifest.csv (liste des enregistrements CWRU).
%
% Projet            : motor-twin-diagnosis
% Objet             : récupérer fe, vitesse et type de défaut de chaque fichier, sans
%                     jamais supposer une fréquence d'échantillonnage.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/data/cwru.py (load_manifest)
% Type de résultat  : lecture de fichier (les données décrites sont des mesures CWRU
%                     enregistrées par d'autres)
% Utilisation       : entrees = lire_manifest(fullfile(racine, 'data', 'manifest.csv'))
%                     Fonction appelée par demo_enveloppe_cwru.m (pas un script).
%
% Entrée  : chemin, chemin du fichier CSV (texte)
% Sortie  : entrees, tableau de structures, un élément par ligne, champs
%             fichier (texte), fs_hz (Hz), rpm (tr/min), defaut (texte : none, inner,
%             ball, outer@6, ...), taille_in (pouces, NaN si vide), charge_hp (hp),
%             split (texte : load<hp> pour l'analyse principale, r48_load<hp> pour le jeu
%             de robustesse à 48 kHz).
% Colonnes attendues : file,url,sha256,fs_hz,channels,load_hp,rpm,fault_location,
%                      fault_size_in,split. Les champs vides sont conservés
%                      (regexp(ligne, ',', 'split')).

    fid = fopen(chemin, 'r');
    if fid < 0
        error('lire_manifest : manifeste introuvable : %s', chemin);
    end

    entete = fgetl(fid);
    colonnes = regexp(entete, ',', 'split');
    if numel(colonnes) ~= 10 || ~strcmp(colonnes{4}, 'fs_hz') || ~strcmp(colonnes{7}, 'rpm')
        fclose(fid);
        error('lire_manifest : en-tête inattendu dans %s', chemin);
    end

    entrees = [];
    ligne = fgetl(fid);
    while ischar(ligne)
        if ~isempty(strtrim(ligne))
            c = regexp(ligne, ',', 'split');
            if numel(c) ~= 10
                fclose(fid);
                error('lire_manifest : ligne à %d champs au lieu de 10 : %s', numel(c), ligne);
            end
            e = struct('fichier', c{1}, ...
                       'fs_hz', str2double(c{4}), ...
                       'rpm', str2double(c{7}), ...
                       'defaut', c{8}, ...
                       'taille_in', str2double(c{9}), ...
                       'charge_hp', str2double(c{6}), ...
                       'split', strtrim(c{10}));
            if isempty(entrees)
                entrees = e;
            else
                entrees(end+1) = e;
            end
        end
        ligne = fgetl(fid);
    end
    fclose(fid);

    if isempty(entrees)
        error('lire_manifest : manifeste vide : %s', chemin);
    end
end
