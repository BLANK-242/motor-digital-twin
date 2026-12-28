function [x, rpm] = lire_cwru(fichier, rpm_manifeste)
% LIRE_CWRU  Charge un enregistrement CWRU (.mat) : voie accéléromètre côté entraînement.
%
% Projet            : motor-twin-diagnosis
% Objet             : extraire la voie DE (drive end) et la vitesse de rotation.
% Date              : 2026-12-02
% Équivalent Python : src/motor_twin/data/cwru.py (load_record)
% Type de résultat  : lecture de données (mesures CWRU enregistrées par d'autres)
% Utilisation       : [x, rpm] = lire_cwru(fichier, rpm_manifeste)
%                     Fonction appelée par demo_enveloppe_cwru.m (pas un script).
%
% Entrées
%   fichier       : chemin du fichier .mat
%   rpm_manifeste : vitesse du manifeste (tr/min), utilisée si le fichier n'en contient pas
% Sorties
%   x   : accélération DE (unité du fichier, g), colonne, valeur moyenne retirée
%   rpm : vitesse de rotation (tr/min) : champ finissant par RPM s'il existe,
%         sinon rpm_manifeste
% Règle : la voie DE est le champ dont le nom finit par _DE_time. S'il y en a plusieurs
% (99.mat contient aussi une copie des voies de 98.mat), on garde celle qui porte le
% numéro du fichier (X099_DE_time) ; erreur s'il n'y en a aucune ou si le choix reste ambigu.

    S = load(fichier);
    noms = fieldnames(S);

    [~, base] = fileparts(fichier);
    propre = sprintf('X%03d', str2double(base));   % préfixe du numéro du fichier
    cles_de = {};
    cle_rpm = '';
    for k = 1:numel(noms)
        if ~isempty(regexp(noms{k}, '_DE_time$', 'once'))
            cles_de{end+1} = noms{k};
        end
        if ~isempty(regexp(noms{k}, 'RPM$', 'once')) && ...
                (isempty(cle_rpm) || strncmp(noms{k}, propre, numel(propre)))
            cle_rpm = noms{k};
        end
    end
    if isempty(cles_de)
        error('lire_cwru : aucune voie _DE_time dans %s', fichier);
    end
    if numel(cles_de) > 1
        cles_de = cles_de(strncmp(cles_de, [propre '_'], numel(propre) + 1));
        if numel(cles_de) ~= 1
            error('lire_cwru : plusieurs voies _DE_time dans %s', fichier);
        end
    end
    cle_de = cles_de{1};

    x = double(S.(cle_de)(:));
    x = x - mean(x);

    rpm = rpm_manifeste;
    if ~isempty(cle_rpm) && numel(S.(cle_rpm)) == 1
        rpm = double(S.(cle_rpm));
    end
end
