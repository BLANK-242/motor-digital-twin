function y = decimer_fft(x, fs, facteur, fmax)
% DECIMER_FFT  Décimation par un facteur entier, sans toolbox (remplace decimate).
%
% Projet            : motor-twin-diagnosis
% Objet             : passer un enregistrement de fs à fs/facteur (ex. 48 kHz -> 12 kHz)
%                     en supprimant d'abord, par FFT, tout ce qui dépasse fmax
%                     (filtre anti-repliement, échantillonnage ensuite).
% Date              : 2026-12-02
% Équivalent Python : scripts/demo_cwru.py (scipy.signal.decimate)
% Type de résultat  : outil de calcul (les données traitées viennent de CWRU)
% Utilisation       : y = decimer_fft(x, fs, 4, 5000)
%                     Fonction appelée par demo_enveloppe_cwru.m (pas un script).
%
% Entrées
%   x       : signal réel, vecteur (unité du signal)
%   fs      : fréquence d'échantillonnage d'entrée fe (Hz)
%   facteur : facteur de décimation M (entier >= 1) ; la sortie est à fs/M
%   fmax    : fréquence de coupure du filtre FFT (Hz), < fs/(2*M)
% Sortie
%   y : signal décimé, colonne, floor-ceil de N/M échantillons
%
% Méthode : X = fft(x) ; X(|f| > fmax) = 0 ; x2 = real(ifft(X)) ; y = x2(1:M:end).
% Le filtre est un masque rectangulaire à phase nulle (circulaire) : pas de retard,
% mais des effets de bord différents de scipy.signal.decimate (voir README).

    if ~isvector(x) || ~isreal(x) || any(~isfinite(x(:)))
        error('decimer_fft : x doit être un vecteur réel fini.');
    end
    if ~isreal(fs) || numel(fs) ~= 1 || ~isfinite(fs) || fs <= 0
        error('decimer_fft : fs doit être un scalaire réel fini > 0.');
    end
    if ~isreal(facteur) || numel(facteur) ~= 1 || facteur < 1 || facteur ~= floor(facteur)
        error('decimer_fft : facteur doit être un entier >= 1.');
    end
    if ~(isreal(fmax) && numel(fmax) == 1 && fmax > 0 && fmax < fs / (2 * facteur))
        error('decimer_fft : il faut 0 < fmax < fs/(2*facteur).');
    end

    x = x(:);
    N = numel(x);
    fk = (0:N-1)' * fs / N;
    fa = min(fk, fs - fk);          % |f| de chaque raie de la FFT à deux faces

    X = fft(x);
    X(fa > fmax) = 0;
    x2 = real(ifft(X));
    y = x2(1:facteur:end);
end
