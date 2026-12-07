"""Cadeia de processamento digital de sinais do afinador.

Fluxo de um bloco (ver Afinador.processar):
    áudio a 44,1/48 kHz -> remove DC -> FIR anti-aliasing + decimação para 8 kHz -> filtro IIR de rede
    -> últimas N = 2048 amostras (256 ms) -> limiar de energia -> estimação de f0 -> clareza mínima
    -> mediana das últimas K estimativas -> nota MIDI mais próxima e desvio em cents.

Métodos de estimação de f0: autocorrelação normalizada (NSDF), pico da FFT e o híbrido (padrão), em que a
autocorrelação escolhe a fundamental e a FFT refina a frequência pelos harmônicos.
"""
import numpy as np
from math import gcd
from scipy.signal import resample_poly, butter, iirnotch, tf2sos, sosfilt, sosfilt_zi

# nomes das notas na notação inglesa (C = Dó); a nota MIDI 69 é o Lá de 440 Hz (A4)
NOMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
A4 = 440.0


def remover_dc(x):
    """Remove o nível DC (média) do bloco."""
    return x - np.mean(x)


def reamostrar(x, fs_in, fs_out=8000):
    """Muda a taxa de amostragem de fs_in para fs_out com reamostragem polifásica.

    O resample_poly aplica um filtro FIR passa-baixas (janela de Kaiser) antes de decimar, que é o
    filtro anti-aliasing digital: sem ele, componentes acima de fs_out/2 seriam rebatidas para a banda.
    A razão é reduzida pelo MDC: 48000 -> 8000 vira 1/6 e 44100 -> 8000 vira 80/441.
    """
    if fs_in == fs_out:
        return np.asarray(x, dtype=float)
    g = gcd(int(fs_in), int(fs_out))
    return resample_poly(x, fs_out // g, int(fs_in) // g)


def projetar_filtro_rede(fs=8000, fc=40.0, rede=60.0, harmonicos=(1, 2, 3), Q=30.0):
    """Projeta o filtro IIR de rede como seções de 2ª ordem (SOS) em cascata.

    Uma seção passa-altas Butterworth de 2ª ordem em `fc` e um notch (rejeita-faixa) de 2ª ordem em cada
    múltiplo da frequência da rede (60, 120 e 180 Hz). Q = 30 dá largura de banda de f/Q (2 Hz em 60 Hz).
    """
    secoes = [butter(2, fc, btype="highpass", fs=fs, output="sos")]
    for h in harmonicos:
        b, a = iirnotch(h * rede, Q, fs=fs)
        secoes.append(tf2sos(b, a))
    return np.vstack(secoes)


def aplicar_filtro(sos, x):
    """Filtra x com as seções SOS, começando no estado de regime para o primeiro valor (reduz o transitório)."""
    zi = sosfilt_zi(sos) * x[0]
    y, _ = sosfilt(sos, x, zi=zi)
    return y


def pre_processar(x, fs_in, fs_proc=8000, N=2048, sos=None):
    """Remove DC, reamostra para fs_proc, aplica o filtro de rede (se houver) e devolve as últimas N amostras.

    O bloco recebido é mais longo que N para que o início, onde ficam os transitórios da reamostragem e do
    filtro IIR, seja descartado.
    """
    y = reamostrar(remover_dc(np.asarray(x, dtype=float)), fs_in, fs_proc)
    if sos is not None:
        y = aplicar_filtro(sos, y)
    return remover_dc(y[-N:])


def rms_db(x):
    """Nível RMS do bloco em dBFS (0 dBFS = senoide de amplitude 1)."""
    r = np.sqrt(np.mean(x ** 2) + 1e-20)
    return 20 * np.log10(r)


def interp_parabolica(y, i):
    """Refina a posição de um máximo pela parábola que passa por y[i-1], y[i] e y[i+1].

    Devolve (posição fracionária, valor no vértice). Se o pico está na borda ou a parábola é degenerada,
    devolve o próprio índice.
    """
    if i <= 0 or i >= len(y) - 1:
        return float(i), y[i]
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    if den == 0:
        return float(i), b
    d = 0.5 * (a - c) / den
    if abs(d) > 1:
        return float(i), b
    return i + d, b - 0.25 * (a - c) * d


def nsdf(x, tau_max):
    """Função de diferença quadrática normalizada (NSDF, McLeod e Wyvill), de 0 a tau_max.

    n'(tau) = 2 r(tau) / sum(x[j]^2 + x[j+tau]^2), com valores entre -1 e 1.
    A autocorrelação r é calculada pela FFT (r = IDFT(|X|^2)), com zero-padding de pelo menos 2n para
    que a correlação não seja circular.
    """
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.rfft(x, nfft)
    r = np.fft.irfft(X * np.conj(X), nfft)[:tau_max + 1]
    # m(tau) pela soma acumulada: energia de x[0:n-tau] + energia de x[tau:n]
    x2 = x ** 2
    acum = np.concatenate(([0.0], np.cumsum(x2)))
    tau = np.arange(tau_max + 1)
    m = acum[n - tau] + (acum[n] - acum[tau])
    return 2 * r / np.maximum(m, 1e-20)


def estimar_autocorrelacao(x, fs, fmin=60, fmax=1100, k=0.88):
    """Estima f0 pela autocorrelação normalizada. Devolve (f0 em Hz, clareza).

    Procura os picos positivos da NSDF entre os atrasos de fmax e fmin e escolhe o primeiro cujo valor é
    pelo menos k vezes o maior pico (evita escolher múltiplos do período). O valor da NSDF nesse pico é a
    clareza: perto de 1 para sinal periódico e perto de 0 para ruído.
    """
    tau_min = max(2, int(np.floor(fs / fmax)))
    tau_max = min(len(x) // 2, int(np.ceil(fs / fmin)))
    n = nsdf(x, tau_max + 1)
    picos = []
    # pula a região positiva em torno de tau = 0 (o sinal é sempre parecido consigo mesmo)
    i = 1
    while i < len(n) - 1 and n[i] > 0:
        i += 1
    # cada trecho positivo da NSDF contribui com o seu maior valor como candidato a pico
    while i < len(n) - 1:
        if n[i] > 0:
            j = i
            while j < len(n) - 1 and n[j] > 0:
                j += 1
            seg = n[i:j]
            p = i + int(np.argmax(seg))
            if tau_min <= p <= tau_max:
                picos.append(p)
            i = j
        else:
            i += 1
    if not picos:
        return 0.0, 0.0
    refinados = [interp_parabolica(n, p) for p in picos]
    maior = max(v for _, v in refinados)
    tau, valor = next((t, v) for t, v in refinados if v >= k * maior)
    return fs / tau, float(min(valor, 1.0))


def espectro(x, fs, nfft):
    """Magnitude da FFT do bloco com janela de Hann e zero-padding até nfft. Devolve (frequências, |X|)."""
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return f, X


def pico_refinado(Xdb, f, i):
    """Frequência do pico i refinada por interpolação parabólica sobre a magnitude em dB."""
    p, _ = interp_parabolica(Xdb, i)
    return np.interp(p, np.arange(len(f)), f)


def estimar_fft(x, fs, fmin=60, fmax=1100, nfft=16384):
    """Estima f0 como o maior pico do espectro entre fmin e fmax.

    É preciso, mas erra a oitava quando um harmônico é mais forte que a fundamental. Não tem medida de
    confiança, por isso o Afinador usa clareza 1 para este método.
    """
    f, X = espectro(x, fs, nfft)
    Xdb = 20 * np.log10(X + 1e-12)
    faixa = np.where((f >= fmin) & (f <= fmax))[0]
    i = faixa[np.argmax(X[faixa])]
    return float(pico_refinado(Xdb, f, i))


def refinar_harmonicos(x, fs, f0, nfft=16384, harmonicos=5, tol=0.03):
    """Refina f0 pela média dos picos dos harmônicos, ponderada pela amplitude.

    Para h = 1..5, procura o pico em h*f0 (±3%) e usa f_h/h como estimativa de f0. Harmônicos fortes
    pesam mais, o que ajuda quando a fundamental é fraca. Se nenhum harmônico for encontrado, devolve f0.
    """
    f, X = espectro(x, fs, nfft)
    Xdb = 20 * np.log10(X + 1e-12)
    soma, pesos = 0.0, 0.0
    for h in range(1, harmonicos + 1):
        alvo = h * f0
        if alvo * (1 + tol) >= fs / 2:
            break
        faixa = np.where((f >= alvo * (1 - tol)) & (f <= alvo * (1 + tol)))[0]
        if len(faixa) < 3:
            continue
        i = faixa[np.argmax(X[faixa])]
        if i == faixa[0] or i == faixa[-1]:
            continue
        fh = pico_refinado(Xdb, f, i)
        soma += X[i] * fh / h
        pesos += X[i]
    if pesos == 0:
        return f0
    return soma / pesos


def corrigir_oitava(x, fs, f0, nfft=16384, fmax=1100, razao=0.15):
    """Dobra f0 quando a autocorrelação escolheu o dobro do período (oitava abaixo).

    Se f0 está certa, os harmônicos ímpares (1º, 3º, 5º) existem. Se eles têm menos de `razao` da
    amplitude dos pares, a frequência verdadeira é 2*f0. Repete no máximo duas vezes.
    """
    f, X = espectro(x, fs, nfft)

    def amplitude(alvo):
        faixa = (f >= alvo * 0.985) & (f <= alvo * 1.015)
        return X[faixa].max() if faixa.any() else 0.0

    for _ in range(2):
        if 2 * f0 > fmax:
            break
        impares = [amplitude(h * f0) for h in (1, 3, 5) if h * f0 < 0.95 * fs / 2]
        pares = [amplitude(h * f0) for h in (2, 4, 6) if h * f0 < 0.95 * fs / 2]
        if not pares or max(impares) >= razao * max(pares):
            break
        f0 *= 2
    return f0


def estimar_hibrido(x, fs, fmin=60, fmax=1100, nfft=16384):
    """Método híbrido: a autocorrelação escolhe a fundamental e a FFT refina. Devolve (f0, clareza)."""
    f_ac, clareza = estimar_autocorrelacao(x, fs, fmin, fmax)
    if f_ac <= 0:
        return 0.0, 0.0
    f_ac = corrigir_oitava(x, fs, f_ac, nfft, fmax)
    return float(refinar_harmonicos(x, fs, f_ac, nfft)), clareza


def frequencia_para_nota(f):
    """Nota mais próxima de f. Devolve (nome, número MIDI, frequência da nota, desvio em cents).

    m = round(69 + 12 log2(f/440)); f_ref = 440 * 2^((m-69)/12); cents = 1200 log2(f/f_ref).
    """
    midi = 69 + 12 * np.log2(f / A4)
    m = int(round(midi))
    f_ref = A4 * 2 ** ((m - 69) / 12)
    cents = 1200 * np.log2(f / f_ref)
    return NOMES[m % 12] + str(m // 12 - 1), m, f_ref, float(cents)


def classificar(cents, tolerancia=5):
    """Classifica o desvio: afinado (|cents| <= tolerância), baixo ou alto."""
    if abs(cents) <= tolerancia:
        return "afinado"
    return "baixo" if cents < 0 else "alto"


class Afinador:
    """Afinador com estado: guarda as últimas K estimativas para estabilizar a leitura.

    Parâmetros principais: fs_proc (taxa de processamento), N (tamanho do bloco), metodo ("hibrido",
    "autocorrelacao" ou "fft"), limiar_db (silêncio), clareza_min (confiança mínima), K (mediana),
    filtro (liga o filtro IIR de rede) e pre_rolagem (amostras extras para o transitório do filtro).
    """

    def __init__(self, fs_proc=8000, N=2048, metodo="hibrido", limiar_db=-50, clareza_min=0.6,
                 K=5, fmin=60, fmax=1100, nfft=16384, filtro=True, pre_rolagem=6400):
        self.fs_proc = fs_proc
        self.N = N
        self.metodo = metodo
        self.limiar_db = limiar_db
        self.clareza_min = clareza_min
        self.K = K
        self.fmin = fmin
        self.fmax = fmax
        self.nfft = nfft
        self.filtro = filtro
        self.pre_rolagem = pre_rolagem
        self.sos = projetar_filtro_rede(fs_proc)
        self.historico = []
        self.ultimo_bloco = None

    def amostras_necessarias(self, fs_in, completo=True):
        """Quantas amostras na taxa de entrada são necessárias para um bloco (com folga de 5%).

        completo=True inclui a pré-rolagem do filtro; completo=False é o mínimo para começar a medir.
        """
        n = self.N + (self.pre_rolagem if completo and self.filtro else 0)
        return int(np.ceil(n * fs_in / self.fs_proc * 1.05))

    def estimar_bloco(self, x):
        """Estima f0 de um bloco já pré-processado e decide o estado: silencio, indefinido ou nota."""
        x = remover_dc(np.asarray(x, dtype=float))
        nivel = rms_db(x)
        if nivel < self.limiar_db:
            return {"f0": 0.0, "clareza": 0.0, "rms_db": nivel, "estado": "silencio"}
        if self.metodo == "autocorrelacao":
            f0, clareza = estimar_autocorrelacao(x, self.fs_proc, self.fmin, self.fmax)
        elif self.metodo == "fft":
            f0 = estimar_fft(x, self.fs_proc, self.fmin, self.fmax, self.nfft)
            clareza = 1.0
        else:
            f0, clareza = estimar_hibrido(x, self.fs_proc, self.fmin, self.fmax, self.nfft)
        if f0 <= 0 or clareza < self.clareza_min:
            return {"f0": 0.0, "clareza": clareza, "rms_db": nivel, "estado": "indefinido"}
        return {"f0": f0, "clareza": clareza, "rms_db": nivel, "estado": "nota"}

    def processar(self, x, fs_in):
        """Processa um trecho de áudio na taxa fs_in e devolve o resultado completo para a interface.

        Se não há nota, o histórico é zerado, para que a próxima nota não herde estimativas antigas.
        """
        y = pre_processar(x, fs_in, self.fs_proc, self.N, self.sos if self.filtro else None)
        self.ultimo_bloco = y
        r = self.estimar_bloco(y)
        if r["estado"] != "nota":
            self.historico = []
            r.update({"nota": None, "f0_estavel": 0.0, "cents": 0.0, "classe": None})
            return r
        self.historico.append(r["f0"])
        self.historico = self.historico[-self.K:]
        # mediana geométrica: a mediana do log equivale a medir em cents, não em Hz
        f_est = float(np.exp(np.median(np.log(self.historico))))
        nome, midi, f_ref, cents = frequencia_para_nota(f_est)
        r.update({"nota": nome, "midi": midi, "f_ref": f_ref, "f0_estavel": f_est,
                  "cents": cents, "classe": classificar(cents)})
        return r


def espectro_visual(y, fs, f0=0.0, fmax=1100.0, nfft=8192, pontos=440, harmonicos=6):
    """Espectro do bloco para a interface: magnitude em dB (0 dB = maior pico até fmax), reduzida a
    `pontos` valores pelo máximo de cada grupo de bins, e o nível de cada harmônico de f0."""
    f, X = espectro(y, fs, nfft)
    sel = f <= fmax
    db = 20 * np.log10(X[sel] / (X[sel].max() + 1e-12) + 1e-6)
    passo = max(1, len(db) // pontos)
    n = len(db) // passo
    reduzido = db[:n * passo].reshape(n, passo).max(axis=1)
    niveis, sub = [], None
    if f0 > 0 and f0 / 2 >= 40:
        faixa = (f >= f0 / 2 * 0.97) & (f <= f0 / 2 * 1.03)
        # energia em f0/2: se for forte, f0 pode ser o dobro da fundamental real (erro de oitava)
        sub = float(max(-80.0, 20 * np.log10(X[faixa].max() / (X[sel].max() + 1e-12) + 1e-6)))
    if f0 > 0:
        for h in range(1, harmonicos + 1):
            faixa = (f >= h * f0 * 0.97) & (f <= h * f0 * 1.03)
            if h * f0 > fmax or not faixa.any():
                break
            niveis.append(float(max(-80.0, 20 * np.log10(X[faixa].max() / (X[sel].max() + 1e-12) + 1e-6))))
    return {"df_hz": float(f[1] * passo), "db": np.round(np.maximum(reduzido, -80), 1).tolist(), "harmonicos_db": niveis,
            "meio_f0_db": sub}

