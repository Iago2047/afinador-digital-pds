"""Geração dos sinais sintéticos usados nos testes (frequência conhecida, para medir o erro exato)."""
import numpy as np

FS_ENTRADA = 48000


def nota_para_freq(midi):
    """Frequência da nota MIDI na escala temperada com A4 = 440 Hz."""
    return 440.0 * 2 ** ((midi - 69) / 12)


def tom(f, dur=0.4, fs=FS_ENTRADA, amps=(1, 0.5, 0.33, 0.25, 0.2), rng=None, amplitude=0.3):
    """Tom harmônico: soma de senoides em h*f com amplitudes `amps` e fases aleatórias, normalizada."""
    rng = rng or np.random.default_rng(0)
    t = np.arange(int(fs * dur)) / fs
    x = np.zeros_like(t)
    for h, a in enumerate(amps, start=1):
        if a == 0 or h * f >= fs / 2:
            continue
        x += a * np.sin(2 * np.pi * h * f * t + rng.uniform(0, 2 * np.pi))
    return amplitude * x / np.max(np.abs(x))


def corda(f, dur=1.0, fs=FS_ENTRADA, rng=None, amplitude=0.3, perda=0.996):
    """Corda dedilhada pelo algoritmo de Karplus-Strong: ruído numa linha de atraso de um período, com
    filtro de média (perda) e um passa-tudo para o atraso fracionário, o que acerta a afinação."""
    rng = rng or np.random.default_rng(0)
    n = int(fs * dur)
    p = fs / f
    L = int(np.floor(p + 0.5))
    frac = p + 0.5 - L
    c = (1 - frac) / (1 + frac)
    buf = rng.uniform(-1, 1, L)
    y = np.zeros(n)
    ant_x, ant_y = 0.0, 0.0
    for i in range(n):
        s = buf[i % L]
        media = perda * 0.5 * (s + buf[(i + 1) % L])
        ap = c * media + ant_x - c * ant_y
        ant_x, ant_y = media, ap
        buf[i % L] = ap
        y[i] = s
    y = y - np.mean(y)
    return amplitude * y / np.max(np.abs(y))


def ruido_branco(n, nivel_db, rng):
    """Ruído branco gaussiano com nível RMS de nivel_db dBFS."""
    return rng.normal(0, 10 ** (nivel_db / 20), n)


def ruido_rosa(n, nivel_db, rng):
    """Ruído rosa (densidade espectral 1/f, parecido com ruído de ambiente) com nível RMS de nivel_db dBFS."""
    X = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(X))
    f[0] = 1
    y = np.fft.irfft(X / np.sqrt(f), n)
    return y / np.std(y) * 10 ** (nivel_db / 20)


def somar_ruido_snr(x, snr_db, rng):
    """Soma ruído branco a x com a relação sinal-ruído pedida (em dB)."""
    p = np.mean(x ** 2)
    return x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x))
