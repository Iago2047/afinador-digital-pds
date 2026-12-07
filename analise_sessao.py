"""Gráficos de uma sessão ao vivo a partir do CSV baixado na interface ("Baixar registro (CSV)").

Uso:
    python analise_sessao.py                          # usa o registro_afinador*.csv mais recente da pasta Downloads
    python analise_sessao.py registro_afinador.csv    # ou um CSV específico

Cria resultados/sessoes/sessao_AAAA-MM-DD_HH-MM-SS/ com uma cópia do CSV, sessao.png (gráficos)
e toques.csv (um resumo por nota tocada).
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COR = {"afinado": "#2ca02c", "baixo": "#1f77b4", "alto": "#ff7f0e"}
HOP_MS, MEIA_JANELA_MS = 64, 128
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


PASTA_SESSOES = Path(__file__).parent / "resultados" / "sessoes"


def csv_mais_recente():
    """Caminho do registro_afinador*.csv mais recente da pasta Downloads."""
    downloads = Path.home() / "Downloads"
    candidatos = sorted(downloads.glob("registro_afinador*.csv"), key=lambda a: a.stat().st_mtime)
    if not candidatos:
        raise SystemExit(f"nenhum registro_afinador*.csv em {downloads}; passe o caminho do CSV")
    return candidatos[-1]


def ler(caminho):
    """Lê o CSV da interface e converte as colunas numéricas."""
    df = pd.read_csv(caminho, sep=";")
    df["hora"] = pd.to_datetime(df.hora, utc=True).dt.tz_convert(datetime.now().astimezone().tzinfo)
    df["t"] = (df.hora - df.hora.iloc[0]).dt.total_seconds()
    for c in ("f0_bloco_hz", "f0_estavel_hz", "cents", "clareza", "rms_db", "t_proc_ms", "rtt_ms", "harm1_db", "harm2_db"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def separar_toques(df, pausa_s=0.3):
    """Agrupa blocos consecutivos com a mesma nota; uma pausa maior que `pausa_s` encerra o toque."""
    notas = df[df.estado == "nota"]
    toques, atual = [], None
    for _, r in notas.iterrows():
        if atual is None or r.nota != atual["nota"] or r.t - atual["fim"] > pausa_s:
            atual = {"nota": r.nota, "inicio": r.t, "fim": r.t, "linhas": []}
            toques.append(atual)
        atual["fim"] = r.t
        atual["linhas"].append(r)
    linhas = []
    for k in toques:
        g = pd.DataFrame(k["linhas"])
        if len(g) < 3:
            continue
        linhas.append({"inicio_s": k["inicio"], "duracao_s": k["fim"] - k["inicio"], "nota": k["nota"], "blocos": len(g),
                       "f0_mediana_hz": g.f0_estavel_hz.median(), "cents_mediana": g.cents.median(),
                       "cents_desvio": g.cents.std(), "afinado_%": 100 * (g.classe == "afinado").mean(),
                       "metodo": g.metodo.mode()[0]})
    return pd.DataFrame(linhas)


CORDAS = ["E2", "A2", "D3", "G3", "B3", "E4"]


def batidas(df, subida_db=10, intervalo_min=1.2):
    """Separa a sessão em batidas pela subida de energia e mede, em cada uma, o que o usuário vê.

    Início = primeiro bloco cuja energia sobe mais de `subida_db` em relação aos 5 blocos anteriores (é o primeiro
    bloco em que o servidor já recebeu o som da batida). Referência = mediana da leitura entre 0,8 e 2,0 s.
    Tempo até a leitura estável = do início até 3 blocos seguidos na nota certa e a até 5 cents da referência.
    """
    rms = df.rms_db.values
    ini = []
    for i in range(5, len(df)):
        if rms[i] - rms[i - 5:i].min() > subida_db and (not ini or df.t.iloc[i] - df.t.iloc[ini[-1]] > intervalo_min):
            ini.append(i)
    linhas = []
    for k, i0 in enumerate(ini):
        t0 = df.t.iloc[i0]
        fim = df.t.iloc[ini[k + 1]] if k + 1 < len(ini) else df.t.iloc[-1] + 1
        g = df[(df.t >= t0) & (df.t < fim)].copy()
        g["ta"] = g.t - t0
        notas = g[g.estado == "nota"]
        est = notas[(notas.ta >= 0.8) & (notas.ta <= 2.0)]
        if est.empty or est.nota.mode()[0] not in CORDAS:
            continue
        corda = est.nota.mode()[0]
        certa = notas[notas.nota == corda]
        ref = certa[(certa.ta >= 0.8) & (certa.ta <= 2.0)].cents.median()
        ok = ((g.estado == "nota") & (g.nota == corda) & ((g.cents - ref).abs() <= 5)).values
        t_est = np.nan
        for j in range(len(ok) - 2):
            if ok[j] and ok[j + 1] and ok[j + 2]:
                t_est = g.ta.iloc[j]
                break
        oitava = corda[:-1] + str(int(corda[-1]) + 1)
        ataque = notas[notas.ta < 0.8]
        inicio = certa[certa.ta < 0.4]
        linhas.append({"inicio_s": t0, "corda": corda, "cents_estavel": ref,
                       "dp_estavel_cents": certa[(certa.ta >= 0.8) & (certa.ta <= 2.0)].cents.std(),
                       "primeira_nota_ms": 1000 * notas.ta.iloc[0] if len(notas) else np.nan,
                       "leitura_estavel_ms": 1000 * t_est,
                       "oitava_no_ataque_%": 100 * (ataque.nota == oitava).mean() if len(ataque) else np.nan,
                       "subida_inicial_cents": inicio.cents.median() - ref if len(inicio) else np.nan})
    return pd.DataFrame(linhas)


def graficos(df, toques, saida, titulo):
    """Figura da sessão: f0 e desvio em cents ao longo do tempo, latência medida e resumo de cada nota."""
    n = df[df.estado == "nota"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.2))
    ax = axs[0, 0]
    ax.semilogy(n.t, n.f0_estavel_hz, ".", ms=3, color="#444")
    for _, r in toques.iterrows():
        ax.annotate(r.nota, (r.inicio_s, r.f0_mediana_hz), xytext=(0, 6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("f0 (Hz)")
    ax.set_title("Frequência fundamental estimada")

    ax = axs[0, 1]
    ax.axhspan(-5, 5, color=COR["afinado"], alpha=0.1)
    for classe, cor in COR.items():
        g = n[n.classe == classe]
        ax.plot(g.t, g.cents.clip(-50, 50), ".", ms=3, color=cor, label=classe)
    ax.set_ylim(-52, 52)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Desvio (cents)")
    ax.set_title("Desvio em relação à nota mais próxima")
    ax.legend(fontsize=8, loc="upper right")

    ax = axs[1, 0]
    rtt = df.rtt_ms.dropna()
    proc = df.t_proc_ms.dropna()
    bins = np.linspace(0, max(rtt.quantile(0.99), proc.quantile(0.99)) * 1.1 + 1e-6, 40)
    ax.hist(rtt, bins=bins, color="#1f77b4", alpha=0.7, label=f"ida e volta (mediana {rtt.median():.1f} ms)")
    ax.hist(proc, bins=bins, color="#ff7f0e", alpha=0.7, label=f"processamento (mediana {proc.median():.1f} ms)")
    ax.set_xlabel("Tempo (ms)")
    ax.set_ylabel("Blocos")
    ax.set_title(f"Latência medida (total estimado ≈ {rtt.median() + HOP_MS + MEIA_JANELA_MS:.0f} ms com bloco e janela)")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    if len(toques):
        y = np.arange(len(toques))
        cores = [COR["afinado"] if abs(c) <= 5 else COR["baixo"] if c < 0 else COR["alto"] for c in toques.cents_mediana]
        ax.barh(y, toques.cents_mediana, xerr=toques.cents_desvio.fillna(0), color=cores, alpha=0.85, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r.nota} ({r.inicio_s:.0f} s)" for _, r in toques.iterrows()], fontsize=8)
        ax.invert_yaxis()
        ax.axvspan(-5, 5, color=COR["afinado"], alpha=0.1)
        ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Desvio mediano ± desvio-padrão (cents)")
    ax.set_title("Resumo de cada nota tocada")
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(saida)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", help="CSV da sessão (padrão: o mais recente da pasta Downloads)")
    a = p.parse_args()
    caminho = Path(a.csv) if a.csv else csv_mais_recente()
    df = ler(caminho)
    pasta = PASTA_SESSOES / f"sessao_{df.hora.iloc[0]:%Y-%m-%d_%H-%M-%S}"
    pasta.mkdir(parents=True, exist_ok=True)
    shutil.copy(caminho, pasta / "registro.csv")
    toques = separar_toques(df)
    toques.to_csv(pasta / "toques.csv", index=False, sep=";", decimal=",", float_format="%.3f")
    graficos(df, toques, pasta / "sessao.png",
             f"Sessão ao vivo — {df.hora.iloc[0]:%d/%m/%Y %H:%M} ({df.t.iloc[-1]:.0f} s, {len(df)} medidas)")
    estados = df.estado.value_counts(normalize=True).mul(100)
    print(f"CSV: {caminho}")
    print(f"duração {df.t.iloc[-1]:.1f} s | {len(df)} medidas | " + " | ".join(f"{k} {v:.0f}%" for k, v in estados.items()))
    print(f"ida e volta: mediana {df.rtt_ms.median():.1f} ms, p95 {df.rtt_ms.quantile(0.95):.1f} ms | "
          f"processamento: mediana {df.t_proc_ms.median():.2f} ms, p95 {df.t_proc_ms.quantile(0.95):.2f} ms")
    if len(toques):
        print("\n" + toques.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    bat = batidas(df)
    if len(bat):
        bat.to_csv(pasta / "batidas.csv", index=False, sep=";", decimal=",", float_format="%.3f")
        res = bat.groupby("corda").agg(batidas=("corda", "size"), cents=("cents_estavel", "median"),
                                       dp_estavel=("dp_estavel_cents", "median"), primeira_nota_ms=("primeira_nota_ms", "median"),
                                       leitura_estavel_ms=("leitura_estavel_ms", "median"), oitava_ataque=("oitava_no_ataque_%", "mean"),
                                       subida_inicial=("subida_inicial_cents", "median")).reindex(CORDAS).dropna(how="all")
        res.reset_index().to_csv(pasta / "batidas_resumo.csv", index=False, sep=";", decimal=",", float_format="%.2f")
        print("\npor batida (resumo por corda):\n" + res.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"\ngráficos e tabelas em: {pasta}")
