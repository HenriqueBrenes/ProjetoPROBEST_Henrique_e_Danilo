import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import scipy.stats as st
from scipy.special import digamma
from scipy.optimize import root_scalar

# ==============================================
# CONFIGURAÇÃO GERAL
# ==============================================
DATA_FILE = 'ndt_tests_corrigido.csv'
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

# ==============================================
# LEITURA E PRÉ-PROCESSAMENTO
# ==============================================
df = pd.read_csv(DATA_FILE)
df['timestamp'] = pd.to_datetime(df.iloc[:, 0], errors='coerce')

cols = ['download_throughput_bps','upload_throughput_bps',
        'rtt_download_sec','rtt_upload_sec','packet_loss_percent',
        'client','server']
df = df[cols].dropna()

# ==============================================
# ESTATÍSTICAS DESCRITIVAS POR CLIENTE E SERVIDOR
# ==============================================
def descriptive_stats_grouped(df, group_cols, data_cols):
    stats_list = []

    # Agrupa pelos campos indicados (client ou server)
    for group_values, group_df in df.groupby(group_cols):
        for col in data_cols:
            desc = {
                'Mean': np.mean(group_df[col]),
                'Median': np.median(group_df[col]),
                'Variance': np.var(group_df[col], ddof=1),
                'StdDev': np.std(group_df[col], ddof=1),
                'Q90': np.quantile(group_df[col], 0.9),
                'Q99': np.quantile(group_df[col], 0.99)
            }
            # Cria índice composto: (cliente/servidor, variável)
            idx = group_values if isinstance(group_values, tuple) else (group_values,)
            idx += (col,)
            stats_list.append((idx, desc))

    # Converte lista em DataFrame multi-índice
    index = pd.MultiIndex.from_tuples([x[0] for x in stats_list],
                                      names=list(group_cols) + ['Variable'])
    stats_df = pd.DataFrame([x[1] for x in stats_list], index=index)
    return stats_df.round(3)

data_cols = ['download_throughput_bps','upload_throughput_bps',
             'rtt_download_sec','rtt_upload_sec','packet_loss_percent']

# Estatísticas por cliente
stats_by_client = descriptive_stats_grouped(df, ['client'], data_cols)


# Estatísticas por servidor
stats_by_server = descriptive_stats_grouped(df, ['server'], data_cols)

# ==============================================
# SELEÇÃO DE CLIENTES DISTINTOS
# ==============================================
client_means = df.groupby('client')['download_throughput_bps'].mean().sort_values()
client_low = client_means.index[0]
client_high = client_means.index[-1]

print(f"Clientes selecionados: {client_low} (baixo throughput) e {client_high} (alto throughput)")
# ==============================================
# ANÁLISE EXPLORATÓRIA DOS DOIS CLIENTES SELECIONADOS
# ==============================================
print("\nGerando análise exploratória para os clientes selecionados...")

# Filtra apenas os dois clientes de interesse
df_clients = df[df['client'].isin([client_low, client_high])]

# Diretório para os gráficos dos clientes
EXPLORATORY_DIR = OUTPUT_DIR / "exploratoria_clientes"
EXPLORATORY_DIR.mkdir(exist_ok=True)

# Histogramas por variável
for col in ['download_throughput_bps', 'upload_throughput_bps', 
            'rtt_download_sec', 'rtt_upload_sec', 'packet_loss_percent']:
    
    plt.figure(figsize=(8, 4))
    sns.histplot(
        data=df_clients,
        x=col,
        hue='client',
        bins=40,
        stat='density',
        multiple='dodge',  # evita warnings de legend
        alpha=0.6
    )
    plt.title(f"Histograma - {col}")
    plt.xlabel(col)
    plt.ylabel("Densidade")
    plt.legend(title='Cliente')
    plt.tight_layout()
    plt.savefig(EXPLORATORY_DIR / f"hist_{col}.png")
    plt.close()

# Boxplots comparando os dois clientes
for col in ['download_throughput_bps', 'upload_throughput_bps', 
            'rtt_download_sec', 'rtt_upload_sec', 'packet_loss_percent']:
    
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df_clients, x='client', y=col)
    plt.title(f"Boxplot - {col} por cliente")
    plt.xlabel("Cliente")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(EXPLORATORY_DIR / f"boxplot_{col}.png")
    plt.close()

# Scatter plot (relação entre Download e Upload)
plt.figure(figsize=(6, 5))
sns.scatterplot(
    data=df_clients,
    x='download_throughput_bps',
    y='upload_throughput_bps',
    hue='client',
    alpha=0.7
)
plt.title("Relação Download vs Upload - Clientes Selecionados")
plt.xlabel("Download Throughput (bps)")
plt.ylabel("Upload Throughput (bps)")
plt.legend(title='Cliente')
plt.tight_layout()
plt.savefig(EXPLORATORY_DIR / "scatter_download_vs_upload.png")
plt.close()

print(f"Gráficos exploratórios salvos em: {EXPLORATORY_DIR.resolve()}")

# ==============================================
# MODELOS MLE
# ==============================================
PSEUDO_M = 100

def mle_gamma(data):
    data = data[data > 0]
    n = len(data)

    ybar = np.mean(data)
    logybar = np.mean(np.log(data))

    # equação do MLE para k
    def score_eq(k):
        return np.log(k) - digamma(k) - (np.log(ybar) - logybar)

    # resolver numericamente
    sol = root_scalar(score_eq, bracket=[1e-6, 1e3], method='bisect')
    k_hat = sol.root

    beta_hat = k_hat / ybar

    return {
        'k_MLE': k_hat,
        'beta_MLE': beta_hat
    }

def mle_normal(data):
    mu = np.mean(data)
    sigma2 = np.var(data, ddof=0)
    return {'mu': mu, 'sigma2': sigma2}

def mle_binomial(loss_percent, n_packets=1000):
    p = np.clip(loss_percent / 100, 0, 1)
    x = np.round(p * n_packets)
    x_tot = np.sum(x)
    n_tot = len(p) * n_packets

    p_hat = x_tot / n_tot
    return {'p_MLE': p_hat}

models = {}
for col in ['download_throughput_bps','upload_throughput_bps']:
    models[col] = mle_gamma(df[col])
for col in ['rtt_download_sec','rtt_upload_sec']:
    models[col] = mle_normal(df[col])
models['packet_loss_percent'] = mle_binomial(df['packet_loss_percent'])

# Organizando MLE em DataFrame
mle_df = pd.DataFrame(models).T.round(3)

# ==============================================
# INFERÊNCIA BAYESIANA (PRIORS CONJUGADAS)
# ==============================================
def bayes_normal(data, mu0=0, k0=0.01, alpha0=2, beta0=1):
    n = len(data)
    ybar = np.mean(data)
    kN = k0 + n
    muN = (k0*mu0 + n*ybar)/kN
    alphaN = alpha0 + n/2
    betaN = beta0 + 0.5*np.sum((data-ybar)**2) + (k0*n*(ybar-mu0)**2)/(2*kN)
    return {'muN': muN, 'kN': kN, 'alphaN': alphaN, 'betaN': betaN}

def bayes_beta_binomial(data):
    p = np.clip(data/100,0,1)
    x = (p*PSEUDO_M).astype(int)
    n = PSEUDO_M
    alpha0, beta0 = 1, 1
    alphaN = alpha0 + np.sum(x)
    betaN = beta0 + np.sum(n - x)
    return {'alphaN': alphaN, 'betaN': betaN}

def bayes_gamma(data, k_fixed, a0=1, b0=1):
    data = data[data > 0]
    n = len(data)

    an = a0 + n * k_fixed
    bn = b0 + np.sum(data)

    return {'an': an, 'bn': bn}

# Executa inferência para todas as métricas
bayes_results = {}
for col in ['rtt_download_sec', 'rtt_upload_sec']:
    bayes_results[col] = bayes_normal(df[col])

bayes_results['packet_loss_percent'] = bayes_beta_binomial(df['packet_loss_percent'])

# Modelo Bayesiano para throughput (download e upload)
for col in ['download_throughput_bps', 'upload_throughput_bps']:
    k_hat = models[col]['k_MLE']
    bayes_results[col] = bayes_gamma(df[col], k_hat)

bayes_df = pd.DataFrame(bayes_results).T.round(3)

# ==============================================
# SELEÇÃO DE CLIENTES DISTINTOS
# ==============================================
client_means = df.groupby('client')['download_throughput_bps'].mean().sort_values()
client_low = client_means.index[0]
client_high = client_means.index[-1]

print(f"Clientes selecionados: {client_low} (baixo throughput) e {client_high} (alto throughput)")

# ==============================================
# DIVISÃO TRAIN / TEST (70% / 30%)
# ==============================================
df_train = df.sample(frac=0.7, random_state=42)
df_test = df.drop(df_train.index)

print(f"Tamanho treino: {len(df_train)}, teste: {len(df_test)}")

# ==============================================
# PREDIÇÃO (POSTERIOR PREDICTIVE) CORRIGIDA
# ==============================================
predictive_stats = {}

# ---------- THROUGHOUT (Gamma-Gamma) ----------
for col in ['download_throughput_bps', 'upload_throughput_bps']:
    post = bayes_results[col]
    
    # Média e variância preditiva aproximadas (Gamma-Gamma)
    # Usando média e variância da Gamma marginal
    an = post['an']
    bn = post['bn']
    k = models[col]['k_MLE']

    if an > 2:
        pred_mean = k * bn / (an - 1)
        pred_var = k * (k + an - 1) * bn**2 / ((an - 1)**2 * (an - 2))
    elif an > 1:
        pred_mean = k * bn / (an - 1)
        pred_var = np.nan
    else:
        pred_mean = np.nan
        pred_var = np.nan

    test_mean = np.mean(df_test[col])
    test_var = np.var(df_test[col], ddof=1)

    predictive_stats[col] = {
        'E[Rnovo|r]': pred_mean,
        'Var[Rnovo|r]': pred_var,
        'Mean_real_teste': test_mean,
        'Var_real_teste': test_var
    }

# ---------- RTT (Normal-Normal) ----------
for col in ['rtt_download_sec', 'rtt_upload_sec']:
    post = bayes_results[col]
    muN = post['muN']
    alphaN = post['alphaN']
    betaN = post['betaN']

    # Média e variância preditiva da Normal-Normal
    pred_mean = muN
    pred_var = betaN / (alphaN - 1)  # Esperança da variância posterior

    test_mean = np.mean(df_test[col])
    test_var = np.var(df_test[col], ddof=1)

    predictive_stats[col] = {
        'E[Rnovo|r]': pred_mean,
        'Var[Rnovo|r]': pred_var,
        'Mean_real_teste': test_mean,
        'Var_real_teste': test_var
    }

# ---------- PACKET LOSS (Beta-Binomial) ----------
col = 'packet_loss_percent'
post = bayes_results[col]
alphaN = post['alphaN']
betaN = post['betaN']

# Posterior preditiva para a proporção de perda (%)
pred_mean = 100 * (alphaN / (alphaN + betaN))
pred_var = 100**2 * (alphaN * betaN) / ((alphaN + betaN)**2 * (alphaN + betaN + 1))

test_mean = np.mean(df_test[col])
test_var = np.var(df_test[col], ddof=1)

predictive_stats[col] = {
    'E[Rnovo|r]': pred_mean,
    'Var[Rnovo|r]': pred_var,
    'Mean_real_teste': test_mean,
    'Var_real_teste': test_var
}

# ---------- DataFrame Final ----------
predictive_df = pd.DataFrame(predictive_stats).T.round(3)

print("Posterior predictive calculada com sucesso.")
print(predictive_df)

# ==============================================
# DIAGNÓSTICOS E GRÁFICOS (AVALIAÇÃO DE AJUSTE)
# ==============================================
for col in ['download_throughput_bps','upload_throughput_bps',
            'rtt_download_sec','rtt_upload_sec','packet_loss_percent']:

    data = df[col].dropna().values

    plt.figure(figsize=(10,4))

    # -------------------------------
    # Histograma + densidade/PMF teórica
    # -------------------------------
    sns.histplot(data, bins=50, stat='density', color='lightblue', label='Dados', kde=False)

    x = np.linspace(min(data), max(data), 500)

    if 'rtt' in col:  # Modelo Normal
        mu = models[col]['mu']
        sigma = np.sqrt(models[col]['sigma2'])
        pdf = st.norm.pdf(x, mu, sigma)
        plt.plot(x, pdf, 'r-', lw=2, label=f'Normal MLE (μ={mu:.3f}, σ={sigma:.3f})')

    elif 'throughput' in col:
        k = models[col]['k_MLE']
        beta = models[col]['beta_MLE']
        scale = 1 / beta

        pdf = st.gamma.pdf(x, a=k, scale=scale)
        plt.plot(x, pdf, 'r-', lw=2,
             label=f'Gamma MLE (k={k:.2f}, β={beta:.4f})')
    
    elif 'packet_loss' in col:
        p = models[col]['p_MLE']
        n = 1000

        k = np.arange(0, n+1)
        pmf = st.binom.pmf(k, n, p)
        k_percent = 100 * k / n

        plt.plot(k_percent, pmf, 'r-', lw=2,
             label=f'Binomial MLE (p={p:.4f})')

    plt.title(f"Avaliação do Ajuste - {col}")
    plt.xlabel(col)
    plt.ylabel("Densidade / Probabilidade")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"ajuste_hist_{col}.png")
    plt.close()

    # -------------------------------
    # QQ Plot
    # -------------------------------
    plt.figure(figsize=(5,5))
    if 'rtt' in col:
        st.probplot(data, dist=st.norm, sparams=(mu, sigma), plot=plt)
    elif 'throughput' in col:
        st.probplot(
            data,
            dist=st.gamma,
            sparams=(k, 0, scale),
            plot=plt
        )
    elif 'packet_loss' in col:
        plt.text(0.1, 0.5, 'QQ-plot não aplicável\npara Binomial',
             transform=plt.gca().transAxes)

    plt.title(f"QQ Plot - {col}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"qqplot_{col}.png")
    plt.close()

print(f"\nResultados e gráficos salvos em: {OUTPUT_DIR.resolve()}")

OUTPUT_FILE = OUTPUT_DIR / "estatisticas_relatorio.txt"

with open(OUTPUT_FILE, 'w') as f:

    # ==============================================
    # Estatísticas descritivas por cliente
    # ==============================================
    f.write("=== Estatísticas Descritivas por Cliente ===\n\n")
    stats_by_client = descriptive_stats_grouped(df, ['client'], data_cols)
    f.write(stats_by_client.to_string())
    f.write("\n\n")

    # ==============================================
    # Estatísticas descritivas por servidor
    # ==============================================
    f.write("=== Estatísticas Descritivas por Servidor ===\n\n")
    stats_by_server = descriptive_stats_grouped(df, ['server'], data_cols)
    f.write(stats_by_server.to_string())
    f.write("\n\n")

    # ==============================================
    # MLE Estimates
    # ==============================================
    f.write("=== MLE Estimates ===\n\n")
    mle_df = pd.DataFrame(models).T.round(3)
    f.write(mle_df.to_string())
    f.write("\n\n")

    # ==============================================
    # Bayesian Posteriors
    # ==============================================
    f.write("=== Bayesian Posteriors ===\n\n")
    bayes_df = pd.DataFrame(bayes_results).T.round(3)
    f.write(bayes_df.to_string())
    f.write("\n")

    # ==============================================
    # Posterior Predictive
    # ==============================================

    f.write("\n\n=== Posterior Predictive Comparison (Todas as Variáveis) ===\n\n")
    f.write(predictive_df.to_string())
    f.write("\n")


print(f"Resultados completos salvos em {OUTPUT_FILE.resolve()}")

# ==============================================
# SEÇÃO 6 — TESTES DE HIPÓTESE (LRT)
# ==============================================

from scipy.stats import chi2

ALPHA = 0.05

# ----------------------------------------------
# Seleção dos dois clientes (já definidos antes)
# ----------------------------------------------
client_A = client_high
client_B = client_low

df_A = df[df['client'] == client_A]
df_B = df[df['client'] == client_B]

print(f"\nTeste LRT entre clientes: {client_A} (A) vs {client_B} (B)")

# ==============================================
# 6.1 LRT — MODELO GAMA–GAMA (THROUGHPUT)
# ==============================================
def lrt_gamma_gamma(data_A, data_B, k):
    yA = data_A[data_A > 0]
    yB = data_B[data_B > 0]

    nA = len(yA)
    nB = len(yB)

    ybarA = np.mean(yA)
    ybarB = np.mean(yB)
    ybar = (nA * ybarA + nB * ybarB) / (nA + nB)

    # Estatística do teste (forma fechada do enunciado)
    W = 2 * k * (
        nA * np.log(ybar / ybarA) +
        nB * np.log(ybar / ybarB)
    )

    chi2_crit = chi2.ppf(1 - ALPHA, df=1)
    reject = W > chi2_crit

    return {
        'nA': nA,
        'nB': nB,
        'Ybar_A': ybarA,
        'Ybar_B': ybarB,
        'Ybar_pooled': ybar,
        'k_MLE': k,
        'W_obs': W,
        'Chi2_crit': chi2_crit,
        'Reject_H0': reject
    }

# Executa teste para download throughput
k_download = models['download_throughput_bps']['k_MLE']
lrt_download = lrt_gamma_gamma(
    df_A['download_throughput_bps'].values,
    df_B['download_throughput_bps'].values,
    k_download
)

# ==============================================
# 6.2 LRT — MODELO NORMAL–NORMAL (RTT)
# ==============================================
def lrt_normal_normal(data_A, data_B, sigma2):
    yA = np.asarray(data_A)
    yB = np.asarray(data_B)

    nA = len(yA)
    nB = len(yB)

    if nA < 2 or nB < 2:
        raise ValueError("Cada grupo precisa de pelo menos 2 observações")

    if sigma2 <= 0:
        raise ValueError("Variância sigma² deve ser positiva")

    ybarA = np.mean(yA)
    ybarB = np.mean(yB)

    W = (nA * nB / (nA + nB)) * ((ybarA - ybarB) ** 2) / sigma2

    chi2_crit = chi2.ppf(1 - ALPHA, df=1)

    return {
        'nA': nA,
        'nB': nB,
        'Ybar_A': ybarA,
        'Ybar_B': ybarB,
        'sigma2_MLE': sigma2,
        'W_obs': W,
        'Chi2_crit': chi2_crit,
        'Reject_H0': W > chi2_crit
    }


# Usa variância MLE global (conforme especificação do projeto)
sigma2_rtt = models['rtt_download_sec']['sigma2']

lrt_rtt = lrt_normal_normal(
    df_A['rtt_download_sec'].values,
    df_B['rtt_download_sec'].values,
    sigma2_rtt
)

# ==============================================
# RESULTADOS ORGANIZADOS
# ==============================================
lrt_results = {
    'Throughput_Download_Gamma_Gamma': lrt_download,
    'RTT_Download_Normal_Normal': lrt_rtt
}

lrt_df = pd.DataFrame(lrt_results).T.round(4)

print("\n=== RESULTADOS LRT — SEÇÃO 6 ===")
print(lrt_df)

# ==============================================
# SALVAR NO RELATÓRIO
# ==============================================
with open(OUTPUT_FILE, 'a') as f:
    f.write("\n\n=== TESTES DE HIPÓTESE (LRT) ===\n\n")
    f.write(f"Clientes comparados: {client_A} (A) vs {client_B} (B)\n")
    f.write(f"Nível de significância: alpha = {ALPHA}\n\n")

    f.write("=== LRT — Gamma–Gamma (Throughput Download) ===\n")
    f.write(pd.Series(lrt_download).to_string())
    f.write("\n\n")

    f.write("=== LRT — Normal–Normal (RTT Download) ===\n")
    f.write(pd.Series(lrt_rtt).to_string())
    f.write("\n")

print("\nTestes de hipótese da Seção 6 executados com sucesso.")
