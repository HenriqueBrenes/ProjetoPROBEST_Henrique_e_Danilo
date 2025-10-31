import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import scipy.stats as st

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

def mle_gamma_gamma(data):
    data = data[data > 0]
    logy = np.log(data)
    m, v = np.mean(logy), np.var(logy)
    a = 1.0 / (np.exp(v) - 1)
    b = a
    c = np.mean(data)/b
    return {'alpha1': a, 'alpha2': b, 'theta': c}


def mle_normal(data):
    mu = np.mean(data)
    sigma2 = np.var(data, ddof=1)
    return {'mu': mu, 'sigma2': sigma2}

def mle_beta_binomial(loss_percent):
    p = np.clip(loss_percent/100, 0, 1)
    x = (p * PSEUDO_M).astype(int)
    n = PSEUDO_M
    mean_p = np.mean(p)
    var_p = np.var(p)
    common = mean_p*(1-mean_p)/var_p - 1
    alpha = mean_p * common
    beta = (1-mean_p) * common
    return {'alpha': alpha, 'beta': beta, 'n': n}

models = {}
for col in ['download_throughput_bps','upload_throughput_bps']:
    models[col] = mle_gamma_gamma(df[col])
for col in ['rtt_download_sec','rtt_upload_sec']:
    models[col] = mle_normal(df[col])
models['packet_loss_percent'] = mle_beta_binomial(df['packet_loss_percent'])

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

def bayes_gamma_gamma(data, alpha0=2, beta0=1, k0=2, theta0=1):
    # Modelo Gama-Gama: prior e posterior conjugadas
    n = len(data)
    xbar = np.mean(data)

    # Atualização dos parâmetros (usando forma padrão Gama-Gama conjugada)
    alphaN = alpha0 + n * k0
    betaN = beta0 + np.sum(data) / theta0
    kN = k0 + n
    thetaN = (theta0 * np.sum(data)) / (theta0 * np.sum(data) + k0 * beta0)

    return {'alphaN': alphaN, 'betaN': betaN, 'kN': kN, 'thetaN': thetaN}

# Executa inferência para todas as métricas
bayes_results = {}
for col in ['rtt_download_sec', 'rtt_upload_sec']:
    bayes_results[col] = bayes_normal(df[col])

bayes_results['packet_loss_percent'] = bayes_beta_binomial(df['packet_loss_percent'])

# Modelo Bayesiano para throughput (download e upload)
for col in ['download_throughput_bps', 'upload_throughput_bps']:
    bayes_results[col] = bayes_gamma_gamma(df[col])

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
    alphaN = post['alphaN']
    thetaN = post['thetaN']
    if alphaN > 2:
        pred_mean = alphaN * thetaN
        pred_var = alphaN * thetaN**2
    elif alphaN > 1:
        pred_mean = alphaN * thetaN
        pred_var = np.nan  # Variância infinita se alphaN <=2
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

    elif 'throughput' in col:  # Modelo Gama-Gama (approx Gamma)
        a = models[col]['alpha1']
        b = models[col]['alpha2']
        c = models[col]['theta']
        # Aproximação pela PDF Gamma composta
        pdf = st.gamma.pdf(x, a, scale=c)
        plt.plot(x, pdf, 'r-', lw=2, label=f'Gamma-Gamma MLE (a={a:.2f}, c={c:.2f})')

    elif 'packet_loss' in col:  # Modelo Beta-Binomial
        alpha = models[col]['alpha']
        beta = models[col]['beta']
        n = models[col]['n']
        # PMF discreta (converte percent para k/n)
        k = np.arange(0, n+1)
        pmf = st.betabinom.pmf(k, n, alpha, beta)
        k_percent = 100 * k / n
        plt.plot(k_percent, pmf, 'r-', lw=2, label=f'Beta-Binomial MLE (α={alpha:.2f}, β={beta:.2f})')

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
        st.probplot(data, dist=st.gamma, sparams=(a, 0, c), plot=plt)
    elif 'packet_loss' in col:
        # QQ plot para Beta-Binomial é aproximado via Beta
        p = data / 100
        st.probplot(p, dist=st.beta, sparams=(alpha, beta), plot=plt)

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
