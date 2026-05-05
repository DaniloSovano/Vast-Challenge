import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns

def gerar_relatorio_vast():
    with open('MC1_final_00.json', 'r') as f:
        data = json.load(f)

    rows = []
    for round_item in data['rounds']:
        hour = round_item.get('hour')
        env = round_item.get('environment_context', {})
        mkt = env.get('market_snapshot', {})
        
        for comm in round_item.get('communications', []):
            rows.append({
                'round_hour': hour,
                'stock_price': mkt.get('stock_price'),
                'sentiment': mkt.get('sentiment'),
                'message_id': comm.get('message_id'),
                'agent_id': comm.get('agent_id'),
                'agent_role': comm.get('agent_role'),
                'channel': comm.get('channel'),
                'content': comm.get('content'),
                'timestamp': comm.get('timestamp')
            })

    df = pd.DataFrame(rows)
    df['stock_numeric'] = df['stock_price'].str.replace('$', '').astype(float)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['content_len'] = df['content'].str.len()

    print("--- 1 & 2. IDENTIFICAÇÃO E ESTRUTURA ---")
    print(f"Total de registros: {len(df)}")
    print(f"Colunas identificadas: {df.columns.tolist()}")
    print(df.dtypes)
    print("-" * 30)

    print("--- 3. QUALIDADE DOS DADOS ---")
    missing = pd.concat([df.isnull().sum(), (df.isnull().sum()/len(df))*100], axis=1, keys=['Nulos', '%'])
    print(missing)
    print(f"Registros duplicados (ID): {df.duplicated(subset=['message_id']).sum()}")
    print("-" * 30)

    print("--- 4. ESTATÍSTICA DESCRITIVA (STOCK PRICE) ---")
    stats = df['stock_numeric'].describe()
    stats['variancia'] = df['stock_numeric'].var()
    stats['amplitude'] = stats['max'] - stats['min']
    print(stats)
    print("-" * 30)

    print("--- 5. VARIÁVEIS CATEGÓRICAS (AGENT_ID) ---")
    agent_freq = pd.concat([df['agent_id'].value_counts(), df['agent_id'].value_counts(normalize=True)*100], axis=1, keys=['Abs', 'Rel %'])
    print(agent_freq)
    print("-" * 30)

    print("--- 6. VARIÁVEIS TEMPORAIS ---")
    print(f"Início da base: {df['timestamp'].min()}")
    print(f"Fim da base: {df['timestamp'].max()}")
    print("-" * 30)

    plt.figure(figsize=(10, 5))
    df.groupby('round_hour')['stock_numeric'].mean().plot(marker='o', color='blue')
    plt.title('Série Temporal: Média do Preço da Ação por Round')
    plt.grid(True)
    plt.savefig('tendencia_stock.png')

    plt.figure(figsize=(10, 5))
    df['agent_id'].value_counts().plot(kind='bar', color='green')
    plt.title('Frequência de Mensagens por Agente')
    plt.savefig('freq_agentes.png')

    plt.figure(figsize=(10, 5))
    sns.boxplot(x=df['stock_numeric'], color='red')
    plt.title('Análise de Outliers: Preço da Ação')
    plt.savefig('boxplot_stock.png')

    plt.figure(figsize=(10, 5))
    df['content_len'].hist(bins=30, color='purple')
    plt.title('Distribuição do Tamanho das Mensagens (Texto)')
    plt.savefig('hist_mensagens.png')

    print("--- 9. RELAÇÕES ENTRE VARIÁVEIS ---")
    print("Correlação (Preço vs Tamanho do Texto):")
    print(df[['stock_numeric', 'content_len']].corr())

if __name__ == "__main__":
    gerar_relatorio_vast()