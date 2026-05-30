import pandas as pd
import numpy as np
from collections import Counter

# Configurar pandas para mostrar mais colunas
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

def load_colleagues_data():
    """Carrega dados dos colegas"""
    df = pd.read_csv(r"C:\Users\danme\Desktop\SAD-Av.Parciall\SAD AT2 - Página1.csv")
    # Limpar dados
    df["Melhor Metrica"] = df["Melhor Metrica"].str.replace(",", ".").str.replace("%", "").str.strip().astype(float)
    df["Algoritmo"] = df["Algoritmo"].str.strip()
    df["Nome Dataset"] = df["Nome Dataset"].str.strip()
    return df

def analyze_colleagues_data(df):
    """Análise exploratória dos dados dos colegas"""
    print("\n" + "="*100)
    print("ANÁLISE COMPLETA DOS TRABALHOS DOS COLEGAS".center(100))
    print("="*100)
    
    print(f"\nTotal de projetos analisados: {len(df)}")
    print(f"Datasets únicos: {df['Nome Dataset'].nunique()}")
    print(f"Algoritmos únicos: {df['Algoritmo'].nunique()}")
    
    # Estatísticas de acurácia
    print("\n" + "-"*100)
    print("ESTATÍSTICAS DE ACURÁCIA".center(100))
    print("-"*100)
    print(f"Acurácia Mínima:     {df['Melhor Metrica'].min():.2f}%")
    print(f"Acurácia Máxima:     {df['Melhor Metrica'].max():.2f}%")
    print(f"Acurácia Média:      {df['Melhor Metrica'].mean():.2f}%")
    print(f"Acurácia Mediana:    {df['Melhor Metrica'].median():.2f}%")
    print(f"Desvio Padrão:       {df['Melhor Metrica'].std():.2f}%")
    print(f"Q1 (25%):            {df['Melhor Metrica'].quantile(0.25):.2f}%")
    print(f"Q3 (75%):            {df['Melhor Metrica'].quantile(0.75):.2f}%")
    
    # Distribuição por quartis
    print("\n" + "-"*100)
    print("DISTRIBUIÇÃO POR QUARTIS".center(100))
    print("-"*100)
    q1 = df['Melhor Metrica'].quantile(0.25)
    q2 = df['Melhor Metrica'].quantile(0.50)
    q3 = df['Melhor Metrica'].quantile(0.75)
    
    print(f"Excelente (≥ {q3:.2f}%): {len(df[df['Melhor Metrica'] >= q3])} projetos")
    print(f"Bom       ({q2:.2f}% - {q3:.2f}%): {len(df[(df['Melhor Metrica'] >= q2) & (df['Melhor Metrica'] < q3)])} projetos")
    print(f"Regular   ({q1:.2f}% - {q2:.2f}%): {len(df[(df['Melhor Metrica'] >= q1) & (df['Melhor Metrica'] < q2)])} projetos")
    print(f"Fraco     (< {q1:.2f}%): {len(df[df['Melhor Metrica'] < q1])} projetos")
    
    # Ranking por acurácia
    print("\n" + "="*100)
    print("TOP 10 MELHORES RESULTADOS DOS COLEGAS".center(100))
    print("="*100)
    top10 = df.nlargest(10, 'Melhor Metrica')[['Nome Dataset', 'Algoritmo', 'Melhor Metrica']]
    print(top10.to_string(index=False, float_format=lambda x: f'{x:.2f}%'))
    
    # Bottom 5
    print("\n" + "="*100)
    print("5 PIORES RESULTADOS DOS COLEGAS".center(100))
    print("="*100)
    bottom5 = df.nsmallest(5, 'Melhor Metrica')[['Nome Dataset', 'Algoritmo', 'Melhor Metrica']]
    print(bottom5.to_string(index=False, float_format=lambda x: f'{x:.2f}%'))


def analyze_algorithms(df):
    """Análise por algoritmo"""
    print("\n" + "="*100)
    print("ANÁLISE POR ALGORITMO".center(100))
    print("="*100)
    
    algo_stats = df.groupby('Algoritmo')['Melhor Metrica'].agg([
        ('Frequência', 'count'),
        ('Acurácia Média', 'mean'),
        ('Acurácia Mín', 'min'),
        ('Acurácia Máx', 'max'),
        ('Desvio Padrão', 'std')
    ]).sort_values('Acurácia Média', ascending=False)
    
    print(algo_stats.to_string(float_format=lambda x: f'{x:.2f}'))
    
    # Ranking de algoritmos
    print("\n" + "-"*100)
    print("RANKING DOS ALGORITMOS (por Acurácia Média)".center(100))
    print("-"*100)
    for i, (algo, row) in enumerate(algo_stats.iterrows(), 1):
        print(f"{i:2d}. {algo:.<25} Média: {row['Acurácia Média']:>7.2f}% | "
              f"Uso: {int(row['Frequência']):>2d}x | Min: {row['Acurácia Mín']:>6.2f}% | "
              f"Max: {row['Acurácia Máx']:>6.2f}% | σ: {row['Desvio Padrão']:>6.2f}%")
    
    return algo_stats


def analyze_datasets(df):
    """Análise por dataset"""
    print("\n" + "="*100)
    print("ANÁLISE POR DATASET".center(100))
    print("="*100)
    
    dataset_stats = df.groupby('Nome Dataset')['Melhor Metrica'].agg([
        ('Melhor Algoritmo', lambda x: df.loc[x.idxmax(), 'Algoritmo']),
        ('Melhor Acurácia', 'max'),
        ('Acurácia Média', 'mean'),
        ('Tentativas', 'count')
    ]).sort_values('Melhor Acurácia', ascending=False)
    
    print(dataset_stats.to_string(float_format=lambda x: f'{x:.2f}'))
    
    # Datasets mais desafiadores
    print("\n" + "-"*100)
    print("DATASETS MAIS DESAFIADORES (Menor Acurácia)".center(100))
    print("-"*100)
    challenging = df.nsmallest(5, 'Melhor Metrica')[['Nome Dataset', 'Algoritmo', 'Melhor Metrica']]
    for idx, row in challenging.iterrows():
        print(f"  {row['Nome Dataset']:.<40} {row['Algoritmo']:>20} {row['Melhor Metrica']:>7.2f}%")


def compare_with_student(student_algo, student_acc, student_dataset="Diagnóstico Diabetes"):
    """Compara resultado do aluno com os colegas"""
    print("\n" + "="*100)
    print("COMPARAÇÃO: VOCÊ vs COLEGAS".center(100))
    print("="*100)
    
    df = load_colleagues_data()
    
    print(f"\nSeu Melhor Resultado:")
    print(f"  Algoritmo: {student_algo}")
    print(f"  Acurácia: {student_acc:.2f}%")
    print(f"  Dataset: {student_dataset}")
    
    # Encontrar resultados do mesmo dataset
    same_dataset = df[df['Nome Dataset'].str.contains(student_dataset, case=False, na=False)]
    
    if not same_dataset.empty:
        print(f"\nResultados dos Colegas no MESMO DATASET ({student_dataset}):")
        for idx, row in same_dataset.iterrows():
            diff = student_acc - row['Melhor Metrica']
            symbol = "✓" if diff > 0 else "✗"
            print(f"  {symbol} {row['Algoritmo']:>20} {row['Melhor Metrica']:>7.2f}% (Diferença: {diff:+.2f}%)")
        
        max_colega = same_dataset['Melhor Metrica'].max()
        if student_acc > max_colega:
            print(f"\n  ✓ VOCÊ VENCEU! Sua acurácia é {student_acc - max_colega:+.2f}% melhor que o melhor colega neste dataset")
        elif student_acc == max_colega:
            print(f"\n  = EMPATE com o melhor colega")
        else:
            print(f"\n  ✗ Seu resultado é {max_colega - student_acc:.2f}% inferior ao melhor colega")
    
    # Análise geral de posicionamento
    print(f"\nSua Posição na Turma (Comparativo Geral):")
    percentile = (df['Melhor Metrica'] <= student_acc).sum() / len(df) * 100
    print(f"  Percentil: {percentile:.1f}% (você superou {percentile:.1f}% dos resultados dos colegas)")
    
    count_better = (df['Melhor Metrica'] > student_acc).sum()
    count_worse = (df['Melhor Metrica'] < student_acc).sum()
    count_equal = (df['Melhor Metrica'] == student_acc).sum()
    
    print(f"  Resultados melhores que o seu: {count_better}")
    print(f"  Resultados piores que o seu: {count_worse}")
    print(f"  Resultados iguais ao seu: {count_equal}")
    
    # Comparação com média
    media = df['Melhor Metrica'].mean()
    mediana = df['Melhor Metrica'].median()
    print(f"\n  Sua acurácia ({student_acc:.2f}%) vs Média da turma ({media:.2f}%): {student_acc - media:+.2f}%")
    print(f"  Sua acurácia ({student_acc:.2f}%) vs Mediana da turma ({mediana:.2f}%): {student_acc - mediana:+.2f}%")
    
    if student_acc >= df['Melhor Metrica'].quantile(0.75):
        print(f"\n  🏆 EXCELENTE: Você está no TOP 25% da turma!")
    elif student_acc >= media:
        print(f"\n  ✓ BOM: Você está acima da média da turma")
    else:
        print(f"\n  ⚠ Você está abaixo da média da turma")


def create_summary_table(df):
    """Cria tabela resumida dos colegas"""
    print("\n" + "="*100)
    print("TABELA RESUMIDA - TODOS OS PROJETOS DOS COLEGAS".center(100))
    print("="*100)
    
    summary = df[['Nome Dataset', 'Algoritmo', 'Melhor Metrica']].copy()
    summary = summary.sort_values('Melhor Metrica', ascending=False)
    summary.columns = ['Dataset', 'Algoritmo', 'Acurácia (%)']
    
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.2f}'))


def find_best_algorithm_per_dataset_type(df):
    """Encontra qual algoritmo é melhor para cada tipo de dataset"""
    print("\n" + "="*100)
    print("ANÁLISE: QUAL ALGORITMO FUNCIONA MELHOR EM QUAL TIPO DE DATASET?".center(100))
    print("="*100)
    
    # Extrair tipo de dataset (primeiras palavras)
    df_copy = df.copy()
    df_copy['Tipo'] = df_copy['Nome Dataset'].str.split().str[0]
    
    type_algo = df_copy.groupby('Tipo').apply(
        lambda x: x.loc[x['Melhor Metrica'].idxmax()]
    )[['Algoritmo', 'Melhor Metrica']]
    
    print("\nMelhor algoritmo por tipo de dataset:")
    for tipo, row in type_algo.iterrows():
        print(f"  {tipo:.<30} {row['Algoritmo']:>20} ({row['Melhor Metrica']:>6.2f}%)")


if __name__ == "__main__":
    print("\n" + "█"*100)
    print("ANÁLISE COMPLETA DOS TRABALHOS DOS OUTROS ALUNOS".center(100))
    print("█"*100)
    
    # Carregar dados
    df = load_colleagues_data()
    
    # Análises
    analyze_colleagues_data(df)
    algo_stats = analyze_algorithms(df)
    analyze_datasets(df)
    
    # Comparação com seu resultado
    compare_with_student("RandomFrest", 92.21, "Diagnóstico Diabetes")
    
    # Tabela resumida
    create_summary_table(df)
    
    # Análise por tipo de dataset
    find_best_algorithm_per_dataset_type(df)
    
    print("\n" + "█"*100)
    print("FIM DA ANÁLISE".center(100))
    print("█"*100)
