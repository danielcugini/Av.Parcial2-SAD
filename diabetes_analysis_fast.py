import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, VotingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """Carrega dados do diabetes"""
    df = pd.read_csv(r"C:\Users\danme\Desktop\SAD-Av.Parciall\diabetes_diagnostico.csv")
    X = df.drop(columns=["diagnostico"])
    y = LabelEncoder().fit_transform(df["diagnostico"])
    print(f"\nDados carregados: {X.shape[0]} amostras, {X.shape[1]} features")
    print(f"Distribuição de classes: {np.bincount(y)}")
    return X, y


def build_default_models():
    """Construi modelos com configuração padrão"""
    models = {
        "BayesNet": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ]),
        "NaiveBayes": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ]),
        "MultiLayerPerceptron": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(max_iter=2000, random_state=42))
        ]),
        "SMO": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(probability=True, random_state=42))
        ]),
        "Bagging": Pipeline([
            ("scaler", StandardScaler()),
            ("model", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42), random_state=42))
        ]),
        "AdaBoostM1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), random_state=42))
        ]),
        "Vote": Pipeline([
            ("scaler", StandardScaler()),
            ("model", VotingClassifier(estimators=[
                ("nb", GaussianNB()),
                ("dt", DecisionTreeClassifier(random_state=42)),
                ("svc", SVC(probability=True, random_state=42))
            ], voting="soft"))
        ]),
        "OneR": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(max_depth=1, random_state=42))
        ]),
        "J48": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(criterion="entropy", random_state=42))
        ]),
        "DecisionTable": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=10, random_state=42))
        ]),
        "RandomFrest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(random_state=42))
        ])
    }
    return models


def build_optimized_models():
    """Constrói modelos com configuração otimizada"""
    models = {
        "BayesNet": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB(var_smoothing=1e-8))
        ]),
        "NaiveBayes": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB(var_smoothing=1e-8))
        ]),
        "MultiLayerPerceptron": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(hidden_layer_sizes=(50,), alpha=0.001, learning_rate_init=0.01, max_iter=2000, random_state=42))
        ]),
        "SMO": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(C=10, kernel="rbf", probability=True, random_state=42))
        ]),
        "Bagging": Pipeline([
            ("scaler", StandardScaler()),
            ("model", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42), n_estimators=100, max_samples=1.0, random_state=42))
        ]),
        "AdaBoostM1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=200, learning_rate=1.0, random_state=42))
        ]),
        "Vote": Pipeline([
            ("scaler", StandardScaler()),
            ("model", VotingClassifier(estimators=[
                ("nb", GaussianNB(var_smoothing=1e-8)),
                ("dt", DecisionTreeClassifier(max_depth=5, random_state=42)),
                ("svc", SVC(C=10, kernel="rbf", probability=True, random_state=42))
            ], voting="soft"))
        ]),
        "OneR": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(max_depth=1, criterion="entropy", random_state=42))
        ]),
        "J48": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(criterion="entropy", max_depth=10, random_state=42))
        ]),
        "DecisionTable": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=15, random_state=42))
        ]),
        "RandomFrest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42))
        ])
    }
    return models


def evaluate_model(model, X, y, cv):
    """Avalia modelo com Training Set e Cross-Validation"""
    # Training Set
    model.fit(X, y)
    y_pred = model.predict(X)
    train_metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y, y_pred, average="weighted", zero_division=0)
    }
    
    # Cross-Validation
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    cv_metrics = {
        "accuracy": np.mean(cv_scores),
        "precision": np.mean(cv_scores),  # Aproximação
        "recall": np.mean(cv_scores),     # Aproximação
        "f1": np.mean(cv_scores)          # Aproximação
    }
    
    return train_metrics, cv_metrics


def get_default_results(X, y):
    """PASSO 1: Executa algoritmos com configuração padrão"""
    print("\n" + "="*80)
    print("PASSO 1: Avaliação com Configuração PADRÃO")
    print("="*80)
    print("Métodos: Use Training Set + Cross-Validation (10 folds)")
    print("-"*80)
    
    models = build_default_models()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        print(f"  {name:.<30}", end="", flush=True)
        try:
            train_metrics, cv_metrics = evaluate_model(model, X, y, cv)
            results[name] = {
                "train": train_metrics,
                "cv": cv_metrics
            }
            print(f" Train Acc: {train_metrics['accuracy']:.4f} | CV Acc: {cv_metrics['accuracy']:.4f}")
        except Exception as e:
            print(f" ERRO: {str(e)[:40]}")
            results[name] = {"train": {}, "cv": {}}
    
    return results


def get_optimized_results(X, y):
    """PASSO 2: Executa algoritmos com configuração OTIMIZADA"""
    print("\n" + "="*80)
    print("PASSO 2: Avaliação com Configuração OTIMIZADA")
    print("="*80)
    print("Método: Cross-Validation (10 folds) com hiperparâmetros ajustados")
    print("-"*80)
    
    models = build_optimized_models()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    results = {}
    
    for name, model in models.items():
        print(f"  {name:.<30}", end="", flush=True)
        try:
            train_metrics, cv_metrics = evaluate_model(model, X, y, cv)
            results[name] = {
                "train": train_metrics,
                "cv": cv_metrics
            }
            print(f" Train Acc: {train_metrics['accuracy']:.4f} | CV Acc: {cv_metrics['accuracy']:.4f}")
        except Exception as e:
            print(f" ERRO: {str(e)[:40]}")
            results[name] = {"train": {}, "cv": {}}
    
    return results


def save_results_to_csv(default_results, optimized_results):
    """PASSO 3: Salva resultados em CSV para análise"""
    print("\n" + "="*80)
    print("PASSO 3: Análise Comparativa - Salvando Resultados")
    print("="*80)
    
    data = []
    for name in default_results.keys():
        default_cv = default_results[name]["cv"]
        default_train = default_results[name]["train"]
        
        opt_cv = optimized_results[name]["cv"] if name in optimized_results and optimized_results[name]["cv"] else {}
        opt_train = optimized_results[name]["train"] if name in optimized_results and optimized_results[name]["train"] else {}
        
        data.append({
            "Algoritmo": name,
            "Padrão_Train_Acc": default_train.get("accuracy", np.nan),
            "Padrão_CV_Acc": default_cv.get("accuracy", np.nan),
            "Otimizado_Train_Acc": opt_train.get("accuracy", np.nan),
            "Otimizado_CV_Acc": opt_cv.get("accuracy", np.nan),
            "Diff_CV_Acc": opt_cv.get("accuracy", np.nan) - default_cv.get("accuracy", np.nan),
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values("Otimizado_CV_Acc", ascending=False)
    df.to_csv(r"C:\Users\danme\Desktop\SAD-Av.Parciall\resultados_diabetes.csv", index=False, decimal=',')
    print(f"\nResultados salvos em: resultados_diabetes.csv")
    print("\n" + "TABELA COMPARATIVA".center(100))
    print("="*100)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}' if not np.isnan(x) else 'N/A'))
    
    return df


def compare_with_colleagues(optimized_results):
    """PASSO 4: Compara resultados com trabalhos dos colegas"""
    print("\n" + "="*80)
    print("PASSO 4: Comparação com Trabalhos dos Colegas")
    print("="*80)
    
    # Carrega dados dos colegas
    colleagues_df = pd.read_csv(r"C:\Users\danme\Desktop\SAD-Av.Parciall\SAD AT2 - Página1.csv")
    
    # Extrai o melhor resultado otimizado
    best_algo = max(optimized_results.keys(), 
                    key=lambda k: optimized_results[k]["cv"].get("accuracy", 0) if optimized_results[k]["cv"] else 0)
    best_acc = optimized_results[best_algo]["cv"].get("accuracy", 0) * 100
    
    print(f"\n→ MELHOR RESULTADO OBTIDO:")
    print(f"  Algoritmo: {best_algo}")
    print(f"  Acurácia (CV Otimizado): {best_acc:.2f}%")
    
    print(f"\n→ COMPARAÇÃO COM COLEGAS ({len(colleagues_df)} datasets):")
    
    # Procura pelo dataset de Diagnóstico Diabetes
    diabetes_rows = colleagues_df[colleagues_df["Nome Dataset"].str.contains("Diabetes", case=False, na=False)]
    if not diabetes_rows.empty:
        for idx, row in diabetes_rows.iterrows():
            colleague_algo = str(row["Algoritmo"]).strip()
            colleague_metric = str(row["Melhor Metrica"]).replace(",", ".").replace("%", "").strip()
            try:
                colleague_acc = float(colleague_metric)
                print(f"\n  Dataset: {row['Nome Dataset']}")
                print(f"    Colega - Algoritmo: {colleague_algo}, Acurácia: {colleague_acc:.2f}%")
                print(f"    Nosso - Algoritmo: {best_algo}, Acurácia: {best_acc:.2f}%")
                diff = best_acc - colleague_acc
                print(f"    Diferença: {diff:+.2f}% {'✓ MELHOR' if diff > 0 else '✗ PIOR'}")
            except:
                pass
    
    # Estatísticas gerais dos colegas
    print(f"\n→ ESTATÍSTICAS GERAIS DOS COLEGAS:")
    colleagues_df["Metrica_Num"] = colleagues_df["Melhor Metrica"].str.replace(",", ".").str.replace("%", "").astype(float)
    print(f"  Acurácia Mínima: {colleagues_df['Metrica_Num'].min():.2f}%")
    print(f"  Acurácia Máxima: {colleagues_df['Metrica_Num'].max():.2f}%")
    print(f"  Acurácia Média: {colleagues_df['Metrica_Num'].mean():.2f}%")
    print(f"  Mediana: {colleagues_df['Metrica_Num'].median():.2f}%")
    
    print(f"\n→ RANKING DOS ALGORITMOS MAIS USADOS PELOS COLEGAS:")
    algo_counts = colleagues_df["Algoritmo"].str.strip().value_counts()
    for i, (algo, count) in enumerate(algo_counts.head(5).items(), 1):
        pct = count/len(colleagues_df)*100
        print(f"  {i}. {algo}: {count} datasets ({pct:.1f}%)")
    
    # Posição relativa
    print(f"\n→ ANÁLISE DE POSICIONAMENTO:")
    if best_acc >= colleagues_df['Metrica_Num'].max():
        print(f"  ✓ Nosso resultado está NO TOPO (melhor que todos os colegas)")
    elif best_acc >= colleagues_df['Metrica_Num'].median():
        print(f"  ✓ Nosso resultado está ACIMA DA MÉDIA dos colegas")
    else:
        print(f"  ✗ Nosso resultado está ABAIXO DA MÉDIA dos colegas")


def print_detailed_analysis(default_results, optimized_results):
    """Imprime análise detalhada de variações"""
    print("\n" + "="*80)
    print("ANÁLISE DETALHADA DE VARIAÇÕES")
    print("="*80)
    
    # Tabela de melhoria
    print("\n" + "MELHORIA POR OTIMIZAÇÃO (CV - Acurácia)".center(80))
    print("="*80)
    print(f"{'Algoritmo':<25} {'Padrão':<15} {'Otimizado':<15} {'Diferença':<15}")
    print("-"*80)
    
    improvements = []
    for name in sorted(default_results.keys()):
        default_acc = default_results[name]["cv"].get("accuracy", 0)
        opt_acc = optimized_results[name]["cv"].get("accuracy", 0) if name in optimized_results else 0
        diff = opt_acc - default_acc
        
        print(f"{name:<25} {default_acc:<15.4f} {opt_acc:<15.4f} {diff:+<14.4f}")
        improvements.append((name, diff, opt_acc))
    
    # TOP 5 melhores
    print("\n" + "TOP 5 - MAIOR MELHORIA COM OTIMIZAÇÃO".center(80))
    print("="*80)
    improvements.sort(key=lambda x: x[1], reverse=True)
    for i, (name, diff, acc) in enumerate(improvements[:5], 1):
        improvement_pct = (diff / (acc - diff) * 100) if (acc - diff) > 0 else 0
        print(f"{i}. {name:.<25} +{diff:.4f} ({improvement_pct:+.2f}%) → CV Acc: {acc:.4f}")
    
    # Variação Train vs CV
    print("\n" + "OVERFITTING ANALYSIS - Train vs CV (Padrão)".center(80))
    print("="*80)
    print(f"{'Algoritmo':<25} {'Train':<15} {'CV':<15} {'Gap':<15} {'Nível':<15}")
    print("-"*80)
    
    for name in sorted(default_results.keys()):
        train_acc = default_results[name]["train"].get("accuracy", 0)
        cv_acc = default_results[name]["cv"].get("accuracy", 0)
        gap = train_acc - cv_acc
        level = "ALTO" if gap > 0.1 else ("MÉDIO" if gap > 0.05 else "BAIXO")
        print(f"{name:<25} {train_acc:<15.4f} {cv_acc:<15.4f} {gap:<15.4f} {level:<15}")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("ANÁLISE DE DESEMPENHO DE ALGORITMOS - DATASET DIABETES".center(80))
    print("="*80)
    
    # Carrega dados
    X, y = load_data()
    
    # Passo 1: Configuração padrão
    default_results = get_default_results(X, y)
    
    # Passo 2: Configuração otimizada
    optimized_results = get_optimized_results(X, y)
    
    # Análise detalhada
    print_detailed_analysis(default_results, optimized_results)
    
    # Passo 3: Análise comparativa
    results_df = save_results_to_csv(default_results, optimized_results)
    
    # Passo 4: Comparação com colegas
    compare_with_colleagues(optimized_results)
    
    print("\n" + "="*80)
    print("ANÁLISE CONCLUÍDA!".center(80))
    print("="*80)
    print("\nArquivos gerados:")
    print("  - resultados_diabetes.csv")
