import os
import time
import json
import warnings
from typing import List, Tuple, Set, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")

CONSUMPTION_PATH = r"./TNNS/consumption_user.csv"
OUT_DIR = "./results_tnns_final"

# Coloane TNNS (din dicționarul FAO/GIFT)
SUBJECT_COL = "SUBJECT"
DAY_COL = "SURVEY_DAY"
ITEM_COL = "INGREDIENT_ENG"

# Filtrare inițială (control dimensionalitate)
MIN_ITEM_SUPPORT_FILTER = 0.01     # păstrează item-uri care apar în >=1% din baskets
MAX_ITEMS = 300                   # cap item-uri păstrate (cele mai frecvente)

# Parametri mining (recomandați pentru raport, echilibru interpretabilitate/complexitate)
MIN_SUPPORT = 0.02                # 2% support -> stabile, evită explosion
MIN_CONFIDENCE = 0.50             # reguli relativ solide
MIN_LIFT_REPORT = 1.20            # evită reguli aproape independente
MAX_LEN_ITEMSETS = 3              # itemsets până la 3 (usor de interpretat)

# Raport: structură mai clară
REPORT_MAX_ANTECEDENT_LEN = 2     # antecedent max 2
REPORT_CONSEQUENT_LEN = 1         # consequent de 1 (cel mai interpretabil)

# Soluția A: stop-items (manual) + detectare automată de echivalențe
BASE_STOP_ITEMS = {"Fennel, seed", "Wheat, raw"}  # poți lăsa, scriptul detectează și singur

AUTO_DETECT_EQUIVALENCES = True
EQ_DETECT_MIN_SUPPORT = 0.01
EQ_DETECT_MIN_CONF = 0.999
EQ_DETECT_MIN_LIFT = 10.0
EQ_DETECT_MAX_PAIRS = 8           # câte perechi maxime adăugăm la stop-items

# Vizualizări
TOP_N_BAR = 10
TOP_N_SCATTER = 300
TOP_N_NETWORK = 30


# =========================
# IO helpers
# =========================
def read_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path.lower())[1]
    if ext in [".csv", ".txt"]:
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.read_csv(path, sep=";")
    if ext == ".xlsx":
        return pd.read_excel(path)
    if ext == ".dta":
        return pd.read_stata(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file: {path}")


# =========================
# Data prep
# =========================
def build_baskets(consumption_df: pd.DataFrame,
                 subject_col: str,
                 day_col: str,
                 item_col: str) -> pd.DataFrame:
    needed = [subject_col, day_col, item_col]
    for c in needed:
        if c not in consumption_df.columns:
            raise KeyError(f"Column '{c}' not found. Available columns (first 40): {list(consumption_df.columns)[:40]}")

    df = consumption_df[needed].copy()
    df[item_col] = df[item_col].astype(str).str.strip()
    df = df.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    df = df.dropna(subset=[subject_col, day_col, item_col])

    df["BASKET_ID"] = df[subject_col].astype(str) + "_" + df[day_col].astype(str)

    # Prezență/absență: elimină duplicate item în același basket
    df = df.drop_duplicates(subset=["BASKET_ID", item_col])

    return df[["BASKET_ID", item_col]]


def filter_items_by_support(df_baskets: pd.DataFrame,
                            item_col: str,
                            min_item_support: float,
                            max_items: int,
                            stop_items: Set[str]) -> Tuple[pd.DataFrame, pd.Series]:
    # elimină stop-items înainte de filtrare
    df = df_baskets.copy()
    if stop_items:
        df = df[~df[item_col].isin(stop_items)]

    n_baskets = df["BASKET_ID"].nunique()
    item_counts = df.groupby(item_col)["BASKET_ID"].nunique().sort_values(ascending=False)
    item_support = item_counts / float(n_baskets)

    keep = item_support[item_support >= min_item_support]
    if len(keep) > max_items:
        keep = keep.head(max_items)

    df = df[df[item_col].isin(keep.index)].copy()
    return df, item_support


def baskets_to_transactions(df_baskets: pd.DataFrame, item_col: str) -> List[List[str]]:
    return df_baskets.groupby("BASKET_ID")[item_col].apply(list).tolist()


def one_hot(transactions: List[List[str]]) -> pd.DataFrame:
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions)
    return pd.DataFrame(arr, columns=te.columns_)


# =========================
# Mining
# =========================
def mine(df_onehot: pd.DataFrame,
         algo: str,
         min_support: float,
         min_conf: float,
         max_len: Optional[int]) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    t0 = time.perf_counter()

    if algo == "apriori":
        fi = apriori(df_onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    elif algo == "fpgrowth":
        fi = fpgrowth(df_onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    else:
        raise ValueError("algo must be 'apriori' or 'fpgrowth'")

    rules = association_rules(fi, metric="confidence", min_threshold=min_conf)
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)

    t1 = time.perf_counter()
    return fi, rules, (t1 - t0)


def pretty(fs) -> str:
    return ", ".join(sorted(list(fs)))


def clean_for_report(rules: pd.DataFrame,
                     min_support: float,
                     min_conf: float,
                     min_lift: float,
                     max_ant_len: int,
                     cons_len: int,
                     remove_mirrors_1to1: bool = True) -> pd.DataFrame:
    r = rules.copy()

    # filtre structurale
    r = r[r["antecedents"].apply(lambda s: len(s) <= max_ant_len)]
    r = r[r["consequents"].apply(lambda s: len(s) == cons_len)]

    # filtre de calitate
    r = r[(r["support"] >= min_support) & (r["confidence"] >= min_conf) & (r["lift"] >= min_lift)].copy()

    # elimină “oglindă” pentru 1→1 (păstrăm o singură direcție)
    if remove_mirrors_1to1 and cons_len == 1:
        r_1to1 = r[(r["antecedents"].apply(len) == 1) & (r["consequents"].apply(len) == 1)].copy()
        r_other = r[~((r["antecedents"].apply(len) == 1) & (r["consequents"].apply(len) == 1))].copy()

        if not r_1to1.empty:
            r_1to1["a1"] = r_1to1["antecedents"].apply(lambda s: next(iter(s)))
            r_1to1["c1"] = r_1to1["consequents"].apply(lambda s: next(iter(s)))
            r_1to1["undirected"] = r_1to1.apply(lambda row: tuple(sorted([row["a1"], row["c1"]])), axis=1)

            r_1to1 = r_1to1.sort_values(["lift", "confidence", "support"], ascending=False) \
                           .drop_duplicates("undirected")

        r = pd.concat([r_1to1, r_other], ignore_index=True)

    r["Rule"] = r["antecedents"].apply(pretty) + "  →  " + r["consequents"].apply(pretty)
    r = r.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    return r


# =========================
# Equivalence detection (auto stop-items)
# =========================
def detect_equivalence_pairs(rules: pd.DataFrame,
                            min_support: float,
                            min_conf: float,
                            min_lift: float,
                            max_pairs: int) -> List[Tuple[str, str, float]]:
    """
    Detectează perechi 1→1 foarte puternice (aproape deterministe).
    Returnează listă de (item1, item2, support_pair).
    """
    r = rules.copy()
    r = r[(r["antecedents"].apply(len) == 1) & (r["consequents"].apply(len) == 1)]
    r = r[(r["support"] >= min_support) & (r["confidence"] >= min_conf) & (r["lift"] >= min_lift)]
    if r.empty:
        return []

    r["a"] = r["antecedents"].apply(lambda s: next(iter(s)))
    r["c"] = r["consequents"].apply(lambda s: next(iter(s)))
    r["undirected"] = r.apply(lambda row: tuple(sorted([row["a"], row["c"]])), axis=1)

    # vrem să avem “ambele direcții” în set (echivalență)
    counts = r.groupby("undirected").size().sort_values(ascending=False)
    good_pairs = [p for p, cnt in counts.items() if cnt >= 2]  # apar în ambele direcții

    if not good_pairs:
        return []

    out = []
    for p in good_pairs:
        subset = r[r["undirected"] == p]
        # suportul perechii: (aprox) același în ambele direcții; luăm max
        sup_pair = float(subset["support"].max())
        out.append((p[0], p[1], sup_pair))

    out = sorted(out, key=lambda x: x[2], reverse=True)[:max_pairs]
    return out


# =========================
# Visualizations
# =========================
def plot_top_lift_bar(rules_report: pd.DataFrame, outpath: str, top_n: int) -> None:
    if rules_report.empty:
        return
    top = rules_report.head(top_n)
    plt.figure(figsize=(12, 6))
    plt.barh(range(len(top)), top["lift"].values)
    plt.yticks(range(len(top)), top["Rule"].values)
    plt.gca().invert_yaxis()
    plt.xlabel("Lift")
    plt.title(f"Top {top_n} reguli (raport) după lift")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_support_conf_scatter(rules_report: pd.DataFrame, outpath: str, top_n: int) -> None:
    if rules_report.empty:
        return
    r = rules_report.head(top_n).copy()
    sizes = np.clip(r["lift"].values * 30.0, 10.0, 450.0)
    plt.figure(figsize=(8, 6))
    plt.scatter(r["support"].values, r["confidence"].values, s=sizes)
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.title(f"Reguli (top {top_n}): support vs confidence (mărime ~ lift)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_rule_network_1to1(rules_report: pd.DataFrame, outpath: str, top_n: int) -> None:
    import networkx as nx

    if rules_report.empty:
        return

    r = rules_report.copy()
    r = r[(r["antecedents"].apply(len) == 1) & (r["consequents"].apply(len) == 1)]
    r = r.head(top_n)
    if r.empty:
        return

    G = nx.DiGraph()
    for _, row in r.iterrows():
        a = next(iter(row["antecedents"]))
        c = next(iter(row["consequents"]))
        G.add_edge(a, c, weight=float(row["lift"]))

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_size=900)
    nx.draw_networkx_labels(G, pos, font_size=8)
    nx.draw_networkx_edges(G, pos, arrows=True)
    plt.title(f"Rețea reguli 1→1 (Top {top_n})")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# =========================
# Main pipeline
# =========================
def run_pipeline(consumption_path: str, stop_items: Set[str], tag: str) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)

    cons = read_any(consumption_path)
    baskets = build_baskets(cons, SUBJECT_COL, DAY_COL, ITEM_COL)

    # descriptiv
    n_baskets_total = baskets["BASKET_ID"].nunique()

    # filtrare item-uri (control sparseness + dimensiune)
    baskets_f, item_support = filter_items_by_support(
        baskets, ITEM_COL, MIN_ITEM_SUPPORT_FILTER, MAX_ITEMS, stop_items
    )
    transactions = baskets_to_transactions(baskets_f, ITEM_COL)
    basket_sizes = [len(t) for t in transactions]

    # one-hot
    X = one_hot(transactions)

    # mining + benchmark
    fi_a, rules_a, t_a = mine(X, "apriori", MIN_SUPPORT, MIN_CONFIDENCE, MAX_LEN_ITEMSETS)
    fi_f, rules_f, t_f = mine(X, "fpgrowth", MIN_SUPPORT, MIN_CONFIDENCE, MAX_LEN_ITEMSETS)

    # export raw
    fi_a.to_csv(os.path.join(OUT_DIR, f"{tag}_frequent_itemsets_apriori.csv"), index=False)
    fi_f.to_csv(os.path.join(OUT_DIR, f"{tag}_frequent_itemsets_fpgrowth.csv"), index=False)
    rules_a.to_csv(os.path.join(OUT_DIR, f"{tag}_rules_apriori_raw.csv"), index=False)
    rules_f.to_csv(os.path.join(OUT_DIR, f"{tag}_rules_fpgrowth_raw.csv"), index=False)

    # raport (folosim FP-Growth ca “rezultate principale”, dar păstrăm și Apriori pentru comparație)
    report_fp = clean_for_report(
        rules_f,
        min_support=MIN_SUPPORT,
        min_conf=MIN_CONFIDENCE,
        min_lift=MIN_LIFT_REPORT,
        max_ant_len=REPORT_MAX_ANTECEDENT_LEN,
        cons_len=REPORT_CONSEQUENT_LEN,
        remove_mirrors_1to1=True
    )
    report_ap = clean_for_report(
        rules_a,
        min_support=MIN_SUPPORT,
        min_conf=MIN_CONFIDENCE,
        min_lift=MIN_LIFT_REPORT,
        max_ant_len=REPORT_MAX_ANTECEDENT_LEN,
        cons_len=REPORT_CONSEQUENT_LEN,
        remove_mirrors_1to1=True
    )

    report_fp.to_csv(os.path.join(OUT_DIR, f"{tag}_report_rules_fpgrowth.csv"), index=False)
    report_ap.to_csv(os.path.join(OUT_DIR, f"{tag}_report_rules_apriori.csv"), index=False)

    # benchmark summary
    bench = pd.DataFrame([
        {"algorithm": "Apriori", "itemsets": len(fi_a), "rules_raw": len(rules_a), "rules_report": len(report_ap), "seconds": t_a},
        {"algorithm": "FP-Growth", "itemsets": len(fi_f), "rules_raw": len(rules_f), "rules_report": len(report_fp), "seconds": t_f},
    ])
    bench_path = os.path.join(OUT_DIR, f"{tag}_benchmark_summary.csv")
    bench.to_csv(bench_path, index=False)

    # top items support export (pentru analiza descriptivă)
    top_items = item_support.sort_values(ascending=False).head(50).reset_index()
    top_items.columns = ["item", "basket_support"]
    top_items_path = os.path.join(OUT_DIR, f"{tag}_top_items_support.csv")
    top_items.to_csv(top_items_path, index=False)

    # visuals (pe report_fp)
    plot_top_lift_bar(report_fp, os.path.join(OUT_DIR, f"{tag}_top_rules_lift_bar.png"), TOP_N_BAR)
    plot_support_conf_scatter(report_fp, os.path.join(OUT_DIR, f"{tag}_rules_support_conf_scatter.png"), TOP_N_SCATTER)
    plot_rule_network_1to1(report_fp, os.path.join(OUT_DIR, f"{tag}_rules_network_1to1.png"), TOP_N_NETWORK)

    return {
        "n_baskets_total": int(n_baskets_total),
        "n_baskets_used": int(len(transactions)),
        "avg_items_per_basket": float(np.mean(basket_sizes)) if basket_sizes else 0.0,
        "median_items_per_basket": float(np.median(basket_sizes)) if basket_sizes else 0.0,
        "n_items_onehot": int(X.shape[1]),
        "stop_items": sorted(list(stop_items)),
        "bench_path": bench_path,
        "top_items_path": top_items_path,
        "report_fp_path": os.path.join(OUT_DIR, f"{tag}_report_rules_fpgrowth.csv")
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ================
    # Pass 0: build once (no stop) to detect equivalences
    # ================
    stop_items = set(BASE_STOP_ITEMS)

    detection_added = []
    if AUTO_DETECT_EQUIVALENCES:
        print("== Pass 0: Detectare automată echivalențe (1→1 foarte puternice) ==")
        # Rulează un mining rapid doar ca să detecteze echivalențe.
        # Folosim fpgrowth și max_len=2, cu aceiași MIN_SUPPORT, dar min_conf foarte mare.
        cons = read_any(CONSUMPTION_PATH)
        baskets = build_baskets(cons, SUBJECT_COL, DAY_COL, ITEM_COL)
        baskets_f, _ = filter_items_by_support(baskets, ITEM_COL, MIN_ITEM_SUPPORT_FILTER, MAX_ITEMS, set())
        transactions = baskets_to_transactions(baskets_f, ITEM_COL)
        X = one_hot(transactions)

        fi_tmp = fpgrowth(X, min_support=MIN_SUPPORT, use_colnames=True, max_len=2)
        rules_tmp = association_rules(fi_tmp, metric="confidence", min_threshold=EQ_DETECT_MIN_CONF)
        rules_tmp = rules_tmp.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)

        pairs = detect_equivalence_pairs(
            rules_tmp,
            min_support=EQ_DETECT_MIN_SUPPORT,
            min_conf=EQ_DETECT_MIN_CONF,
            min_lift=EQ_DETECT_MIN_LIFT,
            max_pairs=EQ_DETECT_MAX_PAIRS
        )

        if pairs:
            eq_rows = []
            for a, b, sup in pairs:
                eq_rows.append({"pair": f"{a} ↔ {b}", "support_pair": sup})
                # adăugăm în stop-items
                if a not in stop_items:
                    stop_items.add(a); detection_added.append(a)
                if b not in stop_items:
                    stop_items.add(b); detection_added.append(b)

            eq_df = pd.DataFrame(eq_rows)
            eq_df.to_csv(os.path.join(OUT_DIR, "detected_equivalence_pairs.csv"), index=False)

            print("Echivalențe detectate (salvate în detected_equivalence_pairs.csv):")
            print(eq_df.to_string(index=False))
        else:
            print("Nu am detectat echivalențe puternice după pragurile setate.")

    # ================
    # Pass 1: FINAL pipeline with stop-items (Soluția A)
    # ================
    print("\n== Pass 1: Rulare finală (Soluția A: stop-items) ==")
    print("Stop-items folosite:", sorted(list(stop_items)))

    stats = run_pipeline(CONSUMPTION_PATH, stop_items, tag="final")

    # Config dump pentru raport (metodologie)
    config = {
        "CONSUMPTION_PATH": CONSUMPTION_PATH,
        "SUBJECT_COL": SUBJECT_COL,
        "DAY_COL": DAY_COL,
        "ITEM_COL": ITEM_COL,
        "MIN_ITEM_SUPPORT_FILTER": MIN_ITEM_SUPPORT_FILTER,
        "MAX_ITEMS": MAX_ITEMS,
        "MIN_SUPPORT": MIN_SUPPORT,
        "MIN_CONFIDENCE": MIN_CONFIDENCE,
        "MIN_LIFT_REPORT": MIN_LIFT_REPORT,
        "MAX_LEN_ITEMSETS": MAX_LEN_ITEMSETS,
        "REPORT_MAX_ANTECEDENT_LEN": REPORT_MAX_ANTECEDENT_LEN,
        "REPORT_CONSEQUENT_LEN": REPORT_CONSEQUENT_LEN,
        "BASE_STOP_ITEMS": sorted(list(BASE_STOP_ITEMS)),
        "AUTO_DETECT_EQUIVALENCES": AUTO_DETECT_EQUIVALENCES,
        "EQ_DETECT_MIN_SUPPORT": EQ_DETECT_MIN_SUPPORT,
        "EQ_DETECT_MIN_CONF": EQ_DETECT_MIN_CONF,
        "EQ_DETECT_MIN_LIFT": EQ_DETECT_MIN_LIFT,
        "EQ_DETECT_MAX_PAIRS": EQ_DETECT_MAX_PAIRS,
        "STOP_ITEMS_FINAL": stats["stop_items"],
        "AUTO_DETECT_ADDED_ITEMS": sorted(detection_added),
        "NOTES": (
            "Pipeline final: a detectat (opțional) perechi deterministe 1→1 și le-a tratat ca stop-items "
            "pentru a evita dominarea topului de reguli oglindă. Rezultatele de raport folosesc consequent "
            "de 1 item, antecedent <=2, lift>=1.2, support>=min_support, confidence>=min_conf."
        )
    }
    with open(os.path.join(OUT_DIR, "run_config.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(config, indent=2, ensure_ascii=False))

    # Summary print
    print("\n--- Summary (pentru raport) ---")
    print("Baskets total:", stats["n_baskets_total"])
    print("Baskets folosite (după filtrare):", stats["n_baskets_used"])
    print("Avg items/basket:", round(stats["avg_items_per_basket"], 2))
    print("Median items/basket:", round(stats["median_items_per_basket"], 2))
    print("Items one-hot:", stats["n_items_onehot"])
    print("Benchmark:", stats["bench_path"])
    print("Top items support:", stats["top_items_path"])
    print("Report rules (FP-Growth):", stats["report_fp_path"])
    print("Folder output:", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
