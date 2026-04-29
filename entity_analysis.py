"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy
from itertools import combinations
import re
import pandas as pd
from collections import Counter




def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    df_copy = df.copy()

    df_copy["processed_text"] = df_copy.apply(
        lambda row: unicodedata.normalize("NFC", row["text"]),
        axis=1
    )

    return df_copy


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    english_df = df[df["language"] == "en"]

    entities = []

    for _, row in english_df.iterrows():
        text_id = row["id"]

        text = row["processed_text"] if "processed_text" in df.columns else row["text"]

        doc = nlp(text)

        for ent in doc.ents:
            entities.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(
        entities,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"]
    )


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    if entity_df.empty:
        return {
            "top_entities": pd.DataFrame(columns=["entity_text", "entity_label", "count"]),
            "label_counts": {},
            "co_occurrence": pd.DataFrame(columns=["entity_a", "entity_b", "co_count"]),
            "per_category": pd.DataFrame(columns=["category", "entity_label", "count"])
        }

    # 1. Top 20 entities by frequency
    top_entities = (
        entity_df
        .groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    # 2. Total count for each entity label
    label_counts = (
        entity_df["entity_label"]
        .value_counts()
        .to_dict()
    )

    # 3. Co-occurrence pairs in the same text
    pair_counts = {}

    for text_id, group in entity_df.groupby("text_id"):
        # Use unique entity names per article to avoid duplicate pairs
        entities = sorted(group["entity_text"].dropna().unique())

        for entity_a, entity_b in combinations(entities, 2):
            pair = (entity_a, entity_b)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    co_occurrence = pd.DataFrame(
        [
            {
                "entity_a": pair[0],
                "entity_b": pair[1],
                "co_count": count
            }
            for pair, count in pair_counts.items()
        ]
    )

    if not co_occurrence.empty:
        co_occurrence = (
            co_occurrence
            .sort_values("co_count", ascending=False)
            .head(50)
            .reset_index(drop=True)
        )
    else:
        co_occurrence = pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])

    # 4. Per-category entity label counts
    entities_with_category = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    per_category = (
        entities_with_category
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    top_entities = stats["top_entities"].copy()

    # Handle empty data safely
    if top_entities.empty:
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "No entity data available", ha="center", va="center", fontsize=14)
        plt.axis("off")
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()
        return

    # Sort so the largest values appear at the top in barh
    top_entities = top_entities.sort_values("count", ascending=True)

    # Create labels like: NASA (ORG)
    labels = top_entities.apply(
        lambda row: f"{row['entity_text']} ({row['entity_label']})",
        axis=1
    )

    # Create a simple color mapping by entity label
    unique_labels = top_entities["entity_label"].unique()
    cmap = plt.cm.get_cmap("tab10", len(unique_labels))
    color_map = {label: cmap(i) for i, label in enumerate(unique_labels)}
    colors = top_entities["entity_label"].map(color_map)

    # Plot
    plt.figure(figsize=(12, 8))
    plt.barh(labels, top_entities["count"], color=colors)

    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.title("Top 20 Entities by Frequency")

    # Add legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color_map[label])
        for label in unique_labels
    ]
    plt.legend(handles, unique_labels, title="Entity Label", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    report_lines = []

    report_lines.append("Named Entity Recognition Analysis Report")
    report_lines.append("=" * 45)
    report_lines.append("")

    # 1. Entity counts per type
    report_lines.append("1. Entity Counts by Type")
    report_lines.append("-" * 30)

    label_counts = stats.get("label_counts", {})

    if label_counts:
        for label, count in label_counts.items():
            report_lines.append(f"{label}: {count}")
    else:
        report_lines.append("No entity labels found.")

    report_lines.append("")

    report_lines.append("2. Top 5 Most Frequent Entities")
    report_lines.append("-" * 30)

    top_entities = stats.get("top_entities")

    if top_entities is not None and not top_entities.empty:
        top_5 = top_entities.head(5)

        for _, row in top_5.iterrows():
            entity_text = row["entity_text"]
            entity_label = row["entity_label"]
            count = row["count"]

            report_lines.append(
                f"{entity_text} ({entity_label}) - {count} times"
            )
    else:
        report_lines.append("No frequent entities found.")

    report_lines.append("")

    report_lines.append("3. Top 3 Co-occurring Entity Pairs")
    report_lines.append("-" * 30)

    if co_occurrence is not None and not co_occurrence.empty:
        top_3_pairs = co_occurrence.head(3)

        for _, row in top_3_pairs.iterrows():
            entity_a = row["entity_a"]
            entity_b = row["entity_b"]
            co_count = row["co_count"]

            report_lines.append(
                f"{entity_a} + {entity_b} - appeared together {co_count} times"
            )
    else:
        report_lines.append("No co-occurring entity pairs found.")

    report_lines.append("")

    report_lines.append("4. Brief Summary")
    report_lines.append("-" * 30)

    total_entities = sum(label_counts.values()) if label_counts else 0

    if total_entities > 0:
        most_common_label = max(label_counts, key=label_counts.get)

        report_lines.append(
            f"The corpus contains {total_entities} recognized entities in total."
        )
        report_lines.append(
            f"The most common entity type is {most_common_label}, "
            f"with {label_counts[most_common_label]} occurrences."
        )

        if top_entities is not None and not top_entities.empty:
            most_common_entity = top_entities.iloc[0]["entity_text"]
            report_lines.append(
                f"The most frequent entity overall is '{most_common_entity}'."
            )

        report_lines.append(
            "These results help identify the main people, organizations, "
            "locations, and other important entities discussed in the corpus."
        )
    else:
        report_lines.append(
            "No entities were found, so there is not enough data to summarize."
        )

    return "\n".join(report_lines)

import pandas as pd
from itertools import combinations

def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text
          'per_category': DataFrame of entity-label counts broken out
                          by article category
    """

    # If no entities were found, return empty results safely
    if entity_df.empty:
        return {
            "top_entities": pd.DataFrame(columns=["entity_text", "entity_label", "count"]),
            "label_counts": {},
            "co_occurrence": pd.DataFrame(columns=["entity_a", "entity_b", "co_count"]),
            "per_category": pd.DataFrame(columns=["category", "entity_label", "count"])
        }

    # 1. Top 20 entities by frequency
    top_entities = (
        entity_df
        .groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    # 2. Total count for each entity label
    label_counts = (
        entity_df["entity_label"]
        .value_counts()
        .to_dict()
    )

    # 3. Co-occurrence pairs in the same text
    pair_counts = {}

    for text_id, group in entity_df.groupby("text_id"):
        # Use unique entity names per article to avoid duplicate pairs
        entities = sorted(group["entity_text"].dropna().unique())

        for entity_a, entity_b in combinations(entities, 2):
            pair = (entity_a, entity_b)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    co_occurrence = pd.DataFrame(
        [
            {
                "entity_a": pair[0],
                "entity_b": pair[1],
                "co_count": count
            }
            for pair, count in pair_counts.items()
        ]
    )

    if not co_occurrence.empty:
        co_occurrence = (
            co_occurrence
            .sort_values("co_count", ascending=False)
            .head(50)
            .reset_index(drop=True)
        )
    else:
        co_occurrence = pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])

    # 4. Per-category entity label counts
    entities_with_category = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    per_category = (
        entities_with_category
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category
    }
def clean_entity_text(text):
    """Clean entity text for graph representation."""
    return re.sub(r"\s+", " ", text.strip())


def make_pair(entity_a, entity_b):
    """Create a sorted pair so A-B and B-A are treated the same."""
    return tuple(sorted([entity_a, entity_b]))


def build_entity_relationship_graph(
    df,
    nlp,
    output_edge_csv="entity_relationship_edges.csv",
    output_network_path="entity_relationship_network.png"
):
    """Build sentence-level and document-level entity relationships."""

    sentence_counter = Counter()
    document_counter = Counter()

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        text = row["processed_text"] if "processed_text" in df.columns else row["text"]
        doc = nlp(text)

        doc_entities = set()
        sentence_pairs_in_doc = set()

        # Sentence-level co-occurrence
        for sent in doc.sents:
            sent_entities = set()

            for ent in sent.ents:
                if ent.label_ != "DATE":
                    sent_entities.add(clean_entity_text(ent.text))

            sent_entities = sorted(sent_entities)

            for entity_a, entity_b in combinations(sent_entities, 2):
                pair = make_pair(entity_a, entity_b)
                sentence_counter[pair] += 3
                sentence_pairs_in_doc.add(pair)

            doc_entities.update(sent_entities)

        # Document-level co-occurrence
        doc_entities = sorted(doc_entities)

        for entity_a, entity_b in combinations(doc_entities, 2):
            pair = make_pair(entity_a, entity_b)

            # Only count as document-level if they did not appear in the same sentence
            if pair not in sentence_pairs_in_doc:
                document_counter[pair] += 1

    rows = []

    for pair, weight in sentence_counter.items():
        rows.append({
            "entity_1": pair[0],
            "entity_2": pair[1],
            "weight": weight,
            "relationship_level": "sentence"
        })

    for pair, weight in document_counter.items():
        rows.append({
            "entity_1": pair[0],
            "entity_2": pair[1],
            "weight": weight,
            "relationship_level": "document"
        })

    edges_df = pd.DataFrame(
        rows,
        columns=["entity_1", "entity_2", "weight", "relationship_level"]
    )

    if not edges_df.empty:
        edges_df = edges_df.sort_values("weight", ascending=False).reset_index(drop=True)

    edges_df.to_csv(output_edge_csv, index=False)

    adjacency_matrix = build_adjacency_matrix(edges_df)

    visualize_entity_network(edges_df, output_network_path)

    return {
        "edges": edges_df,
        "adjacency_matrix": adjacency_matrix
    }


def build_adjacency_matrix(edges_df):
    """Build an adjacency matrix from the weighted edge list."""

    if edges_df.empty:
        return pd.DataFrame()

    entities = sorted(set(edges_df["entity_1"]).union(set(edges_df["entity_2"])))

    matrix = pd.DataFrame(0, index=entities, columns=entities)

    for _, row in edges_df.iterrows():
        entity_1 = row["entity_1"]
        entity_2 = row["entity_2"]
        weight = row["weight"]

        matrix.loc[entity_1, entity_2] += weight
        matrix.loc[entity_2, entity_1] += weight

    return matrix


def visualize_entity_network(edges_df, output_path="entity_relationship_network.png", top_n=30):
    """Visualize the top entity relationships as a network graph."""

    if edges_df.empty:
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "No entity relationships available", ha="center", va="center")
        plt.axis("off")
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()
        return

    try:
        import networkx as nx
    except ImportError:
        print("networkx is not installed. Run: pip install networkx")
        return

    top_edges = edges_df.head(top_n)

    graph = nx.Graph()

    for _, row in top_edges.iterrows():
        graph.add_edge(
            row["entity_1"],
            row["entity_2"],
            weight=row["weight"],
            level=row["relationship_level"]
        )

    plt.figure(figsize=(14, 10))

    pos = nx.spring_layout(graph, seed=42)

    weights = [graph[u][v]["weight"] for u, v in graph.edges()]
    edge_widths = [max(1, weight * 0.5) for weight in weights]

    nx.draw_networkx_nodes(graph, pos, node_size=1200)
    nx.draw_networkx_edges(graph, pos, width=edge_widths, alpha=0.6)
    nx.draw_networkx_labels(graph, pos, font_size=9)

    plt.title("Top 30 Entity Relationships")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

def get_climate_entity_patterns():
    """Return custom climate-specific EntityRuler patterns."""

    return [
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        {"label": "CLIMATE_EVENT", "pattern": "COP26"},
        {"label": "CLIMATE_EVENT", "pattern": "Conference of the Parties"},

        {"label": "POLICY", "pattern": "Paris Agreement"},
        {"label": "POLICY", "pattern": "Kyoto Protocol"},
        {"label": "POLICY", "pattern": "Glasgow Climate Pact"},
        {"label": "POLICY", "pattern": "Nationally Determined Contributions"},
        {"label": "POLICY", "pattern": "NDCs"},
        {"label": "POLICY", "pattern": "Loss and Damage Fund"},

        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "REPORT", "pattern": "IPCC Sixth Assessment Report"},
        {"label": "REPORT", "pattern": "Sixth Assessment Report"},
        {"label": "REPORT", "pattern": "AR6"},

        {"label": "CLIMATE_ORG", "pattern": "IPCC"},
        {"label": "CLIMATE_ORG", "pattern": "UNFCCC"},

        {"label": "THRESHOLD", "pattern": "1.5-degree target"},
        {"label": "THRESHOLD", "pattern": "2-degree target"},
        {"label": "THRESHOLD", "pattern": "1.5°C"},
        {"label": "THRESHOLD", "pattern": "2°C"},

        {"label": "CLIMATE_CONCEPT", "pattern": "net zero"},
        {"label": "CLIMATE_CONCEPT", "pattern": "carbon neutrality"},
        {"label": "CLIMATE_CONCEPT", "pattern": "greenhouse gas emissions"},
        {"label": "CLIMATE_CONCEPT", "pattern": "global warming"},
        {"label": "CLIMATE_CONCEPT", "pattern": "climate change"},
    ]


def build_augmented_nlp(model_name="en_core_web_sm", ruler_position="before", overwrite_ents=True):
    """Build a spaCy pipeline with climate-specific EntityRuler."""

    nlp = spacy.load(model_name)

    if "entity_ruler" in nlp.pipe_names:
        nlp.remove_pipe("entity_ruler")

    if ruler_position == "before":
        ruler = nlp.add_pipe(
            "entity_ruler",
            before="ner",
            config={"overwrite_ents": overwrite_ents}
        )

    elif ruler_position == "after":
        ruler = nlp.add_pipe(
            "entity_ruler",
            after="ner",
            config={"overwrite_ents": overwrite_ents}
        )

    else:
        raise ValueError("ruler_position must be either 'before' or 'after'.")

    ruler.add_patterns(get_climate_entity_patterns())

    return nlp


def compare_entity_counts_before_after(baseline_entity_df, augmented_entity_df):
    """Compare entity counts before and after EntityRuler."""

    baseline_counts = (
        baseline_entity_df["entity_label"]
        .value_counts()
        .reset_index()
    )
    baseline_counts.columns = ["entity_label", "baseline_count"]

    augmented_counts = (
        augmented_entity_df["entity_label"]
        .value_counts()
        .reset_index()
    )
    augmented_counts.columns = ["entity_label", "augmented_count"]

    comparison = baseline_counts.merge(
        augmented_counts,
        on="entity_label",
        how="outer"
    ).fillna(0)

    comparison["baseline_count"] = comparison["baseline_count"].astype(int)
    comparison["augmented_count"] = comparison["augmented_count"].astype(int)
    comparison["delta"] = comparison["augmented_count"] - comparison["baseline_count"]

    return comparison.sort_values("delta", ascending=False).reset_index(drop=True)


def evaluate_ner_predictions(pred_df, gold_df):
    """Evaluate NER predictions using exact span and label matching."""

    required_span_cols = {"text_id", "start_char", "end_char", "entity_label"}

    if required_span_cols.issubset(pred_df.columns) and required_span_cols.issubset(gold_df.columns):
        pred_set = set(
            zip(
                pred_df["text_id"],
                pred_df["start_char"],
                pred_df["end_char"],
                pred_df["entity_label"]
            )
        )

        gold_set = set(
            zip(
                gold_df["text_id"],
                gold_df["start_char"],
                gold_df["end_char"],
                gold_df["entity_label"]
            )
        )

    else:
        pred_set = set(
            zip(
                pred_df["text_id"],
                pred_df["entity_text"],
                pred_df["entity_label"]
            )
        )

        gold_set = set(
            zip(
                gold_df["text_id"],
                gold_df["entity_text"],
                gold_df["entity_label"]
            )
        )

    true_positive = len(pred_set & gold_set)
    false_positive = len(pred_set - gold_set)
    false_negative = len(gold_set - pred_set)

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive > 0 else 0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative
    }


def compute_metric_delta(baseline_metrics, augmented_metrics):
    """Compute precision, recall, and F1 changes."""

    return {
        "precision_delta": augmented_metrics["precision"] - baseline_metrics["precision"],
        "recall_delta": augmented_metrics["recall"] - baseline_metrics["recall"],
        "f1_delta": augmented_metrics["f1"] - baseline_metrics["f1"]
    }


def generate_entity_ruler_analysis(baseline_metrics=None, augmented_metrics=None):
    """Generate 2-paragraph analysis for EntityRuler results."""

    paragraph_1 = (
        "Custom EntityRuler patterns help when the corpus contains domain-specific climate terminology "
        "that general-purpose NER models often miss, such as COP28, Paris Agreement, IPCC AR6, and temperature targets. "
        "These rule-based entities usually improve recall because they allow the pipeline to capture known climate terms "
        "even when the statistical model does not recognize them as named entities. Adding the ruler before the built-in NER "
        "can protect these custom spans early, while adding it after NER can relabel or supplement entities detected by the model."
    )

    paragraph_2 = (
        "However, custom rules can introduce noise when a pattern is too broad or when a phrase has different meanings in different contexts. "
        "For example, terms like climate change or global warming are important climate concepts, but they may appear frequently as general topics "
        "rather than specific named entities. This can increase false positives and reduce precision if the rules are not carefully designed. "
        "The best approach is to use precise patterns for well-defined events, policies, reports, and thresholds, then evaluate the augmented pipeline "
        "against the gold standard to confirm whether the gain in recall is worth any loss in precision."
    )

    if baseline_metrics and augmented_metrics:
        delta = compute_metric_delta(baseline_metrics, augmented_metrics)

        paragraph_2 += (
            f" In this run, precision changed by {delta['precision_delta']:.3f}, "
            f"recall changed by {delta['recall_delta']:.3f}, "
            f"and F1 changed by {delta['f1_delta']:.3f}."
        )

    return paragraph_1 + "\n\n" + paragraph_2

import re
import matplotlib.pyplot as plt
import pandas as pd

MONTHS = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sep": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}


def normalize_date_entity(date_text):
    """Normalize DATE entity text into YYYY or YYYY-MM when possible."""

    if not isinstance(date_text, str):
        return None

    text = date_text.strip().lower()

    # Example: 2023-12 or 2023/12
    match = re.search(r"\b((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])\b", text)
    if match:
        year = match.group(1)
        month = match.group(2).zfill(2)
        return f"{year}-{month}"

    # Example: 12/2023
    match = re.search(r"\b(0?[1-9]|1[0-2])[-/]((?:19|20)\d{2})\b", text)
    if match:
        month = match.group(1).zfill(2)
        year = match.group(2)
        return f"{year}-{month}"

    year_match = re.search(r"\b(?:19|20)\d{2}\b", text)
    year = year_match.group(0) if year_match else None

    month = None
    for month_name, month_number in MONTHS.items():
        if re.search(rf"\b{month_name}\b", text):
            month = month_number
            break

    if year and month:
        return f"{year}-{month}"

    if year:
        return year

    return None


def extract_normalized_date_entities(df, nlp):
    """Extract DATE entities and normalize them."""

    rows = []

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["processed_text"] if "processed_text" in df.columns else row["text"]

        doc = nlp(text)

        for ent in doc.ents:
            if ent.label_ == "DATE":
                normalized = normalize_date_entity(ent.text)

                if normalized is not None:
                    rows.append({
                        "text_id": text_id,
                        "date_text": ent.text,
                        "normalized_date": normalized,
                        "start_char": ent.start_char,
                        "end_char": ent.end_char
                    })

    return pd.DataFrame(
        rows,
        columns=["text_id", "date_text", "normalized_date", "start_char", "end_char"]
    )


def build_temporal_entity_trends(entity_df, date_df):
    """Analyze how entity mentions change over time."""

    if entity_df.empty or date_df.empty:
        return pd.DataFrame(
            columns=["normalized_date", "entity_text", "entity_label", "count"]
        )

    article_dates = (
        date_df
        .groupby("text_id")["normalized_date"]
        .first()
        .reset_index()
    )

    merged = entity_df.merge(article_dates, on="text_id", how="inner")

    merged = merged[
        merged["entity_label"].isin(["ORG", "GPE", "LOC", "NORP", "EVENT"])
    ]

    trends = (
        merged
        .groupby(["normalized_date", "entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["normalized_date", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return trends


def visualize_entity_timeline(trends_df, output_path="entity_timeline.png", top_n=8):
    """Create a timeline visualization showing entity frequency trends."""

    if trends_df.empty:
        plt.figure(figsize=(10, 6))
        plt.text(
            0.5,
            0.5,
            "No temporal entity data available",
            ha="center",
            va="center"
        )
        plt.axis("off")
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()
        return

    top_entities = (
        trends_df
        .groupby("entity_text")["count"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )

    filtered = trends_df[trends_df["entity_text"].isin(top_entities)]

    pivot = (
        filtered
        .pivot_table(
            index="normalized_date",
            columns="entity_text",
            values="count",
            aggfunc="sum",
            fill_value=0
        )
        .sort_index()
    )

    plt.figure(figsize=(12, 7))

    for entity in pivot.columns:
        plt.plot(pivot.index, pivot[entity], marker="o", label=entity)

    plt.xlabel("Time")
    plt.ylabel("Entity Frequency")
    plt.title("Entity Frequency Trends Over Time")
    plt.xticks(rotation=45)
    plt.legend(title="Entity", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def generate_temporal_analysis_paragraph(trends_df):
    """Generate a 1-paragraph analysis of temporal patterns."""

    if trends_df.empty:
        return (
            "The corpus does not contain enough normalized DATE entities to analyze "
            "temporal patterns in climate entity coverage."
        )

    first_period = trends_df["normalized_date"].min()
    last_period = trends_df["normalized_date"].max()

    early_df = trends_df[trends_df["normalized_date"] == first_period]
    recent_df = trends_df[trends_df["normalized_date"] == last_period]

    early_top = (
        early_df
        .sort_values("count", ascending=False)
        .head(5)["entity_text"]
        .tolist()
    )

    recent_top = (
        recent_df
        .sort_values("count", ascending=False)
        .head(5)["entity_text"]
        .tolist()
    )

    location_df = trends_df[trends_df["entity_label"].isin(["GPE", "LOC"])]

    top_locations = (
        location_df
        .groupby("entity_text")["count"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .index
        .tolist()
    )

    return (
        f"The temporal analysis covers entity mentions from {first_period} to {last_period}. "
        f"In the earlier period, the most visible entities include "
        f"{', '.join(early_top) if early_top else 'no major entities'}, while the most recent "
        f"period highlights {', '.join(recent_top) if recent_top else 'no major entities'}. "
        f"Organizations and climate-related institutions appear more prominently when they are "
        f"repeated across recent article dates. Location mentions are concentrated around "
        f"{', '.join(top_locations) if top_locations else 'no dominant locations'}, suggesting "
        f"that climate coverage may shift geographically depending on the events, reports, and "
        f"policy discussions referenced in the corpus."
    )


if __name__ == "__main__":
    import os
    import pandas as pd
    import spacy

    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()

    if raw is not None:
        corpus = preprocess_corpus(raw)

        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # =====================================================
            # Baseline NER
            # =====================================================
            print("\nRunning baseline spaCy NER...")
            entities = run_ner_pipeline(corpus, nlp)

            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Save baseline entities
                entities.to_csv("baseline_entities.csv", index=False)
                print("Baseline entities saved to baseline_entities.csv")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)

                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")

                    print("\nTop 5 entities:")
                    print(stats["top_entities"].head())

                    print("\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Save stats outputs
                    stats["top_entities"].to_csv("top_entities.csv", index=False)
                    stats["co_occurrence"].to_csv("co_occurrence.csv", index=False)
                    stats["per_category"].to_csv("per_category_counts.csv", index=False)

                    # Visualize baseline entity distribution
                    visualize_entity_distribution(stats, "entity_distribution.png")
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate baseline report
                    report = generate_report(stats, stats.get("co_occurrence"))

                    if report is not None:
                        print(f"\n{'=' * 50}")
                        print(report)

                        with open("entity_report.txt", "w", encoding="utf-8") as f:
                            f.write(report)

                        print("\nReport saved to entity_report.txt")

                    # =====================================================
                    # Tier 1: Temporal Entity Analysis
                    # =====================================================
                    print("\n" + "=" * 50)
                    print("Tier 1: Temporal Entity Analysis")
                    print("=" * 50)

                    date_entities = extract_normalized_date_entities(corpus, nlp)
                    date_entities.to_csv("normalized_date_entities.csv", index=False)
                    print("Normalized DATE entities saved to normalized_date_entities.csv")

                    temporal_trends = build_temporal_entity_trends(entities, date_entities)
                    temporal_trends.to_csv("temporal_entity_trends.csv", index=False)
                    print("Temporal entity trends saved to temporal_entity_trends.csv")

                    visualize_entity_timeline(
                        temporal_trends,
                        output_path="entity_timeline.png"
                    )
                    print("Timeline visualization saved to entity_timeline.png")

                    temporal_analysis = generate_temporal_analysis_paragraph(temporal_trends)

                    print("\nTemporal Analysis Paragraph:")
                    print(temporal_analysis)

                    with open("temporal_analysis.txt", "w", encoding="utf-8") as f:
                        f.write(temporal_analysis)

                    print("Temporal analysis saved to temporal_analysis.txt")

                    
                    print("\n" + "=" * 50)
                    print("Tier 2: Entity Relationship Graph")
                    print("=" * 50)

                    relationship_results = build_entity_relationship_graph(
                        corpus,
                        nlp,
                        output_edge_csv="entity_relationship_edges.csv",
                        output_network_path="entity_relationship_network.png"
                    )

                    edges_df = relationship_results["edges"]
                    adjacency_matrix = relationship_results["adjacency_matrix"]

                    print("\nTop 10 entity relationships:")
                    print(edges_df.head(10))

                    adjacency_matrix.to_csv("entity_adjacency_matrix.csv")
                    print("Edge list saved to entity_relationship_edges.csv")
                    print("Adjacency matrix saved to entity_adjacency_matrix.csv")
                    print("Network graph saved to entity_relationship_network.png")

                    
                    print("\n" + "=" * 50)
                    print("Tier 3: Domain-Adapted NER with EntityRuler")
                    print("=" * 50)

                    # EntityRuler before NER
                    print("\nRunning augmented pipeline: EntityRuler BEFORE NER...")
                    augmented_nlp_before = build_augmented_nlp(
                        model_name="en_core_web_sm",
                        ruler_position="before",
                        overwrite_ents=True
                    )

                    augmented_entities_before = run_ner_pipeline(corpus, augmented_nlp_before)
                    augmented_entities_before.to_csv(
                        "augmented_entities_before_ner.csv",
                        index=False
                    )

                    augmented_stats_before = aggregate_entity_stats(
                        augmented_entities_before,
                        corpus
                    )

                    comparison_before = compare_entity_counts_before_after(
                        entities,
                        augmented_entities_before
                    )

                    comparison_before.to_csv(
                        "entity_count_comparison_before_ner.csv",
                        index=False
                    )

                    print("\nEntity count comparison: baseline vs EntityRuler BEFORE NER")
                    print(comparison_before)

                    visualize_entity_distribution(
                        augmented_stats_before,
                        "augmented_entity_distribution_before_ner.png"
                    )

                    # EntityRuler after NER
                    print("\nRunning augmented pipeline: EntityRuler AFTER NER...")
                    augmented_nlp_after = build_augmented_nlp(
                        model_name="en_core_web_sm",
                        ruler_position="after",
                        overwrite_ents=True
                    )

                    augmented_entities_after = run_ner_pipeline(corpus, augmented_nlp_after)
                    augmented_entities_after.to_csv(
                        "augmented_entities_after_ner.csv",
                        index=False
                    )

                    comparison_after = compare_entity_counts_before_after(
                        entities,
                        augmented_entities_after
                    )

                    comparison_after.to_csv(
                        "entity_count_comparison_after_ner.csv",
                        index=False
                    )

                    print("\nEntity count comparison: baseline vs EntityRuler AFTER NER")
                    print(comparison_after)

                    # Generate augmented report using BEFORE version
                    augmented_report = generate_report(
                        augmented_stats_before,
                        augmented_stats_before.get("co_occurrence")
                    )

                    with open("augmented_entity_report.txt", "w", encoding="utf-8") as f:
                        f.write(augmented_report)

                    print("\nAugmented report saved to augmented_entity_report.txt")

                    
                    gold_path = "data/gold_entities.csv"

                    if os.path.exists(gold_path):
                        print("\nGold standard found. Evaluating baseline and augmented pipeline...")

                        gold_df = pd.read_csv(gold_path)

                        baseline_metrics = evaluate_ner_predictions(
                            entities,
                            gold_df
                        )

                        augmented_metrics = evaluate_ner_predictions(
                            augmented_entities_before,
                            gold_df
                        )

                        metric_delta = compute_metric_delta(
                            baseline_metrics,
                            augmented_metrics
                        )

                        print("\nBaseline metrics:")
                        print(baseline_metrics)

                        print("\nAugmented metrics:")
                        print(augmented_metrics)

                        print("\nMetric delta:")
                        print(metric_delta)

                        metrics_report = (
                            "Baseline Metrics:\n"
                            f"{baseline_metrics}\n\n"
                            "Augmented Metrics:\n"
                            f"{augmented_metrics}\n\n"
                            "Metric Delta:\n"
                            f"{metric_delta}\n"
                        )

                        with open("ner_evaluation_metrics.txt", "w", encoding="utf-8") as f:
                            f.write(metrics_report)

                        entity_ruler_analysis = generate_entity_ruler_analysis(
                            baseline_metrics,
                            augmented_metrics
                        )

                    else:
                        print("\nNo gold standard file found at data/gold_entities.csv")
                        print("Skipping precision, recall, and F1 evaluation.")

                        entity_ruler_analysis = generate_entity_ruler_analysis()

                    print("\nEntityRuler Analysis:")
                    print(entity_ruler_analysis)

                    with open("entity_ruler_analysis.txt", "w", encoding="utf-8") as f:
                        f.write(entity_ruler_analysis)

                    print("\nEntityRuler analysis saved to entity_ruler_analysis.txt")

                    print("\n" + "=" * 50)
                    print("Pipeline completed successfully.")
                    print("=" * 50)
