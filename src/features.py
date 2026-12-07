"""Build model inputs from what a founder knows before launch.

Only the launch's own text, topics and timing are used. Upvotes, comments,
reviews and the editor "featured" flag are known only after launch and are
never turned into features.
"""

import re

import numpy as np
import pandas as pd

TOPIC_SPLIT = re.compile(r"[|,]")
MAX_TEXT_CHARS = 5000  # longer descriptions are cut to this length


def topic_list(topic_slugs):
    """Split a topic string such as "productivity|ios" into a list.

    Args:
        topic_slugs: Topic slugs separated by "|" or ",", or an empty string.

    Returns:
        List of lowercase topic slugs with blanks removed.
    """
    return [topic.strip().lower() for topic in TOPIC_SPLIT.split(topic_slugs or "") if topic.strip()]


def launch_text(data):
    """Combine the written fields of each launch into one string for text models.

    Args:
        data: DataFrame with name, tagline, description and topic_slugs columns.

    Returns:
        Series of strings: name, tagline, description and topics joined together.
    """
    topics = data["topic_slugs"].map(lambda value: " ".join(topic_list(value)).replace("-", "_"))
    text = data["name"] + " . " + data["tagline"] + " . " + data["description"] + " . " + topics
    return text.str.slice(0, MAX_TEXT_CHARS)


def structured_features(data):
    """Compute numeric features about timing and the shape of the listing.

    Args:
        data: DataFrame with launched_at (Pacific time), tagline, description
            and topic_slugs columns.

    Returns:
        DataFrame of numeric features, one row per launch, same index as data.
    """
    launched = data["launched_at"]
    features = pd.DataFrame(index=data.index)
    features["weekday"] = launched.dt.dayofweek          # 0 = Monday
    features["is_weekend"] = (features["weekday"] >= 5).astype(int)
    features["hour"] = launched.dt.hour
    features["at_midnight"] = (features["hour"] == 0).astype(int)  # scheduled 12:01 am launch
    features["tagline_words"] = data["tagline"].str.split().str.len().fillna(0)
    features["description_chars"] = np.log1p(data["description"].str.len())
    features["has_description"] = (data["description"].str.len() > 0).astype(int)
    features["n_topics"] = data["topic_slugs"].map(lambda value: len(topic_list(value)))
    features["name_words"] = data["name"].str.split().str.len().fillna(0)
    return features


def topic_matrix(data, vocabulary):
    """One-hot encode topics, keeping only those in a fixed vocabulary.

    Args:
        data: DataFrame with a topic_slugs column.
        vocabulary: List of topic slugs to encode (learned from training data).

    Returns:
        DataFrame of 0/1 columns named "topic_<slug>", same index as data.
    """
    position = {topic: index for index, topic in enumerate(vocabulary)}
    matrix = np.zeros((len(data), len(vocabulary)), dtype=np.int8)
    for row, value in enumerate(data["topic_slugs"]):
        for topic in topic_list(value):
            if topic in position:
                matrix[row, position[topic]] = 1
    return pd.DataFrame(matrix, index=data.index, columns=[f"topic_{topic}" for topic in vocabulary])


def top_topics(data, n=150):
    """Find the most common topics, used as the topic vocabulary.

    Args:
        data: Training DataFrame with a topic_slugs column.
        n: Number of topics to keep.

    Returns:
        List of the n most frequent topic slugs.
    """
    counts = pd.Series([topic for value in data["topic_slugs"] for topic in topic_list(value)]).value_counts()
    return counts.index[:n].tolist()
