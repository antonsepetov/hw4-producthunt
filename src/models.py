"""The non-AI baselines and the machine learning models compared in the project.

Every model has fit(data) and score(data); score returns one number per
launch where higher means "more likely to be a top-5 hit".
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE
from features import launch_text, structured_features, top_topics, topic_list, topic_matrix


class TopicRateBaseline:
    """Non-AI rule: launches in historically popular topics score higher.

    Each topic's past hit rate is computed on training data (with smoothing so
    rare topics are pulled toward the overall rate). A launch scores the best
    rate among its topics.
    """

    name = "Rule: popular topics"

    def __init__(self, smoothing=50):
        """Set how strongly rare topics are pulled toward the overall rate.

        Args:
            smoothing: Number of "pseudo-launches" at the overall hit rate
                added to every topic.
        """
        self.smoothing = smoothing

    def fit(self, data):
        """Learn each topic's historical hit rate.

        Args:
            data: Training DataFrame with topic_slugs and hit columns.

        Returns:
            The fitted baseline.
        """
        self.overall = data["hit"].mean()
        rows = [(topic, hit) for value, hit in zip(data["topic_slugs"], data["hit"]) for topic in topic_list(value)]
        table = pd.DataFrame(rows, columns=["topic", "hit"]).groupby("topic")["hit"].agg(["sum", "count"])
        self.rates = ((table["sum"] + self.smoothing * self.overall) / (table["count"] + self.smoothing)).to_dict()
        return self

    def score(self, data):
        """Score launches by the best historical rate among their topics.

        Args:
            data: DataFrame with a topic_slugs column.

        Returns:
            NumPy array of scores (historical hit rates).
        """
        return np.array([
            max([self.rates.get(topic, self.overall) for topic in topic_list(value)] or [self.overall])
            for value in data["topic_slugs"]
        ])


class PlaybookBaseline:
    """Non-AI rule: one point for each common piece of launch advice followed.

    Points: scheduled at 12:01 am Pacific (a full day to collect votes),
    launched on a weekend (fewer competitors), and a written description of
    at least 200 characters. Topic popularity breaks ties.
    """

    name = "Rule: launch playbook"

    def fit(self, data):
        """Learn the topic rates used only to break ties.

        Args:
            data: Training DataFrame.

        Returns:
            The fitted baseline.
        """
        self.tiebreak = TopicRateBaseline().fit(data)
        return self

    def score(self, data):
        """Count playbook points for each launch.

        Args:
            data: DataFrame with launched_at and description columns.

        Returns:
            NumPy array of scores (0 to 3 points plus a small tie-breaker).
        """
        features = structured_features(data)
        points = (features["at_midnight"] + features["is_weekend"]
                  + (data["description"].str.len() >= 200).astype(int))
        return points.to_numpy() + self.tiebreak.score(data)


class TextModel:
    """Logistic regression that reads the launch's words (TF-IDF) plus timing."""

    name = "ML: text model (TF-IDF + logistic regression)"

    def __init__(self, C=0.5, max_features=200_000):
        """Set regularization and vocabulary size.

        Args:
            C: Inverse regularization strength of the logistic regression.
            max_features: Maximum number of words and word pairs kept.
        """
        self.C = C
        self.max_features = max_features

    def _matrix(self, data, fit=False):
        """Build the sparse input matrix of word weights and scaled timing features.

        Args:
            data: DataFrame of launches.
            fit: Whether to learn the vocabulary and scaling from this data.

        Returns:
            SciPy sparse matrix with one row per launch.
        """
        text = launch_text(data)
        numbers = structured_features(data)
        if fit:
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), min_df=5, max_features=self.max_features,
                sublinear_tf=True, stop_words="english", strip_accents="unicode",
            )
            self.scaler = StandardScaler()
            words = self.vectorizer.fit_transform(text)
            scaled = self.scaler.fit_transform(numbers)
        else:
            words = self.vectorizer.transform(text)
            scaled = self.scaler.transform(numbers)
        return sparse.hstack([words, sparse.csr_matrix(scaled)]).tocsr()

    def fit(self, data):
        """Train on labeled launches.

        Args:
            data: Training DataFrame with a hit column.

        Returns:
            The fitted model.
        """
        self.model = LogisticRegression(C=self.C, max_iter=3000, solver="liblinear")
        self.model.fit(self._matrix(data, fit=True), data["hit"])
        return self

    def score(self, data):
        """Predict the probability that each launch is a hit.

        Args:
            data: DataFrame of launches.

        Returns:
            NumPy array of probabilities.
        """
        return self.model.predict_proba(self._matrix(data))[:, 1]

    def word_weights(self):
        """Return the learned weight of every word and word pair.

        Returns:
            Series of coefficients indexed by term, sorted from most negative
            to most positive.
        """
        terms = self.vectorizer.get_feature_names_out()
        return pd.Series(self.model.coef_[0][: len(terms)], index=terms).sort_values()


class BoostedModel:
    """Gradient-boosted trees on topics, timing and listing shape (no free text)."""

    name = "ML: gradient boosting (topics + timing, no text)"

    def __init__(self, learning_rate=0.05, max_iter=400, n_topics=150):
        """Set the boosting hyperparameters.

        Args:
            learning_rate: Shrinkage applied to each tree.
            max_iter: Number of boosting rounds.
            n_topics: Number of most common topics encoded as inputs.
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.n_topics = n_topics

    def _matrix(self, data):
        """Combine structured features and topic indicators.

        Args:
            data: DataFrame of launches.

        Returns:
            DataFrame of model inputs.
        """
        return pd.concat([structured_features(data), topic_matrix(data, self.topics)], axis=1)

    def fit(self, data):
        """Train on labeled launches.

        Args:
            data: Training DataFrame with a hit column.

        Returns:
            The fitted model.
        """
        self.topics = top_topics(data, self.n_topics)
        self.model = HistGradientBoostingClassifier(
            learning_rate=self.learning_rate, max_iter=self.max_iter,
            l2_regularization=1.0, random_state=RANDOM_STATE,
        )
        self.model.fit(self._matrix(data), data["hit"])
        return self

    def score(self, data):
        """Predict the probability that each launch is a hit.

        Args:
            data: DataFrame of launches.

        Returns:
            NumPy array of probabilities.
        """
        return self.model.predict_proba(self._matrix(data))[:, 1]


def _logit(probability):
    """Convert probabilities to log-odds, clipping away exact 0 and 1.

    Args:
        probability: Array of probabilities.

    Returns:
        NumPy array of log-odds.
    """
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


class CombinedModel:
    """Blend of the text model and the boosted model.

    Both models are trained on the training period. A small logistic
    regression, fit on the validation period, learns how much to trust each.
    """

    name = "ML: combined (text + boosting)"

    def __init__(self, text_model, boosted_model):
        """Store the two already-trained component models.

        Args:
            text_model: Fitted TextModel.
            boosted_model: Fitted BoostedModel.
        """
        self.text_model = text_model
        self.boosted_model = boosted_model

    def _inputs(self, data):
        """Stack the two component models' log-odds as blending inputs.

        Args:
            data: DataFrame of launches.

        Returns:
            Array with two columns, one per component model.
        """
        return np.column_stack([_logit(self.text_model.score(data)), _logit(self.boosted_model.score(data))])

    def fit(self, data):
        """Learn the blending weights.

        Args:
            data: Validation DataFrame with a hit column (not used to train the components).

        Returns:
            The fitted model.
        """
        self.blender = LogisticRegression().fit(self._inputs(data), data["hit"])
        return self

    def score(self, data):
        """Predict the probability that each launch is a hit.

        Args:
            data: DataFrame of launches.

        Returns:
            NumPy array of probabilities.
        """
        return self.blender.predict_proba(self._inputs(data))[:, 1]
