import json
from functools import cache
from importlib.resources import files

from pydantic import BaseModel, Field, model_validator
from sklearn.feature_extraction.text import TfidfVectorizer


class Run(BaseModel):
    task: str
    seed: int
    episodes: int = Field(gt=0)
    successes: int = Field(ge=0)
    collision_failures: int = Field(ge=0)
    timeouts: int = Field(ge=0)
    median_inference_ms: float = Field(gt=0, allow_inf_nan=False)
    mean_forward_calls: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_counts(self):
        if self.successes + self.collision_failures + self.timeouts > self.episodes:
            raise ValueError("Episode outcome counts exceed the number of episodes")
        return self


class RunPair(BaseModel):
    candidate_id: str
    baseline_id: str
    candidate: Run
    baseline: Run


class Passage(BaseModel):
    id: str
    title: str
    body: str
    score: float


class SearchResults(BaseModel):
    passages: list[Passage]


def load_data(name):
    return json.loads(files("simtrace").joinpath("data", name).read_text(encoding="utf-8"))


@cache
def runs():
    return {key: Run.model_validate(value) for key, value in load_data("runs.json").items()}


def compare(candidate_id: str, baseline_id: str) -> RunPair:
    records = runs()
    try:
        candidate, baseline = records[candidate_id], records[baseline_id]
    except KeyError as exc:
        raise ValueError(f"Unknown run ID: {exc.args[0]}. Available: {', '.join(records)}") from None
    if (candidate.task, candidate.seed, candidate.episodes) != (
        baseline.task, baseline.seed, baseline.episodes
    ):
        raise ValueError("Task, seed and episode count must match before comparison.")
    return RunPair(candidate_id=candidate_id, baseline_id=baseline_id,
                   candidate=candidate, baseline=baseline)


@cache
def manual_index():
    manual = load_data("manual.json")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(
        [f"{item['title']} {item['keywords']} {item['body']}" for item in manual]
    )
    return manual, vectorizer, matrix


def search(query: str, limit: int = 3) -> SearchResults:
    if not 1 <= limit <= 6:
        raise ValueError("Limit must be between 1 and 6")
    if not query.strip() or len(query) > 1600:
        raise ValueError("Query must contain between 1 and 1600 characters")
    manual, vectorizer, matrix = manual_index()
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    ranked = sorted(range(len(manual)), key=lambda idx: (-scores[idx], manual[idx]["id"]))
    return SearchResults(passages=[
        Passage(id=manual[idx]["id"], title=manual[idx]["title"],
                body=manual[idx]["body"], score=float(scores[idx]))
        for idx in ranked[:limit] if scores[idx] >= 0.02
    ])
