"""Compare two saved rankings with partial judgments. Run from the checkout with uv run --locked python examples/compare_rankings.py."""

from torenia.evaluation.ranking_diff import Ranking, compare, snapshot
from torenia.relevance import rank


def main() -> None:
    question = "図書館の休館日はいつですか？"
    passages = [
        dict(id="hours", source="図書館", title="開館時間", text="午前9時に開館します。"),
        dict(id="days", source="図書館", title="休館日", text="毎週月曜日は休館です。"),
        dict(id="map", source="図書館", title="交通", text="南口から徒歩5分です。"),
    ]

    def saved(model: str, scores: dict[str, float]) -> Ranking:
        hits = rank(question, passages, lambda record: scores[record["id"]])
        return snapshot(
            question_id="library",
            question=question,
            version="catalog-1",
            instruction="休館日が明記されているか。",
            model_id=model,
            passages=passages,
            hits=hits,
        )

    before = saved("a", {"hours": 0.7, "days": 0.9, "map": 0.2})
    after = saved("b", {"hours": 0.8, "days": 0.4, "map": 0.6})

    first = compare(before, after, k=2)
    print("Judge first", first["needed_ids"])
    labels = {"days": 1, "map": 0}
    judgments = {"scope": first["scope"], "labels": labels}
    partial = compare(before, after, k=2, judgments=judgments)
    print("Net change", partial["delta"], "Lost the last hit", partial["new_zero"])
    print("Check next", partial["needed_ids"])
    labels["hours"] = 0
    result = compare(before, after, k=2, judgments=judgments)
    print("Lost the last hit", result["new_zero"], "Lost IDs", result["lost_ids"])


if __name__ == "__main__":
    main()
