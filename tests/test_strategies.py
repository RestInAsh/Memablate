from memablate.config import Config
from memablate.data import Sample
from memablate.llm import MockLLM
from memablate.strategies import BM25, build_full, build_retrieval, build_summary


def make_sample(n_turns: int = 12) -> Sample:
    turns = []
    for i in range(n_turns):
        role = "user" if i % 2 == 0 else "assistant"
        turns.append({"role": role, "content": f"turn {i}"})
    turns[0] = {"role": "user", "content": "I lent my projector to Marco."}
    turns[7] = {"role": "assistant", "content": "Marco moved to Chengdu last year."}
    return Sample(
        id="t1",
        conversation=turns,
        question="Which city does Marco live in?",
        answer="Chengdu",
        qtype="multi-hop",
    )


def test_full_keeps_all_turns():
    sample = make_sample()
    messages, extra = build_full(sample, Config(), MockLLM())
    assert extra == 0
    # system + 12 turns + 1 question
    assert len(messages) == 14
    assert messages[-1]["content"].startswith("Question:")
    assert any("Chengdu" in m["content"] for m in messages)


def test_retrieval_limits_context_and_finds_evidence():
    cfg = Config(chunk_size=4, top_k=2)
    messages, extra = build_retrieval(make_sample(), cfg, MockLLM())
    assert extra == 0
    excerpts = messages[1]["content"]
    assert "Chengdu" in excerpts  # 关键片段被召回
    assert excerpts.count("[excerpt") == 2


def test_summary_keeps_recent_turns_and_counts_summary_cost():
    cfg = Config(recent_turns=4)
    messages, extra = build_summary(make_sample(12), cfg, MockLLM())
    assert extra > 0  # 摘要调用被计入成本
    assert messages[1]["role"] == "system"
    assert "Summary" in messages[1]["content"]
    # system + summary + 4 recent + question
    assert len(messages) == 7


def test_bm25_ranks_relevant_chunk_first():
    docs = [
        "I went to the market and bought apples.",
        "Marco moved to Chengdu last year.",
        "The weather has been rainy all week.",
    ]
    bm = BM25(docs)
    scores = bm.scores("Which city does Marco live in?")
    assert scores.index(max(scores)) == 1
