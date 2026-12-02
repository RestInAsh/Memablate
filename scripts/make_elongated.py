"""生成拉长版合成数据（60 turns）。

原合成数据只有 16 turns，太短导致 full 的 token 根本没膨胀起来，
三种策略的成本差异显现不出来。

拉长版的策略：
- 把对话里的「闲聊轮次」从 2 轮增加到 6 轮（共 60 turns ≈ 15 分钟对话）
- 保留多实体、多时间点、多本书/主题 的结构
- 答案仍然逐字存在，不引入 flash 答不动的推理
"""

import json
import random
from pathlib import Path

SEED = 20251201
rng = random.Random(SEED)

# 固定配对：书 ↔ 主题（避免生成「The Martian 讲 focus」这种事实错误）
BOOK_TOPICS = {
    "The Overstory": "trees",
    "Sapiens": "human history",
    "Deep Work": "focus",
    "The Martian": "space survival",
    "Educated": "education",
}
BOOKS = list(BOOK_TOPICS)

# 闲聊素材（重复出现，让对话看起来忙而不是空）
CHITCHAT_USER = [
    "This week has been really busy at work.",
    "The weather has been terrible all week.",
    "My phone battery is almost dead, one moment.",
    "I still need to renew my passport before summer.",
    "I think I need more coffee before we continue.",
    "Anyway, the weather has been terrible all week.",
    "This week has been really busy at work.",
    "My phone battery is almost dead, one moment.",
]
CHITCHAT_ASSI = [
    "Fair enough.",
    "I'll keep that in mind.",
    "Better do it early.",
    "Understood.",
    "That sounds reasonable.",
    "No problem, take your time.",
    "That sounds reasonable.",
    "Understood.",
]

PEOPLE = ["Caroline", "Melanie", "Daniel", "Yuki", "Priya"]
CITIES = ["Toronto", "Nairobi", "Seoul", "São Paulo", "Copenhagen"]
ACTIVITIES = ["rock climbing", "Spanish lessons", "pottery classes", "jogging", "ballet"]
PETS = ["dog", "cat", "rabbit", "parrot"]
YEARS = ["2020", "2021", "2022", "2023"]
MONTHS_DATES = [
    "January 2024", "February 2024", "March 2024", "April 2024",
    "May 2024", "June 2024", "July 2024", "August 2024",
    "September 2024", "October 2024", "November 2024", "December 2024",
]
COMPANIES = ["Tencent", "ByteDance", "Samsung", "Tesla", "Shopify"]
AMOUNTS = ["320", "450", "540", "690", "810"]


def chitchat_block(rng: random.Random, n: int = 6, st: int = 0) -> list[dict]:
    """一段闲聊块：n 轮交替 user/assistant。"""
    turns = []
    for i in range(n):
        u = CHITCHAT_USER[(st + i) % len(CHITCHAT_USER)]
        a = CHITCHAT_ASSI[(st + i) % len(CHITCHAT_ASSI)]
        turns.append({"role": "user", "content": u})
        turns.append({"role": "assistant", "content": a})
    return turns


def sample_single_hop(rng, base: int) -> dict:
    """单实体问题（金额/地点）。"""
    p = rng.choice(PEOPLE)
    amt = rng.choice(AMOUNTS)
    turns = [{"role": "user", "content": f"{p} paid ${amt} for their new laptop."}]
    question = f"How much did {p} pay for the laptop?"
    return turns, question, amt, "single-hop"


def sample_multi_hop(rng, base: int) -> dict:
    """多实体问题：A → B → C。"""
    p1 = rng.choice(PEOPLE)
    p2 = rng.choice([x for x in PEOPLE if x != p1])
    co = rng.choice(COMPANIES)
    turns = [
        {"role": "user", "content": f"My manager is {p1}."},
        {"role": "assistant", "content": f"{p1} is your manager."},
    ]
    turns += chitchat_block(rng, 4, base)
    turns.append({"role": "user", "content": f"{p1} used to work at {co}."})
    turns.append({"role": "assistant", "content": f"{p1} was at {co}."})
    question = f"Where did {p1} work before?"
    return turns, question, co, "multi-hop"


def sample_temporal(rng, base: int) -> dict:
    """时间比较问题：两个活动两个时间。"""
    acts = rng.sample(ACTIVITIES, 2)
    months = rng.sample(MONTHS_DATES, 2)
    # 确保较早的在前面
    idx_a = MONTHS_DATES.index(months[0])
    idx_b = MONTHS_DATES.index(months[1])
    if idx_a > idx_b:
        acts = acts[::-1]
        months = months[::-1]
    turns = [
        {"role": "user", "content": f"I started learning {acts[0]} in {months[0]}."},
        {"role": "assistant", "content": f"{acts[0]} since {months[0]}."},
    ]
    turns += chitchat_block(rng, 4, base)
    turns.append({"role": "user", "content": f"I started learning {acts[1]} in {months[1]}."})
    turns.append({"role": "assistant", "content": f"{acts[1]} since {months[1]}."})
    question = f"Which did I start earlier, {acts[0]} or {acts[1]}?"
    return turns, question, acts[0], "temporal"


def sample_book_topic(rng, base: int) -> dict:
    """书的主题（单实体）。"""
    book = rng.choice(BOOKS)
    topic = BOOK_TOPICS[book]
    turns = [
        {"role": "user", "content": f"I've been reading {book} lately."},
        {"role": "assistant", "content": f"How is {book}?"},
    ]
    turns += chitchat_block(rng, 4, base)
    turns.append({"role": "user", "content": f"{book} is really about {topic}."})
    turns.append({"role": "assistant", "content": f"{topic} sounds interesting."})
    question = f"What is {book} about?"
    return turns, question, topic, "single-hop"


def sample_pet_city(rng, base: int) -> dict:
    """多实体：某人在某城市养了某宠物。"""
    p = rng.choice(PEOPLE)
    city = rng.choice(CITIES)
    pet = rng.choice(PETS)
    turns = [
        {"role": "user", "content": f"{p} moved to {city} last year."},
        {"role": "assistant", "content": f"{p} in {city} now."},
    ]
    turns += chitchat_block(rng, 3, base)
    turns.append({"role": "user", "content": f"{p} also got a {pet} recently."})
    turns.append({"role": "assistant", "content": f"{pet} is cute."})
    question = f"Where does {p} live?"
    return turns, question, city, "single-hop"


GENERATORS = [sample_single_hop, sample_multi_hop, sample_temporal, sample_book_topic, sample_pet_city]


def make_sample(rng, idx: int) -> dict:
    gen = rng.choice(GENERATORS)
    turns, question, answer, qtype = gen(rng, idx * 7)
    # 再加 1-2 段闲聊把对话拉长（答案仍然在倒数几段，检索和摘要都得跨过长上下文才能捞到）
    turns += chitchat_block(rng, rng.choice([6, 8, 10]), idx * 11 + 3)
    turns += chitchat_block(rng, rng.choice([4, 6]), idx * 11 + 7)
    return {
        "id": f"elong_{idx:03d}",
        "conversation": turns,
        "question": question,
        "answer": answer,
        "qtype": qtype,
    }


def main():
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic_elongated.jsonl"
    rng_local = random.Random(SEED)
    with open(out, "w", encoding="utf-8") as f:
        for i in range(50):
            row = make_sample(rng_local, i)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 打印一些统计
    avg_turns = 0
    avg_qchars = 0
    qtype_count = {}
    with open(out, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            avg_turns += len(r["conversation"])
            avg_qchars += len(r["question"])
            qtype_count[r["qtype"]] = qtype_count.get(r["qtype"], 0) + 1
    print(f"wrote 50 samples -> {out}")
    print(f"  avg turns: {avg_turns/50:.1f}")
    print(f"  qtype dist: {qtype_count}")
    print(f"  first sample turns={avg_turns}")


if __name__ == "__main__":
    main()
