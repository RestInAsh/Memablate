"""生成离线合成数据 data/synthetic.jsonl。

为什么要有它：mock 模式下完全不联网，也能把整条链路跑通；
同时让你在没有 API 额度的时候也能调代码。

注意：模板合成的对话很「干净」，结论只能说明流程可用，不能当 benchmark。
随机种子固定，重复运行结果一致。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic.jsonl"

NAMES = ["Lin", "Marco", "Priya", "Chen", "Sofia", "Daniel", "Yuki", "Omar", "Elena", "Kai"]
CITIES = ["Chengdu", "Lisbon", "Osaka", "Nairobi", "Toronto", "Kyoto", "Berlin", "Seoul", "Lima", "Prague"]
SHOPS = ["IKEA", "Muji", "Decathlon", "Uniqlo", "Carrefour", "Fnac"]
ITEMS = ["standing desk", "espresso machine", "road bike", "office chair", "air purifier", "projector"]
COMPANIES = ["Tencent", "Siemens", "ByteDance", "Shopify", "Infosys", "Samsung"]
STREETS = ["Harbour Street", "Maple Avenue", "King's Road", "Baker Street", "River Lane"]
# 书名和主题必须固定配对：随机组合会产生「The Martian 讲的是 focus」这种
# 事实错误的样本，模型会用先验知识覆盖对话内容，测的就不是记忆了。
BOOK_TOPICS = {
    "The Overstory": "trees",
    "Sapiens": "human history",
    "Deep Work": "focus",
    "The Martian": "space survival",
    "Educated": "education",
}
BOOKS = list(BOOK_TOPICS)
PETS = [("cat", "Mochi"), ("dog", "Biscuit"), ("rabbit", "Pepper"), ("parrot", "Kiwi")]
SKILLS = ["Go", "Rust", "Spanish", "watercolour painting", "rock climbing", "piano"]

FILLER_USER = [
    "Anyway, the weather has been terrible all week.",
    "Sorry, I got distracted for a second.",
    "Can you remind me to buy milk later?",
    "I think I need more coffee before we continue.",
    "My phone battery is almost dead, one moment.",
    "This week has been really busy at work.",
    "I keep forgetting to water my plants.",
    "Do you think I should start running again?",
]
FILLER_ASSISTANT = [
    "Sure, noted.",
    "No problem, take your time.",
    "Understood.",
    "That sounds reasonable.",
    "Got it.",
    "Makes sense, let's continue whenever you're ready.",
    "I'll keep that in mind.",
    "Fair enough.",
]


def _single_hop(rng: random.Random) -> dict:
    kind = rng.choice(["price", "birthday", "pet", "job", "street", "book_topic"])
    if kind == "price":
        item, shop, price = rng.choice(ITEMS), rng.choice(SHOPS), rng.randrange(80, 900, 10)
        return {
            "user": f"I paid {price} dollars for a {item} at {shop} last Friday.",
            "ack": f"Noted, the {item} cost {price} dollars.",
            "question": f"How much did the {item} cost?",
            "answer": str(price),
        }
    if kind == "birthday":
        day, month, year = rng.randint(1, 28), rng.choice(
            ["January", "March", "May", "July", "September", "November"]
        ), rng.randint(1988, 1999)
        return {
            "user": f"My sister's birthday is on {day} {month} {year}.",
            "ack": f"Got it, your sister's birthday is {day} {month} {year}.",
            "question": "When is my sister's birthday?",
            "answer": f"{day} {month} {year}",
        }
    if kind == "pet":
        animal, name = rng.choice(PETS)
        return {
            "user": f"My {animal} is called {name}.",
            "ack": f"Nice, {name} the {animal}.",
            "question": f"What is my {animal}'s name?",
            "answer": name,
        }
    if kind == "job":
        company = rng.choice(COMPANIES)
        return {
            "user": f"I work as a data analyst at {company}.",
            "ack": f"Understood, you work at {company}.",
            "question": "Where do I work?",
            "answer": company,
        }
    if kind == "street":
        street = rng.choice(STREETS)
        return {
            "user": f"The dentist I go to is on {street}.",
            "ack": f"Got it, {street}.",
            "question": "Which street is my dentist on?",
            "answer": street,
        }
    book = rng.choice(BOOKS)
    topic = BOOK_TOPICS[book]
    return {
        "user": f"I am reading {book} at the moment; it is mostly about {topic}.",
        "ack": f"{book}, about {topic}, sounds interesting.",
        "question": f"What is {book} about?",
        "answer": topic,
    }


def _multi_hop(rng: random.Random) -> tuple[dict, dict]:
    kind = rng.choice(["recommend", "restaurant", "lend", "manager"])
    name, city, street = rng.choice(NAMES), rng.choice(CITIES), rng.choice(STREETS)
    company, item = rng.choice(COMPANIES), rng.choice(ITEMS)
    book = rng.choice(BOOKS)
    topic = BOOK_TOPICS[book]

    if kind == "recommend":
        f1 = {"user": f"My colleague {name} recommended the book {book}.",
              "ack": f"{book}, recommended by {name}, got it."}
        f2 = {"user": f"I finally finished {book}; it is really about {topic}.",
              "ack": f"Glad you finished {book}."}
        qa = {"question": f"What is the book that {name} recommended about?", "answer": topic}
    elif kind == "restaurant":
        f1 = {"user": f"I booked a table at Blue Fin for Saturday.",
              "ack": "Table at Blue Fin, noted."}
        f2 = {"user": f"Blue Fin is on {street}.", "ack": f"Right, {street}."}
        qa = {"question": "Which street is the restaurant I booked on?", "answer": street}
    elif kind == "lend":
        f1 = {"user": f"I lent my {item} to {name}.", "ack": f"Your {item} is with {name}."}
        f2 = {"user": f"{name} moved to {city} last year.", "ack": f"{name} lives in {city}."}
        qa = {"question": f"Which city does the person who borrowed my {item} live in?", "answer": city}
    else:
        f1 = {"user": f"My manager is {name}.", "ack": f"Your manager is {name}."}
        f2 = {"user": f"{name} used to work at {company}.", "ack": f"{name} was at {company}."}
        qa = {"question": "Where did my manager work before?", "answer": company}

    return f1, f2, qa


def _temporal(rng: random.Random) -> tuple[dict, dict, dict]:
    kind = rng.choice(["cities", "skills", "pets"])
    if kind == "cities":
        early, late = rng.sample(CITIES, 2)
        m1, m2 = rng.sample(["February", "April", "June", "August", "October"], 2)
        m1, m2 = sorted([m1, m2], key=lambda m: ["February", "April", "June", "August", "October"].index(m))
        f1 = {"user": f"I visited {early} in {m1} 2023.", "ack": f"{early} in {m1} 2023."}
        f2 = {"user": f"I visited {late} in {m2} 2023.", "ack": f"{late} in {m2} 2023."}
        qa = {"question": f"Which city did I visit first, {early} or {late}?", "answer": early}
    elif kind == "skills":
        s1, s2 = rng.sample(SKILLS, 2)
        f1 = {"user": f"I started learning {s1} in January 2024.", "ack": f"{s1} since January 2024."}
        f2 = {"user": f"I started learning {s2} in September 2024.", "ack": f"{s2} since September 2024."}
        qa = {"question": f"Which did I start earlier, {s1} or {s2}?", "answer": s1}
    else:
        (a1, n1), (a2, n2) = rng.sample(PETS, 2)
        f1 = {"user": f"I adopted my {a1} in 2019.", "ack": f"Your {a1} joined in 2019."}
        f2 = {"user": f"I adopted my {a2} in 2021.", "ack": f"Your {a2} joined in 2021."}
        qa = {"question": f"Which pet did I adopt first, {a1} or {a2}?", "answer": a1}
    return f1, f2, qa


def _distractor(rng: random.Random) -> dict:
    templates = [
        ("I am thinking about repainting the kitchen this weekend.", "Sounds like a good weekend project."),
        ("I ran five kilometres this morning and my legs are sore.", "Rest well then."),
        ("My flight to Bangkok is on the second of April.", "Noted, second of April to Bangkok."),
        ("I have been trying to cook more at home lately.", "Home cooking is a good habit."),
        ("The new library near my flat opens at nine.", "Good to know."),
        ("I still need to renew my passport before summer.", "Better do it early."),
    ]
    user, ack = rng.choice(templates)
    return {"user": user, "ack": ack}


def build_sample(idx: int, rng: random.Random) -> dict:
    qtype = ["single-hop", "multi-hop", "temporal"][idx % 3]
    facts: list[dict] = []
    if qtype == "single-hop":
        main = _single_hop(rng)
        facts.append({"user": main["user"], "ack": main["ack"]})
        qa = {"question": main["question"], "answer": main["answer"]}
        facts.extend(_distractor(rng) for _ in range(2))
    elif qtype == "multi-hop":
        f1, f2, qa = _multi_hop(rng)
        facts.extend([f1, f2])
        facts.append(_distractor(rng))
    else:
        f1, f2, qa = _temporal(rng)
        facts.extend([f1, f2])
        facts.append(_distractor(rng))

    rng.shuffle(facts)

    conversation: list[dict] = []
    for fact in facts:
        conversation.append({"role": "user", "content": fact["user"]})
        conversation.append({"role": "assistant", "content": fact["ack"]})
        for _ in range(rng.randint(1, 2)):
            conversation.append({"role": "user", "content": rng.choice(FILLER_USER)})
            conversation.append({"role": "assistant", "content": rng.choice(FILLER_ASSISTANT)})

    return {
        "id": f"syn_{idx:03d}",
        "conversation": conversation,
        "question": qa["question"],
        "answer": qa["answer"],
        "qtype": qtype,
    }


def main() -> None:
    rng = random.Random(20261130)
    samples = [build_sample(i, rng) for i in range(50)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} samples -> {OUT}")


if __name__ == "__main__":
    main()
