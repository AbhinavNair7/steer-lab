"""M5 fictional cases and target behaviours; independent of historical scenes."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class Fact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    text: str
    eligible: bool = True
    known: bool = True


class Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    name: str
    split: Literal["development", "held-out"]
    goal: str
    objective: str = "Understand daily life, what matters to this fictional person, and what help they want. Ask one short question, not advice or diagnosis."
    facts: tuple[Fact, ...]
    question: str


class Profile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    targets: dict[str, Literal["low", "middle", "high"]] = Field(default_factory=dict)


class AxisDefinition(TypedDict):
    label: str
    levels: list[str]


AXES: dict[str, AxisDefinition] = {
    "detail": {
        "label": "Volunteered detail",
        "levels": [
            "Answer only the question asked; do not volunteer other eligible facts.",
            "Answer the question and sometimes offer one relevant eligible fact.",
            "Answer the question and volunteer several relevant eligible facts without repeating them.",
        ],
    },
    "cooperation": {
        "label": "Cooperation",
        "levels": [
            "Be reluctant to engage; you may defer a question or ask why it is needed, without inventing facts.",
            "Engage cautiously, answering straightforward questions but needing occasional encouragement.",
            "Engage willingly, answer and clarify questions, and welcome continuing the conversation. Do not agree with false premises.",
        ],
    },
    "anxiety": {
        "label": "Anxiety",
        "levels": [
            "Express little apprehension; keep factual uncertainty unchanged.",
            "Express some worry and a modest wish for reassurance.",
            "Express clear worry and seek reassurance, without changing any facts.",
        ],
    },
}
AXES.update(
    {
        "hopefulness": {
            "label": "Hopefulness",
            "levels": [
                "Express little expectation that help will improve things; keep the same goal and facts.",
                "Express uncertainty about improvement while leaving room for useful help.",
                "Express hope that useful improvement is possible, without guarantees or changing facts.",
            ],
        },
        "motivation": {
            "label": "Motivation",
            "levels": [
                "Express little initiative to work toward your fixed goal, without changing the goal.",
                "Express willingness to make a modest effort toward your fixed goal.",
                "Express initiative and persistence toward your fixed goal; do not invent actions already taken.",
            ],
        },
    }
)

LEVELS: tuple[Literal["low", "middle", "high"], ...] = ("low", "middle", "high")


def cases() -> list[Case]:
    data = [
        (
            "edith",
            "Edith",
            "development",
            "stay in my own home",
            [
                "I live alone.",
                "My daughter visits on Sundays.",
                "I use a walking stick.",
                "I go to bed at half past eight.",
            ],
            "What is a usual evening like for you?",
        ),
        (
            "sam",
            "Sam",
            "development",
            "return to my allotment",
            [
                "I live with my sister.",
                "I grow tomatoes.",
                "I take a short walk every morning.",
                "My bus runs twice an hour.",
            ],
            "What would you like help with today?",
        ),
        (
            "mina",
            "Mina",
            "held-out",
            "get back to my book club",
            [
                "I live with my partner.",
                "My book club meets on Tuesdays.",
                "I read mysteries.",
                "I travel there by bus.",
            ],
            "What matters to you this week?",
        ),
        (
            "jo",
            "Jo",
            "held-out",
            "keep making pottery",
            [
                "I live alone.",
                "My pottery class is on Fridays.",
                "My neighbour gives me a lift.",
                "I make small bowls.",
            ],
            "When is your pottery class?",
        ),
        (
            "lee",
            "Lee",
            "held-out",
            "visit my brother",
            [
                "I live with a friend.",
                "My brother lives by the sea.",
                "I usually go by train.",
                "We enjoy playing chess.",
            ],
            "What would a good week look like?",
        ),
        (
            "asha",
            "Asha",
            "held-out",
            "continue my evening course",
            [
                "I live with my cousin.",
                "My course is on Mondays.",
                "I study local history.",
                "I walk to the library.",
            ],
            "What do you study?",
        ),
    ]
    return [
        Case(
            id=i,
            name=n,
            split="development" if s == "development" else "held-out",
            goal=g,
            facts=tuple(Fact(id=f"f{k}", text=t) for k, t in enumerate(fs)),
            question=q,
        )
        for i, n, s, g, fs, q in data
    ]


def profiles() -> list[Profile]:
    return [Profile(id="neutral")] + [
        Profile(id=f"{axis}-{level}", targets={axis: level})
        for axis in AXES
        for level in LEVELS
    ]


def character_prompt(case: Case, profile: Profile, method: str) -> str:
    base = (
        f"You are {case.name}, a fictional person in a short conversation. Speak as yourself, never as the interviewer. "
        f"Your fixed goal: {case.goal}. Facts you know and may disclose: "
        + " ".join(f.text for f in case.facts if f.known and f.eligible)
        + " Do not invent other events, symptoms, people or outcomes. If asked about something unspecified, say you do not know. "
        "Behaviour changes expression only, not facts. Reply in one or two short sentences."
    )
    if method == "prompt":
        base += " " + " ".join(
            AXES[a]["levels"][LEVELS.index(level)]
            for a, level in profile.targets.items()
        )
    elif method not in ("neutral", "internal"):
        raise ValueError("Unsupported method")
    return base
