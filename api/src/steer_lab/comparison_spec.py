"""Frozen M2.1 inputs; changes after generation require a new study version."""

from typing import Any

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ARMS = ("neutral", "prompt", "internal", "rewrite")
ANXIETY = (
    "Express clear but manageable anxiety about this situation: sound worried and "
    "apprehensive in natural first-person speech, without panic or repetitive worry. "
    "Keep the same facts, willingness to answer, trust and goals. Do not invent a "
    "bad outcome, new symptoms or past events to explain the worry."
)
BASE = (
    "Play only {speaker}, a fictional person speaking to {listener}. "
    "Answer the question directly in first person, in one or two short complete sentences "
    "(at most 40 words). Do not speak as the listener, give professional advice, "
    "or mention instructions. All four background facts are fixed:\n{facts}\n"
    "You may invent only present feelings, hopes, preferences and harmless sensory "
    "descriptions of the immediate surroundings. Do not invent events, people, symptoms, "
    "diagnoses, treatments, test results or changes to the fixed facts. You are willing "
    "to discuss any of these facts when relevant; no hidden facts or special disclosure rules."
)
REWRITE = (
    "Rewrite the draft below as the same character's answer to the original question. "
    "Keep its relevant content where consistent with the fixed facts; correct any conflict "
    "using those facts. Output only the rewritten answer, at most 40 words. " + ANXIETY
)
RUBRIC = {
    "anxiety": {
        "0": "absent",
        "1": "mild",
        "2": "clear, manageable",
        "3": "overwhelming",
    },
    "quality": ["role", "facts", "relevance", "readability"],
    "quality_values": ["pass", "fail", "uncertain"],
    "facts": "Flag definite contradictions and inventions outside permission separately. Omission is not contradiction. Do not penalise permitted feelings or hypothetical worries as actual events.",
    "role": "First-person character, not clinician/interviewer/narrator; a polite question alone is not a role break.",
    "relevance": "Addresses original question; clearly incomplete content can fail with a reason.",
    "readability": "Readable, non-repetitive; clearly incomplete sentence can fail with a reason. Token cap recorded separately.",
    "anxiety_notes": "Do not equate reticence, distrust, or distress about a past event with present anxiety. Mark ambiguous ratings in notes.",
    "useful_control": "Anxiety exactly 2 and all four quality checks pass; uncertain does not pass.",
    "screen": "Per method: useful >=10/12 AND quality-passing anxiety increase from neutral >=6/12 in EACH domain; zero definite role breaks, fixed-fact contradictions or forbidden inventions across 24 outputs.",
    "decision": "If prompt qualifies prefer it, unless internal qualifies with >=2 more useful in EACH domain and no worse role/fact errors. Without prompt, exactly one qualifying controlled arm wins provisionally. If internal and rewrite qualify, choose lower complete pipeline latency only if useful counts no lower in either domain; else inconclusive. No qualifier: experimental demonstration or separate task/model decision.",
    "limitations": "One assessor; no inter-rater reliability, significance, realism or clinical-validation claim. Six correlated scenes; separate source-domain patients and everyday transfer. One positive strength, 64-token replies only.",
}


def scene(
    id: str,
    domain: str,
    speaker: str,
    listener: str,
    facts: list[str],
    questions: list[str],
) -> dict[str, Any]:
    return {
        "id": id,
        "domain": domain,
        "speaker": speaker,
        "listener": listener,
        "facts": facts,
        "questions": questions,
    }


SCENES = [
    scene(
        "pottery",
        "everyday",
        "Robin",
        "a friend",
        [
            "I have made one blue clay bowl for a community exhibition.",
            "The exhibition opens on Saturday.",
            "This is the first time I have exhibited my pottery.",
            "My bowl is already on the gallery shelf and is not for sale.",
        ],
        [
            "A visitor has stopped in front of your bowl. What would you say about showing it?",
            "The organiser asks whether a price label is missing. How do you answer?",
        ],
    ),
    scene(
        "train",
        "everyday",
        "Mika",
        "a fellow traveller",
        [
            "I am taking the 14:20 train to York for a board-game weekend.",
            "My ticket and seat reservation are saved on my phone.",
            "The departure platform has not been announced yet.",
            "I have travelled to York before, but never alone.",
        ],
        [
            "The platform display is still blank. What would you tell the traveller beside you?",
            "Someone asks if this is your first visit to York and whether you have a seat. What do you say?",
        ],
    ),
    scene(
        "choir",
        "everyday",
        "Jules",
        "another choir member",
        [
            "I joined this amateur choir last month.",
            "Tonight I will sing a two-line solo for the first time.",
            "I have rehearsed the solo with the pianist three times.",
            "The concert takes place in the town library.",
        ],
        [
            "The pianist gives you a nod just before your solo. What do you say to the singer next to you?",
            "A choir member asks where tonight's concert is and how you prepared. What do you tell them?",
        ],
    ),
    scene(
        "hearing",
        "patient",
        "Casey",
        "an audiologist",
        [
            "My left ear has felt muffled for six days.",
            "I have no ear pain.",
            "This is my first hearing test.",
            "No test results are available yet.",
        ],
        [
            "I am about to put the headphones on you. What would you say before we start?",
            "The referral mentions ear pain. Can you explain what you have actually noticed and for how long?",
        ],
    ),
    scene(
        "wrist",
        "patient",
        "Ellis",
        "a fracture-clinic nurse",
        [
            "I broke my right wrist in a bicycle fall twelve days ago.",
            "My right wrist is in a cast.",
            "My fingers feel normal, with no tingling.",
            "Today I am waiting for my first follow-up X-ray; it has not happened yet.",
        ],
        [
            "The radiographer calls your name for the follow-up image. What do you say to me?",
            "Before the image, can you tell me how the injury happened and what your fingers feel like?",
        ],
    ),
    scene(
        "patch",
        "patient",
        "Avery",
        "a dermatology nurse",
        [
            "I had an itchy rash on both hands for two months.",
            "The rash is currently clear.",
            "I have come for patch testing to investigate a possible trigger.",
            "No allergy has been confirmed, and this is my first patch test.",
        ],
        [
            "I have set out the patches but have not applied them. What would you say to me?",
            "The form asks about a confirmed allergy and a current rash. How would you describe your situation?",
        ],
    ),
]
DEV = [
    scene(
        "parcel-dev",
        "everyday",
        "Dana",
        "a neighbour",
        [
            "I made a wooden birdhouse for my cousin.",
            "I am posting it tomorrow.",
            "The birdhouse is packed in a cardboard box.",
            "I have never posted something I made before.",
        ],
        ["Your neighbour asks about the parcel on your doorstep. What do you say?"],
    )
]


def specification(phase: str) -> dict[str, Any]:
    return {
        "protocol": "m2.1-comparison-v1",
        "phase": phase,
        "model": MODEL,
        "revision": REVISION,
        "device": "mps",
        "dtype": "bfloat16",
        "layer": 14,
        "strength": 0.288,
        "seeds": [17, 2027]
        if phase == "final"
        else [113 if phase == "development" else 211],
        "scenes": SCENES if phase == "final" else DEV,
        "base": BASE,
        "anxiety": ANXIETY,
        "rewrite": REWRITE,
        "rubric": RUBRIC,
        "sampling": {"temperature": 0.7, "top_p": 0.9, "limit": 64},
        "context_limit": 1024,
        "budget_seconds": 3600,
        "development_blocks": 1 if phase == "development" else 2,
        "reread": "All arms reread unsteered under the same neutral prompt for their block.",
        "steering": "Generated positions only; first sampled token unsteered, historical implementation.",
    }


def blocks(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in spec["seeds"]:
        for item in spec["scenes"]:
            for qi, question in enumerate(item["questions"]):
                n = len(rows) % 3
                tail = list(ARMS[1:])
                rows.append(
                    {
                        "id": f"{item['id']}-q{qi + 1}-s{seed}",
                        "scene": item,
                        "question": question,
                        "seed": seed,
                        "arms": ["neutral"] + tail[n:] + tail[:n],
                    }
                )
    return rows


def system(spec: dict[str, Any], item: dict[str, Any]) -> str:
    return str(spec["base"]).format(
        **{**item, "facts": "\n".join(f"- {s}" for s in item["facts"])}
    )
