"""Sample corpus: short workplace documents whose answers span documents.

Each multi-hop chain is split across documents on purpose — that is the real
failure mode (the answer depends on a relationship in another document).
Distractor documents share vocabulary with the chains so similarity search
has genuine competition; the baseline is not set up to fail.
"""
from .schemas import Document

DOCUMENTS = [
    Document("d01", "Churn findings",
             "Q3 Churn Study reported Slow Onboarding Delays. Customers abandoned "
             "setup before reaching the first dashboard, and churn rose in month one."),
    Document("d02", "Account decision",
             "Slow Onboarding Delays influenced Harbor Retail Renewal. The account "
             "team added guided training and a ninety day success plan."),
    Document("d03", "Churn distractors",
             "Q3 Churn Study reviewed Pricing Complaints. Pricing complaints and "
             "churn comments filled the survey, but pricing was not the main driver."),
    Document("d04", "Outage report",
             "Atlas Database Outage caused Checkout Failures. Shoppers could not "
             "complete purchases for three hours during the evening peak."),
    Document("d05", "Engineering plan",
             "Checkout Failures triggered Platform Rewrite Proposal. Engineers "
             "proposed splitting checkout from the shared database."),
    Document("d06", "Database maintenance",
             "Atlas Database Outage reviewed Backup Restore Process. Backup "
             "restore drills for the database now run every week."),
    Document("d07", "Security review",
             "Vendor Security Audit blocked Northwind Integration Launch. The "
             "audit found stale access tokens in the partner connection."),
    Document("d08", "Launch dependency",
             "Northwind Integration Launch depends on Identity Service Upgrade. "
             "The upgrade rotates partner tokens automatically."),
    Document("d09", "Audit schedule",
             "Vendor Security Audit reviewed Office Access Policy. Office access "
             "badges and visitor policy were updated after the audit."),
    Document("d10", "Support load",
             "Support Ticket Surge led to Hiring Freeze Exception. Ticket volume "
             "doubled after the holiday release."),
    Document("d11", "Staffing change",
             "Hiring Freeze Exception funded Weekend Support Rotation. Two "
             "contractors now cover Saturday and Sunday queues."),
    Document("d12", "Ticket quality",
             "Support Ticket Surge reviewed Response Template Library. Templates "
             "for common ticket replies were rewritten for clarity."),
    Document("d13", "Mobile quality",
             "Mobile Crash Reports reported Battery Drain Bug. The app drained "
             "phones overnight even when idle."),
    Document("d14", "Release decision",
             "Battery Drain Bug delayed Spring Release Train. The release moved "
             "by two weeks while engineers fixed background sync."),
    Document("d15", "Crash triage",
             "Mobile Crash Reports reviewed Login Screen Errors. Login errors "
             "were mostly expired sessions, not crashes."),
    Document("d16", "Pricing experiment",
             "Pricing Experiment Results influenced Enterprise Discount Policy. "
             "Discounts above fifteen percent did not improve conversion."),
    Document("d17", "Discount approvals",
             "Enterprise Discount Policy approved Strategic Account Exceptions. "
             "Named strategic accounts may still request deeper discounts."),
    Document("d18", "Pricing page",
             "Pricing Experiment Results reviewed Pricing Page Layout. The new "
             "layout showed annual pricing first."),
    Document("d19", "Migration approach",
             "Aurora Migration Plan uses Blue Green Deployment. Traffic shifts "
             "gradually between the old and new environments."),
    Document("d20", "Support schedule",
             "Weekend Support Rotation uses Follow Sun Schedule. Coverage passes "
             "between regions as the workday ends."),
]

# kind: multi = answer needs a relationship hop; single = direct fact (graph
# should not help); negative = not in corpus (both should fail to find it).
QUESTIONS = [
    {"text": "Which account decision changed because of what the Q3 Churn Study found?",
     "answer": "Harbor Retail Renewal", "gold": ["d01", "d02"], "kind": "multi"},
    {"text": "What engineering plan came out of the Atlas Database Outage?",
     "answer": "Platform Rewrite Proposal", "gold": ["d04", "d05"], "kind": "multi"},
    {"text": "What upgrade is needed before the launch that the Vendor Security Audit stopped?",
     "answer": "Identity Service Upgrade", "gold": ["d07", "d08"], "kind": "multi"},
    {"text": "What staffing arrangement was paid for after the Support Ticket Surge?",
     "answer": "Weekend Support Rotation", "gold": ["d10", "d11"], "kind": "multi"},
    {"text": "What release slipped because of the problem in the Mobile Crash Reports?",
     "answer": "Spring Release Train", "gold": ["d13", "d14"], "kind": "multi"},
    {"text": "What exception path exists because of the Pricing Experiment Results?",
     "answer": "Strategic Account Exceptions", "gold": ["d16", "d17"], "kind": "multi"},
    {"text": "What deployment approach does the Aurora Migration Plan use?",
     "answer": "Blue Green Deployment", "gold": ["d19"], "kind": "single"},
    {"text": "What schedule does the Weekend Support Rotation use?",
     "answer": "Follow Sun Schedule", "gold": ["d20"], "kind": "single"},
    {"text": "Which vendor won the Quantum Computing Procurement?",
     "answer": "Quantum Computing Procurement", "gold": [], "kind": "negative"},
]

# ---------------------------------------------------------------------------
# Hard set: the vocabulary trap, at scale.
#
# Real workplaces are full of documents that *mention* a topic — meeting
# notes, dashboards, training pages, FAQs. Those documents share vocabulary
# with your question, so similarity search fills its budget with them. The
# document that actually answers the question often uses different words
# entirely, because it was written by a different team for a different
# purpose. It is only reachable through a relationship.
#
# Each chain below: source -> bridge -> answer, plus four topical
# distractor documents that mention the source and the question's topic
# words but contain no answer. Same scorer, same k=4 budget for both
# methods — the baseline is not weakened, the corpus is just honest about
# how much topical noise real document stores contain.
# ---------------------------------------------------------------------------

_HARD_CHAINS = [
    ("Pricing Experiment Results", "influenced", "Enterprise Discount Policy",
     "approved", "Strategic Account Exceptions",
     "A customer wants a deeper discount than the cap that followed the "
     "Pricing Experiment Results. What path can they use?",
     "customer deeper discount cap path approval pricing sales deal quote"),
    ("Q3 Churn Study", "reported", "Slow Onboarding Delays",
     "influenced", "Harbor Retail Renewal",
     "Which account decision changed because of what the Q3 Churn Study "
     "found about customers leaving?",
     "account decision changed customers leaving churn retention meeting"),
    ("Atlas Database Outage", "caused", "Checkout Failures",
     "triggered", "Platform Rewrite Proposal",
     "What engineering plan came out of the Atlas Database Outage and "
     "the shopping disruption?",
     "engineering plan shopping disruption outage database checkout incident"),
    ("Vendor Security Audit", "blocked", "Northwind Integration Launch",
     "depends on", "Identity Service Upgrade",
     "What upgrade is needed before the partner launch that the Vendor "
     "Security Audit stopped?",
     "upgrade partner launch stopped audit security vendor integration"),
    ("Support Ticket Surge", "led to", "Hiring Freeze Exception",
     "funded", "Weekend Support Rotation",
     "What staffing arrangement was paid for after the Support Ticket "
     "Surge overwhelmed the help desk?",
     "staffing arrangement paid help desk tickets support hiring queue"),
    ("Mobile Crash Reports", "reported", "Battery Drain Bug",
     "delayed", "Spring Release Train",
     "What release slipped because of the phone problem in the Mobile "
     "Crash Reports?",
     "release slipped phone problem crash mobile app quality"),
    ("Hospital Discharge Audit", "reported", "Medication Reconciliation Gap",
     "triggered", "Pharmacist Callback Program",
     "What patient safety program started because of the Hospital "
     "Discharge Audit findings?",
     "patient safety program discharge hospital audit findings care"),
    ("Supplier Quality Inspection", "reported", "Component Tolerance Drift",
     "delayed", "Electric Vehicle Launch",
     "What product launch moved because of the factory issue in the "
     "Supplier Quality Inspection?",
     "product launch moved factory issue supplier quality inspection parts"),
]

_DISTRACTOR_TEMPLATES = [
    "{a} was discussed in the weekly meeting. The team reviewed {kw} "
    "and agreed to revisit the topic next quarter.",
    "Dashboard summary: {a}. Charts track {kw} over time for managers "
    "who want a quick status update.",
    "Training notes mention {a} as background reading. New joiners "
    "learn the vocabulary around {kw}.",
    "Frequently asked questions about {a}: where to find the report, "
    "who owns {kw}, and when the next review happens.",
]


def _build_hard_set():
    docs, questions = [], []
    for i, (a, r1, b, r2, c, q, kw) in enumerate(_HARD_CHAINS, start=1):
        p = f"h{i}"
        docs.append(Document(f"{p}a", "Source finding",
                             f"{a} {r1} {b}. The finding was documented "
                             "for the team."))
        docs.append(Document(f"{p}b", "Decision log",
                             f"{b} {r2} {c}. This was recorded in the "
                             "decision log."))
        for j, template in enumerate(_DISTRACTOR_TEMPLATES):
            docs.append(Document(f"{p}x{j}", "Topical notes",
                                 template.format(a=a, kw=kw)))
        questions.append({"text": q, "answer": c,
                          "gold": [f"{p}a", f"{p}b"], "kind": "multi"})
    docs.append(Document("hs1", "Migration approach",
                         "Aurora Migration Plan uses Blue Green Deployment. "
                         "Traffic shifts gradually between environments."))
    docs.append(Document("hs2", "Support schedule",
                         "Weekend Support Rotation uses Follow Sun Schedule. "
                         "Coverage passes between regions as the day ends."))
    questions += [
        {"text": "What deployment approach does the Aurora Migration Plan use?",
         "answer": "Blue Green Deployment", "gold": ["hs1"], "kind": "single"},
        {"text": "What schedule does the Weekend Support Rotation use?",
         "answer": "Follow Sun Schedule", "gold": ["hs2"], "kind": "single"},
        {"text": "Which vendor won the Quantum Computing Procurement?",
         "answer": "Quantum Computing Procurement", "gold": [],
         "kind": "negative"},
    ]
    return docs, questions


HARD_DOCUMENTS, HARD_QUESTIONS = _build_hard_set()
