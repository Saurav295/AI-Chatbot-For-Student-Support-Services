# Campus Desk — Student Support Chatbot (prototype)

A working prototype of an AI chatbot for student support: FAQs (admissions,
fees, courses), academic guidance, and wellbeing support — with a hard
safety rail for crisis messages that bypasses the LLM and returns fixed
helpline info instead.

## What's inside

```
student-support-bot/
├── backend/
│   ├── server.py         FastAPI app: classification, FAQ retrieval, Claude call, crisis handling
│   ├── faq_data.json     Sample FAQ knowledge base (edit/extend this)
│   └── requirements.txt
├── frontend/
│   └── index.html        Single-file chat widget (HTML/CSS/JS, no build step)
└── README.md
```

## How it works

1. **Crisis check first.** Every message is checked against a set of
   crisis-language patterns *before* anything touches the LLM. If matched,
   the bot returns a fixed response with helpline numbers — no generative
   text in that path, on purpose.
2. **Classification.** Remaining messages are tagged `wellbeing`,
   `academic`, or `faq` using simple keyword rules (good enough for a
   prototype — swap for a small classifier or embedding similarity later).
3. **FAQ retrieval.** For FAQ-leaning messages, the backend does keyword
   overlap scoring against `faq_data.json` and passes the top matches to
   Claude as grounding context, so answers stay tied to real institutional
   info instead of the model guessing.
4. **Response generation.** Claude (`claude-sonnet-4-6`) generates the reply
   using a system prompt that keeps it warm, honest about uncertainty, and
   careful not to give clinical/diagnostic advice on wellbeing topics.

## Run it locally

```bash
cd backend
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn server:app --reload --port 8000
```

Then open **http://localhost:8000** in your browser — the backend also
serves the frontend widget directly, so no separate server is needed for
this prototype.

(If you'd rather run the frontend separately, e.g. from a different origin,
just open `frontend/index.html` directly — the `API_URL` constant near the
top of the `<script>` tag points at `http://localhost:8000/api/chat`.)

## Customize before using this with real students

- **`INSTITUTION_NAME`, `CRISIS_RESOURCES`** in `server.py` — replace with
  your actual campus counseling center's phone number/hours, and check the
  national helplines are correct for your country.
- **`faq_data.json`** — replace the sample entries with your real FAQ set.
  For a large FAQ set (hundreds+ of entries), swap the keyword-overlap
  `retrieve_faqs()` function for embedding-based retrieval (e.g. a vector
  store) so matching stays accurate as it grows.
- **`CRISIS_PATTERNS` / `WELLBEING_KEYWORDS` / `ACADEMIC_KEYWORDS`** — these
  are simple regex/keyword lists. Consider having your counseling team
  review the crisis patterns specifically, since missed detections there
  matter most.
- **CORS** — `allow_origins=["*"]` is fine for local testing; lock it down
  to your real frontend domain before deploying.
- **Human handoff** — this prototype doesn't include a "connect me to a
  real person" escalation button. For a production version, add one,
  especially for wellbeing conversations that go beyond a quick check-in.

## Suggested next steps

- Add authentication so chat history can be tied to a logged-in student.
- Add a persistent conversation store (currently history lives only in the
  browser tab).
- Add analytics on which FAQ categories get asked most, to guide what to
  expand.
- Get your counseling center to review and approve the wellbeing system
  prompt and crisis-resource text before any real deployment.
