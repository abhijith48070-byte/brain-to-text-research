"""Conservative offline intent extraction and email drafting for research demos.

Only explicit cues are interpreted. The template backend is deterministic.
The optional local instruction model receives extracted fields for drafting.
"""
import argparse
import json
from pathlib import Path
import re

RECIPIENTS = {
    "professor": r"\b(professor|prof|lecturer)\b",
    "teacher": r"\b(teacher|tutor)\b",
    "manager": r"\b(manager|supervisor|boss)\b",
    "colleague": r"\b(colleague|coworker|co worker|teammate)\b",
    "advisor": r"\b(advisor|adviser|mentor)\b",
}
PURPOSES = {
    "availability": r"\b(available|availability|free slots?|open slots?|empty slots?|time slots?)\b",
    "extension": r"\b(extension|extend|extra time)\b",
    "meeting": r"\b(meeting|meet|schedule a call|schedule a chat)\b",
    "update": r"\b(update|progress|status report)\b",
    "thanks": r"\b(thank|thanks|thanking|gratitude)\b",
    "absence": r"\b(absent|absence|miss class|miss the class)\b",
}
DAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today)"
DATE = re.compile(r"\b(?:next\s+|this\s+)?" + DAY + r"\b|\b\d{4}-\d{2}-\d{2}\b", re.I)
EMAIL = re.compile(r"\b(email|e mail|mail|message|write|draft)\b", re.I)
TOPIC = re.compile(r"\b(assignment|project|exam|class|report|lecture|presentation|application|deadline)\b", re.I)


def clean(text):
    return " ".join(re.sub(r"[^\w\s-]", " ", text.lower()).split())


def extract(text):
    """Return explicit slots and reasons to abstain. No inferred names or dates."""
    if not isinstance(text, str) or not 1 <= len(text) <= 1000:
        raise ValueError("Enter between 1 and 1000 characters.")
    s = clean(text)
    recipients = [k for k, pattern in RECIPIENTS.items() if re.search(pattern, s)]
    purposes = [k for k, pattern in PURPOSES.items() if re.search(pattern, s)]
    dates = list(dict.fromkeys(m.group(0).lower() for m in DATE.finditer(text)))
    topic_text = re.sub(r"\bstatus report\b", "status update", s)
    topics = list(dict.fromkeys(m.group(0).lower() for m in TOPIC.finditer(topic_text)))
    action = "email" if EMAIL.search(s) else None
    fields = {"action": action, "recipient": recipients[0] if len(recipients) == 1 else None,
              "purpose": purposes[0] if len(purposes) == 1 else None,
              "date": dates[0] if len(dates) == 1 else None,
              "topic": topics[0] if len(topics) == 1 else None}
    reasons = []
    if re.search(r"\b(?:do not|don't|never|no need to|not to)\b", text, re.I):
        reasons.append("Instruction contains negation")
    for key, values in (("recipient", recipients), ("purpose", purposes), ("date", dates), ("topic", topics)):
        if len(values) > 1:
            reasons.append("Conflicting or multiple " + key + " cues")
    for key in ("action", "recipient", "purpose"):
        if not fields[key]:
            reasons.append("Missing " + key)
    return {"fields": fields, "status": "clarify" if reasons else "ready", "reasons": reasons}


SUBJECTS = {"availability": "Availability", "extension": "Extension request",
            "meeting": "Meeting request", "update": "Progress update",
            "thanks": "Thank you", "absence": "Absence notification"}
REQUESTS = {
    "availability": "Could you please let me know when you are available?",
    "extension": "Could I please request an extension{date}?",
    "meeting": "Could we arrange a meeting{date}?",
    "update": "I wanted to share a brief progress update{date}. [Add the update here.]",
    "thanks": "Thank you for your help. I appreciate your time.",
    "absence": "I wanted to let you know that I will be absent{date}.",
}


def template(fields):
    purpose = fields["purpose"]
    recipient = fields["recipient"]
    greeting = "Professor" if recipient == "professor" else recipient.capitalize()
    value = fields.get("date")
    if value:
        value = re.sub(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                       lambda m: m.group().capitalize(), value)
    date = " for " + value if value else ""
    if purpose == "extension" and value:
        date = " until " + value
    if purpose in ("absence", "meeting") and value:
        date = (" " if value.endswith(("today", "tomorrow")) else " on ") + value
    body = REQUESTS[purpose].format(date=date)
    topic = fields.get("topic")
    subject = SUBJECTS[purpose] + (" regarding " + topic if topic else "")
    if topic:
        body = "I am writing regarding " + topic + ". " + body
    return f"Subject: {subject}\n\nDear {greeting},\n\n{body}\n\nBest regards,\n[Your name]"


def draft_issues(text, fields):
    """Conservative lexical guard. Passing is not a semantic guarantee."""
    if not text:
        return ["Empty draft"]
    allowed = set(re.findall(r"[a-z]+|\d+", template(fields).lower()))
    allowed.update("""subject dear hello hi sincerely regards best kind warm thank thanks you
    your name for time consideration understanding help assistance hope well am writing
    would appreciate kindly please let know if convenient discuss request requesting
    scheduled schedule arrange meeting availability available free slots time update progress
    project assignment exam class report lecture presentation application deadline
    professor teacher manager colleague advisor adviser mentor extension extend extra
    absent absence tomorrow today on until the a an to of and in my i you it is
    regarding about that with for""".split())
    words = set(re.findall(r"[a-z]+|\d+", text.lower()))
    issues = []
    unknown = sorted(words - allowed)
    if unknown:
        issues.append("Unrecognized words: " + ", ".join(unknown))
    dates = set(m.group(0).lower() for m in DATE.finditer(text))
    expected = {fields["date"]} if fields.get("date") else set()
    if dates != expected:
        issues.append("Date differs from supplied fields")
    recipients = {k for k, pattern in RECIPIENTS.items() if re.search(pattern, text, re.I)}
    if recipients != {fields["recipient"]}:
        issues.append("Recipient differs from supplied field")
    purposes = {k for k, pattern in PURPOSES.items() if re.search(pattern, text, re.I)}
    if purposes != {fields["purpose"]}:
        issues.append("Purpose differs from supplied field")
    topics = {m.group(0).lower() for m in TOPIC.finditer(re.sub(r"\bstatus report\b", "status update", text, flags=re.I))}
    if topics != ({fields["topic"]} if fields.get("topic") else set()):
        issues.append("Topic differs from supplied field")
    if not text.lstrip().lower().startswith("subject:") or "[your name]" not in text.lower():
        issues.append("Missing subject or sender placeholder")
    if fields.get("topic") and not re.search(r"\b"+re.escape(fields["topic"])+r"\b", text, re.I):
        issues.append("Topic missing")
    return issues


class LocalDrafter:
    """Optional local instruction model. Weights must already be downloaded."""
    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(4)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                         dtype=torch.float32).eval()

    def __call__(self, fields):
        messages = [
            {"role": "system", "content": "Draft a concise email using only the supplied facts. Never add dates, times, locations, reasons or outcomes. Use [Your name] for the sender. Begin with Subject:. Do not send anything."},
            {"role": "user", "content": "Fields: " + json.dumps(fields) + "\nFactual draft to follow closely:\n" + template(fields)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=180, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def process(text, drafter=None):
    result = extract(text)
    result["input"] = text
    result["backend"] = "local_model" if drafter else "template"
    result["draft"] = None
    if result["status"] == "ready":
        fields = result["fields"]
        if drafter:
            candidate = drafter(fields)
            issues = draft_issues(candidate, fields)
            if issues:
                result["backend"] = "template_fallback"
                result["model_rejection_reasons"] = issues
                result["draft"] = template(fields)
            else:
                result["draft"] = candidate
        else:
            result["draft"] = template(fields)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instruction")
    p.add_argument("--model", type=Path, help="Local instruction-tuned model directory")
    args = p.parse_args()
    print(json.dumps(process(args.instruction, LocalDrafter(args.model) if args.model else None), indent=2))


if __name__ == "__main__":
    main()
