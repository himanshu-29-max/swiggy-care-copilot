import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)


VALID_ORD_RE = re.compile(r"\b(ORD\d{6})\b")
ANY_ORD_RE = re.compile(r"\b(ORD[A-Za-z0-9]*)\b")


def _format_history(session, recalled):
    kept = session.history_for_prompt()
    lines = []
    if session.key_facts:
        lines.append(f"Key facts: {session.key_facts}")
    if recalled:
        rec_str = "; ".join(
            f"Turn {r['turn']} (score={r['score']:.3f}): {r['text']}" for r in recalled
        )
        lines.append(f"Recalled turns: {rec_str}")
    if kept:
        buf_str = " | ".join(f"{t['role']}: {t['text']}" for t in kept)
        lines.append(f"Recent buffer: {buf_str}")
    return "\n".join(lines)


def run_agent(message, session=None):
    if session is None:
        session = Memory()

    raw_text = "" if message is None else str(message)
    trace = []

    # 1. Perceive + Validate empty message
    if not raw_text.strip():
        thought = "Message is empty or whitespace-only; refuse politely without calling tools."
        refusal = "Please provide a message or order ID so I can help you."
        trace.append({
            "thought": thought,
            "action": "refuse",
            "action_input": {"reason": "empty_message"},
            "observation": refusal,
        })
        return {
            "answer": refusal,
            "trace": trace,
            "recalled": [],
            "buffer_tokens": session.buffer_stats()[0],
            "dropped_turns": session.buffer_stats()[1],
        }

    # Recall before adding the current turn so vector search only finds earlier turns.
    recalled = session.recall(raw_text, k=2)
    session.add_user_turn(raw_text)

    valid_match = VALID_ORD_RE.search(raw_text)
    any_match = ANY_ORD_RE.search(raw_text)

    # Validate malformed order ID (e.g. ORD00026) before classifying or calling tools.
    if any_match and not valid_match:
        bad_id = any_match.group(1)
        thought = f"Order ID '{bad_id}' is malformed (must be ORD + 6 digits); refuse without calling tools."
        refusal = f"The order ID '{bad_id}' is not valid. Please share an order ID in the format ORD followed by 6 digits (for example, ORD000266)."
        trace.append({
            "thought": thought,
            "action": "refuse",
            "action_input": {"order_id": bad_id},
            "observation": refusal,
        })
        session.add_ai_turn(refusal)
        used_tokens, dropped = session.buffer_stats()
        return {
            "answer": refusal,
            "trace": trace,
            "recalled": recalled,
            "buffer_tokens": used_tokens,
            "dropped_turns": dropped,
        }

    category, confidence = classify_ticket(raw_text)
    lower_msg = raw_text.lower()
    explicit_oid = valid_match.group(1) if valid_match else None
    remembered_oid = session.key_facts.get("last_order_id", None)

    is_memory_query = any(
        kw in lower_msg
        for kw in ["remind me", "what is my name", "which order", "what did i ask", "earlier"]
    )
    is_greeting = (
        any(kw in lower_msg for kw in ["i am ", "my name is ", "hello", "hi "])
        and explicit_oid is None
        and not any(kw in lower_msg for kw in ["late", "delay", "refund", "compensation", "policy", "fee", "cash", "promo", "freeze", "number", "gold"])
    )
    is_late_or_comp = any(
        kw in lower_msg for kw in ["late", "delay", "compensation", "wait", "eta", "credit"]
    )

    history_str = _format_history(session, recalled)

    # 2. Reason & 3. Act
    if is_memory_query:
        thought = "User is asking about earlier conversation or remembered details; answer from key facts and vector recall tagged [MEMORY]."
        if "what did i ask" in lower_msg or "earlier" in lower_msg:
            if recalled:
                top_r = recalled[0]
                mem_text = (
                    f"In turn {top_r['turn']} (similarity {top_r['score']:.4f}), "
                    f"you asked: {top_r['text']}"
                )
            else:
                mem_text = "No earlier turns found in memory."
        else:
            name = session.key_facts.get("name", "unknown")
            city = session.key_facts.get("city", "unknown")
            last_oid = session.key_facts.get("last_order_id", "none")
            mem_text = (
                f"Your name is {name} (from {city}) and the order you complained about is {last_oid}."
            )

        trace.append({
            "thought": thought,
            "action": "memory_lookup",
            "action_input": {"key_facts": dict(session.key_facts), "top_recall": recalled[:1]},
            "observation": mem_text,
        })
        prompt = build_prompt(raw_text, [{"id": "MEMORY", "text": mem_text}], history=history_str)
        final_answer = mock_llm(prompt)

    elif is_greeting:
        name = session.key_facts.get("name", "there")
        city = session.key_facts.get("city", "")
        city_part = f" from {city}" if city else ""
        mem_text = f"Hello {name}{city_part}! How can I help with your Swiggy order or care question today?"
        thought = "Greeting or introduction detected; acknowledge remembered customer details."
        trace.append({
            "thought": thought,
            "action": "memory_lookup",
            "action_input": {"key_facts": dict(session.key_facts)},
            "observation": mem_text,
        })
        prompt = build_prompt(raw_text, [{"id": "MEMORY", "text": mem_text}], history=history_str)
        final_answer = mock_llm(prompt)

    elif explicit_oid or (remembered_oid and is_late_or_comp):
        target_oid = explicit_oid or remembered_oid
        thought = f"Order ID {target_oid} is present (explicit or remembered); fetch order details first."
        details = get_order_details(target_oid)
        trace.append({
            "thought": thought,
            "action": "get_order_details",
            "action_input": {"order_id": target_oid},
            "observation": details,
        })

        if "error" in details:
            final_answer = f"Sorry, I could not find order {target_oid} in our records. Please double-check the order ID."
        else:
            comp = check_delay_compensation(target_oid)
            trace.append({
                "thought": f"Order {target_oid} found; check P01 delay compensation.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": target_oid},
                "observation": comp,
            })
            risk = predict_refund_risk(target_oid)
            trace.append({
                "thought": f"Also check refund-risk score for {target_oid}.",
                "action": "predict_refund_risk",
                "action_input": {"order_id": target_oid},
                "observation": risk,
            })
            summary_text = (
                f"Order {target_oid} had a delay of {comp['delay_min']} minutes "
                f"(promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min). "
                f"Under P01 late delivery compensation, the credit is INR {comp['compensation_inr']}. "
                f"Refund risk probability is {risk['risk_probability']}."
            )
            prompt = build_prompt(raw_text, [{"id": "P01", "text": summary_text}], history=history_str)
            final_answer = mock_llm(prompt)

    else:
        thought = f"No order ID provided (predicted category={category}, conf={confidence:.2f}); search policy handbook."
        pol_out = search_policy(raw_text)
        trace.append({
            "thought": thought,
            "action": "search_policy",
            "action_input": {"query": raw_text},
            "observation": pol_out,
        })
        results = pol_out["results"]
        if not results or results[0]["score"] < MIN_SCORE:
            prompt = build_prompt(raw_text, [], history=history_str)
        else:
            prompt = build_prompt(raw_text, results, history=history_str)
        final_answer = mock_llm(prompt)

    session.add_ai_turn(final_answer)
    used_tokens, dropped = session.buffer_stats()
    return {
        "answer": final_answer,
        "trace": trace,
        "recalled": recalled,
        "buffer_tokens": used_tokens,
        "dropped_turns": dropped,
    }


if __name__ == "__main__":
    print("=== 3 VALIDATION CASES ===")
    for label, msg in [
        ("Malformed ID", "Where is ORD00026?"),
        ("Empty", "   "),
        ("Unknown ID", "ORD999999 never reached me"),
    ]:
        res = run_agent(msg, Memory())
        tools = [t["action"] for t in res["trace"]]
        print(f"{label}: tools={tools} | answer={res['answer']}")

    print("\n=== 12-TURN SCRIPTED SESSION ===")
    turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    sess = Memory()
    for i, msg in enumerate(turns, 1):
        res = run_agent(msg, sess)
        tools = [t["action"] for t in res["trace"]]
        rec = [(r["turn"], round(r["score"], 4)) for r in res["recalled"]]
        print(
            f"T{i:02d} | buf_tok={res['buffer_tokens']} | dropped={res['dropped_turns']} "
            f"| tools={tools} | recalled={rec}"
        )
        print(f"   USER: {msg}")
        print(f"   ANS : {res['answer']}")

    print("\n=== 8 SINGLE-MESSAGE SCENARIOS ===")
    scenarios = [
        "ORD000266 was delivered so late, what do I get?",
        "Order ORD000047 arrived late",
        "ORD000009 reached after a long wait",
        "ORD000001 was a bit late",
        "ORD000002 was fine, just checking the status",
        "ORD999999 never reached me",
        "Where is ORD00026?",
        "How long does a card refund take?",
    ]
    for i, msg in enumerate(scenarios, 1):
        res = run_agent(msg, Memory())
        tools = [t["action"] for t in res["trace"]]
        print(f"S{i}: tools={tools} | answer={res['answer']}")
