import unittest

from src.data import read_orders, read_tickets
from src.llm import answer
from src.text import clean_text, classify_ticket
from src.tools import check_delay_compensation


class TestSwiggyCareSmoke(unittest.TestCase):
    def test_raw_data_shapes_and_ticket_balance(self):
        orders = read_orders()
        tickets = read_tickets()
        self.assertEqual(len(orders), 4080)
        self.assertEqual(len(tickets), 900)
        counts = tickets["category"].value_counts().to_dict()
        self.assertEqual(len(counts), 6)
        for cat, n in counts.items():
            self.assertEqual(n, 150, f"Expected 150 tickets for {cat}")

    def test_sanity_orders_delay_and_compensation(self):
        expected = [
            ("ORD000266", 104, 100),
            ("ORD000009", 30, 50),
            ("ORD000001", 29, 0),
        ]
        for oid, exp_delay, exp_inr in expected:
            res = check_delay_compensation(oid)
            self.assertEqual(res["delay_min"], exp_delay)
            self.assertEqual(res["compensation_inr"], exp_inr)

    def test_clean_text_removes_noise(self):
        sample = "Order #ORD000123 delayed 45 mins https://help.example.com/t/123 @support #late!!!"
        tokens = clean_text(sample)
        joined = " ".join(tokens)
        self.assertNotIn("http", joined)
        self.assertNotIn("@", joined)
        self.assertNotIn("#", joined)
        self.assertFalse(any(ch.isdigit() for ch in joined))
        self.assertIn("delayed", tokens)

    def test_out_of_scope_policy_refusal(self):
        reply = answer("What is the capital of Australia?")
        self.assertEqual(reply, "No policy found for this question.")

    def test_classify_late_delivery_ticket(self):
        category, confidence = classify_ticket("my order has not arrived and it is late")
        self.assertEqual(category, "late_delivery")
        self.assertGreater(confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
