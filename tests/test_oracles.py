"""Unit tests for the rule-based checkers and the scorer (standard library only).

Run:  python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import score  # noqa: E402
from oracles import (extraction_oracle, intent_oracle, math_oracle,  # noqa: E402
                     math_working_errors, parse_dates, to_24h, tool_oracle)

INTENT = ("Classify the customer message into one of these intents: order_status, cancel_order, "
          "refund_request, change_address, product_question, technical_issue, billing_issue, "
          "speak_to_agent. Reply with the intent only.\n\nMessage: ")
EXTRACT = ("Extract the order details from the message as JSON with the keys product, quantity, city "
           "and delivery_date (YYYY-MM-DD). Reply with JSON only.\n\nMessage: ")
TOOL = "You can call exactly one of these tools: ...\n\nRequest: "
MATH = "Solve the problem. ...\n\nProblem: "


class TestPrimitives(unittest.TestCase):
    def test_dates_all_formats(self):
        self.assertEqual(parse_dates("on 2027-03-24"), ["2027-03-24"])
        self.assertEqual(parse_dates("on 25/05/2027"), ["2027-05-25"])          # DD/MM
        self.assertEqual(parse_dates("on 3 November 2026"), ["2026-11-03"])
        self.assertEqual(parse_dates("on september 21, 2026"), ["2026-09-21"])  # lowercase
        self.assertEqual(parse_dates("on 31/02/2027"), [])                      # invalid date

    def test_24h(self):
        self.assertEqual(to_24h(4, 30, "pm"), "16:30")
        self.assertEqual(to_24h(12, 0, "pm"), "12:00")
        self.assertEqual(to_24h(12, 15, "am"), "00:15")
        self.assertEqual(to_24h(15, 45, None), "15:45")


class TestOracles(unittest.TestCase):
    def test_intent(self):
        self.assertEqual(intent_oracle(INTENT + "I want to cancel #C71126. Thank you!"), "cancel_order")
        self.assertEqual(intent_oracle(INTENT + "Hi, is the desk lamp available in black?"), "product_question")
        self.assertEqual(intent_oracle(INTENT + "I returned the headset 11 days ago and still haven't been refunded."),
                         "refund_request")
        self.assertIsNone(intent_oracle(INTENT + "Something completely different."))

    def test_extraction_number_words_and_plurals(self):
        got = extraction_oracle(EXTRACT + "We need four wireless mice in Dhaka on 16/01/2027, please confirm.")
        self.assertEqual(got, {"product": "wireless mouse", "quantity": 4, "city": "Dhaka",
                               "delivery_date": "2027-01-16"})

    def test_extraction_ignores_contact_digits(self):
        got = extraction_oracle(EXTRACT + "Order request: laptop stand, quantity 57, deliver to Lahore, "
                                          "date 23 July 2026. Contact: Tariq Santos, +1 (288) 555-0151, t@example.com")
        self.assertEqual(got["quantity"], 57)
        self.assertEqual(got["delivery_date"], "2026-07-23")

    def test_tool_currency_direction(self):
        self.assertEqual(tool_oracle(TOOL + "Convert 88 USD to AED."),
                         {"tool": "convert_currency", "arguments": {"amount": 88, "from": "USD", "to": "AED"}})
        self.assertEqual(tool_oracle(TOOL + "I have 6000 UAE dirhams. How many British pounds is that?"),
                         {"tool": "convert_currency", "arguments": {"amount": 6000, "from": "AED", "to": "GBP"}})

    def test_tool_meeting_and_weather(self):
        self.assertEqual(tool_oracle(TOOL + "Set up time with Maria Iqbal on 14/02/2026 at 4:30 pm."),
                         {"tool": "book_meeting", "arguments": {"person": "Maria Iqbal", "date": "2026-02-14",
                                                                "time": "16:30"}})
        self.assertEqual(tool_oracle(TOOL + "Should I take an umbrella in London on 28/04/2027?"),
                         {"tool": "get_weather", "arguments": {"city": "London", "date": "2027-04-28"}})
        self.assertEqual(tool_oracle(TOOL + "Has order #c56568 shipped?"),
                         {"tool": "get_order_status", "arguments": {"order_id": "C56568"}})

    def test_math(self):
        self.assertEqual(math_oracle(MATH + "A team dinner costs 86. They add a 20% tip and split the bill "
                                            "equally between 2 people. How much does each person pay?"), "51.60")
        self.assertEqual(math_oracle(MATH + "The price of a product went from 150 to 142.50. "
                                            "By what percentage did it decrease?"), "5")
        self.assertEqual(math_oracle(MATH + "A customer buys 11 desk lamps at 156 each and uses a 15% discount "
                                            "code. What do they pay in total?"), "1458.60")
        self.assertEqual(math_working_errors("Sum: 175 + 135 + 125 = 435\nAverage: 435 / 3 = 155\nAnswer: 155"),
                         ["Average: 435 / 3 = 155"])


class TestScorer(unittest.TestCase):
    def test_strict_vs_lenient(self):
        ref = json.dumps({"tool": "get_order_status", "arguments": {"order_id": "A1"}})
        fenced = f"```json\n{ref}\n```"
        s = score("tool_call", fenced, ref)
        self.assertFalse(s["strict"])
        self.assertTrue(s["lenient"])
        self.assertTrue(score("intent", " cancel_order\n", "cancel_order")["strict"])
        self.assertFalse(score("intent", "The intent is cancel_order.", "cancel_order")["strict"])
        self.assertTrue(score("intent", "The intent is cancel_order.", "cancel_order")["lenient"])

    def test_math_and_numbers(self):
        ref = "Items: 3 x 146 = 438\nTotal: 438 + 12 = 450\nAnswer: 450"
        self.assertTrue(score("math", "Total is 450.\nAnswer: 450.00", ref)["strict"])
        self.assertFalse(score("math", "The total is 450.", ref)["strict"])
        self.assertTrue(score("math", "The total is 450.", ref)["lenient"])
        ext = json.dumps({"product": "webcam", "quantity": 5, "city": "Doha", "delivery_date": "2026-01-01"})
        self.assertFalse(score("extraction", ext.replace("5", '"5"'), ext)["strict"])  # quantity must be a number


if __name__ == "__main__":
    unittest.main()
