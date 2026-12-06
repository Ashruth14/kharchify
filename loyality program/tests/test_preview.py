import unittest
from datetime import timedelta
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import preview as app


class MessageRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = app.load_data(app.ROOT / 'data')[2]

    def setUp(self):
        self.today = app.DEMO_DATE
        self.person = dict(customer_id='X', first_name='Test', last_feedback_date=None,
                           last_promo_date=None, **{k: True for k in app.CONSENTS})

    def check(self, ages, channel='push'):
        history = [dict(order_id=str(i), order_date=self.today-timedelta(days=a),
                        item='pizza', category='pizza') for i, a in enumerate(ages)]
        return app.make_preview(self.person, history, self.templates, self.today, channel)

    def test_recent_order_takes_priority(self):
        self.assertEqual(self.check([1, 7, 14]).intent, 'feedback')

    def test_future_and_empty(self):
        for ages in ([-1], []):
            p = self.check(ages)
            self.assertEqual((p.status, p.body), ('no_draft', ''))

    def test_regular_overdue(self):
        self.assertEqual(self.check([21, 28, 35]).intent, 'welcome_back')

    def test_same_weekday_frequency(self):
        p = self.check([7, 14])
        self.assertEqual((p.intent, p.status), ('food_nudge', 'draft'))

    def test_same_date_not_counted_twice(self):
        self.assertEqual(self.check([7, 7]).status, 'no_draft')

    def test_sparse_and_stale(self):
        self.assertEqual(self.check([84, 91]).status, 'no_draft')

    def test_per_channel_per_purpose_consent(self):
        self.person.update(promo_push=False, feedback_whatsapp=False)
        for ages, ch in (([7, 14], 'push'), ([1], 'whatsapp')):
            p = self.check(ages, ch)
            self.assertEqual((p.status, p.title, p.body), ('no_draft', '', ''))
        self.assertEqual(self.check([7, 14], 'whatsapp').status, 'draft')
        self.assertEqual(self.check([1], 'push').status, 'draft')

    def test_cooldown_boundary(self):
        for age, expected in [(6, 'no_draft'), (7, 'draft')]:
            self.person['last_promo_date'] = self.today-timedelta(days=age)
            self.assertEqual(self.check([7, 14]).status, expected)

    def test_no_second_request_for_same_meal(self):
        self.person['last_feedback_date'] = self.today-timedelta(days=1)
        self.assertIn('already requested', self.check([1]).reason)

    def test_no_fallback_promotion_after_blocked_feedback(self):
        self.person['feedback_push'] = False
        self.assertEqual(self.check([1, 7, 14]).status, 'no_draft')

    def test_future_contact_is_not_treated_as_safe(self):
        self.person['last_promo_date'] = self.today+timedelta(days=1)
        self.assertEqual(self.check([7, 14]).status, 'no_draft')

    def test_demo_dataset(self):
        customers, histories, templates = app.load_data(app.ROOT / 'data')
        def result(cid, ch='push'):
            return app.make_preview(customers[cid], histories[cid], templates, self.today, ch)
        for cid, kind in [('C101', 'feedback'), ('C102', 'food_nudge'), ('C103', 'welcome_back')]:
            p = result(cid)
            self.assertEqual((p.intent, p.status), (kind, 'draft'))
            self.assertNotIn('{', p.body)
        self.assertEqual(result('C104').status, 'no_draft')


if __name__ == '__main__':
    unittest.main()
